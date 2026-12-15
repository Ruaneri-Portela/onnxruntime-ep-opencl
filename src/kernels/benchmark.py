"""Standalone OpenCL GEMM benchmark and offline tuner. Never changes runtime defaults."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROFILES = ("generic", "Intel/Xe-LP", "NVIDIA/Ampere", "NVIDIA/Blackwell",
            "Qualcomm/A7xx", "AMD/TeraScale2", "Apple/G16", "AMD/RDNA2")


def ceildiv(a, b):
    return (a + b - 1) // b


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def defaults(source):
    return tuple(int(re.search(r"^#define " + name + r" (\d+)$", source,
                               re.M).group(1))
                 for name in ("TX", "TY", "PX", "CY", "TK"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--device", type=int)
    parser.add_argument("--family", choices=PROFILES, default="generic")
    parser.add_argument("--shape", nargs=3, type=int, default=[64, 127, 65],
                        metavar=("M", "N", "K"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("kernel-benchmark.json"))
    args = parser.parse_args()
    import numpy as np
    import pyopencl as cl
    devices = [d for p in cl.get_platforms() for d in p.get_devices()]
    for i, d in enumerate(devices):
        print(f"{i}: {d.platform.name} / {d.name}")
    if args.list:
        return 0
    if args.device is None or not 0 <= args.device < len(devices):
        parser.error("select an explicit --device from --list")
    M, N, K = args.shape
    if min(M, N, K, args.runs) <= 0 or args.warmup < 0:
        parser.error("positive dimensions/runs, nonnegative warmup required")
    d = devices[args.device]
    sizes = [M*K*4, K*N*4, M*N*4]
    if max(M,N,K) >= 2**31 or max(sizes) > min(int(d.max_mem_alloc_size), 2**31-1):
        parser.error("shape exceeds conservative allocation/index limits")
    if sum(sizes) * 2 > int(d.global_mem_size):
        parser.error("insufficient global memory budget")
    ctx = cl.Context([d])
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    rng = np.random.default_rng(42)
    A = rng.uniform(-0.5, 0.5, (M,K)).astype(np.float32)
    B = rng.uniform(-0.5, 0.5, (K,N)).astype(np.float32)
    ref = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)
    mf = cl.mem_flags
    out = np.empty((M,N), np.float32)
    cb = cl.Buffer(ctx, mf.READ_WRITE, out.nbytes)
    ab = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=A)
    bb = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=B)
    candidates = []
    for family in dict.fromkeys(("generic", args.family)):
        for name in ("gemm", "gemm_double_buffer"):
            path = ROOT / family / (name + ".c")
            source = path.read_text(encoding="utf-8")
            default = defaults(source)
            configs = [default]
            if args.tune and name == "gemm_double_buffer":
                configs += list(itertools.product((8,16,32), (4,8), (1,2,4), (1,2), (8,16)))
            for config in dict.fromkeys(configs):
                candidates.append((family, name, source, config))
    if args.fp16:
        path = ROOT / args.family / "gemm_fp16_storage.c"
        if "cl_khr_fp16" in d.extensions.split() and path.is_file():
            source = path.read_text(encoding="utf-8")
            tx, ty, tk = (int(re.search(r"^#define "+n+r" (\d+)$",source,re.M).group(1))
                          for n in ("TX","TY","TK"))
            candidates.append((args.family,"gemm_fp16_storage",source,(tx,ty,1,1,tk)))
        else:
            print("FP16 skipped: extension or variant unavailable")
    rows = []
    for family,name,source,config in candidates:
        tx,ty,px,cy,tk = config
        local = (tx,ty,1)
        flags = ["-cl-std=CL1.2"]
        if name == "gemm_double_buffer":
            flags += [f"-D{k}={v}" for k,v in zip(("TX","TY","PX","CY","TK"),config)]
        row = dict(family=family,kernel=name,config=config,flags=flags,
                   source_sha256=hashlib.sha256(source.encode()).hexdigest())
        rows.append(row)
        try:
            if tx*ty > d.max_work_group_size or any(x>y for x,y in zip(local,d.max_work_item_sizes)):
                raise ValueError("device workgroup limit")
            program = cl.Program(ctx,source).build(options=flags)
            kernel = cl.Kernel(program,name)
            kw = cl.kernel_work_group_info
            if tx*ty > kernel.get_work_group_info(kw.WORK_GROUP_SIZE,d):
                raise ValueError("kernel workgroup limit")
            lds = int(kernel.get_work_group_info(kw.LOCAL_MEM_SIZE,d))
            row["local_bytes"] = lds
            row["private_bytes"] = int(kernel.get_work_group_info(kw.PRIVATE_MEM_SIZE,d))
            if lds > d.local_mem_size:
                raise ValueError("local memory limit")
            a,b,expected = ab,bb,ref
            if name == "gemm_fp16_storage":
                ah,bh=A.astype(np.float16),B.astype(np.float16)
                a=cl.Buffer(ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=ah)
                b=cl.Buffer(ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=bh)
                expected=(ah.astype(np.float64)@bh.astype(np.float64)).astype(np.float32)
            g=(ceildiv(N,tx*px)*tx,ceildiv(M,ty*cy)*ty,1)
            params=[a,b,cb,np.uint32(M),np.uint32(N),np.uint32(K)]
            if name=="gemm":
                stride=np.uint32 if family=="AMD/TeraScale2" else np.uint64
                params += [np.uint32(1),stride(0),stride(0),stride(M*N),np.float32(1),np.float32(0)]
            kernel.set_args(*params)
            def launch():
                event=cl.enqueue_nd_range_kernel(queue,kernel,g,local)
                event.wait()
                return (event.profile.end-event.profile.start)*1e-6
            launch()
            cl.enqueue_copy(queue,out,cb).wait()
            if not np.all(np.isfinite(out)) or not np.allclose(out,expected,rtol=1e-4,atol=1e-4):
                raise ValueError("CPU differential failed")
            for _ in range(args.warmup):
                launch()
            times=[launch() for _ in range(args.runs)]
            cl.enqueue_copy(queue,out,cb).wait()
            if not np.allclose(out,expected,rtol=1e-4,atol=1e-4):
                raise ValueError("post-benchmark differential failed")
            row.update(status="pass", p50_ms=statistics.median(times),
                       p95_ms=percentile(times,0.95), samples_ms=times,
                       max_abs_error=float(np.max(np.abs(out-expected))),
                       max_abs_error_vs_fp32=float(np.max(np.abs(out-ref))))
        except (cl.Error,ValueError) as exc:
            row.update(status="rejected",reason=str(exc))
        print(f"{family}/{name} {config}: {row['status']} {row.get('p50_ms',row.get('reason'))}")
    try:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        commit=None
    valid=[r for r in rows if r["status"]=="pass" and r["kernel"]!="gemm_fp16_storage"]
    winner=min(valid,key=lambda r:(r["p50_ms"],r["p95_ms"])) if valid else None
    report=dict(device=d.name,vendor=d.vendor,platform=d.platform.name,
                driver=d.driver_version,opencl_c=d.opencl_c_version,commit=commit,
                shape=[M,N,K],warmup=args.warmup,runs=args.runs,
                timing="device event only; excludes conversion, compilation, transfers",
                results=rows,winner_fp32=winner)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return 0 if valid else 1


if __name__=="__main__":
    sys.exit(main())
