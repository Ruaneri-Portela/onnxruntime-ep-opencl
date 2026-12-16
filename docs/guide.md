# Implementation guide verification

[English](guide.md) · [Português (Brasil)](guide.pt-BR.md)

Reference: `README-ONNXRuntime-OpenCL-EP.md` in Downloads, sections 1–13.
Executed scope: Windows x64, OpenCL C 1.2, one physical GPU per session,
prebuilt ORT 1.32.0. The project uses the public plugin API; the OpenCL
runtime is a library independent of ORT. CMake checks `VERSION_NUMBER`.
`cmake --install build --prefix build/stage` installs the DLL and probe under
`bin`.

## Milestone checklist

A checked box means a specific verification in this environment.

| Milestone | Verified | Remaining from the full plan |
|---|---|---|
| M0 | ☑ Probe and FP32 Add on Intel and NVIDIA | Full JSON inventory, map/unmap and Pi/CLBlast spike |
| M1 | ☑ Public factory, compiled callbacks, [mixed history](archive/host-staging.md) and strict execution | Revalidate the deregistration cycle and missing-ICD behavior on the current build |
| M2 | ☑ Conv, GEMM, resident allocator and boundary transfers | Memory stress, I/O Binding and inter-EP |
| M3 | ☑ Fusions and constant weight cache | General layout, cost and lifetime planning for the DAG |
| M4 | ☑ Real YOLO on Windows with both GPUs | Raspberry Pi 4/5 with Rusticl and post-NMS detection validation |
| M5 | ☑ [OCR with batch 1](models.md), logits and top-1 | Dynamic sequence, text/BIC and labeled images |
| M6 | ☑ Command profile and manual tile tests | Autotuning, per-partition cost, persistent binary cache and occupancy counters |
| M7 | ☑ Release build and local install | Linux/ARM CI, sanitizers, wheel and portability tests |

The 20+100 protocol confirmed the 1.2× goal on both GPUs.
The K=16 driver fault is documented below as an open limitation.

## Device evidence and coverage

`opencl_ep_probe --list` found both GPUs as `type=0x4`. Windows drivers:
RTX 3050 Laptop `32.0.16.2147` (16 CUs), Iris Xe `32.0.101.7095` (96 CUs).
Both reported OpenCL 3.0 and OpenCL C 1.2. The factory rejects `count != 1`
in `OpenClFactory::create_ep`. The runner picks the device by vendor, passes a
single entry to `AppendExecutionProvider_V2` and sets
`session.disable_cpu_ep_fallback=1`. The CPU session serves only as reference.

`best.onnx` inventory (default domain, opset 18): Conv 161, Sigmoid 139,
Mul 139, Concat 40, Add 34, Split 15, MaxPool 8, AveragePool 5, Reshape 5,
Resize 2, Sub 2, Transpose 1, Softmax 1, Unsqueeze 1 and Div 1. Total:
554 nodes of 15 types. The [matrix](models.md) distinguishes original
nodes from post-fusion kernels. SHA-256 of `yolo_render_input.f32`:
`B3759A14AC92B69CAD8EF38042E51626950240AAEE5E484ACBC7D32DA73F0BD2`.

## Protocol from section 12

From the project root, with the [tensor prepared](../README.md), in
PowerShell without optimization overrides or `CHECK_ONLY` mode:

```powershell
$env:OPENCL_EP_GUIDE_BENCH = '1'
Remove-Item Env:OPENCL_EP_PROFILE -ErrorAction SilentlyContinue
& {
  foreach ($wg in $false,$true,$true,$false) {
    .\tests\benchmark_assets.ps1 -Models best -WebGPU:$wg
  }
} | Set-Content -Encoding UTF8 docs/guide-abba.txt
Remove-Item Env:OPENCL_EP_GUIDE_BENCH
python tests/report_guide.py docs/guide-abba.txt
```

Each process times session creation and the first `Run` separately. After
the differential check it performs 20 warmups and 100 measurements. The last
inference is rechecked outside the timer. The report requires four outputs
within tolerance, validates the final result and computes nearest-rank
percentiles. The two runs per backend are pooled over the 200 samples, not
averaged from percentiles. `runs_per_s` is the inverse of mean latency in
seconds, without parallelism. There is no temperature or clock control. The
test times `Run`, excluding pre/post-processing and driver cache cleanup.

## Recorded result

`docs/guide-abba.txt` holds the raw output and `docs/guide-abba.svg` the
generated chart. Order A1 OpenCL / B1 WebGPU / B2 WebGPU / A2 OpenCL, 100
measurements per GPU and block. All eight runs passed on the four outputs.

| GPU | Backend | p50 | p95 | p99 | Mean | Inferences/s |
|---|---|---:|---:|---:|---:|---:|
| RTX 3050 | OpenCL | 58.55 | 63.25 | 66.13 | 58.80 | 17.01 |
| RTX 3050 | WebGPU | 86.10 | 107.03 | 118.39 | 88.59 | 11.29 |
| Iris Xe | OpenCL | 190.42 | 200.53 | 202.66 | 190.89 | 5.24 |
| Iris Xe | WebGPU | 300.35 | 333.45 | 343.39 | 305.39 | 3.27 |

Latency was reduced by 33.63% on the RTX and 37.49% on the Iris; the
WebGPU/OpenCL ratio is 1.51× and 1.60×. That beats the aspirational 1.2× goal
on both GPUs. Session creation took 421–751 ms on OpenCL and 1.00–1.46 s on
WebGPU, without controlling the driver shader cache. The first `Run` took
320–1,025 ms on OpenCL, already including kernel compilation.

### Incident during the protocol

An earlier run used `OPENCL_EP_TILE_K=16` on NVIDIA and failed reading the
RTX after 300 inferences: `OpenCL resident download failed: -5`, with
`Graphics SM Warp Exception ... Illegal Instruction Encoding` in the driver
log. `docs/guide-k16-incomplete.txt` preserves the output. It is unknown
whether the cause is the tile, the driver or the accumulated load. The
default returned to K=8, which completed 800 warmed inferences in the
protocol above. K=16 remains experimental until isolated reproduction.
