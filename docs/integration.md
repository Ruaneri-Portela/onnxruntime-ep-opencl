# Integration and memory

[English](integration.md) · [Português (Brasil)](integration.pt-BR.md)

[Home](../README.md) · [Models](models.md) · [Measurements](yolo-performance.md)

## Session contract

1. Set `OPENCL_EP_RESIDENT=1` **before** registering the DLL. The factory
   reads this option at creation. Initialize the ORT 1.32.0 API and register
   the library.
2. In `env.GetEpDevices()`, pick an `OpenCLExecutionProvider` with the desired
   `VendorId()`. The plugin accepts only OpenCL GPUs and requires an
   unambiguous match with the ORT hardware. The validated configuration has
   one GPU per vendor. The factory rejects a list with more than one GPU.
3. Configure the session as in the snippet below. `selected` is the chosen
   `Ort::ConstEpDevice`. The complete runner is in
   [gpu_baseline_smoke.cpp](../tests/gpu_baseline_smoke.cpp).

```cpp
Ort::SessionOptions options;
options.DisableMemPattern();
options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
options.AddConfigEntry("session.disable_quant_qdq", "1");
options.AddConfigEntry("session.disable_qdq_constant_folding", "1");
if (ocr) {
  Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(options, "batch", 1));
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
} else {
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
}
options.AppendExecutionProvider_V2(env, {selected},
    std::unordered_map<std::string, std::string>{});
Ort::Session session(env, model_path.c_str(), options);
```

`DisableMemPattern()` is mandatory: ORT may try to produce offset addresses on
the second inference. A `cl_mem` is an opaque handle, not a linear address.
The two Q/DQ options avoid node duplication and preserve weight dequantization
inside the EP. Do not enable cleanup that removes Q/DQ rounding.

## Data path

`ResidentAllocator` obtains buffers from the GPU context. `ResidentTransfer`
copies boundary tensors and checks type, shape, device and capacity. Kernels
reuse the registered buffers. The in-order queue orders dependencies and the
final read waits for results. The temporary pool retains up to 256 MiB per
device. Programs are cached by source and GPU. A session never uses the other
GPU's buffers. The runtime shares cache and mutex; the published numbers come
from sequential sessions.

The host still handles ORT, input preparation, compilation, submission and
synchronization. The warmed profile excludes initializer uploads performed
during initialization. The read call time includes waiting for kernels.

`OPENCL_EP_POOL_MB` sets, before the first allocation, the per-GPU budget in
MiB for free and constant buffers of the legacy path, combined (default: 256;
zero disables retention). Use a non-negative decimal integer. The limit does
not include live activations or the session's resident weights. The runtime
rejects individual allocations above `CL_DEVICE_MAX_MEM_ALLOC_SIZE`.

## Minimum OpenCL version

The target is **OpenCL 1.2** (`CL_TARGET_OPENCL_VERSION 120`): in-order queue,
`cl_mem` buffers, OpenCL C 1.2 kernels. The test GPUs advertise OpenCL 3.0
with OpenCL C 1.2, so higher versions are not required.

Ideas noted for newer versions, not implemented or measured yet:

| Feature | Version | Potential use |
|---|---|---|
| Subgroups (`cl_khr_subgroups`) | 2.0/3.0 | Reductions and GEMM with register exchange, no workgroup barriers |
| `clCreateCommandQueueWithProperties` | 2.0 | Out-of-order queue with explicit event dependencies |
| SVM (`CL_DEVICE_SVM_*`) | 2.0 | Avoid staging on unified memory, only after measuring real zero-copy |
| Binary cache (`clGetProgramInfo`) | 1.2 already allows | Reduce compilation cold start across processes |
| FP16 (`cl_khr_fp16`) | 1.2 extension | Only with tolerance tests; not a default |

These would require a capability probe and their own tests; nothing was
adopted without measurement.

## Diagnostics

| Symptom | Check |
|---|---|
| DLL not loaded | Check x64 architecture, `PATH`, MinGW runtime and OpenCL ICD. |
| No GPU selected | Compare the probe with ORT's `EpDevice`s and the hexadecimal vendor. |
| Second run fails | Confirm `DisableMemPattern()` and the use of registered buffers. |
| Forbidden fallback at creation | `OPENCL_EP_TRACE=1` reports rejected nodes and fused Q/DQ pairs. Check batch and optimization. |
| Counters are zero | Set `OPENCL_EP_PROFILE=1` before the first queue in the process. |
| INT8 diverges | Check the reference, the Q/DQ graph and rounding. Do not raise the tolerance to mask failures. |

`OPENCL_EP_DECODE_ONCE=0` disables the dequantized weight cache.
`OPENCL_EP_TILE_K=8`, `16` or `32` controls the GEMM tile depth. The default
is 8. K=16 on NVIDIA shortened short runs but failed a long run with a driver
exception; it remains experimental (see the [guide](guide.md)). The value
falls back to 8 if the dimension is not divisible by the chosen depth.
`OPENCL_EP_ROWS=8` or `16` sets GEMM channels per workgroup. The default is
16 on NVIDIA (128 channels) and 8 on Intel (64) when the dimension allows.
`OPENCL_EP_TILE_POS=64` or `128` sets positions per workgroup; 128 and 96 did
not beat 64 and remain experimental. `OPENCL_EP_PIPELINE=1` enables
double-buffered local memory in GEMM (neutral in measurements; off by default).
`OPENCL_EP_GEMM_VEC=0` disables the `float4` loads of the resident Gemm/MatMul.
`OPENCL_EP_WINOGRAD=1` enables Winograd F(2×2,3×3) for 3×3 stride-1 Conv with
groups=1, off by default and never applied to quantized graphs. See
[analysis and result](winograd.md).
`OPENCL_EP_CHAIN=1` fuses chains of up to 4 consecutive elementwise nodes
(Add/Sub/Mul/Div/Tanh/Sigmoid/Relu/Sqrt) of equal shape into one kernel.
Off by default: slower on the RTX and slightly better on the Iris.
`OPENCL_EP_DYNAMIC=0` disables JIT specialization of Gemm/MatMul/Conv/
GridSample with dynamic shapes. The kernel compiles on the first run of each
real shape and is reused afterwards; this is what lets the OCR `If` subgraphs
be served.
`OPENCL_EP_SPLITK=1..4` forces (1 disables) split-K with a reduction buffer.
`auto` applies the heuristic on any GPU; without the variable it only runs
on GPUs with at least 128 compute units. The heuristic only splits layers
that launch few workgroups.

`OPENCL_EP_SPATIAL_MIN_K` sets the depth (K = input channels × 9) from which
the sliding-window kernel is preferred over GEMM for 3×3 Conv. The default is
4096 (512 input channels); 0 disables the preference. Quantized graphs never
use it, to preserve rounding parity.

To investigate a regression use `OPENCL_EP_GEMM=0` (off), `p` (1×1), `s`
(3×3), `1` (both); `OPENCL_EP_WIDE=0` restricts the tile to 32 channels.
`OPENCL_EP_SPATIAL=0` disables the 3×3 specialization. The older options
`OPENCL_EP_FLAT`, `OPENCL_EP_CONV_CHANNEL_TILE`, `OPENCL_EP_KERNEL_CACHE`,
`OPENCL_EP_ELEMENTWISE_FASTPATH`, `OPENCL_EP_PINNED_HOST_BUFFERS` and
`OPENCL_EP_ASYNC_UPLOADS` are experimental. Use a fresh process per
configuration.
