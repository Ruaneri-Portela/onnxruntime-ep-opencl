# OpenCL validation on macOS (Apple Silicon)

[English](opencl-validation.md) · [Português (Brasil)](opencl-validation.pt-BR.md)

This document records the state of OpenCL provider execution for the unified
YOLO+OCR model and the split-pipeline models, with reproducible evidence.

## Environment

| Item | Value |
|---|---|
| Machine | macOS, Apple Silicon (unified memory) |
| Provider | `OpenCLExecutionProvider` (plugin EP) |
| Build | Release arm64 in `build-macos/` |
| Mode | `OPENCL_EP_RESIDENT=1` (resident buffers, no memory pattern) |

## Building and testing

```sh
cmake -S . -B build-macos -DCMAKE_BUILD_TYPE=Release
cmake --build build-macos --parallel 8
ctest --test-dir build-macos --output-on-failure
```

The portability tests cover: default path, pinned buffers, uncached
buffers and profiling (`opencl_portability`, `opencl_portability_pinned`,
`opencl_portability_uncached`, `opencl_portability_profile`).
Result: **4/4 passed**.

## Node assignment (`container_ocr_tracker.onnx`)

Measured with `session.record_ep_graph_assignment_info=1`, fixed shapes
(`H=1440`, `W=2560`, `T=64`) and `OPENCL_EP_RESIDENT=1`:

```
ASSIGNMENT {'OpenCLExecutionProvider': 3079}
CPU_OPS 0 []
```

Every node - including both control-flow `If` nodes - is assigned to the
`OpenCLExecutionProvider`. The `If` nodes use ORT's kernel registry
(`CreateIfKernel`): ORT orchestrates the subgraphs while the EP runs the
branches.

## Resident operator coverage

Static and dynamic kernels implemented in `src/ep/resident_ops.h`, each
validated against the ONNX Runtime CPU reference with synthetic models run
OpenCL-only:

- Convolution, pooling (`MaxPool`, `GlobalAveragePool`), `Resize` (nearest
  and linear half_pixel), `Softmax`, `ArgMax`.
- `Gemm`/`MatMul`, bidirectional `LSTM` with dynamic batch.
- `Gather`, `GatherND`, `ScatterND`, `Where`, `OneHot`, `Slice`, `Split`,
  `Concat`, `Transpose`, `Squeeze`/`Unsqueeze`, `Shape`, `Size`,
  `ConstantOfShape`, `Expand`, `Tile`, `Reshape`, `Pad`, `Clip`, `CumSum`,
  `Range`, `NonZero`, `Mod`, `Sqrt`, `Max`/`Min`, reductions
  (`ReduceMax`/`Min`/`Sum`/`Mean`), comparisons and logical operators,
  `RoiAlign` (avg, half_pixel, sampling_ratio=1), `NonMaxSuppression`
  (batch 1, center_point_box=1).

Empty tensors (dimension 0, common when there are no detections) are
handled by every dynamic kernel; `0` and `1` broadcast to `0`, as in
ONNX/NumPy.

## Measured results

The local video `video2.mkv` starts with a corrupted HEVC region (missing
POC 46-58 references). YOLO also detects no containers in this video:
running `best.onnx` on CPU over the frame at 10 s gave a maximum score of
0.00046. The benchmarks below therefore measure throughput with
`detections=0` and do not exercise the crop/OCR paths.

Run with `--seek-seconds 10`, `--no-preview --no-tui`,
`OPENCL_EP_RESIDENT=1` and `MISA_OPENCL_EP_LIBRARY` pointing at
`build-macos/libonnxruntime_providers_opencl.dylib`. Both finished with
`exit=0`:

| Pipeline | Frames | YOLO mean (ms) | p95 (ms) | e2e mean (ms) | e2e p95 (ms) | QPS (e2e) | Peak RSS (MB) | Detections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified | 16 | 246.67 | 256.81 | 252.10 | 262.23 | 3.97 | 1186.6 | 0 |
| Split | 30 | 258.59 | 285.05 | 262.00 | 288.37 | 3.82 | 424.8 | 0 |

The split pipeline measured 30 frames; the unified one measured 16
because the benchmark reaches the end of the video starting from second
10. Those segments had no detections (`ocr_ms` null).

### OpenCL vs CPU with real detections

From second 135 onward the detector finds containers (max score 0.93).
Same input, 15 frames, identical results (135 detections and 74 crops in
both):

| Provider | YOLO mean (ms) | OCR mean (ms) | e2e mean (ms) | QPS | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| CPU | 212.19 | 108.61 | 333.26 | 3.00 | 903.6 |
| **OpenCL resident** | **123.97** | 124.23 | **262.07** | **3.82** | 455.6 |
| OpenCL (staged) | 460.80 | 1875.30 | 2499.45 | 0.40 | 616.8 |

With identical detections, the resident path is ~1.7x faster than the
CPU for YOLO and ~1.3x end to end; resident OCR is close to the CPU.

### Split pipeline assignment

With Split-13 accepted, every model in the split pipeline is 100% OpenCL
in the static assignment:

| Model | OpenCL | CPU |
|---|---:|---:|
| `best.onnx` (YOLO) | 553 | 0 |
| `horizontal.onnx` | 867 | 0 |
| `vertical.onnx` | 867 | 0 |

## Numerical correctness: resident vs staged

On the same frame (`best.onnx`, 640x640 letterboxed input):

| Mode | Detections | Crops | Max diff vs CPU |
|---|---:|---:|---:|
| Non-resident (staged) | 9 | 22 | - (identical detections) |
| Resident (`OPENCL_EP_RESIDENT=1`) | 9 | 22 | 1.1e-3 on `output0` (~1e-6 relative) |

Resident mode now matches the CPU (top score 0.9201080 vs 0.9201083).
Root cause: the dynamic `Split` mapped logical outputs by index when ORT
drops an output without consumers, feeding downstream nodes with the
wrong tensor (commit `13b0ea4`).

Bugs fixed during the investigation:

- Dynamic `Split` with unconsumed outputs (the main cause).
- `Softmax` normalized the whole tensor from the axis onward (`13123c3`).
- 3D `MatMul/Gemm` collapsed the batch dimension (`85fbcee`).
- Static `Split` with dropped outputs, and Split-13 accepted.

## Unified pipeline: tracker state

The unified model keeps the tracker state in tensors with dimension `T`
(track rows), which grows every frame. CaptureAPI created the state
tensors with the concrete `T` reported by the EP, so the next Run was
rejected:

```
Got invalid dimensions for input: state_boxes
 index: 0 Got: 408 Expected: 1024
```

Fixed in CaptureAPI (commit `172f1b7`): `T` stays dynamic so the EP can
resolve the shape at runtime. Afterwards the unified pipeline runs on
OpenCL with 15 frames and 212 detections - the same total as the CPU:

| Provider | Frames | Detections | Mean (ms) | p50 (ms) | p95 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 15 | 212 | 316.1 | 319.8 | 461.2 | 3.16 |
| OpenCL resident | 15 | 212 | 924.5 | 920.6 | 977.0 | 1.08 |

The unified pipeline is still slower than the CPU. Two optimizations
already applied:

- Tracker state rounded up to multiples of 64 with inert rows (CaptureAPI
  `61704de`), reducing plan recompilation: p95 from 3700 to 2335 ms.
- Elementwise chain fusion enabled by default in OpenCL resident mode
  (CaptureAPI `4f37477`, `OPENCL_EP_CHAIN=1`): mean from 1259 to 924 ms
  and p95 from 2335 to 977 ms, with the same 212 detections.

The profile (`OPENCL_EP_PROFILE=1 OPENCL_EP_PROFILE_PRINT=1`, unified
session with 6 executions) shows where the cost comes from:

```
kernels=13895 kernel_device_ms=135.5 submit_host_ms=6.1
upload_host_ms=209.6 download_host_ms=5535.3
writes=1089 reads=504 program_host_ms=55.1 kernel_create_host_ms=38.5
```

There are about 500 GPU-to-CPU reads per frame, each blocking and draining
the in-order queue: the read wait time (~920 ms/frame) almost equals the
whole benchmark time, while real GPU work is ~23 ms/frame. The bottleneck
is synchronization around metadata tensors that ORT needs on the CPU, not
arithmetic. Reducing those round trips (keeping shapes on device, or
batching copies) is the next target.

Supporting measurements:

- YOLO alone (`best.onnx`, 3 runs): `reads=33`, `download_host_ms=345` vs
  `kernel_device_ms=10.6` - the wait for each blocking read dominates even
  with few reads.
- Pinned host buffers (`OPENCL_EP_PINNED_HOST_BUFFERS=1`): 922 ms vs
  924 ms on the unified pipeline - no gain.
- Source traced by stack (`OPENCL_EP_TRACE_READ_STACKS`) and by shape
  (`OPENCL_EP_TRACE_READS`): most transfers are **H2D re-uploads of
  constant weights every frame** (e.g. 32x `[512,512,3,3]` at 9.4 MB) via
  ORT Memcpy nodes, plus small metadata D2H reads. Uploads cost
  ~35 ms/frame; the bulk of the wait (~920 ms) comes from blocking D2H
  reads that each drain the in-order queue (~11 ms per read, against
  ~23 ms of GPU work per frame).
- ORT only skips re-uploading initializers if the EP caches them and uses
  `OrtNodeFusionOptions.drop_constant_initializers`, which requires
  caching every weight in the EP - a pending structural refactor.

## Known limitations

- Some dynamic operators still read small values back to the CPU to size
  their outputs (`NonZero` count, `ConstantOfShape` dimensions, `Range`
  scalars, `Resize` sizes, `NonMaxSuppression` count). Assigning the node to
  OpenCL does not remove that synchronization.
- With no detections in the test video, the recognizers' crop/OCR paths were
  not exercised by these benchmarks.
- The numbers above come from one Apple Silicon machine; physical
  portability to Intel, NVIDIA, AMD, Adreno and Mali is not yet validated.
