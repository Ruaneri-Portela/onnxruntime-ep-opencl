# OpenCL validation on macOS (Apple Silicon)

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
| OpenCL (staged, correct) | 460.80 | 1875.30 | 2499.45 | 0.40 | 616.8 |

The currently correct OpenCL path (staging) is still **slower than the
CPU** on this Mac. Resident mode, the fast one, still has the numerical
divergence described above on the YOLO graph.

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
| Resident (`OPENCL_EP_RESIDENT=1`) | 0 | 0 | 338.9 on `output0` (was 630.7) |

Investigation of resident mode so far, with evidence:

- Fixed: `Softmax` normalized the whole tensor from the axis onward instead
  of each axis slice (commit `13123c3`); 3D `MatMul/Gemm` collapsed the
  batch dimension (`85fbcee`).
- With intermediate outputs added to the graph (`OPENCL_EP_DUMP_EXTRA`
  diagnostic mode), every probed tensor matches the CPU; only `output0`
  and `mul` differ by ~1e-3 (numerical noise).
- Ruled out: graph optimizations (fails with `ORT_DISABLE_ALL` too),
  input/output aliasing (0 occurrences), async race (forcing `clFinish`
  does not change the result), memory pattern on/off, double use of
  pooled buffers (345 allocations for 345 releases), Winograd, GEMM and
  the elementwise fast path (knobs do not change the result).
- Output is deterministic (3 identical runs), and even a zero input
  diverges from the CPU (344.9), so it is not uninitialized memory.
- The remaining root cause is still open; resident mode must not be
  considered numerically validated for the YOLO multi-branch graph.

## Known limitations

- Some dynamic operators still read small values back to the CPU to size
  their outputs (`NonZero` count, `ConstantOfShape` dimensions, `Range`
  scalars, `Resize` sizes, `NonMaxSuppression` count). Assigning the node to
  OpenCL does not remove that synchronization.
- With no detections in the test video, the recognizers' crop/OCR paths were
  not exercised by these benchmarks.
- The numbers above come from one Apple Silicon machine; physical
  portability to Intel, NVIDIA, AMD, Adreno and Mali is not yet validated.
