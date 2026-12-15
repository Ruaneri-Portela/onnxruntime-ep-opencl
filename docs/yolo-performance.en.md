# GPU-only suite: YOLO and OCR

[Português](yolo-performance.md)

[Home](../README.en.md) · [Models](models.en.md) · [Integration](integration.en.md) · [History](iterations.en.md)

## Results from 2026-12-14

Windows x64, prebuilt ORT 1.32.0, RTX 3050 Laptop and Iris Xe. Ninja/MinGW
Release build. One session per GPU, without profiling during latency
measurements. All 12 combinations passed the differential test, including
the last measured inference. The table shows the 20-run suite with the weight
cache and K=8, the current default. The guide's 100-run protocol appears in
the next section.

| Model | RTX mean / p95 (ms) | Iris mean / p95 (ms) |
|---|---:|---:|
| YOLO FP32 | 66.73 / 75.86 | 186.55 / 193.31 |
| YOLO INT8 v3 | 114.33 / 118.45 | 360.43 / 385.87 |
| Vertical FP32 | 36.23 / 40.44 | 67.39 / 70.49 |
| Vertical INT8 v2 | 37.28 / 42.72 | 67.27 / 68.60 |
| Horizontal FP32 | 40.51 / 46.88 | 68.30 / 69.49 |
| Horizontal INT8 v2 | 37.42 / 40.59 | 70.55 / 74.13 |

## Comparison with WebGPU 0.6.0

`best.onnx` FP32, [guide](guide.en.md) protocol: 20 warmups and 100
measurements per process, in OpenCL / WebGPU / WebGPU / OpenCL order.

| GPU | OpenCL A1 / A2 (mean) | WebGPU B1 / B2 (mean) | p50 OpenCL / WebGPU | Mean reduction |
|---|---:|---:|---:|---:|
| RTX | 74.00 / 74.11 | 85.26 / 82.24 | 73.91 / 82.86 | 11.58% |
| Iris | 168.63 / 173.96 | 282.27 / 276.97 | 170.31 / 276.05 | 38.74% |

Reduction = `100 × (1 − OpenCL mean / WebGPU mean)`. The 200 samples per
backend and GPU are in `docs/guide-abba.txt`; the chart is
`docs/guide-abba.svg`. The 1.2× goal was reached on the Iris (1.63×) but not
on the RTX (1.13×). In the earlier short run the RTX reached a 13.69%
reduction.

WebGPU did not create OCR sessions without CPU fallback. On YOLO INT8 it ran
but did not pass the numeric comparison. Those cases do not provide a valid
speed baseline.

![Latency evolution and per-model suite](yolo-performance-history.svg)

## Unified pipeline in TraceCapture

On 2026-12-14, CaptureAPI's `TraceCapture.exe` ran the unified model
`container_ocr_tracker_if.onnx` (opset 18; 1,488 nodes in the main graph and
two `If` subgraphs of 1,162 nodes) on `video2.mkv`, seek 475 s, 100 measured
frames after 5 warmups, with `MISA_UNIFIED_IMAGE_HW=1440x2560`.

| Provider | GPU | Mean (ms) | p50 (ms) | p95 (ms) | Detections |
|---|---|---:|---:|---:|---:|
| OpenCL | RTX 3050 | 176.24 | 143.11 | 291.90 | 613 |
| OpenCL | Iris Xe | 241.50 | 239.16 | 260.81 | 613 |
| CPU | — | 338.42 | 312.67 | 516.76 | 613 |

Mean speedup was 1.92× on the RTX and 1.40× on the Iris; at p50, 2.19× and
1.31×. All 613 detections match across the three runs, validating the
end-to-end pipeline result, although the runner does not compare intermediate
tensors. The EP covers the main graph (889 claimed nodes) with one upload and
boundary transfers per host node. The OCR `If` subgraphs have dynamic shapes
(`N`/`T`) and stay on the CPU. Session creation took 2.5–2.9 s with the
driver shader cache warm.

## Reproduction

Run from the project root after the [build and input preparation](../README.en.md).
The scripts expect the SDK and the WebGPU package in `$HOME\Downloads`. Use
`-Downloads` or `-Build` to point elsewhere.

```powershell
$env:YOLO_LONG_BENCH = '1'
.\tests\benchmark_assets.ps1 -Int8
.\tests\benchmark_assets.ps1 -Models best
.\tests\benchmark_assets.ps1 -Models best -WebGPU
.\tests\benchmark_assets.ps1 -Models best -WebGPU
.\tests\benchmark_assets.ps1 -Models best
Remove-Item Env:YOLO_LONG_BENCH

# Separate profile, with boundary transfer checks.
$env:OPENCL_EP_PROFILE = '1'
.\tests\benchmark_assets.ps1 -Int8
Remove-Item Env:OPENCL_EP_PROFILE

# Quick check without benchmarking.
$env:OPENCL_EP_CHECK_ONLY = '1'
.\tests\benchmark_assets.ps1 -Int8
Remove-Item Env:OPENCL_EP_CHECK_ONLY

# Legacy control and resident path, YOLO FP32 only.
.\tests\benchmark_resident.ps1 -Modes host,resident,webgpu
```

## How to read the numbers

- A differential run precedes two warmups and 5 or 20 measurements. The timed
  interval covers `Session::Run` with host input and outputs. It excludes
  image preparation, session creation and decoding. Percentiles use the
  nearest-rank method. Runs use separate processes, without control of
  clocks, temperature or external load.
- `gpu_baseline_smoke` uses a single-threaded ORT CPU reference with the same
  graph optimization level. It requires types, shapes and finite values, with
  `|GPU − CPU| ≤ 1e-4 + 1e-4 × |CPU|`. The worst absolute OCR error was
  `3.14713e-05`; top-1 matched at all 26 positions in every case.
- The runner stops with an aggregate error if any model fails. A `MISMATCH`
  line may carry a diagnostic time; it does not count as a pass.
- The profile counts OpenCL commands and ORT prevents fallback of executable
  nodes. None of these metrics measures execution unit occupancy. The suite
  does not measure detection precision or recognition rate on labeled data.
