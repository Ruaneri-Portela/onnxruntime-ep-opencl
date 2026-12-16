# GPU-only suite: YOLO and OCR

[English](yolo-performance.md) · [Português (Brasil)](yolo-performance.pt-BR.md)

[Home](../README.md) · [Models](models.md) · [Integration](integration.md) · [History](iterations.md)

## Results from 2026-12-14

Windows x64, prebuilt ORT 1.32.0, RTX 3050 Laptop and Iris Xe. Ninja/MinGW
Release build. One session per GPU, without profiling during latency
measurements. All 12 combinations passed the differential test, including
the last measured inference. The table shows the 20-run suite with the weight
cache, K=8 and 16 channel rows on NVIDIA (8 on Intel). The guide's 100-run
protocol appears in the next section.

| Model | RTX mean (ms) | Iris mean (ms) |
|---|---:|---:|
| YOLO FP32 | 52.64 | 164.79 |
| YOLO INT8 v3 | 96.43 | 267.31 |
| Vertical FP32 | 26.34 | 63.68 |
| Vertical INT8 v2 | 27.67 | 65.02 |
| Horizontal FP32 | 27.43 | 64.66 |
| Horizontal INT8 v2 | 27.43 | 64.96 |

## Comparison with WebGPU 0.6.0

`best.onnx` FP32, [guide](guide.md) protocol: 20 warmups and 100
measurements per process, in OpenCL / WebGPU / WebGPU / OpenCL order.

| GPU | OpenCL A1 / A2 (mean) | WebGPU B1 / B2 (mean) | p50 OpenCL / WebGPU | Mean reduction |
|---|---:|---:|---:|---:|
| RTX | 57.43 / 60.18 | 87.11 / 90.07 | 58.55 / 86.10 | 33.63% |
| Iris | 188.07 / 193.70 | 312.09 / 298.68 | 190.42 / 300.35 | 37.49% |

Reduction = `100 × (1 − OpenCL mean / WebGPU mean)`. The 200 samples per
backend and GPU are in `docs/guide-abba.txt`; the chart is
`docs/guide-abba.svg`. The WebGPU/OpenCL ratio is 1.51× on the RTX and 1.60×
on the Iris, so the aspirational 1.2× goal was reached on both GPUs. The
previous run had 74.05 / 171.30 in the same order, with process variation.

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

## Other hosts (2026-12-14)

Same `best.onnx` model, FP32, 20 warmed runs or one runner pass.

| Host | Device | OpenCL | CPU | WebGPU |
|---|---|---:|---:|---:|
| Windows (Asus-De-Nero) | RTX 3050 | 52.6–58.8 ms | ~295–313 ms | 84–89 ms |
| Windows | Iris Xe | 165–190 ms | — | 280–305 ms |
| mercotainer | RTX 5090 | 15.6–18.6 ms | 241–266 ms | 29.1 ms |
| mercotainer | AMD Radeon iGPU (rusticl) | 721.6 ms | 241–266 ms | 611.1 ms |
| jetsonorinnano | Orin (PoCL CUDA) | 182.6 ms | 924.9 ms | — |
| WSL Ubuntu | RTX 3050 (PoCL CUDA) | 119.9 ms | 421 ms | — |
| WSL Ubuntu | PoCL CPU (i7-12700H) | 4,163 ms | 421 ms | — |

On mercotainer the 20+100 protocol confirmed automatic split-K: OpenCL
p50 16.55/16.85 ms against WebGPU 25.73/25.54 ms (1.55×). Every case with a
number passed the differential comparison against the host CPU. WebGPU on mercotainer uses the NVIDIA adapter through Vulkan, and on the AMD
iGPU it was measured on adapter 1 (611.1 ms). The OCR `If` subgraphs stay on the CPU on every
host because of their dynamic shapes.

## Reproduction

Run from the project root after the [build and input preparation](../README.md).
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
