# Optimization log

[English](iterations.md) · [Português (Brasil)](iterations.pt-BR.md)

[Current results](yolo-performance.md) · [Chart](yolo-performance-history.svg)

Times in ms as RTX / Iris. Each row is one identified run or set; differences
between processes may include clock variation.

| YOLO FP32 | RTX / Iris | Note |
|---|---:|---|
| Per-callback staging | 815.26 / 1036.36 | Local control; 376 uploads and 293 reads in the earlier profile |
| Resident buffers | 228.93 / 650.79 | 1 upload and 4 reads; WebGPU 102.82 / 293.21 |
| Conv 3×3 with sliding window | 98.71 / 354.38 | Same 278 kernels |
| Linear 8-channel Conv 1×1 | 129.00 / 345.08 | Experiment; WebGPU 76.55 / 318.08 |
| Implicit GEMM | 113.59 / 281.01 | Local memory, 32 × 64 tile |
| GEMM 1×1 only | 143.39 / 338.32 | High load variation |
| GEMM 3×3 only | 159.77 / 329.38 | Same |
| GEMM both | 88.76 / 270.61 | Repeat |
| GEMM off | 95.52 / 355.14 | Control |
| GEMM 64 × 64 | 80.59 / 243.27 | WebGPU 170.53 / 292.53; only 5 measurements |
| Vector accesses A1, A2 | 77.36 / 231.02; 79.05 / 237.92 | 20 per run; WebGPU 75.11 / 268.23 and 75.23 / 268.63 |
| Model runner | 76.38 / 227.10 | New runner with the Misa input |
| Bias after the sum | 75.57 / — | NVIDIA diagnostic |
| GEMM on odd inputs | 61.27 / 173.54 | First suite after the fix |
| Kernel cache | 65.76 / 181.46 | Still experimental |
| Repeat after LSTM fix | 63.08 / 201.15 | YOLO does not use LSTM |
| 20-run suite A1, A2 | 67.01 / 185.07; 67.90 / 199.78 | WebGPU 81.24 / 320.02 and 95.70 / 324.93 |
| Release, before weight cache | 67.28 / 186.00 | 20 inferences |
| Release, after cache | 66.73 / 186.55 | FP32 control |
| ABBA Release K=8 | 66.90 / 190.83; 99.33 / 200.10 | WebGPU 82.17 / 326.18 and 81.21 / 336.66 |
| K=8, 16, 32 | 74.05 / 185.56; 66.00 / 189.54; 64.77 / 242.84 | 5 inferences per test |
| K=16, 8 | 62.55 / 199.73; 109.24 / 188.59 | K=32 regressed on the Iris |
| ABBA Release K=16 RTX and K=8 Iris | 91.57 / 191.28; 69.16 / 189.07 | Short run, high variance |
| 20+100 protocol, K=8 | 74.05 / 171.30 | WebGPU 83.75 / 279.62; [earlier comparison](yolo-performance.md) |
| 16 channel rows | 52.64 / 164.79 | NVIDIA default; 8 rows on Intel; full suite |
| 128 positions × 256 lanes | ~126 / 191 | Worse than 64 positions; not adopted |
| Double-buffered local memory | ~55.5 / ~188 | Neutral within noise; `OPENCL_EP_PIPELINE=0` by default |
| float4 loads in Gemm/MatMul | ~41.6 / — | A/B 41.6 vs 43.75 ms; within noise, kept |
| Winograd F(2×2,3×3) | ratio 0.925 | 5 pairs on the RTX; ~8% slower, opt-in |
| K=4 | 69.47 / 207.57 | More barriers than K=8; K=8 gave 59.71 / 196.37 |
| K=16/32 on the RTX 5090 | 26.4 / 27.2 | K=8 gave 31.9 ms; not adopted because of the K=16 driver fault |
| K=16 + double buffer on the 3050 | 83.4 and a failure | ~11% faster, but failed on repeat; K=8 gave 93.9 |
| K=16 reproduction campaign | ~115 inferences before failing | `download failed: -5`, nvlddmkm 153, node 194 = Conv 56 + SiLU [1,512,20,20] |
| K=16 with a 512-channel P≤400 exception | 3,450 inferences without failure | 20+100 protocol: +6.4% on the RTX and -2.2% on the Iris; not promoted |
| 32 positions × 64 lanes | 140.1 / 244.3 | More workgroups but worse: 96.0 / 201.2 with 64 positions |
| Forced split-K (4) | 133.3 / 259.7 | Worse than no split: 91.5 / 204.9 |
| Automatic split-K on the RTX 5090 | 15.6–18.6 | No split: 31.1; fixed S=4: 23.4–24.4 |
| Automatic split-K on the 3050/Iris | 89.0 / 188.8 | Control 92.5 / 197.2; ~4–5%, within noise |
| Auto split-K target (16/64/256) | 101.6 / 101.9 / 109.1 | Control 102.5 on the RTX; no tunable gain |
| Per-layer autotuner | 103.2 / — | Control 98.7 on the RTX; ~5% worse, reverted |
| Sliding window for K≥4096 | 106.0 / 203.6 | Throttled state gave 31% / 37%; normal state, isolated, -1.5% / 0% |
| Sliding window for few workgroups | -18.5% on the RTX | Worse than GEMM; opt-in, not adopted |
| Paired 20+100 protocol, auto | 98.7 / 191.6 | Control 100.7 / 201.6; ~2% and ~5%, not promoted |
| 32 channel rows | 88.1 / 1036.9 | Register spilling; 16 rows gave 64.5 / 224.1 |
| Dynamic Gemm/MatMul (JIT) | 49.4 / 99.6 | OCR control 52.2 / 98.9; within noise |
| Dynamic Conv (JIT) | 60.2 / 95.9 | OCR control 61.4 / 95.0; within noise |
| Elementwise chains | 43.85 / 84.87 | Control 37.21 / 87.82; opt-in |

| Host instrumentation | 63.0 ms in program_for | Includes one-time compilation of the first inference; small in steady state |

The RTX 3050 ran at 1740 MHz (max 2100) and 16–22 W under load, at
59–64 °C. Process-to-process variation reached tens of percent in OCR and
YOLO, so same-run A/B comparisons are more reliable than absolute numbers
from distant runs.
| K=16 with 16 rows | 49.57 / — | ~8% better, but K=16 already failed a long run |
| Final 20+100 protocol | 58.80 / 190.89 | WebGPU 88.59 / 305.39; [guide](guide.md) |

### Unified model in TraceCapture

| Stage | RTX / Iris | Note |
|---|---:|---|
| OpenCL, 100 frames | 176.24 / 241.50 | p50 143.11 / 239.16; 889 nodes in the EP |
| CPU, 100 frames | 338.42 | p50 312.67; same reference for both GPUs |
| Detections | 613 / 613 / 613 | OpenCL RTX, OpenCL Iris and CPU match |

To accept the unified graph, the runtime now allocates a minimum buffer for
empty tensors (initial `T=0` state), stages host tensors at boundaries
(Transpose, elementwise and resident operations), skips zero-work dispatches
and accepts empty buffers in transfers. The plugin also links `libstdc++`,
`libgcc` and `libwinpthread` statically, because the application's
`LoadLibraryExW` does not search the MinGW runtime on `PATH`.

### OCR and INT8

Diagnostics exposed intermediates in temporary copies of the models. A
rounding difference in AveragePool changed later quantization. The column sum
order, blocked accumulations, bias application and residue-corrected FMA
division were adjusted. Benchmarks with numeric error do not count as gains.

| Stage | Vertical FP32 | Vertical INT8 | YOLO INT8 |
|---|---:|---:|---:|
| Before the final Intel fix | 40.81 / 79.28 | 46.97 / 91.90 | 121.29 / failed |
| Q/DQ and cache | 54.32 / 81.46 | 55.99 / 86.80 | 167.80 / 329.44 |
| Parallel LSTM projections | 37.38 / 78.91 | 42.96 / 75.64 | 137.06 / 318.79 |
| No DQ duplication, 20 measurements | 36.89 / 67.69 | 46.05 / 81.13 | 135.95 / 316.68 |
| Release without weight cache | 37.90 / 71.93 | 41.27 / 91.56 | 190.47 / 328.57 |
| Release with weight cache | 36.23 / 67.39 | 37.28 / 67.27 | 114.33 / 360.43 |

On the horizontal model, the Release measured 36.10 / 67.02 in FP32 and
38.54 / 77.49 in INT8 before the cache. Afterwards: 40.51 / 68.30 and
37.42 / 70.55. The cache removes 284 dispatches from YOLO INT8 and 72 from
each OCR INT8. On the Iris, YOLO INT8 got slower in that comparison; latency
gains cannot be inferred from fewer commands alone. To repeat with lower
memory use: `OPENCL_EP_DECODE_ONCE=0` and `benchmark_assets.ps1 -OnlyInt8`.

The kernel count dropped from 1,780 to 1,382 in quantized YOLO. The OCR
profile went from 839 to 841 FP32 kernels with two LSTM preparations, and
from 1,020 to 990 in INT8 after removing DQ duplication. Command count alone
does not determine latency.

### K=16 tile fault on NVIDIA

With K=16 on the RTX, the read failed after 300 warmed inferences
(`OpenCL resident download failed: -5`). The Windows log recorded
`Graphics SM Warp Exception ... Illegal Instruction Encoding` in
`nvlddmkm`. The tile was reverted to K=8 and the 800-inference protocol
passed. [Incomplete output](guide-k16-incomplete.txt) preserved; cause not
isolated between tile, driver and load.

### Winograd

Analysis in [winograd.en.md](winograd.md): the FMA/local-read ratio of
simple F(2,3) is below the current GEMM, and the weight transform would add
device memory. Recorded as a separate project.

### Archive from before resident mode

- [First plugin](archive/first-plugin.md)
- [Historical operator, test and staging report](archive/host-staging.md)
- [Chart of the first iterations](archive/yolo-performance-history.svg)
