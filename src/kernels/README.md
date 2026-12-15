# Standalone architecture kernel sources (OpenCL C 1.2)

[Architecture and study guide (Portuguese)](../../docs/kernel-architecture.md) · [Contributor rules](../../AGENTS.md)

Not integrated into the runtime or CMake. These are candidates, not measured speedups. Each source is independently compiled with -cl-std=CL1.2 (do not concatenate without isolating macros). FP32 only. The generic/ directory is the portable reference candidate. Existing production kernels are untouched.

| Directory | Target | Conv/GEMM local | Register tile (positions x channels) | K | LDS Conv/GEMM bytes | Elementwise vector | Transpose tile | Reduce WG |
|---|---|---|---|---|---|---|---|---|
| generic | portable | 8x8 | 1x1 | 8 | 576 | 1 | 8 | 64 |
| Intel/Xe-LP | Iris Xe | 8x8 | 2x2 | 8 | 1120 | 4 | 16 | 64 |
| NVIDIA/Ampere | RTX 3050 | 16x8 | 2x2 | 16 | 3200 | 4 | 32 | 128 |
| NVIDIA/Blackwell | RTX 5090 | 16x8 | 4x4 | 16 | 6336 | 4 | 32 | 256 |
| Qualcomm/A7xx | Adreno 732 / Snapdragon 7+ Gen 3 | 8x8 | 2x1 | 8 | 832 | 4 | 16 | 64 |
| AMD/TeraScale2 | Radeon HD 6700M | 8x8 | 4x1 | 8 | 1344 | 4 | 16 | 64 |
| Apple/G16 | M4 Pro | 8x8 | 4x2 | 16 | 3200 | 4 | 32 | 128 |
| AMD/RDNA2 | 9950X3D iGPU | 16x4 | 2x2 | 8 | 1344 | 4 | 16 | 64 |

Conv uses implicit im2col with padded local tiles, group convolution, stride/dilation/padding and optional SiLU. GEMM is row-major, supports batch strides and alpha/beta; matmul.c is a separate overwrite-only entry point with the same tiling and strides. Softmax is a stable last-axis max/sum reduction for finite logits. Elementwise supports same-shape operands and scalar tail. Transpose is 2D only. Pooling is NCHW without dilation, reduction last axis only. Not complete ONNX operator implementations; broadcast, arbitrary axes, padding policies, NaN semantics and ONNX shape validation require host dispatch. No FP16, tensor cores, subgroup intrinsics or proprietary extensions. 

Host must validate dimensions, legal op modes, buffer capacity, non-overlap of input/output except elementwise exact aliasing, signed coordinate arithmetic, group divisibility, all index/byte products and global geometry. Skip empty outputs. TeraScale2 uses uint/int addressing; all offsets/products and padded global coordinates must fit 32-bit and signed coordinates must fit int. Others use size_t/long. GEMM/MatMul strides and elementwise count use explicit uint on TeraScale2 and ulong elsewhere (cl_uint/cl_ulong host ABI). Internal size_t follows device width. Bias buffer must exist even when unused. Use actual device and kernel workgroup/local-memory limits; if not eligible choose a different candidate. No implicit fallback yet. Transpose launch global dimension 1 is ceil(rows/T)*8 (not round_up(rows,T)); local (T,8). Compare all kernels against CPU including odd dimensions, K tail, groups, strides, dilation, empty cases and NaNs. Pooling/Max/Min NaN semantics must be verified before dispatch. No claim of numerical parity or acceleration until tested on devices.

Source layout: src/kernels/<vendor>/<generation>/<operator>.c and src/kernels/generic/<operator>.c.

## Specialized shape paths (research revision)

Each family adds conv1x1.c (no spatial divisions in tile loads, padded local storage), conv3x3_direct.c (register/vector output strip, no LDS/barriers), depthwise3x3.c (no cross-channel staging), and gemv.c (vectorized dot products with workgroup reduction for OCR). NVIDIA Ampere/Blackwell also include gemv_splitk_partial.c + gemv_splitk_finalize.c; first launch global (M*WG,splits), local (WG,1), second launch global M after completion of first, temporary M*splits FP32. Choose splits>0, limit scratch and measure. These are separate candidate algorithms, not replacements for the original generic convolution/GEMM. All contracts require positive dimensions except explicitly supported K=0 GEMM, finite inputs, valid dummy bias buffers, checked indices and coordinates; no runtime integration. Use non-overlapping input/output except documented exact aliasing. For direct 3x3 finite inputs, compare padding and vector tails against CPU. No fast-math build flags.

| Family | Pointwise local | Output tile P x OC | K | Direct/vector width | GEMV WG |
|---|---|---|---|---|---|
| generic | 8x8 | 8x8 | 8 | 1 | 32 |
| Intel/Xe-LP | 16x4 | 32x8 | 8 | 2 | 64 |
| NVIDIA/Ampere | 32x4 | 32x16 | 16 | 2 | 128 |
| NVIDIA/Blackwell | 32x4 | 64x16 | 16 | 4 | 128 |
| Qualcomm/A7xx | 8x8 | 16x8 | 8 | 4 | 64 |
| AMD/TeraScale2 | 8x8 | 32x8 | 8 | 4 | 64 |
| Apple/G16 | 16x4 | 32x8 | 16 | 4 | 64 |
| AMD/RDNA2 | 16x4 | 32x4 | 8 | 2 | 64 |

Research references (hardware principles; CUDA/Metal/SYCL-specific features are not assumed available in OpenCL):
- Intel Xe-LP: https://www.intel.com/content/www/us/en/developer/articles/guide/lp-api-developer-optimization-guide.html — test low SLM/register pressure, compiler-selected SIMD widths; pointwise TX=16 as candidate.
- NVIDIA: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ — coalescing and padded local tiles; https://docs.nvidia.com/cuda/ampere-tuning-guide/ and https://docs.nvidia.com/cuda/archive/12.9.0/blackwell-tuning-guide/index.html — compare occupancy and register reuse, without assuming CUDA tensor instructions, asynchronous copy or warp intrinsics available.
- Qualcomm: https://www.qualcomm.com/news/onq/2016/06/better-opencl-performance-qualcomm-adreno-gpu-memory-optimization — vector loads and reducing redundant memory access; compare direct versus tiled kernels, not assume a fixed wave size. Target Adreno 732.
- AMD RDNA: https://gpuopen.com/learn/rdna-performance-guide/ — wave32/64 and local bank conflicts; use small workgroups for 2-CU integrated graphics, compare register footprint and dispatch latency.
- TeraScale2: use independent vector accumulator lanes and 32-bit checked coordinates, local memory only when reuse amortizes barriers; old driver and VLIW compiler require real testing. Avoid requiring FP64/FP16.
- Apple: https://developer.apple.com/videos/play/tech-talks/10580/ — balance threadgroup memory and register occupancy. G16/G16S M4 Pro: test direct and tiled rather than relying on Metal-only features.

Benchmark selection per operation, shape, driver and device: 20 warmups, 100 timed iterations; compare medians and p95 with baseline and CPU numerics, track kernel private/local memory, bytes and thermal stability. Evaluate small, irregular and large dimensions, including odd K, border/stride, tails, batch, group, optional bias/SiLU. No claim of optimum before device measurements. Standalone syntax checker: python3 src/kernels/check_syntax.py (clang required).

### Additional memory/occupancy candidates

- conv3x3_slide.c (all families): for four adjacent stride-1 outputs, the full interior row uses one float4 load plus at most two scalar halo loads, constructing shifted vectors in registers. The previous direct variant can load up to three overlapping float4 vectors per row. This reduces explicit overlapping loads, not a measured DRAM reduction. Compare both against implicit GEMM; likely more attractive at small channel counts or low occupancy and on VLIW/mobile GPUs. Handles odd widths and padding; do not use for grouped, stride-2 or dilated conv.
- NVIDIA gemm_splitk_partial.c + gemm_splitk_finalize.c: independent K slices, no atomic accumulation, explicit scratch [batches,splits,M,N]. Partial global (ceil(N/TP)*TX,ceil(M/TC)*TY,batches*splits), local (TX,TY,1); finalize global (N*M,batches) after partial completion. Keep splits small (1/2/4/8), require positive splits, disjoint allocations and checked products. Use only when normal GEMM underfills the GPU and scratch cost is justified. This is separate from gemv_splitk_partial.c + gemv_splitk_finalize.c. Summation order differs; test numerical tolerance.
- The old production kernels and build/dispatch are untouched. Syntax tests are not device-level validation.

### One source, one microprogram

Each .c file is a standalone OpenCL C program with exactly one __kernel entry point. It can be passed individually to clCreateProgramWithSource and built with -cl-std=CL1.2; it has no dependency on a separate kernel source or runtime-generated preamble. Internal helper functions/macros may remain in the same file. Multi-pass algorithms are separate programs with an explicit buffer and launch-order contract, like distinct shader stages or compute dispatches. The host owns compilation, argument binding, NDRange and dependencies. No main() and no host-side C compilation are required. For study, start with generic/elementwise.c, then generic/gemm.c and generic/conv.c, comparing their architecture variants. All sources are experimental until compiled and validated on the target devices.

## Packed weights and recurrent projections

See [optimization and validation guide](../../docs/kernel-optimization.md). Each architecture now includes pack_conv1x1_weights.c, conv1x1_packed.c, lstm_pack_recurrent.c, lstm_project_input.c and lstm_recurrent256.c. They are separate experimental FP32 microprograms, not enabled in production. All packed buffers are explicitly owned by the host and must be invalidated when their source weights change. Recurrent path requires a 256-lane workgroup, including a successful kernel-specific capability check; use an existing eligible implementation otherwise. Numerical accumulation order differs from the legacy path.

## Layout, fusion and precision experiments

All eight families now contain nchw_to_nhwc4.c, nhwc4_to_nchw.c, pack_conv3x3_nhwc4.c, conv3x3_nhwc4.c, resize_concat2.c and gemm_double_buffer.c. Seven families (excluding TeraScale2) also contain optional gemm_fp16_storage.c; require cl_khr_fp16 and keep FP32 fallback. See [contracts and tuning guide](../../docs/kernel-tuning.md). No runtime integration. Double buffering is cooperative, not guaranteed async copy. Measure conversion and packing cost separately and end-to-end.
