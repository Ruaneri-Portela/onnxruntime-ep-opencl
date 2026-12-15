# Standalone architecture kernel sources (OpenCL C 1.2)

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
