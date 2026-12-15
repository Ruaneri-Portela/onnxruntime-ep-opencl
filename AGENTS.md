# AGENTS.md

## Scope and intent

This repository implements an ONNX Runtime execution provider using OpenCL.
Treat `src/kernels/` as an independent library of GPU microprograms, analogous
to a collection of GLSL compute shaders. Correctness and portability precede
performance. Read [kernel architecture](docs/kernel-architecture.md) and
[src/kernels/README.md](src/kernels/README.md) before changing kernel sources.

## Mandatory kernel architecture

- One self-contained OpenCL C source file (.c), one `__kernel` entry point.
  Local helper functions, constants and macros are allowed. Do not require
  includes of other project kernel files, a generated source preamble, host
  C/C++ code, or `main()`. The .c extension denotes OpenCL C in this directory.
- Use `src/kernels/generic/<operation>.c` for portable implementations and
  `src/kernels/<Vendor>/<Generation>/<operation>.c` for specializations.
  Use GPU architecture names rather than individual commercial GPU models.
  Preserve the case and spelling of existing directories.
- Use descriptive suffixes for competing algorithms or shape specializations
  (e.g. conv1x1.c, conv3x3_slide.c). For multi-pass algorithms, create separate
  files for partial, finalize or other stages. Document each intermediate
  buffer, its layout, size, ownership and dispatch dependency.
- Sources must be independently readable and compilable as OpenCL C 1.2
  (`-cl-std=CL1.2`). Do not compile them with the host C compiler, concatenate
  them into an inseparable source blob, or put new kernel bodies in C++ string
  literals. Existing legacy runtime-generated kernels remain until a separate,
  explicitly authorized migration.
- Keep host responsibilities outside these files: ONNX graph interpretation,
  shape validation, allocation, device selection, compiler options, kernel
  argument binding, enqueue, synchronization, cache and fallback.
- Default to FP32 and portable OpenCL C 1.2 built-ins. Do not introduce a
  mandatory dependence on CUDA, Vulkan, Metal, ROCm, proprietary subgroup
  intrinsics, FP16, FP64 or tensor cores. A future optional extension variant
  must be separate, capability-gated, documented and explicitly validated;
  retain a portable alternative.
- The current kernel-library work is source-only. Do not wire new kernels
  into the provider, change CMake, replace existing production dispatch, or
  enable architecture-specific defaults unless the user requests integration.

## Architecture mapping

| Directory | Reference GPU |
|---|---|
| generic/ | Portable OpenCL C 1.2 |
| Intel/Xe-LP/ | Iris Xe |
| NVIDIA/Ampere/ | RTX 3050 |
| NVIDIA/Blackwell/ | RTX 5090 |
| Qualcomm/A7xx/ | Adreno 732 (Snapdragon 7+ Gen 3) |
| AMD/TeraScale2/ | Radeon HD 6700M / Whistler |
| AMD/RDNA2/ | Ryzen 9 9950X3D integrated graphics |
| Apple/G16/ | M4 Pro |

The mapping is a design reference, not evidence of device support. Future
selection must use actual GPU identity, device and kernel capabilities and
operation eligibility, with a generic fallback. Do not select by vendor alone.

## Source contracts and safety

Every kernel must document the entry point, data types, tensor layout, argument
order/ABI, legal shapes, vector tails, exact global/local NDRange and any
required workgroup size, local and scratch memory, aliasing and numerical
assumptions. Keep comments close to the source so a reader can study it in
isolation.

- Validate all dimension, byte, offset and global-size products in the host
  before dispatch; a zero-element output must not enqueue a zero-sized NDRange.
- Match explicit OpenCL scalar types with host cl_uint/cl_ulong etc.; do not
  pass host size_t blindly. TeraScale2 uses checked 32-bit address arithmetic;
  preserve ONNX INT64 data semantics and signed padding coordinates.
- Guard vector loads/stores, odd sizes, K tails, padding and group boundaries.
  Never read a full vector outside an allocation. Workgroup barriers must be
  reached uniformly by all participating work-items.
- Do not assume FP16/FP64 support, cache sizes, a particular SIMD/wave width,
  sufficient local memory, device maximum allocation or unified memory.
  Check both CL_DEVICE_* and CL_KERNEL_* limits during future integration.
- Preserve ONNX semantics. Restricted kernels are valid only for their
  documented domains; do not silently substitute for a general operator.
  No blanket fast-relaxed-math, silent precision loss, fake output or
  error masking. Explain NaN/Inf and accumulation-order restrictions.
- Prefer reuse, coalesced traffic, safe register tiling, local-memory padding,
  bounded scratch and algorithms that suit actual workload shapes. A larger
  tile or vector width is not automatically faster.

## Validation and reporting

1. For every added/changed .c, verify exactly one entry point and independent
   compilation for SPIR 32/64-bit using
   `python3 src/kernels/check_syntax.py` (Clang required).
2. Syntax success is not driver compilation, numerical correctness, or proof
   of speed. When a device is available, compile with the actual OpenCL driver,
   compare against a CPU reference and the generic implementation. Cover
   normal/odd shapes, padding, stride, tails, group, batch, invalid dispatch
   rejection, empty outputs, numerical extremes and supported aliasing.
3. Measure warmed performance (20 warmups, 100 timed runs), p50/p95, scratch
   and peak memory; record GPU, driver, compiler flags, shape and exact commit.
   Check long-run stability. Do not claim an improvement without a baseline
   on the same hardware and workload.
4. Keep variant documentation and sources in sync. Record unavailable SDK,
   devices, tests or benchmark evidence honestly in the PR. Do not mark
   candidates validated just because files exist or a syntax check passes.

## Repository boundaries

Use focused commits; do not undo unrelated work or modify production code as
part of a documentation-only or standalone-kernel task. Do not enable/disable
CI workflows, merge branches, or push unrelated changes without authorization.
For future integration, follow the existing ORT SDK/version and build
instructions in the root README and validate both generic and vendor paths.
