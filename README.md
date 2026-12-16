# OpenCL Execution Provider for ONNX Runtime

[English](README.md) · [Português (Brasil)](README.pt-BR.md)

Experimental plugin for **prebuilt ORT 1.32.0**, Windows x64 and OpenCL 1.2.
Each session uses one GPU. The suite covers YOLO, vertical OCR and horizontal
OCR in FP32 and with Q/DQ quantization, on the RTX 3050 Laptop and the Iris Xe.

| Goal | Document |
|---|---|
| Configure the EP in an application | [Integration and memory](docs/integration.md) |
| Check operators, shapes and restrictions | [Model matrix](docs/models.md) |
| Reproduce the tests and compare with WebGPU | [Performance and validation](docs/yolo-performance.md) |
| Follow the evolution | [Chart](docs/yolo-performance-history.svg) · [Experiments](docs/iterations.md) |
| Audit milestones M0–M7 and repeat the 20+100 protocol | [Guide checklist](docs/guide.md) |
| Understand why Winograd is not adopted yet | [Winograd analysis](docs/winograd.md) |
| Read the complete documentation index | [Documentation](docs/README.md) |
| Validate Apple Silicon | [macOS validation](docs/opencl-validation.md) |
| Study kernel optimization | [Packed weights and LSTM](docs/kernel-optimization.md) · [Tuning and microbenchmarks](docs/kernel-tuning.md) |
| Optimize legacy AMD GPUs | [TeraScale roadmap](docs/amd-terascale-legacy.md) |

## Windows build

Run from the `onnxruntime-ep-opencl` root in PowerShell. Requirements: each
vendor's OpenCL driver, CMake, Ninja, a C++17 toolchain and the OpenCL import
library. These are the paths used on the test machine. The CUDA SDK provides
only the OpenCL headers in this example.

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DONNXRUNTIME_ROOT=$HOME\Downloads\onnxruntime-win-x64-1.32.0" `
  "-DOpenCL_INCLUDE_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\include" `
  "-DOpenCL_LIBRARY=C:\msys64\ucrt64\lib\libOpenCL.dll.a"
cmake --build build
cmake --install build --prefix build/stage
.\build\opencl_ep_probe.exe --list
```

The MinGW plugin is `build\libonnxruntime_providers_opencl.dll`. It links the
GCC runtime statically, so no MinGW DLLs are needed next to the application.
The probe enumerates devices; ORT performs placement validation.

## First run

```powershell
# Generate the tensor if it does not exist yet. To reproduce the numbers, use this scene:
.\tests\prepare_yolo_image.ps1 `
  -ImagePath ..\onnxruntime-ep-v3d\third_party\V3DLib\Examples\RayTracing\reference.png `
  -OutputPath .\build\yolo_render_input.f32

# One session per GPU; to test only one, use -Vendors 10de or -Vendors 8086.
.\tests\benchmark_assets.ps1 -Assets E:\Misa\models\assets -Int8
```

The script sets `OPENCL_EP_RESIDENT=1`, disables memory patterns and forbids
CPU fallback. Without the variable, the plugin uses the legacy staging path.
For the tested files, prefer the FP32 models when latency matters. The INT8
files are smaller, but still use FP32 convolutions.

## Code

- `src/ep/opencl_ep.cpp`: registration, GPU selection, partitioning and callbacks.
- `src/ep/resident_ops.h`: additional OCR and quantization operations.
- `src/runtime/opencl_runtime.cpp`: kernels, queues, events and buffer pool.
- `include/opencl_ep/`: allocation, transfer and execution interfaces.
- `tests/`: ORT runners, micrographs and PowerShell scripts.

## Standalone GPU microprograms

See [kernel architecture](docs/kernel-architecture.md), [standalone OpenCL C sources](src/kernels/README.md) and [contributor instructions](AGENTS.md). These sources are not integrated into production dispatch or CMake yet.
