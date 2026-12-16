# OpenCL Execution Provider para ONNX Runtime

[English](README.md) · [Português (Brasil)](README.pt-BR.md)

Plugin experimental para **ORT 1.32.0 pré-compilado**, Windows x64 e OpenCL 1.2.
Cada sessão usa uma GPU. A bateria cobre YOLO, OCR vertical e OCR horizontal
em FP32 e com quantização Q/DQ, na RTX 3050 Laptop e na Iris Xe.

| Objetivo | Documento |
|---|---|
| Configurar o EP na aplicação | [Integração e memória](docs/integration.pt-BR.md) |
| Conferir operadores, formas e restrições | [Matriz dos modelos](docs/models.pt-BR.md) |
| Reproduzir os testes e comparar com WebGPU | [Desempenho e validação](docs/yolo-performance.pt-BR.md) |
| Consultar a evolução | [Gráfico](docs/yolo-performance-history.svg) · [Experimentos](docs/iterations.pt-BR.md) |
| Auditar os marcos M0–M7 e repetir o protocolo 20+100 | [Checklist do guia](docs/guide.pt-BR.md) |
| Entender por que Winograd ainda não foi adotado | [Análise de Winograd](docs/winograd.pt-BR.md) |
| Estudar os microprogramas GPU independentes | [Arquitetura dos kernels](docs/kernel-architecture.pt-BR.md) · [Fontes](src/kernels/README.pt-BR.md) |
| Otimizar GPUs AMD legadas (TeraScale/VLIW5) | [Roadmap TeraScale](docs/amd-terascale-legacy.pt-BR.md) |
| Consultar o índice completo | [Documentação](docs/README.pt-BR.md) |
| Validar Apple Silicon | [Validação macOS](docs/opencl-validation.pt-BR.md) |
| Estudar otimizações | [Pesos e LSTM](docs/kernel-optimization.pt-BR.md) · [Autotuning e microbenchmarks](docs/kernel-tuning.pt-BR.md) |

## Build no Windows

Execute na raiz `onnxruntime-ep-opencl` em PowerShell. Requisitos: driver
OpenCL de cada fabricante, CMake, Ninja, toolchain C++17 e import library
OpenCL. Estes são os caminhos usados na máquina de teste. O SDK CUDA fornece
apenas os headers OpenCL neste exemplo.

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

O plugin gerado pelo MinGW é `build\libonnxruntime_providers_opencl.dll`.
Ele é linkado estaticamente contra o runtime do GCC, então não exige DLLs do
MinGW ao lado da aplicação. O probe enumera dispositivos; a validação de
placement é feita pelo ORT.

## Primeira execução

```powershell
# Gere o tensor se ainda não existir. Para reproduzir os números, use esta cena:
.\tests\prepare_yolo_image.ps1 `
  -ImagePath ..\onnxruntime-ep-v3d\third_party\V3DLib\Examples\RayTracing\reference.png `
  -OutputPath .\build\yolo_render_input.f32

# Uma sessão por GPU; para testar só uma, use -Vendors 10de ou -Vendors 8086.
.\tests\benchmark_assets.ps1 -Assets E:\Misa\models\assets -Int8
```

O script ativa `OPENCL_EP_RESIDENT=1`, desativa padrões de memória e proíbe
fallback CPU. Sem a variável, o plugin usa o caminho legado com staging.
Para os arquivos testados, prefira os modelos FP32 quando a prioridade for
latência. Os arquivos INT8 são menores, mas ainda usam convoluções FP32.

## Código

- `src/ep/opencl_ep.cpp`: registro, seleção da GPU, particionamento e callbacks.
- `src/ep/resident_ops.h`: operações adicionais de OCR e quantização.
- `src/runtime/opencl_runtime.cpp`: kernels, filas, eventos e pool de buffers.
- `src/kernels/`: biblioteca standalone de microprogramas OpenCL C por arquitetura (ainda não integrada ao runtime).
- `AGENTS.md`: regras de contribuição e manutenção da arquitetura.
- `include/opencl_ep/`: interfaces de alocação, transferência e execução.
- `tests/`: runners ORT, micrografos e scripts PowerShell.
