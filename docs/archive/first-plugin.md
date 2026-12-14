# Histórico: primeiro plugin ONNX Runtime OpenCL

> Versão anterior ao modo residente. [Voltar ao guia atual](../../README.md).

Plugin experimental para ONNX Runtime 1.32.0 e OpenCL. O provider atualmente
registra GPUs OpenCL e executa um subconjunto restrito de `Add` FP32.

## Organização

- `src/ep/` — factory, capability, compilação e callback de compute do plugin ORT.
- `src/runtime/` — inicialização e gerenciamento do runtime OpenCL.
- `include/opencl_ep/` — interfaces internas.
- `tests/` — smoke test de registro e execução do EP via ORT.

## Dependências e build

Requer headers OpenCL, ICD loader e CMake. No Windows, com headers do CUDA
Toolkit e o import library do MSYS2/MinGW:

```sh
cmake -S . -B build -G Ninja \
  -DOpenCL_ROOT=/path/to/opencl \
  -DOpenCL_LIBRARY=/path/to/libOpenCL.dll.a
cmake --build build
./build/opencl_ep_probe --list
./build/opencl_ep_probe --add 0 1048576 100
```

## Situação

- **M0 probe:** descoberta e Add FP32 standalone executados nas GPUs Intel e
  NVIDIA desta máquina; ver [relatório original](host-staging.md).
- **M1 plugin ORT:** registro, partição e execução Add/Sub/Mul/Div FP32
  (opset 7–18), Sigmoid FP32 (opset 1–18), fusão SiLU de Sigmoid+Mul,
  Concat FP32 (opset 4–18), Conv 2D FP32, MaxPool 2D FP32 (opset 8–18) e
  AveragePool 2D FP32 (opset 7–18), no subconjunto descrito na documentação
  passaram em modelos mínimos no ORT pré-compilado 1.32.0, tanto na RTX 3050
  quanto na Iris Xe. O contador no plugin confirma execução do callback OpenCL
  por sessão.
- O factory agora associa OpenCL aos `OrtHardwareDevice` fornecidos pelo ORT
  (sem fabricar hardware) e usa o device ID ORT na memória host-accessible.
- Os elementwise aceitam somente tensores FP32 com forma estática idêntica;
  broadcasting e formatos alternativos não estão suportados.
- Concat aceita tensores FP32 estáticos de mesmo rank, com dimensões não
  concatenadas idênticas e eixo positivo/negativo válido.
- MaxPool aceita somente NCHW rank-4 FP32 estático, kernel/strides 2D,
  padding NOTSET, sem ceil mode, dilations 1 e um output (sem índices).
- Resize suporta somente FP32 NCHW rank-4 estático com scales constantes,
  modo nearest/asymmetric/floor e antialias desativado; outros modos não são
  anunciados.
- Split é suportado para saídas FP32 estáticas, com buffers do subgrafo
  mapeados pela identidade/nome do output; um nó do modelo continua em fallback.
- Conv aceita NCHW/OIHW rank-4 FP32 estático com grupo, bias opcional,
  strides/dilations e padding explícito `NOTSET`; não implementa auto_pad.
- O YOLO `best.onnx` passou comparação de quatro outputs contra ORT CPU com
  input FP32 zero e também com pixels de uma cena renderizada do projeto, em
  ambas as GPUs. O teste de imagem usa letterbox/RGB `[0,1]`, mas não valida
  classes semanticamente nem substitui imagem do domínio do modelo. Com ORT
  otimizado padrão, Unsqueeze fica fora do EP (553/554). Também foi validado um
  modo GPU-only com `ORT_DISABLE_ALL` e
  `session.disable_cpu_ep_fallback=1`: a criação de sessão exige todos os nós
  no EP, e os 554 nós foram compilados/executados, incluindo 15 Split e
  1 Unsqueeze, em ambas as GPUs. A configuração GPU-only e o placement padrão
  diferem. Comparação GPU-only com WebGPU 0.6.0 (mesmo input, 2 warmups,
  5 runs): OpenCL levou 1909 ms vs WebGPU 90 ms na RTX 3050, e 2119 ms vs
  WebGPU 297 ms na Iris Xe. OpenCL ficou mais lento em ambas; a meta de
  desempenho não foi atingida.
- Resize foi validado somente no subconjunto nearest/asymmetric/floor usado pelo
  modelo; Softmax está coberto para FP32 estático e os eixos do opset 13–18.
  Reshape está coberto para FP32 com target INT64 constante e contagem preservada.
  Transpose está coberto para formas estáticas FP32 e permutação válida.
  todos os 15 Split são executados no YOLO, incluindo sizes INT64 constantes,
  com mapeamento de outputs por nome. Ainda falta validar detecções
  semanticamente em imagens representativas do domínio; ainda não há alegação
  de detecções semanticamente validadas.
