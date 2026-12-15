# Validação OpenCL no macOS (Apple Silicon)

Este documento registra o estado da execução do provider OpenCL no modelo
unificado YOLO+OCR e nos modelos do pipeline dividido, com evidências
reproduzíveis.

## Ambiente

| Item | Valor |
|---|---|
| Máquina | macOS, Apple Silicon (memória unificada) |
| Provider | `OpenCLExecutionProvider` (plugin EP) |
| Build | Release arm64 em `build-macos/` |
| Modo | `OPENCL_EP_RESIDENT=1` (buffers residentes, sem mem pattern) |

## Como compilar e testar

```sh
cmake -S . -B build-macos -DCMAKE_BUILD_TYPE=Release
cmake --build build-macos --parallel 8
ctest --test-dir build-macos --output-on-failure
```

Os testes de portabilidade cobrem: caminho padrão, buffers pinned,
buffers não cacheáveis e perfil (`opencl_portability`,
`opencl_portability_pinned`, `opencl_portability_uncached`,
`opencl_portability_profile`). Resultado: **4/4 aprovados**.

## Atribuição de nós (`container_ocr_tracker.onnx`)

Medida com `session.record_ep_graph_assignment_info=1`, shapes fixos
(`H=1440`, `W=2560`, `T=64`) e `OPENCL_EP_RESIDENT=1`:

```
ASSIGNMENT {'OpenCLExecutionProvider': 3079}
CPU_OPS 0 []
```

Todos os nós - incluindo os dois `If` de controle de fluxo - são atribuídos
ao `OpenCLExecutionProvider`. Os `If` usam o kernel registry do ORT
(`CreateIfKernel`): o ORT orquestra os subgrafos e o EP executa os ramos.

## Cobertura de operadores residentes

Kernels estáticos e dinâmicos implementados em `src/ep/resident_ops.h`,
validados individualmente contra a referência do ONNX Runtime (CPU) em
modelos sintéticos executados somente no OpenCL:

- Convolução, pooling (`MaxPool`, `GlobalAveragePool`), `Resize` (nearest e
  linear half_pixel), `Softmax`, `ArgMax`.
- `Gemm`/`MatMul`, `LSTM` bidirecional com batch dinâmico.
- `Gather`, `GatherND`, `ScatterND`, `Where`, `OneHot`, `Slice`, `Split`,
  `Concat`, `Transpose`, `Squeeze`/`Unsqueeze`, `Shape`, `Size`,
  `ConstantOfShape`, `Expand`, `Tile`, `Reshape`, `Pad`, `Clip`, `CumSum`,
  `Range`, `NonZero`, `Mod`, `Sqrt`, `Max`/`Min`, reduções
  (`ReduceMax`/`Min`/`Sum`/`Mean`), comparações e operadores lógicos,
  `RoiAlign` (avg, half_pixel, sampling_ratio=1), `NonMaxSuppression`
  (batch 1, center_point_box=1).

Tensores vazios (dimensão 0, comuns quando não há detecções) são tratados
por todos os kernels dinâmicos; `0` e `1` fazem broadcast para `0`, como no
ONNX/NumPy.

## Resultados medidos

O vídeo local `video2.mkv` começa com uma região HEVC corrompida
(referências POC 46-58 ausentes). O YOLO também não detecta nenhum contêiner
nesse vídeo: rodando `best.onnx` na CPU sobre o frame de 10 s, o score máximo
foi 0,00046. Por isso os benchmarks abaixo medem vazão, mas com
`detections=0`, e não exercitam caminhos de crop/OCR.

Executados com `--seek-seconds 10`, `--no-preview --no-tui`,
`OPENCL_EP_RESIDENT=1` e `MISA_OPENCL_EP_LIBRARY` apontando para
`build-macos/libonnxruntime_providers_opencl.dylib`. Ambos terminaram com
`exit=0`:

| Pipeline | Frames | YOLO médio (ms) | p95 (ms) | e2e médio (ms) | e2e p95 (ms) | QPS (e2e) | RSS pico (MB) | Detecções |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unificado | 16 | 246,67 | 256,81 | 252,10 | 262,23 | 3,97 | 1186,6 | 0 |
| Dividido | 30 | 258,59 | 285,05 | 262,00 | 288,37 | 3,82 | 424,8 | 0 |

O pipeline dividido mediu 30 frames; o unificado mediu 16 porque o
benchmark atinge o fim do vídeo a partir do segundo 10. Nesses trechos não
houve detecções (`ocr_ms` nulo).

### Comparação OpenCL x CPU com detecções reais

A partir do segundo 135 o detector encontra contêineres (score máximo
0,93). Mesma entrada, 15 frames, resultados idênticos (135 detecções e 74
crops em ambos):

| Provider | YOLO médio (ms) | OCR médio (ms) | e2e médio (ms) | QPS | RSS pico (MB) |
|---|---:|---:|---:|---:|---:|
| CPU | 212,19 | 108,61 | 333,26 | 3,00 | 903,6 |
| OpenCL (staging, correto) | 460,80 | 1875,30 | 2499,45 | 0,40 | 616,8 |

Ou seja: o caminho OpenCL atualmente correto (staging) ainda é **mais
lento que a CPU** neste Mac. O modo residente, que é o rápido, segue com a
divergência numérica descrita acima no grafo do YOLO.

### Atribuição do pipeline dividido

Com a aceitação de Split-13, todos os modelos do pipeline dividido são
100% OpenCL na atribuição:

| Modelo | OpenCL | CPU |
|---|---:|---:|
| `best.onnx` (YOLO) | 553 | 0 |
| `horizontal.onnx` | 867 | 0 |
| `vertical.onnx` | 867 | 0 |

## Correção numérica: residente x staging

No mesmo frame (`best.onnx`, entrada 640x640 letterbox):

| Modo | Detecções | Crops | diff máximo vs CPU |
|---|---:|---:|---:|
| Não residente (staging) | 9 | 22 | - (detecções idênticas) |
| Residente (`OPENCL_EP_RESIDENT=1`) | 0 | 0 | 338,9 em `output0` (era 630,7) |

Investigação do modo residente até aqui, com evidências:

- Corrigido: `Softmax` normalizava o tensor inteiro a partir do eixo em vez
  de cada fatia do eixo (commit `13123c3`); `MatMul/Gemm` 3D colapsava a
  dimensão de batch (`85fbcee`).
- Com saídas intermediárias adicionadas ao grafo (modo de diagnóstico
  `OPENCL_EP_DUMP_EXTRA`), todos os tensores sondados batem com a CPU;
  apenas `output0` e `mul` divergem por ~1e-3 (ruído numérico).
- Descartado: otimizações do grafo (falha também com `ORT_DISABLE_ALL`),
  aliasing entrada/saída (0 ocorrências), corrida assíncrona (forçar
  `clFinish` não muda o resultado), mem pattern ligado/desligado, duplo uso
  de buffers do pool (345 alocações para 345 liberações), Winograd, GEMM e
  fast-path elementwise (knobs não alteram o resultado).
- A saída é determinística (3 execuções idênticas), e mesmo com entrada
  zerada diverge da CPU (344,9), então não é memória não inicializada.
- A causa raiz do restante segue aberta; o caminho residente não deve ser
  considerado numericamente validado para o grafo multi-ramo do YOLO.

## Limitações conhecidas

- Alguns operadores dinâmicos ainda leem pequenos valores de volta para a
  CPU para dimensionar a saída (`NonZero` contagem, `ConstantOfShape`
  dimensões, `Range` escalares, `Resize` tamanhos, `NonMaxSuppression`
  contagem). A atribuição do nó ao OpenCL não elimina essa sincronização.
- Sem detecções no vídeo de teste, os caminhos de crop/OCR dos recognizers
  não foram exercitados nesses benchmarks.
- Os números acima são de uma máquina Apple Silicon; portabilidade para
  Intel, NVIDIA, AMD, Adreno e Mali permanece não validada fisicamente.
