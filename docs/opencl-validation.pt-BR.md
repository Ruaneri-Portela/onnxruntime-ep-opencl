# Validação OpenCL no macOS (Apple Silicon)

[English](opencl-validation.md) · [Português (Brasil)](opencl-validation.pt-BR.md)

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
| **OpenCL residente** | **123,97** | 124,23 | **262,07** | **3,82** | 455,6 |
| OpenCL (staging) | 460,80 | 1875,30 | 2499,45 | 0,40 | 616,8 |

Com detecções idênticas, o caminho residente é ~1,7x mais rápido que a
CPU no YOLO e ~1,3x no e2e; o OCR residente fica próximo da CPU.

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
| Residente (`OPENCL_EP_RESIDENT=1`) | 9 | 22 | 1,1e-3 em `output0` (relativo ~1e-6) |

O modo residente agora bate com a CPU (top score 0,9201080 contra
0,9201083). Causa raiz encontrada: o `Split` dinâmico mapeava as saídas
lógicas pelo índice quando o ORT remove uma saída sem consumidores,
alimentando os nós seguintes com o tensor errado (commit `13b0ea4`).

Bugs corrigidos durante a investigação:

- `Split` dinâmico com saídas não consumidas (causa principal).
- `Softmax` normalizava o tensor inteiro a partir do eixo (`13123c3`).
- `MatMul/Gemm` 3D colapsava a dimensão de batch (`85fbcee`).
- `Split` estático com saídas descartadas e Split-13 aceito.

## Pipeline unificado: estado do tracker

O modelo unificado mantém o estado do tracker em tensores com dimensão `T`
(linhas de tracks), que cresce a cada frame. O CaptureAPI criava os
tensores de estado com o `T` concreto relatado pelo EP, e o Run seguinte
era rejeitado:

```
Got invalid dimensions for input: state_boxes
 index: 0 Got: 408 Expected: 1024
```

Corrigido no CaptureAPI (commit `172f1b7`): `T` é mantida dinâmica para o EP
resolver a forma em runtime. Depois disso o pipeline unificado roda no
OpenCL com 15 frames e 212 detecções - o mesmo total do CPU:

| Provider | Frames | Detecções | Médio (ms) | p50 (ms) | p95 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 15 | 212 | 316,1 | 319,8 | 461,2 | 3,16 |
| OpenCL residente | 15 | 212 | 924,5 | 920,6 | 977,0 | 1,08 |

O unificado ainda é mais lento que a CPU. Duas otimizações já aplicadas:

- Estado do tracker arredondado para múltiplos de 64 com linhas inertes
  (CaptureAPI `61704de`), reduzindo recompilação de planos: p95 de 3700
  para 2335 ms.
- Fusão de cadeias elementwise ativada por padrão no residente OpenCL
  (CaptureAPI `4f37477`, `OPENCL_EP_CHAIN=1`): médio de 1259 para 924 ms e
  p95 de 2335 para 977 ms, com as mesmas 212 detecções.

O perfil (`OPENCL_EP_PROFILE=1 OPENCL_EP_PROFILE_PRINT=1`, sessão dividido
unificado com 6 execuções) mostra a origem do custo:

```
kernels=13895 kernel_device_ms=135.5 submit_host_ms=6.1
upload_host_ms=209.6 download_host_ms=5535.3
writes=1089 reads=504 program_host_ms=55.1 kernel_create_host_ms=38.5
```

São ~500 leituras GPU→CPU por frame, cada uma bloqueante e drenando a fila
in-order: o tempo de espera das leituras (~920 ms/frame) praticamente iguala
o tempo total do benchmark, enquanto o trabalho real de GPU é ~23 ms/frame.
Ou seja, o gargalo é a sincronização em torno de tensores de metadados que
o ORT precisa na CPU, não a aritmética. Reduzir essas idas e voltas (manter
shapes no device, ou agrupar cópias) é o próximo alvo.

Medições de apoio:

- Só o YOLO (`best.onnx`, 3 execuções): `reads=33`, `download_host_ms=345`
  contra `kernel_device_ms=10.6` - a espera de cada leitura bloqueante
  domina mesmo com poucas leituras.
- Buffers pinned de host (`OPENCL_EP_PINNED_HOST_BUFFERS=1`): 922 ms contra
  924 ms no unificado - sem ganho.
- Rastreada a origem por pilha (`OPENCL_EP_TRACE_READ_STACKS`) e por shape
  (`OPENCL_EP_TRACE_READS`): a maioria das transferências é **H2D de pesos
  constantes reenviados a cada frame** (ex.: 32× `[512,512,3,3]` de 9,4 MB),
  via Memcpy do ORT, além de D2H pequenos de metadados. O upload custa
  ~35 ms/frame; o grosso da espera (~920 ms) vem das leituras D2H
  bloqueantes, cada uma drenando a fila in-order (~11 ms por leitura, contra
  ~23 ms de GPU por frame).
- O ORT só evita o reenvio de inicializadores se o EP os cachear e usar
  `OrtNodeFusionOptions.drop_constant_initializers`, o que exige cachear
  todos os pesos no EP - refatoração estrutural pendente.

## Limitações conhecidas

- Alguns operadores dinâmicos ainda leem pequenos valores de volta para a
  CPU para dimensionar a saída (`NonZero` contagem, `ConstantOfShape`
  dimensões, `Range` escalares, `Resize` tamanhos, `NonMaxSuppression`
  contagem). A atribuição do nó ao OpenCL não elimina essa sincronização.
- Sem detecções no vídeo de teste, os caminhos de crop/OCR dos recognizers
  não foram exercitados nesses benchmarks.
- Os números acima são de uma máquina Apple Silicon; portabilidade para
  Intel, NVIDIA, AMD, Adreno e Mali permanece não validada fisicamente.
