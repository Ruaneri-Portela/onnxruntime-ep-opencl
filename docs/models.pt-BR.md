# Matriz de modelos

[English](models.md) · [Português (Brasil)](models.pt-BR.md)

[Início](../README.pt-BR.md) · [Integração](integration.pt-BR.md) · [Medições](yolo-performance.pt-BR.md)

Raiz da bateria: `E:\Misa\models\assets`. Todos os casos abaixo passaram
individualmente em NVIDIA `0x10de` e Intel `0x8086`. A cobertura se refere
às operações, atributos e formas destes arquivos, não a todo o padrão ONNX.

| Arquivo relativo | Opset | Nós no arquivo | Nós vistos pelo EP | Kernels por inferência | Uploads / leituras |
|---|---:|---:|---:|---:|---:|
| `best.onnx` | 18 | 554 | 554 | 278 | 1 / 4 |
| `best_int8v3.onnx` | 18 | 1.926 | 1.926 | 1.098 | 1 / 4 |
| `vertical/vertical.onnx` | 17 | 1.154 | 839 | 841 | 1 / 1 |
| `horizontal/horizontal.onnx` | 17 | 1.154 | 839 | 841 | 1 / 1 |
| `vertical/vertical_int8v2.onnx` | 17 | 1.376 | 1.061 | 918 | 1 / 1 |
| `horizontal/horizontal_int8v2.onnx` | 17 | 1.376 | 1.061 | 918 | 1 / 1 |

Os contadores são de inferências aquecidas. Cada LSTM usa dois kernels.
O ORT simplifica o grafo OCR durante a inicialização, inclusive constantes e
operações de forma. Todos os nós executáveis restantes ficam no EP. A sessão
de referência CPU é independente. `ocr_onnx/container_ocr_tracker_if.onnx`
não faz parte desta bateria.

## YOLO

- Entrada RGB FP32 `[1,3,640,640]`, letterbox 114 e normalização `[0,1]`.
  Quatro saídas, 638.400 valores. O `best.onnx` em Downloads e o da pasta
  Misa têm o mesmo SHA-256: `AEA2EA7FA2BFFB709A48FAA81CDE6F5DF1E6EC6FEDB69740E9826B29AD24D5A2`.
- Conv NCHW/OIHW com bias opcional, MaxPool, AveragePool, Concat, Split,
  Add, Sub, Mul, Div, Sigmoid, Softmax, Reshape, Transpose, Unsqueeze e Resize.
  Resize usa nearest/asymmetric/floor e escalas constantes. Formas e eixos
  auxiliares devem ser constantes nos caminhos especializados.
- Fusões SiLU, Conv+SiLU e Add+SiLU. GEMM implícita usa memória local e
  tiles de 32 ou 64 canais × 64 posições nas convoluções elegíveis.

## OCR

- Entrada FP32 `[1,1,32,100]`, batch fixado em 1. Saída `logits` `[1,26,38]`.
  Entrada sintética determinística em `[-1,1]`. O runner verifica os 988 logits
  e o índice mais provável de cada uma das 26 posições.
- Além de operadores compartilhados com YOLO, usa Relu, Tanh,
  GlobalAveragePool, Gemm, MatMul, Squeeze, Cast, ArgMax, OneHot, GridSample
  bilinear com borda e `align_corners=1`, e LSTM bidirecional IOFC.
- LSTM especializado: sequência 26, batch 1, hidden 256, entrada 256 ou 512,
  saída de sequência. As projeções de entrada são calculadas em paralelo e os
  pesos recorrentes são reorganizados na GPU.

## Unificado (TraceCapture)

`ocr_onnx/container_ocr_tracker_if.onnx` é um grafo único YOLO + tracking +
OCR, com estado recorrente. Opset 18, 14 entradas e 31 saídas. O grafo
principal tem 1.488 nós: Conv 161, Mul 159, Unsqueeze 148, Gather 125,
Concat 86, And 82, Add 59, Where 55, Equal 51, Slice 43, Cast 40, Sub 37,
Greater 28, Max 26, Identity 26, entre outros. Os dois subgrafos `If`
(ramo de OCR) têm 1.162 nós cada, incluindo Gemm 106, MatMul 82, Conv 37,
LSTM 2 e GridSample 1.

O EP reivindica 889 nós do grafo principal. `H`/`W` precisam ser fixados por
`MISA_UNIFIED_IMAGE_HW=HxW`; sem isso o letterbox calculado em runtime deixa
todas as formas simbólicas. Os subgrafos `If` usam lotes dinâmicos de crops e
ficam na CPU.

## Quantização

Os arquivos INT8 usam QuantizeLinear e DequantizeLinear. O EP funde pares
compatíveis de escala e zero point, preservando arredondamento e saturação:
544 pares no YOLO e 73 em cada OCR. Pesos por canal usam eixo 0.
Em 142 convoluções do YOLO e 36 de cada OCR, pesos e bias constantes com
consumidor único são dequantizados na GPU uma vez por partição e mantidos
em memória até o fim da sessão. Isso aumenta a memória de dispositivo usada
pelos pesos para economizar trabalho a cada frame. Convoluções e acumulações
são FP32. Não há promessa de aceleração INT8 nativa.
O teste compara cada modelo com sua própria referência CPU, nunca INT8 contra FP32.
