# Model matrix

[English](models.md) · [Português (Brasil)](models.pt-BR.md)

[Home](../README.md) · [Integration](integration.md) · [Measurements](yolo-performance.md)

Suite root: `E:\Misa\models\assets`. Every case below passed individually on
NVIDIA `0x10de` and Intel `0x8086`. Coverage refers to the operations,
attributes and shapes of these files, not to the whole ONNX standard.

| Relative file | Opset | Nodes in file | Nodes seen by EP | Kernels per inference | Uploads / reads |
|---|---:|---:|---:|---:|---:|
| `best.onnx` | 18 | 554 | 554 | 278 | 1 / 4 |
| `best_int8v3.onnx` | 18 | 1,926 | 1,926 | 1,098 | 1 / 4 |
| `vertical/vertical.onnx` | 17 | 1,154 | 839 | 841 | 1 / 1 |
| `horizontal/horizontal.onnx` | 17 | 1,154 | 839 | 841 | 1 / 1 |
| `vertical/vertical_int8v2.onnx` | 17 | 1,376 | 1,061 | 918 | 1 / 1 |
| `horizontal/horizontal_int8v2.onnx` | 17 | 1,376 | 1,061 | 918 | 1 / 1 |

Counters come from warmed inferences. Each LSTM uses two kernels. ORT
simplifies the OCR graph during initialization, including constants and
shape operations. All remaining executable nodes stay in the EP. The CPU
reference session is independent. `ocr_onnx/container_ocr_tracker_if.onnx`
is not part of this suite.

## YOLO

- RGB FP32 input `[1,3,640,640]`, letterbox 114 and `[0,1]` normalization.
  Four outputs, 638,400 values. `best.onnx` in Downloads and the one in the
  Misa folder share the same SHA-256:
  `AEA2EA7FA2BFFB709A48FAA81CDE6F5DF1E6EC6FEDB69740E9826B29AD24D5A2`.
- Conv NCHW/OIHW with optional bias, MaxPool, AveragePool, Concat, Split,
  Add, Sub, Mul, Div, Sigmoid, Softmax, Reshape, Transpose, Unsqueeze and
  Resize. Resize uses nearest/asymmetric/floor and constant scales. Auxiliary
  shapes and axes must be constant on specialized paths.
- SiLU, Conv+SiLU and Add+SiLU fusions. Implicit GEMM uses local memory and
  32- or 64-channel × 64-position tiles on eligible convolutions.

## OCR

- FP32 input `[1,1,32,100]`, batch fixed at 1. `logits` output `[1,26,38]`.
  Deterministic synthetic input in `[-1,1]`. The runner checks all 988 logits
  and the most likely index of each of the 26 positions.
- Besides operators shared with YOLO, it uses Relu, Tanh, GlobalAveragePool,
  Gemm, MatMul, Squeeze, Cast, ArgMax, OneHot, border bilinear GridSample
  with `align_corners=1`, and a bidirectional IOFC LSTM.
- Specialized LSTM: sequence 26, batch 1, hidden 256, input 256 or 512,
  sequence output. Input projections are computed in parallel and recurrent
  weights are repacked on the GPU.

## Unified (TraceCapture)

`ocr_onnx/container_ocr_tracker_if.onnx` is a single YOLO + tracking + OCR
graph with recurrent state. Opset 18, 14 inputs and 31 outputs. The main
graph has 1,488 nodes: Conv 161, Mul 159, Unsqueeze 148, Gather 125,
Concat 86, And 82, Add 59, Where 55, Equal 51, Slice 43, Cast 40, Sub 37,
Greater 28, Max 26, Identity 26, among others. The two `If` subgraphs (OCR
branch) have 1,162 nodes each, including Gemm 106, MatMul 82, Conv 37,
LSTM 2 and GridSample 1.

The EP claims 889 nodes of the main graph. `H`/`W` must be fixed through
`MISA_UNIFIED_IMAGE_HW=HxW`; otherwise the runtime letterbox computation
leaves every shape symbolic. The `If` subgraphs use dynamic crop batches and
stay on the CPU.

## Quantization

The INT8 files use QuantizeLinear and DequantizeLinear. The EP fuses
compatible scale and zero-point pairs while preserving rounding and
saturation: 544 pairs in YOLO and 73 in each OCR. Per-channel weights use
axis 0. In 142 YOLO convolutions and 36 per OCR model, constant weights and
bias with a single consumer are dequantized on the GPU once per partition
and kept in memory until the session ends. This increases device memory used
by weights to save work on every frame. Convolutions and accumulations are
FP32. There is no promise of native INT8 acceleration. The test compares each
model with its own CPU reference, never INT8 against FP32.
