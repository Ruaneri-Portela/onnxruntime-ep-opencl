# Otimização de microprogramas OpenCL — pesos e OCR

[Arquitetura](kernel-architecture.md) · [Contratos](../src/kernels/README.md) · [Benchmarks históricos](yolo-performance.md)

## Hipótese e prioridade

A biblioteca permanece standalone, FP32, OpenCL C 1.2. O objetivo é diminuir instruções de endereço, melhorar coalescência e reutilizar pesos imutáveis. Os resultados históricos pertencem ao runtime anterior, não aos novos microprogramas. Winograd já apresentou regressão em um experimento do projeto; não habilitá-lo automaticamente.

## Conv 1x1 com pesos empacotados

`pack_conv1x1_weights.c` transforma [OC,IC] em [ceil(OC/4),IC,4]. O kernel `conv1x1_packed.c` usa quatro canais de saída por lane, carregamento float4 e tile cooperativo em memória local. Não converte NCHW para NHWC nem materializa im2col. O host deve amortizar o empacotamento por versão imutável de pesos e contabilizar a alocação extra. A saída permanece NCHW. Bias e SiLU opcionais são calculados no mesmo dispatch.

| Família | Local | TK | Bytes locais |
|---|---|---|---|
| generic | 8x4 | 8 | 800 |
| Intel/Xe-LP | 16x4 | 8 | 1056 |
| NVIDIA/Ampere | 32x4 | 8 | 1568 |
| NVIDIA/Blackwell | 32x4 | 8 | 1568 |
| Qualcomm/A7xx | 8x8 | 8 | 1312 |
| AMD/TeraScale2 | 8x8 | 4 | 656 |
| Apple/G16 | 16x4 | 8 | 1056 |
| AMD/RDNA2 | 16x4 | 8 | 1056 |

## LSTM IOFC para OCR

Três programas independentes: `lstm_pack_recurrent.c` (cache de pesos), `lstm_project_input.c` (todas as projeções X*W em paralelo), `lstm_recurrent256.c` (um grupo por direção e batch, recorrência em memória local). O empacotamento coloca I/O/F/C do mesmo neurônio em float4, permitindo ler o estado h[k] uma vez para quatro gates. As projeções são reduzidas a um escalar por gate antes da recorrência. O caminho antigo do projeto já utiliza duas etapas e pesos reorganizados; medir diretamente contra ele, não contra uma implementação ingênua. A nova projeção ocupa T*B*D*H*4 floats em vez de quatro parciais por gate do caminho antigo descrito no código. Peso recorrente empacotado ocupa D*H*H*4 floats. Não afirmar redução da memória total sem incluir coexistência de pesos originais e empacotados. A projeção é candidata, não necessariamente mais rápida que GEMM tiled.

Domínio: layout ONNX 0, hidden=256, direção forward (D=1) ou bidirecional (D=2), sigmoid/tanh/tanh padrão, sem peepholes, clip, sequence_lens ou input_forget. Bias e estados ausentes representados por buffers zero. Saídas Y, Y_h, Y_c explícitas. Requer workgroup 256 e validação do driver; não assumir que todas as GPUs suportam esse kernel. A sincronização antes da leitura e antes de sobrescrever h é obrigatória. Sequência dinâmica é aceita no argumento T; não há integração nem reivindicação de suporte ONNX geral.

## Validação mínima

1. Compile cada fonte em SPIR32 e SPIR64; depois compile no ICD real. Confirme limites CL_DEVICE e CL_KERNEL.
2. Teste Conv com OC=1,3,4,5,31,32,65; IC=1,7,8,9,63; P irregular; bias e SiLU. Compare contra conv1x1 e CPU.
3. Teste LSTM com T=1,2,26, B=1,2,4, D=1,2, I=1,255,256,512, estados/bias nulos e não nulos. Compare Y/Y_h/Y_c contra ONNX Runtime CPU, incluindo direção reversa e tolerância 1e-4 + 1e-4*abs(ref) inicialmente; registre erros e top-1 OCR. Rejeite shapes fora do domínio.
4. Faça 20 aquecimentos e 100 medições intercaladas, p50/p95, tempo de pack a frio e amortizado, bytes e scratch. Verifique modelos completos após integração autorizada. Não use fast-relaxed-math para mascarar regressões.

## Próximas experiências

GEMM de projeção LSTM em tiles com saída IOFC direta; convolução 3x3 NHWC4 com custo de conversão explicitamente medido; fusões de resize/concat; double-buffering cooperativo; autotuning offline por shape e dispositivo. Não habilitar extensões FP16 ou instruções proprietárias sem capability gate e fallback. Priorizar RDNA2 integrada e Iris Xe pelos benchmarks históricos, mas medir cada GPU separadamente.

Estado: fontes candidatas, sem benchmark ou compilação em GPU desta rodada.
