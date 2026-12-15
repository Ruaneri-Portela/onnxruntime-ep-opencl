# Otimização e autotuning standalone

[Arquitetura](kernel-architecture.md) · [Fontes](../src/kernels/README.md)

## Novos caminhos

- NHWC4: nchw_to_nhwc4 -> conv3x3_nhwc4 -> nhwc4_to_nchw. Pesos preparados por pack_conv3x3_nhwc4. Layout X/Y [N,H,W,ceil(C/4),4]; Wpack [ceil(OC/4),9,ceil(IC/4),4,4]. Zerar canais de padding. Conv restrita a 3x3, stride/dilation 1, padding 1, groups 1. Bias e SiLU opcionais. O custo de conversão pode eliminar ganhos; preservar layout entre operadores apenas quando o host puder provar equivalência.
- Resize+Concat: resize_concat2 combina nearest/asymmetric/floor, escalas inteiras positivas e concatenação de dois NCHW no eixo C, na ordem A ampliado, B. Elimina um buffer de A ampliado e uma leitura/escrita intermediária. Não serve para outras políticas de Resize.
- GEMM double buffer: dois tiles locais alternados, prefetch cooperativo e uma barreira por transição. Não promete overlap assíncrono. Compara-se com GEMM convencional. TX/TY/PX/CY/TK são macros configuráveis via -D, com geometria recalculada; host valida limites.
- FP16 storage: A/B half, C float, acumulação float, exige cl_khr_fp16 por política conservadora. Não há uso de tensor cores nem garantia de aceleração FP16. TeraScale2 permanece FP32. Separar erro de quantização de erro de cálculo.

## Limites

Todos os produtos e somas de índices e bytes devem caber no tipo de endereçamento do dispositivo; TeraScale2 usa uint e int. Buffers não sobrepostos. Shapes positivos; nenhum enqueue vazio. Verificar CL_DEVICE_MAX_WORK_GROUP_SIZE, CL_DEVICE_MAX_WORK_ITEM_SIZES, CL_KERNEL_WORK_GROUP_SIZE, CL_KERNEL_LOCAL_MEM_SIZE e limites de alocação. Não usar fast-relaxed-math. Variantes ainda experimentais.

## Protocolo de medição

Compile no ICD real, valide contra CPU, descarte variantes inválidas. Compare shapes pequenos, irregulares e reais. Use 20 warmups, 100 amostras, mediana e p95; registrar GPU, driver, versão OpenCL C, flags, hash das fontes, shape, memória, custo de conversão e packing. Repetir em ordem alternada para reduzir efeitos de temperatura. Nenhuma configuração deve ser adotada automaticamente pelo runtime nesta fase.

## Executor inicial de microbenchmarks

Instale Python 3, NumPy, PyOpenCL e o ICD real do dispositivo. A ferramenta não requer ONNX Runtime nem altera o provider.

```bash
python -m pip install numpy pyopencl
python src/kernels/benchmark.py --list
python src/kernels/benchmark.py --device 0 --family NVIDIA/Ampere --shape 65 127 129 --tune --output ampere.json
python src/kernels/benchmark.py --device 0 --family AMD/TeraScale2 --shape 64 128 256 --output legacy.json
```

Selecionar explicitamente o índice real, não assumir que 0 é a GPU. O executor compara GEMM genérico, GEMM da família e double buffer com referência CPU float64 arredondada a float32, valida antes/depois e registra p50/p95, amostras, identidade do dispositivo, driver, hash da fonte, opções e memória local/privada. --tune pesquisa TX/TY/PX/CY/TK somente no double buffer; limitações do dispositivo/kernel e falhas numéricas rejeitam candidatos. --fp16 testa uma variante separada, se extensão e arquivo existirem, e não participa da seleção FP32. O relatório JSON é offline e não ativa configurações no runtime.

Escopo inicial: GEMM não transposto, batch 1. Conv NHWC4, Resize+Concat, LSTM, custo de pack e conversões ainda precisam de harness específico. O teste mede eventos do dispositivo, não latência end-to-end. A ordem dos candidatos não é intercalada; repetir em processos independentes antes de aceitar um vencedor. O autotuning inicial não é prova de ótimo global. Nenhum resultado de hardware foi produzido nesta revisão.
