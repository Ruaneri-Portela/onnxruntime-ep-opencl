# Roadmap: AMD TeraScale Legacy (OpenCL 1.2)

Estado: proposta de engenharia; não implica suporte validado, mudanças de código ou ganho medido. Alvo inicial: Radeon HD 6700M (Whistler, PCI ID 1002:6740), Windows x64 com AMD APP e, em uma segunda etapa, Linux/r600 com Rusticl se a GPU for enumerada e passar os testes. Preservar compatibilidade com os demais vendors.

## 1. Hardware de referência

Capturas GPU-Z 2.72.0 fornecidas pelo mantenedor, dezembro de 2026:

| Propriedade | Valor |
|---|---|
| GPU | Whistler, TeraScale 2/VLIW5, 480 ALUs, 6 CUs |
| Clock | 725 MHz |
| FP32 pico teórico (MAD contado como 2 FLOPs) | 696 GFLOPS |
| Memória global OpenCL | 1024 MB |
| Alocação máxima individual | 512 MB |
| LDS | 32 KiB |
| Cache global reportado | 0 bytes |
| Endereçamento do dispositivo | 32 bits |
| Alinhamento base | 2048 bits = 256 bytes |
| Buffer constante / argumentos constantes | 65536 bytes / 8 |
| Vetores nativos e preferenciais | char16, short8, int4, long2, float4 |
| FP16, FP64, SVM, unified memory | Não reportados como suportados |
| Compilador, linker, profiling, imagens | Disponíveis |
| Plataforma | OpenCL 2.0 AMD-APP (1800.11), FULL_PROFILE |
| Driver Windows | 15.201.1151.1008, 04/11/2015 |
| Barramento e banda GPU-Z | PCIe 2.0 x4 ativo; 14,4 GB/s reportados |

O valor de banda do GPU-Z não é coerente com 900 MHz DDR e 128 bits (28,8 GB/s); HyperMemory não identifica o tipo físico de RAM. Usar 14,4 GB/s como hipótese conservadora até medir. Os 1024 MB reportados não garantem orçamento livre nem VRAM dedicada. O pico FP32 não equivale a desempenho real. A versão da plataforma não confirma a versão do dispositivo nem OpenCL C; consultar ambas. Não inferir suporte a OpenCL 2.0, FP16, FP64 ou atomic extensions.

## 2. P0 — Compatibilidade e identificação automática

Arquivos: `src/runtime/opencl_runtime.cpp`, `include/opencl_ep/`, `src/ep/opencl_ep.cpp`, probe e testes.

- [ ] Registrar CL_DEVICE_VERSION, CL_DEVICE_OPENCL_C_VERSION, CL_DRIVER_VERSION, CL_DEVICE_VENDOR_ID, nome, CUs, frequência, CL_DEVICE_ADDRESS_BITS, memória global/local, MAX_MEM_ALLOC_SIZE, MAX_WORK_GROUP_SIZE, MAX_WORK_ITEM_SIZES, vetores preferred/native e extensões. Consultar CL_DEVICE_HOST_UNIFIED_MEMORY e alignment. Registrar CL_KERNEL_WORK_GROUP_SIZE, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE e CL_KERNEL_LOCAL_MEM_SIZE após compilação.
- [ ] Identificar AMD (0x1002) + identidade comprovada TeraScale (PCI ID quando disponível por extensão ou metadados ORT; aliases Whistler/HD 6700M etc.). Não aplicar apenas por vendor, número de CUs, largura vetorial ou 32 bits; GPUs desconhecidas ficam no perfil genérico. Manter override explícito e log da razão de seleção. Proposta de identificador `amd_terascale_legacy`; ainda não existe.
- [ ] Verificar compilador disponível, OpenCL C >= 1.2, criação de contexto/fila in-order e build com -cl-std=CL1.2. Se insuficiente, não reivindicar nós. Não habilitar SVM, subgroups, device enqueue, FP16/FP64 ou extensões não anunciadas.
- [ ] Testar correspondência do dispositivo OpenCL com EpDevice ORT (vendor 1002), inclusive GPU integrada Intel coexistente; evitar seleção ambígua. Validar Windows x64 + ICD x64 + ORT 1.32.0. A GPU pode ter address_bits=32 mesmo com host x64.
- [ ] Smoke: copy, Add, Mul, float4, barreira/LDS, int64 de dados, profiling; capturar build log completo e fallback seguro de algoritmo antes de enfileirar. Não confundir seleção CPU explícita na criação com retry automático de falha em Session::Run.

## 3. P0 — Memória e endereçamento

- [ ] Manter residente quando seguro, uma fila in-order, DisableMemPattern e mínimo de transferências PCIe. Preferir reutilização à realocação; medir bytes e tempo por inferência.
- [ ] Pool inicial de buffers livres 64–128 MiB (testar 0/64/128/256). O limite atual OPENCL_EP_POOL_MB não cobre ativações vivas e pesos residentes. Introduzir contabilidade separada de bytes vivos, reservados, pesos, staging, pico e falhas. Orçamento total inicial conservador 512–640 MiB, ajustar com medições; não presumir memória livre pela capacidade global. Evitar retenção excessiva e desalocar buffers livres antes de retry.
- [ ] Respeitar 512 MiB por alocação e limite real consultado. Verificar multiplicações de dimensões/bytes e offsets no host com size_t/aritmética checada. Tiling de operações grandes, sem materializar im2col global; evitar OOM silencioso. Alinhamento de subbuffers conforme CL_DEVICE_MEM_BASE_ADDR_ALIGN (bits -> bytes). Não usar cl_mem como ponteiro aritmético.
- [ ] Especializar índices de endereço para uint apenas se o maior offset em bytes/elementos, strides, produtos intermediários, global IDs e tamanho de despacho forem comprovadamente representáveis. Conservar long para dados ONNX INT64, índices negativos e shape metadata; não truncar índices. Manter caminho genérico 64 bits quando necessário e rejeitar alocação impossível.
- [ ] Preservar tensors com zero elementos, shapes, broadcasting 0 com 1, estados opcionais e validação de eixos. Não enfileirar NDRange de tamanho 0 ou gerar divisão por zero. Cobrir Gather, Where, Transpose, binários, Resize, Concat e NMS/tracker vazio.

## 4. P1 — Kernels e autotuning

O runtime já contém GEMM implícito, convolução pointwise/spatial, parâmetros de tile, split-K e checks de local memory. Alterar seleção por perfil, não substituir globalmente. Em `execute_conv2d`, tile_lanes=2*tile_pos; rows*8 canais; LDS estimada = K*(tile_pos+rows*8)*4*stages. Escolher apenas formas elegíveis e validar limites também por kernel compilado.

| Candidato | Work-items | LDS estimada, estágio único |
|---|---:|---:|
| K=8, rows=4, pos=32 | 64 | 2048 B |
| K=8, rows=8, pos=32 | 64 | 3072 B |
| K=8, rows=4, pos=64 | 128 | 3072 B |
| K=8, rows=8, pos=64 | 128 | 4096 B |
| K=16, rows=8, pos=64 (experimental) | 128 | 8192 B |

- [ ] Começar com 64 work-items, K=8, rows=4, pos=32; comparar 128 e rows=8. Não presumir que um workgroup de 256 seja válido/ótimo. Usar limite do dispositivo e do kernel, e arredondar global com guardas de bounds. LDS alvo 2–8 KiB, medir pressão de registradores e throughput.
- [ ] Comparar float4 com escalar: vload4/vstore4 para acessos contíguos, alinhamento apropriado, caminho residual e sem acesso fora do tensor. Usar múltiplos acumuladores independentes para favorecer VLIW5; testar unroll moderado. Vetor preferido não promete ganho 4x. Manter NCHW e layout original inicialmente, testar packing somente se custo amortizado.
- [ ] Conv 1x1: GEMM implícito vs pointwise; 3x3: implicit GEMM vs spatial/sliding window; profundidade K=8/16 (16 somente após validação longa), tiles menores para shapes estreitos. Winograd desligado no baseline, experimentar apenas FP32 e com paridade. Fusão Conv+SiLU e elementwise quando reduz tráfego e dispatch sem alterar semântica. Não habilitar fast-relaxed-math globalmente.
- [ ] Split-K=1 e pipeline local duplo desligados por padrão; experimentar split-K=2 em camadas que geram poucos grupos, considerando temporário e redução. Evitar otimização para GPUs de muitas CUs na GPU de 6 CUs.
- [ ] OCR: medir separadamente GEMM/MatMul vetorizados, LSTM, GridSample, operações de forma e overhead JIT. Explorar fusões e blocos pequenos sem mudar estado do tracker. INT8 Q/DQ atual usa convoluções FP32; não supor dot-product INT8 nativo; comparar cache de pesos dequantizados versus pressão de memória.
- [ ] Autotune limitado a candidatos elegíveis; medir aquecido em fila com profiling, escolher por latência mediana + memória e validação numérica. Cache de escolha por dispositivo, driver, versão de kernel, precisão, op/shape. Fallback conservador se compilação falhar. Não retunar a cada frame.
- [ ] Cache persistente de binários (OpenCL 1.2 clGetProgramInfo/CL_PROGRAM_BINARIES e clCreateProgramWithBinary), versionar por dispositivo/driver/fonte/opções; invalidar binário inválido, recompilar fonte; limitar tamanho. Distinguir cache atual em processo de cache persistente proposto.
- [ ] Evitar kernels monolíticos muito longos no Windows/WDDM; medir duração máxima, dividir trabalho quando necessário e não recomendar desabilitar TDR. Diagnosticar CL_OUT_OF_RESOURCES, CL_MEM_OBJECT_ALLOCATION_FAILURE, CL_BUILD_PROGRAM_FAILURE e driver reset; preservar erros e não retornar resultados falsos.

## 5. Configuração inicial reproduzível (opções já existentes)

Após compilar seguindo o README e preparar o tensor YOLO, usar um PowerShell novo por configuração:

```powershell
.\build\opencl_ep_probe.exe --list
$env:OPENCL_EP_RESIDENT = '1'
$env:OPENCL_EP_POOL_MB = '128'
$env:OPENCL_EP_TILE_K = '8'
$env:OPENCL_EP_TILE_POS = '32'
$env:OPENCL_EP_WIDE = '0'
$env:OPENCL_EP_SPLITK = '1'
$env:OPENCL_EP_PIPELINE = '0'
$env:OPENCL_EP_WINOGRAD = '0'
$env:OPENCL_EP_KERNEL_CACHE = '1'
$env:OPENCL_EP_GEMM_VEC = '1'
$env:OPENCL_EP_PINNED_HOST_BUFFERS = '0'
$env:OPENCL_EP_ASYNC_UPLOADS = '0'
$env:OPENCL_EP_CHECK_ONLY = '1'
.\tests\benchmark_assets.ps1 -Assets 'E:\Misa\models\assets' -Models best -Vendors 1002
Remove-Item Env:OPENCL_EP_CHECK_ONLY
$env:YOLO_LONG_BENCH = '1'
.\tests\benchmark_assets.ps1 -Assets 'E:\Misa\models\assets' -Models best -Vendors 1002
```

WIDE=0 restringe o tile de canais; não força GEMM em shapes inelegíveis. GEMM_VEC atua em Gemm/MatMul residente, não globalmente em todos os kernels. Comparar uma variável por vez com padrões: TILE_POS=64; WIDE=1; GEMM_VEC=0; GEMM=0; SPATIAL=0; POOL_MB=64/256; DECODE_ONCE=0 para Q/DQ. PROFILE=1 em processo separado. TRACE=1 e DUMP_SOURCE somente para diagnosticar (não usar na medição). Ver [integração](integration.md).

## 6. P2 — Validação e demonstração

- [ ] Compilar Windows Release, enumerar GPU e comprovar placement pelo ORT; usar runner GPU-only sem fallback em modelos suportados. Para pipeline híbrido declarar nós CPU/GPU, não anunciar GPU-only sem evidência.
- [ ] Executar micrografos (float4 e caudas, INT64, dimensões zero, offsets, alocações pequenas/grandes, dinâmica e erro legítimo), depois YOLO FP32, OCR horizontal/vertical FP32, Q/DQ e pipeline unificado. Testar frames sem detecção e com múltiplos crops, IDs e estados recorrentes. Comparar resultados CPU/GPU, shapes e tipos; usar tolerância publicada 1e-4 + 1e-4*abs(CPU) quando aplicável e top-1 OCR, BBOXs/IDs/texto para pipeline. Não relaxar para encobrir erro.
- [ ] Protocolo: 20 aquecimentos + 100 medições, p50/p95/média, FPS, cold start, pico de memória, bytes PCIe, kernels por inferência, tempo de GPU e tempo fim a fim. Registrar driver, clocks, temperaturas, modelo/hash, resolução e número de crops; usar CPU do mesmo host como referência. Rodar 1000 frames de estabilidade sem erro de driver nem crescimento não limitado de memória. Repetir em Linux/Rusticl se disponível; comparar sem assumir suporte/conformidade.
- [ ] Regressões nos vendors existentes (RTX, Iris, Apple, Broadcom/PoCL quando disponíveis), preservar caminho genérico. Aprovação do perfil automático só após estabilidade e equivalência; ganhos de performance devem ser medidos contra baseline na mesma GPU.

Metas de demonstração (não medidas): primeiro inferência correta, depois buscar ~1 FPS para YOLO 640x640 FP32 ou ~5 FPS para um YOLO nano 320x320, dependendo da complexidade. Pico de 696 GFLOPS e banda reportada de 14,4 GB/s sugerem gargalo de memória (48,3 FLOP/byte no cruzamento teórico). Para modelo de F GFLOPs, T_compute = 1000*F/(696*eficiência) ms; somar/considerar tráfego, dispatch e CPU. Sem FLOPs reais e medições, não tratar metas como previsão garantida. Benchmark documentado de RTX/Iris em [desempenho](yolo-performance.md) não é medição desta Radeon.

## 7. Ordem de entrega

P0: probe + identificação + limites + micrografos; P1: memória/índices e kernels/autotune; P2: benchmark diferencial e estabilidade, integração automática, demonstração pública. Cada etapa deve manter fallback genérico e registrar evidência. Nenhum item marcado como concluído apenas por esta documentação.
