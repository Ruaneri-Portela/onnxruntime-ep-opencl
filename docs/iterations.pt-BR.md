# Diário de otimização

[English](iterations.md) · [Português (Brasil)](iterations.pt-BR.md)

[Resultados atuais](yolo-performance.pt-BR.md) · [Gráfico](yolo-performance-history.svg)

Tempos em ms no formato RTX / Iris. Cada linha é uma rodada ou conjunto
identificado; diferenças entre processos podem incluir variação de clocks.

| YOLO FP32 | RTX / Iris | Observação |
|---|---:|---|
| Staging por callback | 815,26 / 1036,36 | Controle local; 376 uploads e 293 leituras no perfil anterior |
| Buffers residentes | 228,93 / 650,79 | 1 upload e 4 leituras; WebGPU 102,82 / 293,21 |
| Conv 3×3 com janela deslizante | 98,71 / 354,38 | Mesmos 278 kernels |
| Conv 1×1 linear de 8 canais | 129,00 / 345,08 | Experimento; WebGPU 76,55 / 318,08 |
| GEMM implícita | 113,59 / 281,01 | Memória local, tile 32 × 64 |
| GEMM só 1×1 | 143,39 / 338,32 | Variação de carga elevada |
| GEMM só 3×3 | 159,77 / 329,38 | Idem |
| GEMM ambas | 88,76 / 270,61 | Repetição |
| GEMM desligada | 95,52 / 355,14 | Controle |
| GEMM 64 × 64 | 80,59 / 243,27 | WebGPU 170,53 / 292,53; só 5 medições |
| Acessos vetoriais A1, A2 | 77,36 / 231,02; 79,05 / 237,92 | 20 por rodada; WebGPU 75,11 / 268,23 e 75,23 / 268,63 |
| Runner de modelos | 76,38 / 227,10 | Novo runner com entrada Misa |
| Bias após a soma | 75,57 / — | Diagnóstico NVIDIA |
| GEMM em entradas ímpares | 61,27 / 173,54 | Primeira bateria após ajuste |
| Cache de kernels | 65,76 / 181,46 | Continua experimental |
| Repetição após ajuste LSTM | 63,08 / 201,15 | LSTM não é usado pelo YOLO |
| Bateria de 20 A1, A2 | 67,01 / 185,07; 67,90 / 199,78 | WebGPU 81,24 / 320,02 e 95,70 / 324,93 |
| Release, antes do cache de pesos | 67,28 / 186,00 | 20 inferências |
| Release, após o cache | 66,73 / 186,55 | Controle FP32 |
| ABBA Release K=8 | 66,90 / 190,83; 99,33 / 200,10 | WebGPU 82,17 / 326,18 e 81,21 / 336,66 |
| K=8, 16, 32 | 74,05 / 185,56; 66,00 / 189,54; 64,77 / 242,84 | 5 inferências por teste |
| K=16, 8 | 62,55 / 199,73; 109,24 / 188,59 | K=32 regressivo na Iris |
| ABBA Release K=16 RTX e K=8 Iris | 91,57 / 191,28; 69,16 / 189,07 | Resultado curto, alta variância |
| Protocolo 20+100, K=8 | 74,05 / 171,30 | WebGPU 83,75 / 279,62; [comparação anterior](yolo-performance.pt-BR.md) |
| 16 linhas de canais | 52,64 / 164,79 | Padrão NVIDIA; 8 linhas na Intel; bateria completa |
| 128 posições × 256 lanes | ~126 / 191 | Pior que 64 posições; não adotado |
| Duplo buffer em memória local | ~55,5 / ~188 | Neutro dentro do ruído; `OPENCL_EP_PIPELINE=0` por padrão |
| Cargas float4 no Gemm/MatMul | ~41,6 / — | A/B 41,6 vs 43,75 ms; dentro do ruído, mantido |
| Winograd F(2×2,3×3) | razão 0,925 | 5 pares na RTX; ~8% mais lento, opt-in |
| K=4 | 69,47 / 207,57 | Mais barreiras que K=8; K=8 deu 59,71 / 196,37 |
| K=16/32 na RTX 5090 | 26,4 / 27,2 | K=8 deu 31,9 ms; não adotado pelo defeito de driver do K=16 |
| K=16 + duplo buffer na 3050 | 83,4 e falha | ~11% mais rápido, mas falhou na repetição; K=8 deu 93,9 |
| K=16, campanha de reprodução | ~115 inferências até falhar | `download failed: -5`, nvlddmkm 153, nó 194 = Conv 56 + SiLU [1,512,20,20] |
| K=16 com exceção para 512 canais em P≤400 | 3.450 inferências sem falha | Protocolo 20+100: +6,4% na RTX e -2,2% na Iris; não promovido |
| 32 posições × 64 lanes | 140,1 / 244,3 | Mais workgroups, mas pior: 96,0 / 201,2 com 64 posições |
| Split-K forçado (4) | 133,3 / 259,7 | Pior que sem split: 91,5 / 204,9 |
| Split-K automático na RTX 5090 | 15,6–18,6 | Sem split: 31,1; S=4 fixo: 23,4–24,4 |
| Split-K automático na 3050/Iris | 89,0 / 188,8 | Controle 92,5 / 197,2; ~4–5%, dentro do ruído |
| Alvo do split-K automático (16/64/256) | 101,6 / 101,9 / 109,1 | Controle 102,5 na RTX; sem ganho ajustável |
| Autotuner por camada | 103,2 / — | Controle 98,7 na RTX; ~5% pior, revertido |
| Janela deslizante para K≥4096 | 106,0 / 203,6 | Em estado lento deu 31% / 37%; no estado normal, isolado, -1,5% / 0% |
| Janela deslizante por poucos workgroups | -18,5% na RTX | Pior que o GEMM; opt-in e não adotado |
| Protocolo 20+100 pareado, auto | 98,7 / 191,6 | Controle 100,7 / 201,6; ~2% e ~5%, não promovido |
| 32 linhas de canal | 88,1 / 1036,9 | Spill de registradores; 16 linhas deu 64,5 / 224,1 |
| Gemm/MatMul dinâmicos (JIT) | 49,4 / 99,6 | Controle 52,2 / 98,9 no OCR; dentro do ruído |
| Conv dinâmico (JIT) | 60,2 / 95,9 | Controle 61,4 / 95,0 no OCR; dentro do ruído |
| Cadeias elementwise | 43,85 / 84,87 | Controle 37,21 / 87,82; opt-in |

| Instrumentação de host | 63,0 ms de program_for | Inclui a compilação única da 1ª inferência; em regime é pequeno |

A RTX 3050 operou a 1740 MHz (máximo 2100) e 16–22 W sob carga, com
59–64 °C. A variação entre processos chegou a dezenas de por cento em OCR e
YOLO, então comparações A/B na mesma rodada são mais confiáveis que números
absolutos de execuções distantes.
| K=16 com 16 linhas | 49,57 / — | ~8% melhor, mas o K=16 já falhou numa rodada longa |
| Protocolo 20+100 final | 58,80 / 190,89 | WebGPU 88,59 / 305,39; [guia](guide.pt-BR.md) |

### Modelo unificado no TraceCapture

| Etapa | RTX / Iris | Observação |
|---|---:|---|
| OpenCL, 100 frames | 176,24 / 241,50 | p50 143,11 / 239,16; 889 nós no EP |
| CPU, 100 frames | 338,42 | p50 312,67; mesma referência para as duas GPUs |
| Detecções | 613 / 613 / 613 | OpenCL RTX, OpenCL Iris e CPU coincidem |

Para aceitar o grafo unificado, o runtime passou a alocar um buffer mínimo
para tensores vazios (estado inicial `T=0`), a preparar tensores de host nas
fronteiras (Transpose, elementwise e operações residentes), a ignorar
despachos com work size zero e a corrigir a rejeição de buffers vazios nas
transferências. O plugin também passou a linkar `libstdc++`, `libgcc` e
`libwinpthread` estaticamente, pois o `LoadLibraryExW` da aplicação não
procura o runtime MinGW no `PATH`.

### OCR e INT8

O diagnóstico expôs intermediários em cópias temporárias dos modelos. Uma
diferença de arredondamento em AveragePool mudava a quantização posterior.
Foram ajustadas a ordem das somas em colunas, acumulações em blocos,
aplicação do bias e divisão com correção de resíduo por FMA.
Os benchmarks com erro numérico não contam como ganho.

| Etapa | Vertical FP32 | Vertical INT8 | YOLO INT8 |
|---|---:|---:|---:|
| Antes da correção final Intel | 40,81 / 79,28 | 46,97 / 91,90 | 121,29 / falhou |
| Q/DQ e cache | 54,32 / 81,46 | 55,99 / 86,80 | 167,80 / 329,44 |
| Projeções LSTM paralelas | 37,38 / 78,91 | 42,96 / 75,64 | 137,06 / 318,79 |
| Sem duplicação de DQ, 20 medições | 36,89 / 67,69 | 46,05 / 81,13 | 135,95 / 316,68 |
| Release sem cache de pesos | 37,90 / 71,93 | 41,27 / 91,56 | 190,47 / 328,57 |
| Release com cache de pesos | 36,23 / 67,39 | 37,28 / 67,27 | 114,33 / 360,43 |

No horizontal, o Release mediu 36,10 / 67,02 em FP32 e 38,54 / 77,49
em INT8 antes do cache. Depois: 40,51 / 68,30 e 37,42 / 70,55.
O cache remove 284 despachos no YOLO INT8 e 72 em cada OCR INT8. Na Iris,
o tempo do YOLO INT8 aumentou nessa comparação; não se pode inferir ganho
de latência apenas pela redução de comandos. Para repetir com menor consumo
de memória: `OPENCL_EP_DECODE_ONCE=0` e `benchmark_assets.ps1 -OnlyInt8`.

O número de kernels caiu de 1.780 para 1.382 no YOLO quantizado. O perfil
OCR passou de 839 para 841 kernels FP32 com duas preparações LSTM e de
1.020 para 990 no INT8 após remover a duplicação de DQ. O número de comandos
por si só não determina a latência.

### Falha do tile K=16 na NVIDIA

Com K=16 na RTX, a leitura falhou após 300 inferências aquecidas
(`OpenCL resident download failed: -5`). O log do Windows registrou
`Graphics SM Warp Exception ... Illegal Instruction Encoding` no
`nvlddmkm`. O tile foi revertido para K=8 e o protocolo de 800 inferências
passou. [Saída incompleta](guide-k16-incomplete.txt) preservada; causa não
isolada entre tile, driver e carga.

### Winograd

Análise em [winograd.md](winograd.pt-BR.md): a razão FMA/leitura local do F(2,3)
simples fica abaixo do GEMM atual, e a transformada dos pesos adicionaria
memória de dispositivo. Fica registrado como projeto separado.

### Arquivo anterior ao modo residente

- [Primeiro plugin](archive/first-plugin.md)
- [Relatório histórico de operadores, testes e staging](archive/host-staging.md)
- [Gráfico das primeiras iterações](archive/yolo-performance-history.svg)
