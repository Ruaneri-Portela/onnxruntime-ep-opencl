# Bateria GPU-only: YOLO e OCR

[English](yolo-performance.md) · [Português (Brasil)](yolo-performance.pt-BR.md)

[Início](../README.pt-BR.md) · [Modelos](models.pt-BR.md) · [Integração](integration.pt-BR.md) · [Histórico](iterations.pt-BR.md)

## Resultados de 14/12/2026

Windows x64, ORT pré-compilado 1.32.0, RTX 3050 Laptop e Iris Xe. Build
Ninja/MinGW Release. Uma sessão por GPU, sem profiling nas medições de
latência. As 12 combinações passaram no teste diferencial, inclusive na
última inferência medida. A tabela mostra a bateria de 20 medições com o
cache de pesos, K=8 e 16 linhas de canais na NVIDIA (8 na Intel).
O protocolo de 100 medições do guia aparece na seção seguinte.

| Modelo | RTX média (ms) | Iris média (ms) |
|---|---:|---:|
| YOLO FP32 | 52,64 | 164,79 |
| YOLO INT8 v3 | 96,43 | 267,31 |
| Vertical FP32 | 26,34 | 63,68 |
| Vertical INT8 v2 | 27,67 | 65,02 |
| Horizontal FP32 | 27,43 | 64,66 |
| Horizontal INT8 v2 | 27,43 | 64,96 |

## Comparação com WebGPU 0.6.0

`best.onnx` FP32, protocolo do [guia](guide.pt-BR.md): 20 aquecimentos e 100
medições por processo, em ordem OpenCL / WebGPU / WebGPU / OpenCL.

| GPU | OpenCL A1 / A2 (média) | WebGPU B1 / B2 (média) | p50 OpenCL / WebGPU | Redução da média |
|---|---:|---:|---:|---:|
| RTX | 57,43 / 60,18 | 87,11 / 90,07 | 58,55 / 86,10 | 33,63% |
| Iris | 188,07 / 193,70 | 312,09 / 298,68 | 190,42 / 300,35 | 37,49% |

Redução = `100 × (1 − média OpenCL / média WebGPU)`. As 200 amostras por
backend e GPU estão em `docs/guide-abba.txt`; o gráfico, em
`docs/guide-abba.svg`. A razão WebGPU/OpenCL é 1,51× na RTX e 1,60× na Iris,
portanto a meta aspiracional de 1,2× foi atingida nas duas GPUs. A rodada
anterior tinha 74,05 / 171,30 na mesma ordem, com variação entre processos.

O WebGPU não criou sessões OCR sem fallback CPU. Em YOLO INT8, executou mas
não passou a comparação numérica. Esses casos não fornecem baseline válida
de velocidade.

![Evolução de latência e bateria por modelo](yolo-performance-history.svg)

## Pipeline unificado no TraceCapture

Em 14/12/2026 o `TraceCapture.exe` do CaptureAPI rodou o modelo unificado
`container_ocr_tracker_if.onnx` (opset 18; 1.488 nós no grafo principal e dois
subgrafos `If` de 1.162 nós), com `video2.mkv`, seek de 475 s, 100 frames
medidos após 5 de aquecimento e `MISA_UNIFIED_IMAGE_HW=1440x2560`.

| Provider | GPU | Média (ms) | p50 (ms) | p95 (ms) | Detecções |
|---|---|---:|---:|---:|---:|
| OpenCL | RTX 3050 | 176,24 | 143,11 | 291,90 | 613 |
| OpenCL | Iris Xe | 241,50 | 239,16 | 260,81 | 613 |
| CPU | — | 338,42 | 312,67 | 516,76 | 613 |

O ganho médio foi 1,92× na RTX e 1,40× na Iris; no p50, 2,19× e 1,31×.
As 613 detecções coincidem nas três execuções, o que valida o resultado
fim a fim do pipeline, embora o runner não compare tensores intermediários.
O EP cobre o grafo principal (889 nós reivindicados) com 1 upload e
transferências de fronteira por nó de host. Os subgrafos `If` de OCR têm
formas dinâmicas (`N`/`T`) e permanecem na CPU. A criação da sessão levou
2,5–2,9 s com o cache de shaders do driver aquecido.

## Outros hosts (14/12/2026)

Mesmo modelo `best.onnx`, FP32, 20 execuções aquecidas ou uma rodada do runner.

| Host | Dispositivo | OpenCL | CPU | WebGPU |
|---|---|---:|---:|---:|
| Windows (Asus-De-Nero) | RTX 3050 | 52,6–58,8 ms | ~295–313 ms | 84–89 ms |
| Windows | Iris Xe | 165–190 ms | — | 280–305 ms |
| mercotainer | RTX 5090 | 15,6–18,6 ms | 241–266 ms | 29,1 ms |
| mercotainer | AMD Radeon iGPU (rusticl) | 721,6 ms | 241–266 ms | 611,1 ms |
| jetsonorinnano | Orin (PoCL CUDA) | 182,6 ms | 924,9 ms | — |
| WSL Ubuntu | RTX 3050 (PoCL CUDA) | 119,9 ms | 421 ms | — |
| WSL Ubuntu | PoCL CPU (i7-12700H) | 4.163 ms | 421 ms | — |

No mercotainer, o protocolo 20+100 confirmou o split-K automático: OpenCL
p50 16,55/16,85 ms contra WebGPU 25,73/25,54 ms (1,55×). Todos os casos com
número passaram na comparação diferencial contra a CPU do host. O WebGPU do mercotainer usa o adaptador NVIDIA via Vulkan, e na iGPU AMD
foi medido no adaptador 1 (611,1 ms). Os subgrafos `If` do OCR continuam na CPU em todos os hosts,
pelas formas dinâmicas.

## Reprodução

Execute na raiz do projeto após o [build e preparo da entrada](../README.pt-BR.md).
Os scripts esperam o SDK e o pacote WebGPU em `$HOME\Downloads`. Use
`-Downloads` ou `-Build` para apontar a outros diretórios.

```powershell
$env:YOLO_LONG_BENCH = '1'
.\tests\benchmark_assets.ps1 -Int8
.\tests\benchmark_assets.ps1 -Models best
.\tests\benchmark_assets.ps1 -Models best -WebGPU
.\tests\benchmark_assets.ps1 -Models best -WebGPU
.\tests\benchmark_assets.ps1 -Models best
Remove-Item Env:YOLO_LONG_BENCH

# Perfil separado, com verificação de transferências de fronteira.
$env:OPENCL_EP_PROFILE = '1'
.\tests\benchmark_assets.ps1 -Int8
Remove-Item Env:OPENCL_EP_PROFILE

# Verificação rápida sem benchmark.
$env:OPENCL_EP_CHECK_ONLY = '1'
.\tests\benchmark_assets.ps1 -Int8
Remove-Item Env:OPENCL_EP_CHECK_ONLY

# Controle legado e caminho residente, apenas YOLO FP32.
.\tests\benchmark_resident.ps1 -Modes host,resident,webgpu
```

## Como interpretar

- Uma execução diferencial precede dois aquecimentos e 5 ou 20 medições.
  O intervalo medido cobre `Session::Run` com entrada e saídas em host.
  Não inclui preparação de imagem, criação da sessão ou decodificação.
  Percentis usam o método de posto mais próximo. Os testes usam processos
  separados, sem controle de clocks, temperatura ou carga externa.
- `gpu_baseline_smoke` usa uma referência ORT CPU de uma thread, com o mesmo
  nível de otimização do grafo. Exige tipos, formas e valores finitos, com
  `|GPU − CPU| ≤ 1e-4 + 1e-4 × |CPU|`. O pior erro absoluto OCR foi
  `3,14713e-05`; o top-1 coincidiu nas 26 posições de todos os casos.
- O runner para com erro agregado se algum modelo falhar. Uma linha
  `MISMATCH` pode ter tempo diagnóstico; não conta como aprovação.
- O perfil mede comandos OpenCL e o ORT impede fallback de nós executáveis.
  Nenhuma dessas métricas mede ocupação das unidades de execução. A bateria
  não mede precisão de detecção ou taxa de reconhecimento em dados rotulados.
