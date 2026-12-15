# Bateria GPU-only: YOLO e OCR

[English version](yolo-performance.en.md)

[Início](../README.md) · [Modelos](models.md) · [Integração](integration.md) · [Histórico](iterations.md)

## Resultados de 14/12/2026

Windows x64, ORT pré-compilado 1.32.0, RTX 3050 Laptop e Iris Xe. Build
Ninja/MinGW Release. Uma sessão por GPU, sem profiling nas medições de
latência. As 12 combinações passaram no teste diferencial, inclusive na
última inferência medida. A tabela mostra a bateria de 20 medições com o
cache de pesos e K=8, o padrão atual. O protocolo de 100 medições do guia
aparece na seção seguinte.

| Modelo | RTX média / p95 (ms) | Iris média / p95 (ms) |
|---|---:|---:|
| YOLO FP32 | 66,73 / 75,86 | 186,55 / 193,31 |
| YOLO INT8 v3 | 114,33 / 118,45 | 360,43 / 385,87 |
| Vertical FP32 | 36,23 / 40,44 | 67,39 / 70,49 |
| Vertical INT8 v2 | 37,28 / 42,72 | 67,27 / 68,60 |
| Horizontal FP32 | 40,51 / 46,88 | 68,30 / 69,49 |
| Horizontal INT8 v2 | 37,42 / 40,59 | 70,55 / 74,13 |

## Comparação com WebGPU 0.6.0

`best.onnx` FP32, protocolo do [guia](guide.md): 20 aquecimentos e 100
medições por processo, em ordem OpenCL / WebGPU / WebGPU / OpenCL.

| GPU | OpenCL A1 / A2 (média) | WebGPU B1 / B2 (média) | p50 OpenCL / WebGPU | Redução da média |
|---|---:|---:|---:|---:|
| RTX | 74,00 / 74,11 | 85,26 / 82,24 | 73,91 / 82,86 | 11,58% |
| Iris | 168,63 / 173,96 | 282,27 / 276,97 | 170,31 / 276,05 | 38,74% |

Redução = `100 × (1 − média OpenCL / média WebGPU)`. As 200 amostras por
backend e GPU estão em `docs/guide-abba.txt`; o gráfico, em
`docs/guide-abba.svg`. A meta de 1,2× foi atingida na Iris (1,63×) e não na
RTX (1,13×). Na rodada curta anterior a RTX chegou a 13,69% de redução.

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

## Reprodução

Execute na raiz do projeto após o [build e preparo da entrada](../README.md).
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
