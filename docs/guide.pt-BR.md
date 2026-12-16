# Verificação do guia de implementação

[English](guide.md) · [Português (Brasil)](guide.pt-BR.md)

Referência: `README-ONNXRuntime-OpenCL-EP.md` em Downloads, seções 1–13.
Escopo executado: Windows x64, OpenCL C 1.2, GPU física por sessão, ORT
pré-compilado 1.32.0. O projeto usa a API pública de plugins; o runtime
OpenCL é uma biblioteca independente do ORT. O CMake confere `VERSION_NUMBER`.
`cmake --install build --prefix build/stage` instala a DLL e o probe em `bin`.

## Checklist por marco

Uma caixa marcada indica uma verificação específica neste ambiente.

| Marco | Verificado | Pendente do plano completo |
|---|---|---|
| M0 | ☑ Probe e Add FP32 em Intel e NVIDIA | Inventário completo JSON, map/unmap e spike Pi/CLBlast |
| M1 | ☑ Factory pública, callbacks compilados, [histórico misto](archive/host-staging.md) e execução estrita | Revalidar ciclo de desregistro e ausência de ICD no build atual |
| M2 | ☑ Conv, GEMM, alocador residente e transferências de fronteira | Stress de memória, I/O Binding e inter-EP |
| M3 | ☑ Fusões e cache de pesos constantes | Planejamento geral de layout, custo e lifetime do DAG |
| M4 | ☑ YOLO real em Windows nas duas GPUs | Raspberry Pi 4/5 com Rusticl e validação de detecções pós-NMS |
| M5 | ☑ [OCR com batch 1](models.pt-BR.md), logits e top-1 | Sequência dinâmica, texto/BIC e imagens rotuladas |
| M6 | ☑ Perfil de comandos e testes manuais de tiles | Autotuning, custo por partição, cache binário persistente e contadores de ocupação |
| M7 | ☑ Build Release e instalação local | CI Linux/ARM, sanitizers, wheel e testes de portabilidade |

O protocolo 20+100 confirmou a meta de 1,2× nas duas GPUs.
O defeito do driver com K=16 está documentado abaixo como limitação aberta.

## Evidência de dispositivo e cobertura

`opencl_ep_probe --list` encontrou as duas GPUs `type=0x4`. Drivers Windows:
RTX 3050 Laptop `32.0.16.2147` (16 CUs), Iris Xe `32.0.101.7095` (96 CUs).
Ambas informaram OpenCL 3.0 e OpenCL C 1.2. A factory rejeita `count != 1`
em `OpenClFactory::create_ep`. O runner escolhe o dispositivo por fabricante,
passa uma única entrada para `AppendExecutionProvider_V2` e define
`session.disable_cpu_ep_fallback=1`. A sessão CPU serve apenas de referência.

Inventário de `best.onnx` (domínio padrão, opset 18): Conv 161, Sigmoid 139,
Mul 139, Concat 40, Add 34, Split 15, MaxPool 8, AveragePool 5, Reshape 5,
Resize 2, Sub 2, Transpose 1, Softmax 1, Unsqueeze 1 e Div 1. Total:
554 nós de 15 tipos. A [matriz](models.pt-BR.md) distingue nós originais de
kernels após fusão. SHA-256 de `yolo_render_input.f32`:
`B3759A14AC92B69CAD8EF38042E51626950240AAEE5E484ACBC7D32DA73F0BD2`.

## Protocolo da seção 12

Na raiz do projeto, com o [tensor preparado](../README.pt-BR.md), em PowerShell
sem overrides de otimização ou modo `CHECK_ONLY`:

```powershell
$env:OPENCL_EP_GUIDE_BENCH = '1'
Remove-Item Env:OPENCL_EP_PROFILE -ErrorAction SilentlyContinue
& {
  foreach ($wg in $false,$true,$true,$false) {
    .\tests\benchmark_assets.ps1 -Models best -WebGPU:$wg
  }
} | Set-Content -Encoding UTF8 docs/guide-abba.txt
Remove-Item Env:OPENCL_EP_GUIDE_BENCH
python tests/report_guide.py docs/guide-abba.txt
```

Cada processo mede criação de sessão e primeiro `Run` separadamente. Após
a verificação diferencial, faz 20 aquecimentos e 100 medições. A última
inferência é reconferida fora do cronômetro. O relatório exige quatro saídas
dentro da tolerância, valida o resultado final e calcula percentis por posto
mais próximo. As duas rodadas por backend são combinadas pelas 200 amostras,
não pela média dos percentis. `runs_per_s` é o inverso da latência média em
segundos, sem paralelismo. Não há controle de temperatura ou clocks. O teste
mede `Run`, sem pré/pós-processamento ou limpeza do cache do driver.

## Resultado registrado

`docs/guide-abba.txt` contém a saída bruta e `docs/guide-abba.svg` o gráfico
gerado. Ordem A1 OpenCL / B1 WebGPU / B2 WebGPU / A2 OpenCL, 100 medições por
GPU e bloco. As oito execuções passaram nas quatro saídas.

| GPU | Backend | p50 | p95 | p99 | Média | Inferências/s |
|---|---|---:|---:|---:|---:|---:|
| RTX 3050 | OpenCL | 58,55 | 63,25 | 66,13 | 58,80 | 17,01 |
| RTX 3050 | WebGPU | 86,10 | 107,03 | 118,39 | 88,59 | 11,29 |
| Iris Xe | OpenCL | 190,42 | 200,53 | 202,66 | 190,89 | 5,24 |
| Iris Xe | WebGPU | 300,35 | 333,45 | 343,39 | 305,39 | 3,27 |

Latência reduzida em 33,63% na RTX e 37,49% na Iris; a razão WebGPU/OpenCL
é 1,51× e 1,60×. Isso supera a meta aspiracional de 1,2× nas duas GPUs.
Criação de sessão foi 421–751 ms no OpenCL e 1,00–1,46 s no WebGPU, sem
controle de cache de shaders do driver. O primeiro `Run` foi 320–1.025 ms
no OpenCL, já incluindo compilação de kernels.

### Incidente durante o protocolo

Uma rodada anterior usou `OPENCL_EP_TILE_K=16` na NVIDIA e falhou na leitura
da RTX após 300 inferências: `OpenCL resident download failed: -5`, com
`Graphics SM Warp Exception ... Illegal Instruction Encoding` no log do
driver. O arquivo `docs/guide-k16-incomplete.txt` preserva a saída. Não se
sabe se a causa é o tile, o driver ou a carga acumulada. O padrão voltou a
K=8, que completou 800 inferências aquecidas no protocolo acima. K=16 fica
experimental até haver reprodução isolada.
