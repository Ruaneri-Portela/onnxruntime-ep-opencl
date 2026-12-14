# Histórico: staging por operador e primeiros testes residentes

> Registro cronológico anterior à integração completa. As limitações e os
> resultados abaixo descrevem versões antigas. Consulte a [bateria atual](../yolo-performance.md).

## Modelo encontrado

Não há modelo ONNX no diretório do projeto. O modelo disponível está em
`C:\Users\Nero\Downloads\misa-captureapi-0.2.0-Windows-AMD64\assets\best.onnx`
(102,834,279 bytes). A inspeção do protobuf ONNX encontrou opset padrão **18**,
554 nós e:

| Operador | Nós |
|---|---:|
| Conv | 161 |
| Mul | 139 |
| Sigmoid | 139 |
| Concat | 40 |
| Add | 34 |
| Split | 15 |
| MaxPool | 8 |
| Reshape | 5 |
| AveragePool | 5 |
| Resize | 2 |
| Sub | 2 |
| Div | 1 |
| Softmax | 1 |
| Transpose | 1 |
| Unsqueeze | 1 |

Este inventário define a cobertura necessária para esse grafo opset 18; não é
uma alegação de suporte semântico ou de execução pelo provider.

## Smoke test ORT Add

Foram gerados modelos ONNX mínimos (opset 18, FP32, shape `[16]`) para verificar
o ciclo completo do plugin. Com o pacote pré-compilado `onnxruntime-win-x64-1.32.0`,
o smoke registrou dois dispositivos do EP e executou o callback OpenCL uma vez
por GPU para Add, Sub, Mul, Div, Sigmoid, Concat e MaxPool:

```text
ORT_HARDWARE type=1 vendor_id=0x10de vendor="NVIDIA" id=9634
ORT_HARDWARE type=1 vendor_id=0x8086 vendor="Intel Corporation" id=18086
PASS ORT Add vendor_id=0x10de OpenCL_EP_compute_calls=1
PASS ORT Add vendor_id=0x8086 OpenCL_EP_compute_calls=1
PASS registered OpenCL EP devices=2
smoke_exit=0
```

O smoke compara os resultados com os valores esperados e consulta um
contador por operador exportado pelo plugin para rejeitar sucesso por fallback CPU.
O runtime atual cria contexto/programa/buffers por chamada e copia os dados;
este smoke valida correção e placement, não desempenho.

| Operador | NVIDIA RTX 3050 | Intel Iris Xe |
|---|---|---|
| Add | PASS | PASS |
| Sub | PASS | PASS |
| Mul | PASS | PASS |
| Div | PASS | PASS |
| Sigmoid | PASS | PASS |
| Concat | PASS | PASS |
| MaxPool | PASS | PASS |

É validação isolada, não cobertura completa das semânticas ONNX: somente FP32
com formas estáticas idênticas é aceito para elementwise; broadcasting ainda
não está implementado. Concat foi testado com duas entradas 2D, eixo 1 e shapes
`[2,2] + [2,1] -> [2,3]`.
MaxPool validou shape `[1,1,4,4] -> [1,1,2,2]`, kernel/stride `[2,2]`,
sem padding.
O stress encontrou a causa provável dos crashes anteriores: as structs C de
callback (`OrtEpFactory`, `OrtNodeComputeInfo` e `OrtAllocator`) eram derivadas
sem valor-inicialização da struct-base, deixando callbacks/campos reservados
indeterminados. Elas agora são inicializadas com `{}` antes de preencher os
campos usados. Após a correção, o smoke Add completou 20/20 processos, cada um
executando NVIDIA e Intel. Isso é evidência do conserto do crash observado, mas
não substitui stress mais longo com múltiplas sessões e operadores.

## Primeira inferência do YOLO real

Os resultados desta seção são anteriores à fusão SiLU e ficam preservados como
histórico.

O modelo `assets/best.onnx` foi carregado em sessões ORT selecionando
separadamente RTX 3050 e Iris Xe. A inferência usou entrada FP32 toda zero,
gerada a partir do shape fixo reportado pelo próprio modelo. Para cada GPU, os
quatro outputs foram comparados com uma segunda sessão ORT CPU; shapes e dtype
devem coincidir e cada elemento deve respeitar `1e-4 + 1e-4*abs(cpu)`.
Os contadores do plugin confirmaram execução efetiva de sete tipos de nós por
dispositivo:

```text
PASS ORT model session creation vendor_id=0x10de OpenCL_Concat_partitions=40
PASS ORT MaxPool partitions vendor_id=0x10de count=8
YOLO compiled Add=34
YOLO compiled Sub=2
YOLO compiled Mul=138
YOLO compiled Div=0
YOLO compiled Sigmoid=139
YOLO compiled Concat=40
YOLO compiled MaxPool=8
PASS YOLO synthetic-zero inference vendor_id=0x10de outputs=4 OpenCL_Concat_compute_calls=40 OpenCL_MaxPool_compute_calls=8
PASS ORT model session creation vendor_id=0x8086 OpenCL_Concat_partitions=40
PASS ORT MaxPool partitions vendor_id=0x8086 count=8
YOLO compiled Add=34
YOLO compiled Sub=2
YOLO compiled Mul=138
YOLO compiled Div=0
YOLO compiled Sigmoid=139
YOLO compiled Concat=40
YOLO compiled MaxPool=8
PASS YOLO synthetic-zero inference vendor_id=0x8086 outputs=4 OpenCL_Concat_compute_calls=40 OpenCL_MaxPool_compute_calls=8
PASS registered OpenCL EP devices=2
yolo_inference_exit=0
```

Reprodução (é uma execução diferencial, não benchmark):

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\onnxruntime-ep-opencl\build\ep_registration_smoke.exe `
  C:\Users\Nero\Downloads\onnxruntime-win-x64-1.32.0\lib\onnxruntime.dll `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\libonnxruntime_providers_opencl.dll `
  C:\Users\Nero\Downloads\misa-captureapi-0.2.0-Windows-AMD64\assets\best.onnx YoloRun
```

Isso valida somente o caso sintético de zeros e o caminho misto EP/CPU. O ORT
emitiu o aviso esperado de que nós não suportados ficaram em outros EPs/CPU;
não significa cobertura OpenCL completa. Ainda faltam inputs reais e
pré/pós-processamento, validar saídas YOLO semânticas e medir latência contra
baselines GPU.

O caminho de execução criava `cl_context`, fila, `cl_program`/build e `cl_mem`
em cada callback, além de transferir entradas e sincronizar/readback por nó.
A pesquisa da API oficial de plugin ORT confirma que `CreateState` pode manter
estado por nó/sessão; práticas OpenCL favorecem contextos/programas persistentes
e reutilização de alocações. Foi adicionado cache por dispositivo de
contexto/fila/programas e pool de buffers limitado a 256 MiB (com serialização
do queue compartilhado).

A medição abaixo usa entrada zero, uma execução fria e média aquecida após duas
execuções de warmup (5 runs medidos). O baseline CPU e a sessão OpenCL são do
mesmo processo; a sessão OpenCL continua mista e copia/sincroniza por nó:

| Dispositivo selecionado | ORT CPU (ms) | OpenCL EP misto (ms) | Comparação |
|---|---:|---:|---:|
| RTX 3050, fria | 281.419 | 1611.15 | misto ~5,7× mais lento |
| Iris Xe, fria | 317.977 | 1621.01 | misto ~5,1× mais lento |
| RTX 3050, média aquecida | 509.643 | 1232.9 | misto ~2,4× mais lento |
| Iris Xe, média aquecida | 394.159 | 924.538 | misto ~2,3× mais lento |

As caches reduziram o tempo frio medido anteriormente (NVIDIA 45,0 s -> 1,61 s;
Intel 9,34 s -> 1,62 s), mas a meta de superar CPU ainda não foi alcançada.
Os números usam entrada sintética zero, não imagem real, não execução integral
na GPU e não comparação com baseline CUDA/DirectML/OpenVINO. A próxima
otimização necessária é manter intermediários residentes e fundir subgrafos,
eliminando readback/upload entre callbacks; a representação de memória e suas
transferências ainda precisam ser projetadas e validadas pelas APIs públicas.

## Fusão SiLU

Foi integrada fusão do padrão `Sigmoid(x)` seguido por `Mul(x, sigmoid(x))`.
O EP exige que a saída de Sigmoid tenha exatamente um consumidor (o Mul), tipos
FP32 e formas estáticas iguais. A partição substitui ambos os nós por um kernel
SiLU e, assim, elimina uma execução OpenCL, leitura de resultado intermediário e
posterior upload. O smoke ONNX de dois nós passou numericamente nas duas GPUs:

```text
PASS ORT SiLU vendor_id=0x10de OpenCL_EP_compute_calls=1
PASS ORT SiLU vendor_id=0x8086 OpenCL_EP_compute_calls=1
```

No modelo `best.onnx`, o EP fundiu e executou 138 desses padrões em cada GPU:

```text
YOLO compiled Mul=0
YOLO compiled Sigmoid=1
YOLO compiled SiLU=138
PASS YOLO synthetic-zero inference vendor_id=0x10de outputs=4 ... OpenCL_SiLU_compute_calls=138
PASS YOLO synthetic-zero inference vendor_id=0x8086 outputs=4 ... OpenCL_SiLU_compute_calls=138
```

Os quatro outputs continuaram passando a comparação com ORT CPU. Nessa
execução, média aquecida (5 runs após 2 warmups) foi RTX 3050: CPU 676,157 ms,
EP misto 851,138 ms; Iris Xe: CPU 667,536 ms, EP misto 1383,17 ms. A medição é
sintética e variável, não estabelece ganho e segue sendo mais lenta que CPU.
Não existe ainda validação com imagem real, execução de todos os nós na GPU ou
comparação com baseline GPU.

## AveragePool 2D

Foi acrescentado AveragePool FP32 para rank-4 NCHW estático e kernel/strides
2D, `auto_pad=NOTSET`, `ceil_mode=0` e pads explícitos não negativos. O divisor
respeita `count_include_pad`; dilatação não é aplicável a AveragePool. O smoke
sem padding confirmou a média dos quatro resultados em ambos os dispositivos:

```text
PASS ORT AveragePool vendor_id=0x10de OpenCL_EP_compute_calls=1
PASS ORT AveragePool vendor_id=0x8086 OpenCL_EP_compute_calls=1
```

No YOLO, os cinco AveragePool foram compilados e executados no EP em ambas as
GPUs. A entrada continuou sendo zeros sintéticos; os quatro outputs passaram a
comparação contra ORT CPU:

```text
YOLO compiled AveragePool=5
... vendor_id=0x10de ... OpenCL_AveragePool_compute_calls=5
... vendor_id=0x8086 ... OpenCL_AveragePool_compute_calls=5
```

Nesta execução, a média de 5 runs aquecidos (após 2 warmups) foi CPU 535,024 ms
vs EP misto 803,216 ms (RTX 3050), e CPU 370,785 ms vs EP misto 642,09 ms
(Iris Xe). Variância é alta e o caminho misto ainda perde para CPU. Isto não
é benchmark conclusivo, não usa imagem real e não é baseline GPU.

## Conv 2D

Foi acrescentado Conv FP32 direto em OpenCL: entrada NCHW, pesos OIHW, saída
NCHW, dimensões estáticas, bias opcional, `group`, strides, dilations e pads
explícitos com `auto_pad=NOTSET`. Pesos/bias passam por cache de buffers de
constantes limitado a 256 MiB por dispositivo; kernels somam os produtos via
FMA. Não há atualmente suporte a `auto_pad`, FP16/quantizados ou GEMM otimizada.

O smoke usa entrada 3×3 e filtro 2×2 com resultado esperado `[12,16,24,28]`:

```text
PASS ORT Conv vendor_id=0x10de OpenCL_EP_compute_calls=1
PASS ORT Conv vendor_id=0x8086 OpenCL_EP_compute_calls=1
```

No YOLO foram compilados e confirmados pelo contador de callback todos os 161
Conv em cada dispositivo. O kernel foi então alterado para processar quatro
posições X consecutivas por work-item usando acumuladores `float4`/FMA e
`vload4` somente quando a janela está dentro dos limites e o offset do input é
alinhado a quatro floats; as demais posições usam o caminho escalar. O smoke
Conv e os quatro outputs YOLO continuaram passando
contra ORT CPU. A última execução medida foi:

| GPU | ORT CPU aquecido (ms) | OpenCL misto aquecido (ms) | Relação |
|---|---:|---:|---:|
| RTX 3050 | 393,446 | 1162,81 | 2,95× mais lento |
| Iris Xe | 369,678 | 1650,13 | 4,46× mais lento |

São médias de 5 runs após 2 warmups, com input zero; não são baseline GPU nem
latência com imagem real. Em comparação não controlada com a rodada anterior,
os tempos mistos caíram, mas a variância impede atribuir esse delta somente à
vetorização. O objetivo de superar CPU segue não atingido. O kernel ainda
transfere/sincroniza cada tensor por operador; a próxima etapa precisa eliminar
esse round-trip e comparar uma estratégia GEMM OpenCL com o kernel direto,
usando benchmark pareado e repetível.

Foi corrigido também o caminho de pesos/bias que excede o limite do cache de
constantes: buffers transitórios agora são criados com cópia dos dados de host
e liberados, sem voltar ao pool genérico de buffers graváveis. O caminho comum
do YOLO usa o cache persistente; o caso acima do limite não foi exercitado por
um modelo de teste nesta rodada.

## Fusão Conv + SiLU e teste mais recente

Foi adicionada a fusão dos nós `Conv -> Sigmoid -> Mul` quando a saída Conv
alimenta exatamente esse padrão e as formas/tipos satisfazem as restrições
descritas. Um único kernel executa a convolução `float4` e aplica SiLU antes de
escrever o resultado, removendo um callback e o tensor intermediário. Smoke:

```text
PASS ORT ConvSiLU vendor_id=0x10de OpenCL_EP_compute_calls=1
PASS ORT ConvSiLU vendor_id=0x8086 OpenCL_EP_compute_calls=1
```

No YOLO, em cada GPU foram compiladas 122 partições Conv+SiLU, 39 Conv sem
fusão, 16 SiLU sem Conv e 5 AveragePool, além de Add/Sub/Concat/MaxPool. Isso
cobre 527 dos 554 nós originais antes da inclusão de broadcasting; os demais
ainda ficavam fora do EP. O contador
confirmou execução e os quatro outputs passaram comparação com ORT CPU no input
zero.

Média aquecida (2 warmups, 5 runs) desta rodada:

| GPU | ORT CPU (ms) | OpenCL EP misto (ms) | Relação |
|---|---:|---:|---:|
| RTX 3050 | 366,234 | 1051,3 | 2,87× mais lento |
| Iris Xe | 363,781 | 1928,21 | 5,30× mais lento |

A fusão reduz callbacks/intermediários, mas ainda não supera CPU. O teste segue
sintético e misto; não comprova inferência integral GPU, imagem real ou vantagem
frente a outro baseline GPU.

## Broadcasting multidirecional elementwise

Add/Sub/Mul/Div agora aceitam broadcasting estático multidirecional em FP32
(incluindo tensores de ranks diferentes e escalar), calculando offsets de
entrada no kernel por coordenadas da saída. O smoke Div com `[2,1] / [1,3] ->
[2,3]` passou em ambos os dispositivos:

```text
PASS ORT DivBroadcast vendor_id=0x10de OpenCL_EP_compute_calls=1
PASS ORT DivBroadcast vendor_id=0x8086 OpenCL_EP_compute_calls=1
```

Na sessão ORT otimizada padrão, Unsqueeze não é entregue ao EP (553/554 nós).
Com `ORT_DISABLE_ALL` e fallback CPU explicitamente desabilitado, todos os 554
nós passam a ser atribuídos ao EP e Unsqueeze executa; validação GPU-only abaixo.

## Validação GPU-only do YOLO

O smoke `YoloImageNoFallbackNoOptRun`/`YoloNoFallbackNoOptRun` cria a sessão com
`ORT_DISABLE_ALL` e `session.disable_cpu_ep_fallback=1`. A opção do ORT exige
que todos os nós do grafo principal sejam atribuídos ao EP; se houver qualquer
fallback CPU, a criação da sessão falha. A sessão foi criada e executada nas
duas GPUs. Os contadores confirmaram 15 callbacks Split e 1 Unsqueeze por
inferência, além dos demais callbacks YOLO. Os quatro outputs passaram a
comparação diferencial contra uma sessão ORT CPU separada, com input da cena
renderizada e input zero. Portanto, a execução do EP nessa configuração não é
mista. O modo usa otimizações de grafo desabilitadas para que ORT apresente
Unsqueeze ao EP; o caminho com otimizações padrão ainda não satisfaz placement
GPU-only.

Médias aquecidas (5 execuções) do modo GPU-only, comparadas apenas à CPU:

| Entrada | GPU | ORT CPU (ms) | OpenCL GPU-only (ms) |
|---|---|---:|---:|
| renderizada | RTX 3050 | 2016,64 | 1693,02 |
| renderizada | Iris Xe | 2117,86 | 3216,50 |
| zero | RTX 3050 | 2248,50 | 1821,83 |
| zero | Iris Xe | 1808,92 | 3273,54 |

Essas medições não são uma baseline GPU e não demonstram superioridade sobre
outro provider GPU. Não foi validada a semântica das detecções.

## Baseline GPU: ORT WebGPU

### Histórico visual de desempenho

![Histórico GPU-only de latência YOLO](yolo-performance-history.svg)

O gráfico registra as iterações de inferência GPU-only: ponto inicial,
especialização Conv 1×1 tiled, fusão AddSiLU e experimento host-pinned. Os
benchmarks OpenCL de produção usam input letterbox, otimizações ORT desabilitadas
e cinco execuções aquecidas. A medição OpenCL inicial foi 1909,05 ms (RTX 3050)
/ 2119,39 ms (Iris Xe); a repetição mais recente com Conv 1×1 tiled e fusão
AddSiLU foi 715,02 / 1079,81 ms. A baseline WebGPU pareada foi 73,503 /
294,025 ms. Isso representa redução de latência OpenCL de cerca de 62,5% / 49,1%
contra o ponto inicial, mas não supera a GPU baseline. Os pontos
são médias de rodadas, não uma série estatística de longo prazo. O A/B
host-pinned é mostrado separadamente como experimento, não como melhoria
promovida.

Na validação após a fusão AddSiLU, ambos os runners usaram o mesmo input
letterbox, otimizações ORT desabilitadas, fallback CPU proibido, dois warmups e
cinco execuções medidas. Outputs diferenciais passaram em ambos:

| GPU | OpenCL GPU-only (ms) | WebGPU GPU-only (ms) | OpenCL / WebGPU |
|---|---:|---:|---:|
| RTX 3050 | 715,02 | 73,503 | 9,7× mais lento |
| Iris Xe | 1079,81 | 294,025 | 3,7× mais lento |

Esta etapa priorizou cobertura/placement: os 554 nós ONNX estão atribuídos a
partições OpenCL, incluindo 16 fusões AddSiLU. Isso descarta queda de nós para
CPU como explicação, mas não elimina os uploads/readbacks host↔GPU entre
callbacks. As latências acima não mostram aceleração frente a WebGPU.

No profiling OpenCL após AddSiLU, uma inferência aquecida registrou 376 uploads,
278 kernels e 293 downloads por execução, contra 392/294/309 antes da fusão.
Assim, a fusão removeu 16 uploads, 16 kernels e 16 downloads por inferência; os
tempos dos eventos continuam diagnósticos e não são usados como benchmark de
latência. Uma amostragem do contador Windows `GPU Engine` durante o runner viu
pico de 93,6% em um engine 3D do processo, enquanto `nvidia-smi` teve somente
cinco amostras com pico de 9%; como a coleta não identificou de forma confiável
qual adaptador gerou o pico nem mede ocupação de unidades de execução, não é
evidência de saturação sustentada da GPU.

Foi localizado o plugin WebGPU 0.6.0 para Windows x64 no ambiente. O probe do
ORT 1.32.0 enumerou os dispositivos WebGPU com vendor IDs `0x10de` (RTX 3050)
e `0x8086` (Iris Xe). O runner `tests/gpu_baseline_smoke.cpp` seleciona o
adaptador explicitamente, desabilita fallback CPU e valida os quatro outputs
contra uma sessão CPU separada. Ambos os casos passaram. OpenCL e WebGPU foram
medidos com o mesmo tensor letterbox, `ORT_DISABLE_ALL`, fallback CPU
desabilitado, dois warmups e cinco execuções medidas:

| GPU | OpenCL GPU-only (ms) | WebGPU GPU-only (ms) | OpenCL / WebGPU |
|---|---:|---:|---:|
| RTX 3050 | 1909,05 | 90,20 | 21,2× mais lento |
| Iris Xe | 2119,39 | 296,70 | 7,1× mais lento |

Esta rodada fornece baseline GPU real e mostra que o objetivo de velocidade
**não foi atingido**. São médias de cinco execuções em uma rodada, sem
distribuição p95; a razão precisa de repetição controlada antes de ser tratada
como estável. O provider WebGPU registrou `Developer Mode is not enabled;
skipping Agility SDK device factory creation`, mas selecionou os vendor IDs
esperados e passou criação/inferência GPU-only sem fallback CPU.

### Gargalo OpenCL identificado no caminho de dados

Inspeção do runtime identificou uma limitação arquitetural compatível com a
grande diferença de latência: os callbacks OpenCL recebem tensores de host,
fazem `clEnqueueWriteBuffer(..., CL_TRUE, ...)` para cada entrada e
`clEnqueueReadBuffer(..., CL_TRUE, ...)` para cada saída. O caminho Conv repete
esse ciclo inclusive para ativações entre camadas em
`execute_conv2d` (`src/runtime/opencl_runtime.cpp`); os outros operadores têm
ciclos equivalentes.
Assim, apesar de a sessão proibir fallback CPU, os tensores intermediários
voltam ao host entre callbacks, em vez de permanecerem residentes na GPU.

O profile mede os comandos de todos os operadores do EP. Não foi feita uma troca
superficial para transferências não bloqueantes: o callback ainda precisa
devolver outputs ao ORT, e isso não elimina o round-trip. O próximo trabalho
deve investigar buffers de device residentes entre nós ou fusão de partições.

O caminho atual do plugin confirma esse limite: os operadores recebem os
buffers via `OrtKernelContext`, alocam buffers OpenCL temporários, fazem upload,
kernel e readback no próprio callback. Portanto, reter ativações em `cl_mem`
entre callbacks não é uma alteração local do runtime: seria necessário um
contrato de alocação/compartilhamento de memória suportado pelo ORT ou compilar
subgrafos fundidos que preservem os intermediários no mesmo callback.

Como primeiro passo para memória residente, `resident_chain_smoke` executa
dois kernels OpenCL separados (Add e SiLU) na mesma fila in-order, com um
`cl_mem` intermediário compartilhado. Ele faz dois uploads de entrada e um
único download de saída, sem transferência intermediária. Com 65.536 elementos
e valores positivos/negativos, o erro absoluto máximo foi `4,76837e-07` nas
duas GPUs; ambos os casos passaram. O teste é **standalone**, compara com a
fórmula no host e não usa ORT: não representa buffers residentes entre callbacks
do EP nem demonstra ganho na latência YOLO. A integração requer alocador,
transferências, sincronização e conversão dos callbacks para memória de
dispositivo, além de testes de lifetime e sessões simultâneas.
Cada sessão seleciona uma única GPU OpenCL; executar os testes Intel e NVIDIA
em sequência não distribui a inferência entre dispositivos. A estratégia
residente futura deve manter contexto, alocador, buffers e transferências
vinculados à GPU escolhida pela sessão, sem multi-GPU.

Como etapa seguinte, o runtime ganhou funções experimentais para alocar e
liberar `cl_mem` no contexto cacheado de uma GPU, com upload/download síncronos
e validação de contexto e capacidade. `resident_allocator_smoke` confirmou
round-trip e rejeição de tamanho inválido e de uso no contexto da outra GPU,
em Intel e NVIDIA. Essas funções ainda **não estão conectadas** ao alocador
`OrtDataTransferImpl` ou aos kernels do EP; não reduzem transferências do YOLO
nem alteram seus benchmarks.
Uma nova validação do caminho de produção, ainda sem usar essa infraestrutura,
passou GPU-only com outputs diferenciais em ambas: 793,227 ms (RTX) e
1081,43 ms (Iris), médias de cinco runs aquecidos. É uma repetição de baseline,
não uma medição de benefício da memória residente nem comparação WebGPU pareada.

Em seguida, foi acrescentada uma implementação inicial de `OrtAllocator` para
`cl_mem` e um ramo de criação associado ao identificador da GPU. Os callbacks
Alloc/Reserve/Free foram testados diretamente nas duas placas com round-trip e
rejeição de contexto/tamanho inválidos. O alocador **não é anunciado ao ORT**
nem exercitado pelo ORT: faltavam a implementação de `OrtDataTransferImpl`,
placement de memória de device e callbacks de operadores compatíveis. Após o
build, o smoke YOLO com o caminho antigo passou sem fallback nas duas GPUs:
696,566 ms RTX e 1098,73 ms Iris (cinco runs); são medições de controle, não
evidência de ganho nem comparação WebGPU pareada.

Foi acrescentado um primeiro kernel Add que recebe `cl_mem` diretamente e
encadeia operações na fila do contexto cacheado. O smoke testou duas chamadas
Add com intermediário residente, dois uploads e um download, nas duas GPUs,
além de rejeitar buffers de outro contexto. O caminho continua fora do ORT e
não suporta ainda broadcasting; não acelera o YOLO de produção. Também foi
adicionado filtro para que o registro do EP aceite apenas dispositivos OpenCL
que informem `CL_DEVICE_TYPE_GPU`, evitando associação acidental por vendor ID
com um dispositivo OpenCL CPU.

Após essa alteração, o YOLO de controle GPU-only passou nos quatro outputs nas
duas placas, com médias aquecidas 1052,33 ms (RTX) e 1470,05 ms (Iris).
Esses números são uma repetição de controle, não uma otimização residente ou
comparação WebGPU pareada.

Há agora uma implementação experimental síncrona de `OrtDataTransferImpl`
para cópias CPU↔GPU identificada por vendor e ID do dispositivo. Ela verifica
tipo e forma dos tensores, tamanho, contexto OpenCL e rejeita streams e outros
dispositivos. `resident_transfer_smoke` criou tensores ORT reais e confirmou
upload/download e rejeição de GPU incorreta em Intel e NVIDIA. O objeto é testado
diretamente, antes do registro experimental descrito abaixo; o modo padrão do
EP ainda usa memória de host. Não há benchmark YOLO novo nem benefício de
latência atribuído a essa etapa.

#### Primeira integração residente experimental no ORT

Com `OPENCL_EP_RESIDENT_ADD_EXPERIMENT=1`, a factory anuncia um alocador
`OpenCLDevice` e implementa cópias síncronas CPU↔GPU. Nesse modo experimental,
o EP anuncia somente **Add/Sub/Mul/Div FP32 com shapes iguais, Sigmoid e
Transpose FP32 estáticos**;
não use o modo com o YOLO,
pois os outros operadores ainda não têm callbacks residentes. O modo padrão
permanece inalterado.

O micrografo ONNX `AddChain` calcula `(a+b)+b` em dois nós. Com otimização ORT
desabilitada e fallback CPU proibido, ambos os callbacks recebem `cl_mem`
validado no contexto da GPU escolhida, sem upload/readback no intermediário.
O teste comparou a saída com o valor esperado:

```text
PASS ORT AddChain vendor_id=0x10de OpenCL_EP_compute_calls=2
PASS ORT AddChain vendor_id=0x8086 OpenCL_EP_compute_calls=2
PASS registered OpenCL EP devices=2
```

As duas GPUs são testadas separadamente, não em paralelo numa mesma sessão.
A integração cobre apenas esse micrografo; falta adaptar os operadores do YOLO,
testar múltiplas sessões/lifetime e fazer benchmark GPU-only pareado antes de
afirmar benefício de desempenho.

O modo residente foi ampliado para Sub, Mul e Div de shapes iguais. Para Sub e
Div, a ordem das entradas da partição ORT é mapeada pelos nomes dos valores,
preservando a ordem ONNX. Os quatro microtestes passaram sem fallback CPU nas
duas GPUs, além de o AddChain continuar passando. Broadcasting, entradas
repetidas e demais operadores não são anunciados no modo residente.
Uma nova execução YOLO de controle no modo padrão passou nas duas GPUs:
704,228 ms RTX / 1264,57 ms Iris, médias de cinco runs. Essa rodada não usa
memória residente, não é benchmark WebGPU pareado e não evidencia ganho.

Sigmoid FP32 estático também foi adaptado ao modo residente. Os smokes `Sigmoid`
e `AddSigmoid` passaram sem fallback CPU nas duas placas; o segundo executa
callbacks Add e Sigmoid separados sobre o intermediário `cl_mem`, validando a
saída esperada. O AddChain continuou passando. Isso não habilita o YOLO
residente: faltam fusões, broadcasting e os demais operadores, incluindo Conv.
Não foi medida latência YOLO nesta etapa.

Transpose estático foi adaptado para consumir e produzir `cl_mem` no modo
residente, com validação de contexto, tamanho e proibição de operação in-place.
O teste ORT `[1,2,3] -> [1,3,2]` passou sem fallback CPU em Intel e NVIDIA;
o mesmo teste no modo padrão e o micrografo residente Add→Sigmoid passaram.
Após o build, o YOLO no modo padrão passou diferencialmente nas duas placas:
845,256 ms RTX / 1085,84 ms Iris, médias de cinco runs. É controle do caminho
existente, não benchmark do YOLO residente nem ganho comparado a WebGPU.

O grafo possui 16 cadeias residuais `Add -> Sigmoid -> Mul` (SiLU aplicada ao
resultado do Add). A fusão foi implementada com um kernel que calcula
`(a+b)/(1+exp(-(a+b)))`; a tentativa inicial falhava porque o novo código de
operação caía no ramo de Sigmoid simples do kernel genérico. O kernel agora tem
um ramo explícito de Add+SiLU. O micrografo opset 18, shape `[16]`, passou a
comparação esperada em ambas as GPUs (`PASS ORT AddSiLU`, um callback por
dispositivo).

No YOLO GPU-only, o EP compilou 16 partições AddSiLU e 18 Add restantes por
dispositivo; os quatro outputs passaram comparação diferencial com ORT CPU:

```text
YOLO compiled Add=18
YOLO compiled AddSiLU=16
PASS YOLO image-input inference vendor_id=0x10de outputs=4
PASS YOLO image-input inference vendor_id=0x8086 outputs=4
PASS registered OpenCL EP devices=2
```

Com `session.disable_cpu_ep_fallback=1`, a criação da sessão falha se algum nó
não for atribuído ao EP. A soma das partições compiladas, contando cada fusão
pelos nós originais que representa, cobre os 554 nós do grafo. Isso confirma
placement sem fallback de operadores para CPU; não significa que não haja
transferências de memória pela host entre callbacks.

Também foi testada uma geometria explícita de work-group 1D de 64 work-items no
kernel Conv, arredondando o global size e preservando a guarda de saída. O
smoke GPU-only passou (161 callbacks Conv, 976 Conv+SiLU, outputs diferenciais
aprovados nas duas GPUs). Numa execução por configuração, a média foi 2028 ms
(RTX) / 2671 ms (Iris) com local size 64, contra 1879 ms / 2936 ms quando o
driver escolhia o local size (`nullptr`). O sentido do resultado foi oposto
entre placas e a variação entre rodadas foi alta; portanto o teste não justifica
fixar 64. O código manteve a escolha automática do driver.

A tentativa de amostrar `GPU Engine` por PID não obteve amostras válidas.
Implementei então profiling por eventos OpenCL (`OPENCL_EP_PROFILE=1`) e medi
cinco execuções aquecidas na sessão GPU-only com input letterbox. O profiling
fica desligado por padrão para evitar custo adicional no caminho normal. Cada
inferência aquecida registrou 294
kernels, 392 uploads e 309 downloads; os uploads únicos de pesos ocorreram
antes da janela medida. Médias por inferência:

| GPU | Upload device | Kernel device | Download device | Upload host API | Kernel submit host | Download host API | Inferência |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3050 | 250 ms | 438 ms | 214 ms | 409 ms | 52 ms | 817 ms | 1817 ms |
| Iris Xe | 341 ms | 1236 ms | 261 ms | 365 ms | 28 ms | 1695 ms | 2735 ms |

Somando durações de comandos OpenCL da fila serial, a fila esteve executando
comandos por cerca de 50% do tempo de inferência na RTX e 67% na Iris nesta
rodada. Isso **não é ocupação de SM/EU** nem utilization do Windows: inclui
transferências e não revela quanto cada unidade computacional ficou ocupada.
O tempo das chamadas host `ReadBuffer` inclui espera por kernels anteriores;
não se deve somar essas chamadas às durações de eventos. O profiling com eventos
também pode alterar os tempos. A inferência medida foi 1817 ms na RTX e 2735 ms
na Iris, mas não é comparação válida com WebGPU sem profiling.

Os dados agora apontam mais precisamente para muitos comandos e sincronizações:
294 launches por inferência, downloads host acumulados de 817/1695 ms e fila
com gaps; portanto ainda há oportunidade de reduzir ida-e-volta e melhorar o
ritmo de submissão, sem evidência para atribuir isso somente a baixa ocupação.

### Experimento de uploads não bloqueantes

Adicionei `OPENCL_EP_ASYNC_UPLOADS` como opção experimental, desligada por
padrão. `1` torna não bloqueantes os uploads de ativações nas duas GPUs;
`intel` aplica isso somente ao dispositivo OpenCL Intel. A fila in-order mantém
a dependência upload→kernel, e a leitura bloqueante antes do retorno garante
que os buffers de origem continuam vivos até o fim do callback. O teste também
drena uploads pendentes em caso de erro.

Em duas rodadas por modo, com profiling ligado, o tempo aquecido médio variou:

| GPU | Upload bloqueante | Upload async | Diferença observada |
|---|---:|---:|---:|
| RTX 3050 | 2022 ms | 2137 ms | async ~6% mais lento |
| Iris Xe | 3101 ms | 2438 ms | async ~21% mais rápido |

Mas houve variação substancial entre execuções (por exemplo, Intel 2263–3330
ms) e uma rodada adicional `intel` deu 2576 ms na Iris. Os outputs e placement
GPU-only passaram em todas as rodadas. O upload async reduziu o tempo acumulado
das chamadas host de upload na Iris (~391 para ~162 ms/run no A/B), mas não
demonstrou ganho estável de latência total. Por isso continua opt-in e não há
alegação de que supera WebGPU; os dados são diagnósticos com profiling e não
comparação pareada com WebGPU.

Para coletar os contadores, defina `$env:OPENCL_EP_PROFILE = "1"` antes do
smoke. Para testar async sem profiling, remova essa variável e defina
`$env:OPENCL_EP_ASYNC_UPLOADS = "intel"`. Sem ambas as variáveis, o runtime
mantém uploads bloqueantes e não cria eventos de profiling.

Uma verificação adicional sem profiling, com `OPENCL_EP_ASYNC_UPLOADS=intel`,
passou em ambas: RTX 3050 1756 ms e Iris Xe 1924 ms (5 runs aquecidos). A
rodada controle anterior, bloqueante e também sem profiling, foi 1804/2201 ms.
Como são apenas uma rodada por configuração, em momentos distintos e sem
baseline WebGPU simultânea, a diferença não é evidência conclusiva de ganho.

Também acrescentei cache opt-in dos objetos `cl_kernel`
(`OPENCL_EP_KERNEL_CACHE=1`), além do cache de programas já existente. Quatro
rodadas A/B sem profiling, na ordem uncached/cached/cached/uncached, deram
média de 1894/1821 ms na RTX (~4% menor com cache) e 2458/2646 ms na Iris (~8%
maior), com grande variação entre execuções Intel (2072–2844 ms uncached). O
cache conserva kernels até a destruição do runtime; não foi ativado por padrão,
pois não há benefício consistente nas duas GPUs. Outputs passaram e a sessão
permaneceu GPU-only em todas as rodadas.

### Experimento de buffers host-pinned

Para avaliar o custo de staging de cada callback, adicionei a opção experimental
`OPENCL_EP_PINNED_HOST_BUFFERS=1`: buffers reutilizáveis são criados com
`CL_MEM_ALLOC_HOST_PTR` e uploads/readbacks usam map/unmap com cópia explícita
para o endereço mapeado. A opção permanece desligada por padrão e não mantém
ativações residentes entre operadores; cada callback ainda precisa devolver os
resultados ao ORT.

Fiz A/B alternado baseline/pinned/pinned/baseline, sem profiling; cada processo
passou nos quatro outputs e no placement GPU-only. Médias das duas rodadas por
modo:

| GPU | Buffer normal (ms) | Host-pinned (ms) | Observação |
|---|---:|---:|---|
| RTX 3050 | 813,7 | 874,4 | pinned ~7,5% mais lento |
| Iris Xe | 1026,0 | 1002,1 | pinned ~2,3% mais rápido |

Cada média agrega duas médias de cinco inferências, mas são poucas rodadas e a
variação observada é maior que a possível diferença na Iris. Não há ganho
consistente; a opção segue experimental e não é ativada por padrão.

### Caminhos de Conv e elementwise — novas iterações A/B

Implementei um caminho linear para elementwise com shapes idênticos, evitando
div/mod por elemento; a versão com broadcasting continua no kernel genérico.
O caminho pode ser habilitado com `OPENCL_EP_ELEMENTWISE_FASTPATH=1`, mas fica
desligado por padrão. Em oito execuções alternadas (quatro médias de cinco runs
por modo), o genérico mediu 717/1046 ms (RTX/Iris) e o linear 789/1114 ms.
Variação entre processos foi alta e o sinal agregado não sustenta ganho, então
não promovi o caminho linear como padrão.

Também implementei um tile experimental de 4 canais × 4 posições para Conv não
pointwise (`OPENCL_EP_CONV_CHANNEL_TILE=1`), reutilizando os loads de entrada
entre canais de saída. O smoke diferencial passou nas duas GPUs, mas no A/B
generic/tile/tile/generic as médias foram 907/1093 ms para generic e
957/1428 ms para channel-tiled. Ficou cerca de 5,5% pior na RTX e 30,7% pior na
Iris; permanece opt-in e desligado por padrão. Esses resultados e as médias dos
candidatos estão também no gráfico; não são ganhos adotados.

### Conv 1×1 em tile de canais e posições

Implementei um kernel específico para Conv 1×1, grupo 1, largura de stride 1 e
dilations 1. Um work-item calcula quatro canais de saída por quatro posições X,
reutilizando a leitura do tile de entrada; demais Conv continuam no kernel
anterior. No YOLO, 91 dos 161 callbacks Conv usaram a especialização. Outputs
continuaram dentro da tolerância CPU e todos os nós seguiram no EP.

No A/B alternado generic/pointwise/pointwise/generic, com profiling, a soma dos
eventos de kernel caiu consistentemente:

| GPU | Conv genérico (ms/run) | Conv tiled 1×1 (ms/run) | Redução |
|---|---:|---:|---:|
| RTX 3050 | 362 | 203 | 44% |
| Iris Xe | 710 | 578 | 19% |

Em seguida, com profiling desligado, comparei o YOLO GPU-only com WebGPU usando
o mesmo input, `ORT_DISABLE_ALL`, dois warmups e cinco medições. Os dois
providers passaram suas comparações diferenciais com ORT CPU:

| GPU | OpenCL tiled (ms) | WebGPU (ms) | OpenCL/WebGPU |
|---|---:|---:|---:|
| RTX 3050 | 732 | 77,6 | 9,4× mais lento |
| Iris Xe | 988 | 267,8 | 3,7× mais lento |

O kernel tiled melhorou a duração dos kernels Conv, mas a meta de superar a GPU
baseline continua não atingida. São médias de cinco execuções numa rodada; não
representam p95 nem estabilidade de longo prazo.
Para forçar o kernel Conv genérico no A/B, use
`$env:OPENCL_EP_CONV_POINTWISE = "0"`; sem essa variável, a especialização
compatível fica ativa.

Reprodução da baseline (PowerShell; `adapterIndex=0` NVIDIA, `1` Intel):

```powershell
$wgpu = "C:\Users\Nero\Downloads\onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64\onnxruntime_ep_webgpu"
$env:PATH = "$wgpu;$wgpu\D3D12;C:\Users\Nero\Downloads\onnxruntime-win-x64-1.32.0\lib;$env:PATH"
$env:D3D12SDKPath = "$wgpu\D3D12"
.\onnxruntime-ep-opencl\build\gpu_baseline_smoke.exe `
  C:\Users\Nero\Downloads\onnxruntime-win-x64-1.32.0\lib\onnxruntime.dll `
  "$wgpu\onnxruntime_providers_webgpu.dll" `
  C:\Users\Nero\Downloads\misa-captureapi-0.2.0-Windows-AMD64\assets\best.onnx `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\yolo_render_input.f32 `
  10de 0 disable-graph-optimization
```

## Resize nearest para o modelo YOLO

Foi implementado o subconjunto necessário aos dois nós Resize do modelo:
entrada FP32 NCHW rank-4, escalas estáticas `[1,1,2,2]`, modo `nearest`,
`coordinate_transformation_mode=asymmetric`, `nearest_mode=floor`,
`antialias=0` e política `stretch`. Outros modos, formas dinâmicas e `sizes`
não são anunciados como suportados. O microteste `[1,1,2,2] -> [1,1,4,4]`
comparado com valores esperados passou em Intel e NVIDIA. No YOLO de input zero,
ambos os callbacks executaram e os quatro outputs finais continuaram dentro da
tolerância ORT CPU. Uma repetição `YoloImageRun` com a cena renderizada também
passou nos dois dispositivos, contando dois callbacks Resize por inferência.
Esta ativação não cobre os demais operadores faltantes e não muda a situação
de Split, que continua no fallback.

## Softmax opset 13

O nó YOLO usa `Softmax(axis=1)` em FP32 sobre `[1,16,4,8400]`. Foi adicionado
um kernel estável (subtrai o máximo antes de `exp`) para Softmax opset 13–18,
tensor estático e qualquer eixo válido. O smoke `[2,3]`, eixo 1, e a execução do
YOLO com input zero e com pixels da cena renderizada passaram comparação dos
quatro outputs finais contra ORT CPU em Intel e NVIDIA; o contador confirma um
callback Softmax por inferência. Na rodada de imagem, médias de cinco execuções
(CPU / EP misto): RTX 3050 **1746,87 / 2669,25 ms**, Iris Xe
**663,35 / 2532,53 ms**. Isso não é comparação com GPU baseline e não demonstra
ganho; Softmax aqui não é validado semanticamente como detecção.

## Reshape estático

Foi adicionado suporte FP32 para `Reshape` quando o target INT64 é inicializador
constante, as formas de entrada/saída são estáticas e o total de elementos não
muda. O alvo e `allowzero` são verificados no compile; o callback confere o
tensor de forma recebido e executa uma cópia linear via OpenCL. O smoke
`[1,6] -> [2,3]` passou nos dois dispositivos. No `best.onnx`, os cinco Reshape
foram compilados/executados em Intel e NVIDIA; `YoloImageRun` passou a comparação
dos quatro outputs finais contra ORT CPU. Médias aquecidas de cinco execuções
(CPU / EP misto): RTX 3050 **1425,49 / 2497,02 ms**, Iris Xe
**1485,12 / 3232,20 ms**. Nenhuma dessas medidas compara com baseline GPU.

## Transpose e Unsqueeze

`Transpose` aceita FP32 estático de rank 1–8, permutação explícita (ou a reversa
ONNX padrão) e formas coerentes com a permutação. O smoke `[1,2,3]` com
`perm=[0,2,1]` passou em Intel e NVIDIA. No YOLO, o callback real
`[1,4,16,8400] -> [1,16,4,8400]`, `perm=[0,2,1,3]`, executou uma vez e os quatro
outputs finais passaram comparação com ORT CPU em ambas as GPUs.

`Unsqueeze` aceita FP32 estático e tensor INT64 de axes constante (opset 13–18),
validando rank, eixos e dimensões de unidade; o smoke `[2,3] -> [1,2,3]` passou
nos dois dispositivos. No `best.onnx`, o contador de compilação/executação
permaneceu zero mesmo expondo o valor intermediário `unsqueeze` como output:
o ORT não entregou esse nó ao EP. Portanto, não anuncio cobertura desse nó
durante a inferência YOLO.

Na rodada de `YoloImageRun` após ativar Transpose, médias aquecidas de cinco
execuções (CPU / EP misto): RTX 3050 **1685,03 / 2382,37 ms**, Iris Xe
**1579,96 / 2878,59 ms**. Não é benchmark contra GPU baseline e não demonstra
ganho.

### Investigação de Split

O kernel Split FP32 estático é suportado para dimensões conhecidas. A causa da
divergência anterior era a suposição de que a ordem dos outputs da partição
compilada pelo ORT sempre coincidia com a ordem declarada no nó ONNX. No
diagnóstico, `node_Split_180` declara `[s0,s1]`, mas o subgrafo compilado
apresenta `[s1,s0]`. O callback agora constrói um mapa por nome de tensor entre
outputs do nó e outputs do subgrafo, e solicita os buffers pela posição correta.

Um smoke diferencial com somente a segunda saída do Split pública e a primeira
consumida por Sigmoid passou em RTX 3050 e Iris Xe. No YOLO, os 15 callbacks
Split foram executados por inferência sem variável de diagnóstico ou alteração
do grafo; os quatro outputs finais passaram comparação com ORT CPU em input zero
e na cena renderizada, nas duas GPUs. O Split com `sizes=[64,4]` recebe dois
inputs; o callback valida a aridade e compara o vetor INT64 às formas compiladas
antes de executar o kernel. As médias aquecidas CPU/EP misto foram:

| Entrada | GPU | ORT CPU (ms) | OpenCL misto (ms) |
|---|---|---:|---:|
| renderizada | RTX 3050 | 3297,58 | 3122,80 |
| renderizada | Iris Xe | 3270,11 | 3752,76 |
| zero | RTX 3050 | 3131,61 | 3015,28 |
| zero | Iris Xe | 2530,59 | 3407,32 |

Após habilitar Split com sizes, nova rodada aquecida de cinco execuções
(CPU / EP misto) mediu imagem: RTX 3050 **1985,86 / 1787,40 ms**, Iris Xe
**2091,05 / 2748,69 ms**; input zero: RTX 3050 **2100,82 / 1863,74 ms**,
Iris Xe **2465,24 / 2730,56 ms**. A variação é grande e não representa
comparação com baseline GPU.

São medições variáveis contra CPU, não baseline GPU nem evidência de ganho
consistente. A semântica das detecções também não foi validada.

Experimentos adicionais anteriores à correção do mapeamento de outputs:

- `DisableMemPattern()` junto de `DisableCpuMemArena()` não corrigiu a
  divergência na RTX 3050.
- Substituir temporariamente o kernel OpenCL por cópia CPU no callback também
  não corrigiu o output final (`EP=6.82797`, `CPU=8.47504`).

Naquele estado, o cálculo OpenCL não parecia ser a causa isolada; a falha era
atribuída provisoriamente ao comportamento dos outputs intermediários e ao
lifetime entre partições. A inspeção posterior da ordem de outputs identificou
o mapeamento incorreto descrito acima e corrigiu o caso validado.

O teste de outputs intermediários, antes da correção, refinou o caso: expor somente
`split_1_split_0` tornou a comparação dos quatro outputs YOLO correta na RTX
3050; expor somente `split_1_split_1` ou somente `cat_2` não corrigiu. O grafo
confirma que `split_1_split_1` alimenta dois Conv, enquanto ambos outputs do
Split são consumidos mais tarde por `node_cat_2`. Um micrografo estático com
shape `[1,128,160,160]`, produtor Conv+SiLU, Split, três Conv 1x1 (um output do
Split com fan-out para dois deles) e Concat incluindo os próprios outputs do
Split passou em Intel e NVIDIA. Isso reproduz dimensões, fusão e fan-out, mas
não a longa distância até `node_cat_2`; a evidência aponta para lifetime do
primeiro output em uma sequência maior de partições, ainda sem correção.

Com Split no fallback, validações antigas também passaram nos dois dispositivos.
Essas medições são históricas; os dados posteriores acima refletem o mapeamento
corrigido. Nenhuma rodada compara contra baseline GPU.

Reprodução:

```powershell
python onnxruntime-ep-opencl\tests\create_add_model.py onnxruntime-ep-opencl\build\opencl_add_smoke.onnx Add
python onnxruntime-ep-opencl\tests\create_add_model.py onnxruntime-ep-opencl\build\opencl_concat_smoke.onnx Concat
cmake --build onnxruntime-ep-opencl\build
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\onnxruntime-ep-opencl\build\ep_registration_smoke.exe `
  C:\Users\Nero\Downloads\onnxruntime-win-x64-1.32.0\lib\onnxruntime.dll `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\libonnxruntime_providers_opencl.dll `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\opencl_add_smoke.onnx Add
.\onnxruntime-ep-opencl\build\ep_registration_smoke.exe `
  C:\Users\Nero\Downloads\onnxruntime-win-x64-1.32.0\lib\onnxruntime.dll `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\libonnxruntime_providers_opencl.dll `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\opencl_concat_smoke.onnx Concat
```

## Probe executado

Build: CMake + Ninja + MinGW, headers OpenCL do CUDA Toolkit 13.5 e ICD
`C:\Windows\System32\OpenCL.dll`. Dispositivos reportados como `CL_DEVICE_TYPE_GPU`:

```text
0: NVIDIA CUDA | NVIDIA GeForce RTX 3050 Laptop GPU | OpenCL 3.0 CUDA | OpenCL C 1.2 | 16 CUs
1: Intel(R) OpenCL Graphics legacy (integrated) | Intel(R) Iris(R) Xe Graphics | OpenCL 3.0 NEO | OpenCL C 1.2 | 96 CUs
PASS device="NVIDIA GeForce RTX 3050 Laptop GPU" elements=1048576 iterations=100 mean_kernel_us=75.0877
PASS device="Intel(R) Iris(R) Xe Graphics" elements=1048576 iterations=100 mean_kernel_us=77.324
```

Comando:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\onnxruntime-ep-opencl\build\opencl_ep_probe.exe --list
.\onnxruntime-ep-opencl\build\opencl_ep_probe.exe --add 0 1048576 100
.\onnxruntime-ep-opencl\build\opencl_ep_probe.exe --add 1 1048576 100
```

É uma medida de kernel Add sem transferência por execução (20 aquecimentos,
100 amostras). Não calcula intervalos de confiança. **Não compara inferência YOLO nem demonstra vantagem
sobre CUDA/DirectML/OpenVINO ou execução GPU baseline.** O pacote ORT CPU 1.32.0
foi extraído de Downloads. O YOLO foi executado separadamente pelo smoke de
sessão mista descrito acima; esta medição não usa esse benchmark.

## Checklist

- [x] M0: probe físico OpenCL e validação numérica de Add em ambas as GPUs.
- [ ] M0: benchmark reprodutível (warmup, distribuição p50/p95, comparativo CPU).
- [x] M1: plugin ORT registra, particiona e executa Add FP32 via OpenCL nas duas
      GPUs; o contador do callback confirma execução real no EP.
- [x] M2 inicial: Add/Sub/Mul/Div/Sigmoid/Concat/MaxPool FP32 nos formatos
      limitados descritos acima, exercitados em Intel e NVIDIA.
- [ ] M2+: validação diferencial de formas/opções adicionais contra ORT CPU.
- [x] YOLO opset 18: caso zero sintético, quatro outputs comparados com ORT CPU
      e partições OpenCL confirmadas em Intel e NVIDIA.
- [ ] YOLO opset 18: imagem de domínio real e validação semântica das saídas.
- [ ] Comparação end-to-end com EPs GPU disponíveis; só então avaliar meta de
      ganho. “Mais rápido que GPU” não é pressuposto nem resultado atual.

## Entrada de imagem (teste diferencial)

Foi adicionado um modo opcional `YoloImageRun` ao `ep_registration_smoke` e o
preparador `tests/prepare_yolo_image.ps1`. Ele aplica letterbox 640x640 com
preenchimento RGB 114, converte para NCHW FP32 RGB em `[0,1]` e permite comparar
os quatro outputs do EP com ORT CPU para o mesmo tensor. O teste abaixo usa
`reference.png`, uma cena renderizada incluída nos exemplos RayTracing do
projeto, não uma fotografia de domínio do modelo:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File `
  onnxruntime-ep-opencl/tests/prepare_yolo_image.ps1 `
  onnxruntime-ep-v3d/third_party/V3DLib/Examples/RayTracing/reference.png `
  onnxruntime-ep-opencl/build/yolo_render_input.f32
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\onnxruntime-ep-opencl\build\ep_registration_smoke.exe `
  C:\Users\Nero\Downloads\onnxruntime-win-x64-1.32.0\lib\onnxruntime.dll `
  E:\OpenCLEP\onnxruntime-ep-opencl\build\libonnxruntime_providers_opencl.dll `
  C:\Users\Nero\Downloads\misa-captureapi-0.2.0-Windows-AMD64\assets\best.onnx `
  YoloImageRun E:\OpenCLEP\onnxruntime-ep-opencl\build\yolo_render_input.f32
```

Em 2026-12-14, os quatro outputs passaram a tolerância diferencial nos dois
dispositivos, com Split ainda no fallback. Médias aquecidas de cinco execuções
(CPU / EP misto, após habilitar Resize): RTX 3050 **2541,50 / 1325,94 ms**;
Intel Iris Xe **582,22 / 3064,17 ms**. A variabilidade entre rodadas é alta e
o mesmo processo compara CPU e EP sequencialmente; estes números não constituem
benchmark controlado nem comparação com uma GPU baseline. Este caso demonstra
execução com pixels de imagem, mas não valida detecções/classes semanticamente
nem substitui uma imagem representativa do domínio de treino.
