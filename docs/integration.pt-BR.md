# Integração e memória

[English](integration.md) · [Português (Brasil)](integration.pt-BR.md)

[Início](../README.pt-BR.md) · [Modelos](models.pt-BR.md) · [Medições](yolo-performance.pt-BR.md)

## Contrato de uma sessão

1. Defina `OPENCL_EP_RESIDENT=1` **antes** de registrar a DLL. A factory lê
   essa opção na criação. Inicialize a API ORT 1.32.0 e registre a biblioteca.
2. Em `env.GetEpDevices()`, escolha um `OpenCLExecutionProvider` com o
   `VendorId()` desejado. O plugin aceita apenas GPUs OpenCL e requer
   correspondência inequívoca com o hardware ORT. A configuração validada
   tem uma GPU por fabricante. A factory rejeita uma lista com mais de uma GPU.
3. Configure a sessão conforme o trecho abaixo. `selected` é o `Ort::ConstEpDevice`
   selecionado. O runner completo está em [gpu_baseline_smoke.cpp](../tests/gpu_baseline_smoke.cpp).

```cpp
Ort::SessionOptions options;
options.DisableMemPattern();
options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
options.AddConfigEntry("session.disable_quant_qdq", "1");
options.AddConfigEntry("session.disable_qdq_constant_folding", "1");
if (ocr) {
  Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(options, "batch", 1));
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
} else {
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
}
options.AppendExecutionProvider_V2(env, {selected},
    std::unordered_map<std::string, std::string>{});
Ort::Session session(env, model_path.c_str(), options);
```

`DisableMemPattern()` é obrigatório: o ORT pode tentar gerar endereços com
offset na segunda inferência. Um `cl_mem` é um handle opaco, não um endereço
linear. As duas opções Q/DQ evitam duplicação de nós e preservam a dequantização
dos pesos no EP. Não habilite limpeza que elimine o arredondamento de Q/DQ.

## Caminho dos dados

`ResidentAllocator` obtém buffers do contexto da GPU. `ResidentTransfer`
copia os tensores de fronteira e confere tipo, forma, dispositivo e capacidade.
Os kernels reutilizam os buffers registrados. A fila in-order ordena as
dependências e a leitura final espera os resultados. O pool de temporários
retém até 256 MiB por dispositivo. Os programas são cacheados por fonte e GPU.
Uma sessão não usa os buffers da outra GPU. O runtime compartilha cache e
mutex; os números publicados são de sessões sequenciais.

O host ainda cuida do ORT, preparação de entradas, compilação, submissão e
sincronização. O perfil aquecido exclui uploads de inicializadores na
inicialização. O tempo da chamada de leitura inclui espera pelos kernels.

`OPENCL_EP_POOL_MB` define, antes da primeira alocação, o orçamento em MiB
por GPU para buffers livres e constantes do caminho legado, juntos (padrão:
256; zero desliga a retenção). Use um inteiro decimal não negativo. O limite
não inclui ativações vivas ou pesos residentes da sessão. O runtime rejeita
alocações individuais acima de `CL_DEVICE_MAX_MEM_ALLOC_SIZE`.

## Versão mínima do OpenCL

O alvo é **OpenCL 1.2** (`CL_TARGET_OPENCL_VERSION 120`): fila in-order,
buffers `cl_mem`, kernels OpenCL C 1.2. As GPUs de teste anunciam OpenCL 3.0
com OpenCL C 1.2, então versões maiores não são necessárias.

Ideias anotadas para versões mais novas, ainda não implementadas nem medidas:

| Recurso | Versão | Uso potencial |
|---|---|---|
| Subgrupos (`cl_khr_subgroups`) | 2.0/3.0 | Reduções e GEMM com exchange de registradores, sem barreiras de workgroup |
| `clCreateCommandQueueWithProperties` | 2.0 | Fila out-of-order com dependências explícitas por evento |
| SVM (`CL_DEVICE_SVM_*`) | 2.0 | Evitar staging em memória unificada, somente após medir zero-copy real |
| Cache de binários (`clGetProgramInfo`) | 1.2 já permite | Reduzir o cold start de compilação entre processos |
| FP16 (`cl_khr_fp16`) | 1.2 extensão | Só com teste de tolerância; não adotar por padrão |

Esses recursos exigiriam capability probe e testes próprios; nada foi adotado
sem medição.

## Diagnóstico

| Sintoma | Verificação |
|---|---|
| DLL não carregada | Verifique arquitetura x64, `PATH`, runtime MinGW e ICD OpenCL. |
| Nenhuma GPU selecionada | Compare o probe com os `EpDevice`s do ORT e o vendor hexadecimal. |
| Falha na segunda execução | Confirme `DisableMemPattern()` e o uso de buffers registrados. |
| Fallback proibido na criação | `OPENCL_EP_TRACE=1` informa nós rejeitados e pares Q/DQ fundidos. Confira batch e otimização. |
| Contadores zerados | Defina `OPENCL_EP_PROFILE=1` antes da primeira fila no processo. |
| INT8 diverge | Confira a referência, o grafo Q/DQ e o arredondamento. Não aumente a tolerância para mascarar falhas. |

`OPENCL_EP_DECODE_ONCE=0` desativa o cache de pesos dequantizados.
`OPENCL_EP_TILE_K=8`, `16` ou `32` controla a profundidade do tile de GEMM.
O padrão é 8. K=16 na NVIDIA encurtou rodadas curtas, mas falhou numa rodada
longa com exceção do driver; permanece experimental (ver [guia](guide.pt-BR.md)).
O valor volta a 8 se a dimensão não for divisível pela profundidade escolhida.
`OPENCL_EP_ROWS=8` ou `16` fixa os canais por workgroup do GEMM. O padrão é
16 na NVIDIA (128 canais) e 8 na Intel (64), quando a dimensão permite.
`OPENCL_EP_TILE_POS=64` ou `128` fixa as posições por workgroup; 128 e 96 não
superaram 64 e ficam experimentais. `OPENCL_EP_PIPELINE=1` ativa duplo buffer
em memória local no GEMM (neutro nas medições; padrão desligado).
`OPENCL_EP_GEMM_VEC=0` desativa as cargas `float4` do Gemm/MatMul residente.
`OPENCL_EP_WINOGRAD=1` ativa o Winograd F(2×2,3×3) para Conv 3×3 stride 1
com groups=1, desligado por padrão e nunca aplicado a grafos
quantizados. Ver [análise e resultado](winograd.pt-BR.md).
`OPENCL_EP_CHAIN=1` funde cadeias de até 4 nós elementwise consecutivos
(Add/Sub/Mul/Div/Tanh/Sigmoid/Relu/Sqrt) de mesmo formato em um kernel.
Desligado por padrão: mais lento na RTX e levemente melhor na Iris.
`OPENCL_EP_DYNAMIC=0` desativa a especialização JIT de Gemm/MatMul/Conv/
GridSample com formas dinâmicas. Ela compila o kernel na primeira execução de
cada forma real e o reutiliza nas seguintes; é o que permite atender os
subgrafos `If` do OCR.
`OPENCL_EP_SPLITK=1..4` força (1 desliga) o split-K com buffer de redução. O
valor `auto` aplica o heurístico em qualquer GPU; sem a variável, ele só roda
em GPUs com pelo menos 128 unidades de computação. O heurístico só divide as
camadas que geram poucos workgroups.

`OPENCL_EP_SPATIAL_MIN_K` define a profundidade (K = canais de entrada × 9)
a partir da qual a janela deslizante é preferida ao GEMM nas Conv 3×3. O
padrão é 4096 (512 canais de entrada); 0 desativa a preferência.
Grafos quantizados nunca usam essa preferência, para preservar a paridade de
arredondamento.

Para investigar uma regressão use `OPENCL_EP_GEMM=0` (desligado), `p` (1×1),
`s` (3×3), `1` (ambos); `OPENCL_EP_WIDE=0` restringe o tile a 32 canais.
`OPENCL_EP_SPATIAL=0` desliga a especialização 3×3. As opções antigas
`OPENCL_EP_FLAT`, `OPENCL_EP_CONV_CHANNEL_TILE`, `OPENCL_EP_KERNEL_CACHE`,
`OPENCL_EP_ELEMENTWISE_FASTPATH`, `OPENCL_EP_PINNED_HOST_BUFFERS` e
`OPENCL_EP_ASYNC_UPLOADS` são experimentais. Use um processo novo por configuração.
