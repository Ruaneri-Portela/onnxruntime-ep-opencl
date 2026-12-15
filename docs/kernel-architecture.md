# Biblioteca de microprogramas OpenCL

[Início](../README.md) · [Fontes e contratos](../src/kernels/README.md) · [Regras para agentes](../AGENTS.md)

## Objetivo

Separar a implementação matemática da GPU do código que organiza a execução.
Cada kernel é um microprograma independente, de maneira análoga a um compute
shader GLSL. É possível estudar seu algoritmo, compilar e testar a fonte
isoladamente, comparar variantes de uma mesma operação e reutilizar o código
em outro host OpenCL.

Esta é a arquitetura adotada para a biblioteca standalone. Os kernels novos
ainda não estão integrados ao provider; os caminhos de produção anteriores
continuam intactos.

## Organização

```text
src/kernels/
├── generic/
│   ├── conv.c
│   ├── gemm.c
│   └── ...
├── Intel/Xe-LP/
├── NVIDIA/Ampere/
├── NVIDIA/Blackwell/
├── Qualcomm/A7xx/
├── AMD/TeraScale2/
├── AMD/RDNA2/
└── Apple/G16/
```

A hierarquia usa fabricante e geração do núcleo gráfico, não o nome de um
produto específico. `generic/` é o caminho portátil de referência.
Arquiteturas podem compartilhar o algoritmo e diferir no tile, vetorização ou
consumo de memória; variantes só devem se tornar padrão depois de medidas.
Veja os alvos e parâmetros atuais em [src/kernels/README.md](../src/kernels/README.md).

## Um arquivo, um ponto de entrada

Cada arquivo .c contém código OpenCL C 1.2, exatamente um ponto de entrada
`__kernel` e, se necessário, seus próprios helpers, macros e constantes.
Não contém código de host e não depende de concatenação, geração JIT de
preâmbulos ou includes de outros kernels. O arquivo pode ser passado
individualmente ao compilador do driver. O sufixo .c não significa que seja
uma unidade compilável pelo compilador C da CPU.

Exemplo didático de microprograma elementwise, com proteção de limites:

```c
__kernel void add(__global const float* a,
                  __global const float* b,
                  __global float* c, uint n) {
    size_t i = get_global_id(0);
    if (i < n) c[i] = a[i] + b[i];
}
```

Seu equivalente conceitual em GLSL compute usa `gl_GlobalInvocationID` no
lugar de `get_global_id`. A distribuição paralela de invocações é semelhante,
mas as linguagens, APIs de compilação, tipos de recursos e sincronização não
são intercambiáveis. O exemplo OpenCL não é um executável standalone de CPU:
precisa de um host que crie contexto, buffers e fila, compile o programa e
enfileire o kernel.

## Contrato de um microprograma

Cada fonte deve permitir entender sem consultar o runtime:

| Item | O que documentar |
|---|---|
| Interface | Nome do kernel, tipos, ordem dos argumentos e ABI |
| Dados | Layout, dimensões, stride, precisão e condições de aliasing |
| Domínio | Shapes, atributos, restrições e casos não suportados |
| Dispatch | Global/local NDRange, arredondamento, workgroup exigido |
| Memória | Acessos, padding, LDS/SLM, scratch e limites |
| Resultado | Operação, ordem de acumulação, tolerância e restrições numéricas |
| Dependências | Buffers intermediários e ordem de execução se houver múltiplos passes |

A documentação do contrato pode residir no cabeçalho da fonte e na descrição
da biblioteca, mas a fonte não deve depender dessa descrição para compilar.

## Algoritmos de múltiplos passes

Algoritmos como split-K não precisam ser monolíticos. Cada etapa continua
sendo um microprograma independente.

```text
gemm_splitk_partial.c
        │
        ▼
scratch[batches, splits, M, N]
        │  dependência de conclusão
        ▼
gemm_splitk_finalize.c
        │
        ▼
      saída C
```

O host aloca o scratch, configura os argumentos e estabelece a dependência
entre os enqueues (ordenação em fila in-order ou eventos explícitos).
A etapa finalize soma os parciais e aplica alpha/beta uma única vez.
Não pressupor sincronização global entre workgroups dentro do mesmo kernel.

## Separação de responsabilidades

| Biblioteca GPU | Host OpenCL / ONNX Runtime EP |
|---|---|
| Algoritmo e aritmética | Interpretação do grafo ONNX |
| Índices de work-item | Validação de shapes, offsets, tamanhos e tipos |
| Reutilização local, tiles, vetores | Seleção da variante e verificação das capacidades |
| Barreiras de workgroup | Alocação, transferência e vida útil dos buffers |
| Escrita dos resultados | Compilação, cache, argumentos, enqueue e dependências |

Fluxo planejado para uma futura integração:

```text
Operação ONNX + shape + GPU
        │
        ▼
Seleção por arquitetura e capacidade
        │
        ├── Variante específica elegível
        └── generic/ se não houver variante elegível
        │
        ▼
Fonte .c → compilador OpenCL do driver → cl_program / cl_kernel
        │
        ▼
Argumentos + NDRange + buffers → GPU
```

O fallback acima é um desenho futuro de seleção por operação, não um
comportamento já implementado. Erros após enqueue não devem provocar retry
cego com buffers de saída parcialmente modificados. Uma operação fora do
domínio dos kernels deve seguir o caminho de suporte/fallback do provider
quando a integração for autorizada.

## Como estudar e testar

1. Comece por `generic/elementwise.c`: identificação de work-items,
   limites e operações independentes.
2. Leia `generic/gemm.c`: memória local, barreiras e reutilização de tiles.
3. Compare `generic/conv.c` com conv1x1, conv3x3_direct e conv3x3_slide.
4. Compare os mesmos arquivos nas famílias TeraScale2, A7xx, Xe-LP, G16,
   RDNA2, Ampere e Blackwell. Observe registradores, tráfego e geometria,
   não apenas o tamanho do código.
5. Estude o split-K NVIDIA como composição de programas com intermediários.

Verificação independente de sintaxe (requer Python 3 e Clang):

```bash
python3 src/kernels/check_syntax.py
```

Para um único arquivo:

```bash
clang -x cl -cl-std=CL1.2 -target spir64 -fsyntax-only src/kernels/generic/gemm.c
```

O verificador atual percorre as fontes .c para os alvos SPIR de 32 e 64 bits.
Isso não substitui a compilação no ICD real, teste diferencial nem medição
de desempenho. A execução isolada requer um host de testes OpenCL que ainda
não é fornecido por esta documentação.

## Critério de qualidade

A ordem é correção, portabilidade, estabilidade e desempenho. Compare com CPU
e referência genérica, incluindo dimensões irregulares, bordas e caudas de
vetores. Registre resultados por dispositivo, driver, operação e shape,
com 20 aquecimentos e 100 medições, p50/p95, memória e estabilidade. Não
declare uma variante mais rápida sem medir na mesma GPU. Use as regras do
[AGENTS.md](../AGENTS.md) para contribuições futuras.

## Estado atual e evolução

As fontes independentes e seus contratos existem na biblioteca. Os kernels
especializados ainda são candidatos a otimização, e a cobertura não
equivale a todos os operadores ONNX. A migração dos kernels legados, criação
de seleção automática, cache de programas, integração ao CMake e ao runtime,
e validação abrangente nas GPUs físicas serão mudanças separadas.
