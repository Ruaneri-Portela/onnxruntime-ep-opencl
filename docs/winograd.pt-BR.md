# Por que Winograd F(2×2,3×3) não foi adotado ainda

[English](winograd.md) · [Português (Brasil)](winograd.pt-BR.md)

[Início](../README.pt-BR.md) · [Resultados](yolo-performance.pt-BR.md) · [Diário](iterations.pt-BR.md)

Este é um registro de projeto, não um resultado medido. A conclusão é que a
variante simples de Winograd não se projeta como ganho claro sobre o GEMM
implícito atual, e que uma implementação completa exigiria um kernel
register-blocked maior do que o orçamento desta rodada.

## Conta

Para uma convolução 3×3 com `IC` canais de entrada e `OC` de saída, a
decomposição F(2,3) troca `4 saídas × 9 · IC` MACs por `16 · IC` MACs na
transformada, ou seja 2,25× menos multiplicações. A transformação de entrada
`V = BᵀdB` custa 32 adições por tile por canal; a de saída `Y = AᵀMA` custa
~24 adições por tile por canal de saída.

## Layouts avaliados

| Layout | Acumuladores por lane | Leituras locais de V por canal | FMAs por canal | Razão FMA/leitura |
|---|---:|---:|---:|---:|
| lane = (p, tile) | 16 | 16 | 16 | 1,0 |
| lane = (p, 4 canais) | 64 | 16 | 64 | 3,2 |
| lane = (p, 8 canais) | 128 | 16 | 128 | 5,3 |
| GEMM atual | 64 | 4 X + 1 peso | 512 | ~12,8 |

O GEMM implícito atual reutiliza X e pesos em registradores entre 16 linhas de
canal; em Winograd cada lane precisa reler `V[p][tile]` a cada canal, o que
pressiona a memória local e reduz a densidade de FMAs. Além disso, a
transformada de V só usa 16 lanes de 128, e cada canal exige barreiras de
sincronização (2 por bloco de canais), contra 2 por tile de 8 canais hoje.

## Custo da transformação dos pesos

O cache por sessão pedido evitaria repetir `U = GgGᵀ` a cada frame, mas
armazena 16/9 ≈ 1,78× mais valores que o peso original (4×4 contra 3×3 por
par de canais). No YOLO isso adicionaria centenas de MiB de memória de
dispositivo; o cache teria de ser invalidado quando o ORT libera o buffer de
peso, o que exige integração com `release_resident_buffer`.

## Conclusão

O kernel foi implementado atrás de `OPENCL_EP_WINOGRAD=1` e passou nos modelos
FP32 nas duas GPUs. Em cinco pares intercalados na RTX, a razão mediana
direto/Winograd foi 0,925: cerca de 8% mais lento. Um lote anterior chegou a
favorecê-lo, mas a máquina varia muito entre processos. Ele também divergiu
nos grafos quantizados (a requantização amplifica o arredondamento), por isso
é desabilitado quando há QuantizeLinear. Fica opt-in e o GEMM direto continua
o padrão. Para valer, precisaria de V com padding de banco, vetorização
explícita e menos barreiras - um projeto próprio.
