# Por que Winograd F(2×2,3×3) não foi adotado ainda

[English version](winograd.en.md)

[Início](../README.md) · [Resultados](yolo-performance.md) · [Diário](iterations.md)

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

Um F(2,3) ingênuo tende a empatar ou perder para o GEMM atual. Para valer, ele
precisaria de transformadas register-blocked, V em memória local com padding
de banco e vetorização explícita por fabricante - um projeto próprio, com
testes diferenciais por etapa antes de entrar na bateria. Enquanto isso, a
convolução direta com 16 linhas de canal na NVIDIA (ganho medido de ~20%) é o
padrão.
