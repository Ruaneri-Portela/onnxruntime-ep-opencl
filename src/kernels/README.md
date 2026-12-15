# Kernels por fabricante e geração

Convenção: `src/kernels/<Vendor>/<Generation>/<operator>.c`.
A extensão .c identifica **OpenCL C**, não C do host. Nunca adicionar esses
arquivos como unidades C compiladas pelo compilador do host.

- Generic/CL12: fallback portátil, OpenCL C 1.2.
- Apple/Silicon: Apple Silicon, futuras especializações por família M.
- AMD/TeraScale: Radeon HD 5000/6000; capacidades devem ser verificadas.
- AMD/GCN e AMD/RDNA: gerações AMD posteriores, separadas do legado.
- NVIDIA/Ampere: arquitetura da RTX 3050; NVIDIA/Blackwell: RTX 5090.
- Intel/Xe: Iris Xe e variantes; distinguir capacidades no runtime.
- Broadcom/VideoCoreVI: experimental, somente quando houver OpenCL válido.

Cada geração tem um conv.c reservado para futura migração. Os arquivos
marcados como reservados não contêm kernels executáveis e não são registrados.
Não selecionar uma geração somente pelo vendor. A seleção futura deve usar
identidade do dispositivo, driver e capacidades, com fallback Generic/CL12
por operação quando a variante não existir ou não for elegível.

Migração incremental: o Add do probe foi movido sem alterar a fonte OpenCL
nem a lógica do host; o CMake incorpora a fonte em um header gerado, evitando
dependência de arquivos externos durante a execução. Os kernels de produção
e geradores JIT existentes continuam em src/runtime/opencl_runtime.cpp e
src/ep/resident_ops.h. Para Conv/GEMM dinâmicos, separar templates OpenCL C
dos geradores de shapes, opções e dispatch no host. Migrar com testes
diferenciais, limites de memória e paridade numérica antes de ativar variantes.

Nomes de operadores previstos: conv.c, gemm.c, matmul.c, pooling.c,
elementwise.c, reduce.c, transpose.c, gather.c, resize.c, lstm.c,
quantize.c. Não duplicar kernels portáteis se não houver ganho comprovado.
