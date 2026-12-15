/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * Optional cl_khr_fp16, row-major half A[M,K], half B[K,N], float C[M,N].
 * FP32 accumulation, no native half arithmetic assumption. Quantized input
 * values define reference; separately compare conversion error versus FP32.
 * Global (ceil(N/TX)*TX,ceil(M/TY)*TY), local (TX,TY).
 * Positive dims, disjoint buffers, checked products. Local 4*(TY*(TK+1)+TK*(TX+1)).
 * Host must verify cl_khr_fp16, compiler and kernel/device limits.
 */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TX 16
#define TY 8
#define TK 16
typedef size_t idx_t;
__attribute__((reqd_work_group_size(TX,TY,1)))
__kernel void gemm_fp16_storage(__global const half *A, __global const half *B,
                               __global float *C, uint M, uint N, uint K) {
    uint lx=get_local_id(0),ly=get_local_id(1),lid=ly*TX+lx;
    idx_t r0=(idx_t)get_group_id(1)*TY,p0=(idx_t)get_group_id(0)*TX;
    if(r0>=M||p0>=N)return;
    __local float a[TY][TK+1],b[TK][TX+1];
    float acc=0.0f;
    for(idx_t base=0;base<K;) {
        for(uint i=lid;i<TY*TK;i+=TX*TY) {
            uint r=i/TK,k=i%TK;
            a[r][k]=(r<M-r0&&k<K-base)?vload_half((r0+r)*K+base+k,A):0.0f;
        }
        for(uint i=lid;i<TK*TX;i+=TX*TY) {
            uint k=i/TX,p=i%TX;
            b[k][p]=(p<N-p0&&k<K-base)?vload_half((base+k)*N+p0+p,B):0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for(uint k=0;k<TK;++k)acc=fma(a[ly][k],b[k][lx],acc);
        barrier(CLK_LOCAL_MEM_FENCE);
        if(K-base<=TK)break;
        base+=TK;
    }
    if(ly<M-r0&&lx<N-p0)C[(r0+ly)*N+p0+lx]=acc;
}
