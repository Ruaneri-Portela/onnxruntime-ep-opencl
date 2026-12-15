/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * FP32 row-major C[M,N]=A[M,K]*B[K,N], overwrite, no transpose/batch.
 * Global (ceil(N/TP)*TX,ceil(M/TC)*TY), local (TX,TY).
 * Positive M,N,K, checked products, finite inputs, disjoint allocations.
 * Two alternating local tiles: 8*(TC*(TK+1)+TK*(TP+1)) bytes.
 * Prefetch next tile before current arithmetic; one barrier per transition.
 * No guaranteed asynchronous overlap in OpenCL 1.2: measure compiler behavior.
 */
#ifndef TX
#define TX 16
#endif
#ifndef TY
#define TY 8
#endif
#ifndef PX
#define PX 4
#endif
#ifndef CY
#define CY 4
#endif
#ifndef TK
#define TK 16
#endif
#define TP (TX*PX)
#define TC (TY*CY)
#define WG (TX*TY)
typedef size_t idx_t;
#define MAC(a,b,c) fma((b),(c),(a))

__attribute__((reqd_work_group_size(TX,TY,1)))
__kernel void gemm_double_buffer(__global const float *A, __global const float *B,
                                 __global float *C, uint M, uint N, uint K) {
    uint lx = get_local_id(0), ly = get_local_id(1), lid = ly*TX+lx;
    idx_t p0 = (idx_t)get_group_id(0)*TP, r0 = (idx_t)get_group_id(1)*TC;
    if (p0 >= N || r0 >= M) return;
    __local float a[2][TC][TK+1], b[2][TK][TP+1];
    float acc[CY][PX];
    for (uint c=0;c<CY;++c) for (uint p=0;p<PX;++p) acc[c][p]=0.0f;
    for (uint i=lid;i<TC*TK;i+=WG) {
        uint c=i/TK,k=i%TK;
        a[0][c][k]=(c<M-r0 && k<K)?A[(r0+c)*K+k]:0.0f;
    }
    for (uint i=lid;i<TK*TP;i+=WG) {
        uint k=i/TP,p=i%TP;
        b[0][k][p]=(p<N-p0 && k<K)?B[(idx_t)k*N+p0+p]:0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint slot=0;
    for (idx_t base=0;base<K;) {
        uint more=K-base>TK;
        if (more) {
            idx_t next=base+TK;
            for (uint i=lid;i<TC*TK;i+=WG) {
                uint c=i/TK,k=i%TK;
                a[slot^1][c][k]=(c<M-r0 && k<K-next)?A[(r0+c)*K+next+k]:0.0f;
            }
            for (uint i=lid;i<TK*TP;i+=WG) {
                uint k=i/TP,p=i%TP;
                b[slot^1][k][p]=(p<N-p0 && k<K-next)?B[(next+k)*N+p0+p]:0.0f;
            }
        }
        for (uint k=0;k<TK;++k)
            for (uint c=0;c<CY;++c)
                for (uint p=0;p<PX;++p)
                    acc[c][p]=MAC(acc[c][p],a[slot][ly+c*TY][k],b[slot][k][lx+p*TX]);
        if (!more) break;
        barrier(CLK_LOCAL_MEM_FENCE);
        slot^=1;
        base+=TK;
    }
    for (uint c=0;c<CY;++c) if (ly+c*TY<M-r0)
        for (uint p=0;p<PX;++p) if (lx+p*TX<N-p0)
            C[(r0+ly+c*TY)*N+p0+lx+p*TX]=acc[c][p];
}
