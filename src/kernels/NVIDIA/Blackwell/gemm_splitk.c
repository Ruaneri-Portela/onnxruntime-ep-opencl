/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; candidate, not hardware-benchmarked. */
/* Split-K partials: global (ceil(N/TP)*TX,ceil(M/TC)*TY,batches*splits); local (TX,TY,1). Scratch [batches,splits,M,N], splits>0. */
#define TX 16
#define TY 8
#define PX 4
#define CY 4
#define TK 16
#define TP (TX*PX)
#define TC (TY*CY)
#define WG (TX*TY)
typedef size_t idx_t;
typedef long coord_t;
#define MAC(a,b,c) fma((b),(c),(a))
__attribute__((reqd_work_group_size(TX,TY,1)))
__kernel void gemm_partial(__global const float* A,__global const float* B,__global float* C,
 uint M,uint N,uint K,uint batches,ulong sa,ulong sb,uint splits) {
 uint lx=get_local_id(0),ly=get_local_id(1),lid=ly*TX+lx;
 idx_t p0=(idx_t)get_group_id(0)*TP,r0=(idx_t)get_group_id(1)*TC,bs=get_group_id(2);
 if(!splits)return;
 idx_t batch=bs/splits,split=bs%splits;
 if(batch>=batches || p0>=N || r0>=M) return;
 uint q=K/splits,r=K%splits;
 idx_t begin=split*q+min((uint)split,r),len=q+(split<r);
 __local float a[TC][TK+1],b[TK][TP+1];float acc[CY][PX];
 for(uint c=0;c<CY;++c)for(uint p=0;p<PX;++p)acc[c][p]=0;
 for(idx_t base=0;base<len;) {
  for(uint i=lid;i<TC*TK;i+=WG){uint cc=i/TK,kk=i%TK;
   a[cc][kk]=(cc<M-r0 && kk<len-base)?A[batch*sa+(r0+cc)*K+begin+base+kk]:0;}
  for(uint i=lid;i<TK*TP;i+=WG){uint kk=i/TP,pp=i%TP;
   b[kk][pp]=(pp<N-p0 && kk<len-base)?B[batch*sb+(begin+base+kk)*N+p0+pp]:0;}
  barrier(CLK_LOCAL_MEM_FENCE);
  for(uint kk=0;kk<TK;++kk)for(uint c=0;c<CY;++c)
   for(uint p=0;p<PX;++p)acc[c][p]=MAC(acc[c][p],a[ly+c*TY][kk],b[kk][lx+p*TX]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if(len-base<=TK)break;base+=TK;
 }
 for(uint c=0;c<CY;++c)if(ly+c*TY<M-r0)
  for(uint p=0;p<PX;++p)if(lx+p*TX<N-p0){
   idx_t i=((batch*splits+split)*M+r0+ly+c*TY)*N+p0+lx+p*TX;
   C[i]=acc[c][p];
  }
}

/* Second pass: global (N*M,batches), local chosen by driver. Run after
 * partials complete. C is disjoint from scratch; sc>=M*N if batches>1. */
__kernel void gemm_finalize(__global const float* partial,__global float* C,
 uint M,uint N,uint batches,uint splits,ulong sc,float alpha,float beta){
 size_t i=get_global_id(0),b=get_global_id(1),plane=(size_t)M*N;
 if(i>=plane||b>=batches||!splits)return;
 float sum=0;
 for(uint j=0;j<splits;++j)sum+=partial[(b*splits+j)*plane+i];
 size_t dst=b*sc+i;
 C[dst]=alpha*sum+(beta==0?0:beta*C[dst]);
}
