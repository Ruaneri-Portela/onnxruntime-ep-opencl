/* NVIDIA/Blackwell: OpenCL C 1.2, FP32. Experimental standalone kernel. */
/* NCHW pointwise, stride=1, no pad, groups=1. Global (ceil(P/TP)*TX,ceil(OC/TC)*TY,N); local (TX,TY,1). */
#define TX 32
#define TY 4
#define PX 2
#define CY 4
#define TK 16
#define TP (TX*PX)
#define TC (TY*CY)
#define WG (TX*TY)
typedef size_t idx_t;
#define MAC(a,b,c) fma((b),(c),(a))
__attribute__((reqd_work_group_size(TX,TY,1)))
__kernel void conv1x1(__global const float* x,__global const float* w,__global const float* b,__global float* y,uint N,uint IC,uint OC,uint P,uint has_bias,uint silu){
 uint lx=get_local_id(0),ly=get_local_id(1),lid=ly*TX+lx;
 idx_t p0=(idx_t)get_group_id(0)*TP,c0=(idx_t)get_group_id(1)*TC,n=get_group_id(2);
 if(n>=N||p0>=P||c0>=OC)return;
 __local float a[TK][TP+1],wt[TK][TC+1];float acc[CY][PX];
 for(uint c=0;c<CY;++c)for(uint p=0;p<PX;++p)acc[c][p]=0;
 for(idx_t base=0;base<IC;){
  for(uint i=lid;i<TK*TP;i+=WG){uint kk=i/TP,pp=i%TP;
   a[kk][pp]=(kk<IC-base&&pp<P-p0)?x[(n*IC+base+kk)*P+p0+pp]:0;}
  for(uint i=lid;i<TK*TC;i+=WG){uint cc=i/TK,kk=i%TK;
   wt[kk][cc]=(kk<IC-base&&cc<OC-c0)?w[(c0+cc)*IC+base+kk]:0;}
  barrier(CLK_LOCAL_MEM_FENCE);
  for(uint kk=0;kk<TK;++kk)for(uint c=0;c<CY;++c){float z=wt[kk][ly+c*TY];
   for(uint p=0;p<PX;++p)acc[c][p]=MAC(acc[c][p],a[kk][lx+p*TX],z);}
  barrier(CLK_LOCAL_MEM_FENCE);
  if(IC-base<=TK)break;base+=TK;
 }
 for(uint c=0;c<CY;++c)if(ly+c*TY<OC-c0){idx_t oc=c0+ly+c*TY;float bias=has_bias?b[oc]:0;
  for(uint p=0;p<PX;++p)if(lx+p*TX<P-p0){float z=acc[c][p]+bias;
   y[(n*OC+oc)*P+p0+lx+p*TX]=silu?z/(1.0f+exp(-z)):z;}}
}
