/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; candidate, not hardware-benchmarked. */
/* NCHW/OIHW grouped Conv, optional bias/SiLU. Global (ceil(P/TP)*TX,ceil(OC/groups/TC)*TY,N*groups); local (TX,TY,1). */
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
__kernel void conv2d(__global const float* x,__global const float* w,__global const float* bias,__global float* y,
 uint N,uint IC,uint IH,uint IW,uint OC,uint OH,uint OW,uint KH,uint KW,uint SH,uint SW,uint PH,uint PW,uint DH,uint DW,uint groups,uint has_bias,uint silu) {
 uint lx=get_local_id(0),ly=get_local_id(1),lid=ly*TX+lx;
 idx_t p0=(idx_t)get_group_id(0)*TP,c0=(idx_t)get_group_id(1)*TC,ng=get_group_id(2);
 idx_t n=ng/groups,g=ng%groups,ipg=IC/groups,opg=OC/groups,P=(idx_t)OH*OW,area=(idx_t)KH*KW,K=ipg*area;
 if(n>=N || p0>=P || c0>=opg) return;
 __local float a[TK][TP+1],b[TC][TK+1]; float acc[CY][PX];
 for(uint c=0;c<CY;++c) for(uint p=0;p<PX;++p) acc[c][p]=0;
 for(idx_t base=0;base<K;) {
  for(uint i=lid;i<TK*TP;i+=WG) {
   uint kk=i/TP,pp=i%TP; float z=0;
   if(kk<K-base && pp<P-p0) {
    idx_t j=base+kk,pos=p0+pp,ic=j/area,ky=(j/KW)%KH,kx=j%KW;
    coord_t iy=(coord_t)(pos/OW)*(coord_t)SH-(coord_t)PH+(coord_t)ky*(coord_t)DH;
    coord_t ix=(coord_t)(pos%OW)*(coord_t)SW-(coord_t)PW+(coord_t)kx*(coord_t)DW;
    if(iy>=0 && iy<(coord_t)IH && ix>=0 && ix<(coord_t)IW)
     z=x[((n*IC+g*ipg+ic)*IH+(idx_t)iy)*IW+(idx_t)ix];
   } a[kk][pp]=z;
  }
  for(uint i=lid;i<TC*TK;i+=WG) {uint cc=i/TK,kk=i%TK;
   b[cc][kk]=(cc<opg-c0 && kk<K-base)?w[(g*opg+c0+cc)*K+base+kk]:0;}
  barrier(CLK_LOCAL_MEM_FENCE);
  for(uint kk=0;kk<TK;++kk) for(uint c=0;c<CY;++c) {
   float wt=b[ly+c*TY][kk];
   for(uint p=0;p<PX;++p) acc[c][p]=MAC(acc[c][p],a[kk][lx+p*TX],wt);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(K-base<=TK) break; base+=TK;
 }
 for(uint c=0;c<CY;++c) {uint cc=ly+c*TY;if(cc<opg-c0) {
  idx_t oc=g*opg+c0+cc;
  for(uint p=0;p<PX;++p) {uint pp=lx+p*TX;if(pp<P-p0) {
   float z=acc[c][p]+(has_bias?bias[oc]:0);
   y[(n*OC+oc)*P+p0+pp]=silu?z/(1.0f+exp(-z)):z;
  }}
 }}
}
