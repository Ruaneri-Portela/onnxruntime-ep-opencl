/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; candidate, not hardware-benchmarked. */
/* NCHW FP32 MaxPool/AvgPool, no dilation; mode 0 max,1 avg. Global N*C*OH*OW; local implementation-selected. Host validates padding and output shape. */
typedef size_t idx_t;typedef long coord_t;
__kernel void pool2d(__global const float* x,__global float* y,uint N,uint C,uint IH,uint IW,uint OH,uint OW,uint KH,uint KW,uint SH,uint SW,uint PH,uint PW,uint mode,uint include_pad){
 idx_t gid=get_global_id(0),P=(idx_t)OH*OW,total=(idx_t)N*C*P;if(gid>=total)return;
 idx_t pos=gid%P,base=(gid/P)*IH*IW;
 coord_t oy=(coord_t)(pos/OW)*(coord_t)SH-(coord_t)PH,ox=(coord_t)(pos%OW)*(coord_t)SW-(coord_t)PW;
 float a=mode?0.0f:-INFINITY;uint count=0;
 for(uint ky=0;ky<KH;++ky)for(uint kx=0;kx<KW;++kx){
  coord_t iy=oy+(coord_t)ky,ix=ox+(coord_t)kx;
  if(iy>=0&&iy<(coord_t)IH&&ix>=0&&ix<(coord_t)IW){float z=x[base+(idx_t)iy*IW+(idx_t)ix];a=mode?a+z:fmax(a,z);++count;}
 }
 y[gid]=mode?(count||include_pad?a/(float)(include_pad?KH*KW:count):0.0f):a;
}
