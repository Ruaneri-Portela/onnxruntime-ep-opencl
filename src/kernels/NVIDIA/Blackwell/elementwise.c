/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; candidate, not hardware-benchmarked. */
/* Same-shape FP32; op 0 add,1 sub,2 mul,3 div,4 max,5 min,6 SiLU,7 sigmoid,8 ReLU. All pointers valid. Global ceil(n/4). */
typedef size_t idx_t;
__kernel void elementwise(__global const float* a,__global const float* b,__global float* y,size_t n,uint op){
 idx_t g=get_global_id(0);if(g>=n/4+(n%4!=0))return;idx_t i=g*4;
 if(n-i>=4){float4 x=vload4(0,a+i),z=vload4(0,b+i);float4 o=op==0?x+z:op==1?x-z:op==2?x*z:op==3?x/z:op==4?fmax(x,z):op==5?fmin(x,z):op==6?x/(1.0f+exp(-x)):op==7?1.0f/(1.0f+exp(-x)):fmax(x,0.0f);vstore4(o,0,y+i);return;}
 for(uint j=0;j<4 && j<n-i;++j){float x=a[i+j],z=b[i+j];y[i+j]=op==0?x+z:op==1?x-z:op==2?x*z:op==3?x/z:op==4?fmax(x,z):op==5?fmin(x,z):op==6?x/(1.0f+exp(-x)):op==7?1.0f/(1.0f+exp(-x)):fmax(x,0.0f);}
}
