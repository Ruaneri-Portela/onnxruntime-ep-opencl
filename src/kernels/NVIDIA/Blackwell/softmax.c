/* NVIDIA/Blackwell: stable FP32 last-axis Softmax. Global rows*WG, local WG. Finite logits, positive len, disjoint input/output. */
#define WG 256
typedef size_t idx_t;
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void softmax_rows(__global const float* x,__global float* y,uint rows,uint len){
 idx_t row=get_group_id(0);uint l=get_local_id(0);if(row>=rows || !len)return;
 __local float s[WG];float m=-INFINITY;
 for(idx_t i=l;i<len;){m=fmax(m,x[row*(idx_t)len+i]);if(len-i<=WG)break;i+=WG;}
 s[l]=m;barrier(CLK_LOCAL_MEM_FENCE);
 for(uint step=WG/2;step;step/=2){if(l<step)s[l]=fmax(s[l],s[l+step]);barrier(CLK_LOCAL_MEM_FENCE);}
 m=s[0];barrier(CLK_LOCAL_MEM_FENCE);
 float sum=0;
 for(idx_t i=l;i<len;){sum+=exp(x[row*(idx_t)len+i]-m);if(len-i<=WG)break;i+=WG;}
 s[l]=sum;barrier(CLK_LOCAL_MEM_FENCE);
 for(uint step=WG/2;step;step/=2){if(l<step)s[l]+=s[l+step];barrier(CLK_LOCAL_MEM_FENCE);}
 sum=s[0];
 for(idx_t i=l;i<len;){y[row*(idx_t)len+i]=exp(x[row*(idx_t)len+i]-m)/sum;if(len-i<=WG)break;i+=WG;}
}
