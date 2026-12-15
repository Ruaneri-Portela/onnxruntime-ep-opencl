/* Two-pass split-K for skinny row-major GEMV, when row count underfills GPU. FP32 CL1.2. No atomics. */
#define WG 128
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void gemv_partial(__global const float* A,__global const float* x,__global float* partial,uint M,uint K,uint splits){
 size_t row=get_group_id(0),split=get_group_id(1);uint l=get_local_id(0);
 if(row>=M||split>=splits)return;
 uint q=K/splits,r=K%splits;
 size_t begin=split*q+min((uint)split,r),len=q+(split<r);
 __local float s[WG];float a=0;
 for(size_t i=l;i<len;){size_t j=begin+i;a=fma(A[row*K+j],x[j],a);if(len-i<=WG)break;i+=WG;}
 s[l]=a;barrier(CLK_LOCAL_MEM_FENCE);
 for(uint t=WG/2;t;t/=2){if(l<t)s[l]+=s[l+t];barrier(CLK_LOCAL_MEM_FENCE);}
 if(l==0)partial[row*splits+split]=s[0];
}
__kernel void gemv_finalize(__global const float* partial,__global const float* bias,__global float* y,uint M,uint splits,uint has_bias){
 size_t row=get_global_id(0);if(row>=M)return;float a=0;for(uint i=0;i<splits;++i)a+=partial[row*splits+i];y[row]=a+(has_bias?bias[row]:0);
}
