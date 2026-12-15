/* NVIDIA/Blackwell: OpenCL C 1.2, FP32. Experimental standalone kernel. */
/* y[b,m]=dot(A[b,m,:],x[b,:])+optional bias[m]. A row-major [M,K], strides sa/sx in elements, 0 broadcasts. Global (M*WG,batches); local (WG,1). For OCR recurrent projections and skinny matrices. */
#define WG 128
#define V 4
typedef size_t idx_t;
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void gemv(__global const float* A,__global const float* x,__global const float* bias,__global float* y,uint M,uint K,uint batches,ulong sa,ulong sx,uint has_bias){
 idx_t row=get_group_id(0),b=get_group_id(1);uint l=get_local_id(0);
 if(row>=M||b>=batches)return;
 __local float s[WG];float a=0;
 float4 acc=(float4)(0);idx_t blocks=K/V;
 for(idx_t j=l;j<blocks;){idx_t i=j*V;
  float4 u=vload4(0,A+b*sa+row*K+i),z=vload4(0,x+b*sx+i);
  acc=fma(u,z,acc);if(blocks-j<=WG)break;j+=WG;}
 a+=acc.s0;a+=acc.s1;a+=acc.s2;a+=acc.s3;
 for(uint j=l;j<K%V;j+=WG){idx_t i=blocks*V+j;a+=A[b*sa+row*K+i]*x[b*sx+i];}
 s[l]=a;barrier(CLK_LOCAL_MEM_FENCE);
 for(uint t=WG/2;t;t/=2){if(l<t)s[l]+=s[l+t];barrier(CLK_LOCAL_MEM_FENCE);}
 if(l==0)y[b*M+row]=s[0]+(has_bias?bias[row]:0);
}
