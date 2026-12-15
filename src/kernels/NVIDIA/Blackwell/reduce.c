/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; candidate, not hardware-benchmarked. */
/* Contiguous last-axis sum/max/mean; mode 0 sum,1 max,2 mean. Global rows*WG; local WG. Length must be positive for mean/max. */
#define WG 256
typedef size_t idx_t;
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void reduce_rows(__global const float* x,__global float* y,uint rows,uint len,uint mode){
 idx_t row=get_group_id(0);uint l=get_local_id(0);if(row>=rows)return;__local float s[WG];float a=mode==1?-INFINITY:0;
 for(idx_t i=l;i<len;){float z=x[row*(idx_t)len+i];a=mode==1?fmax(a,z):a+z;if(len-i<=WG)break;i+=WG;}
 s[l]=a;barrier(CLK_LOCAL_MEM_FENCE);
 for(uint step=WG/2;step;step/=2){if(l<step)s[l]=mode==1?fmax(s[l],s[l+step]):s[l]+s[l+step];barrier(CLK_LOCAL_MEM_FENCE);}
 if(l==0)y[row]=mode==2?s[0]/(float)len:s[0];
}
