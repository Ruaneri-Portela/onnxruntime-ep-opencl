/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; candidate, not hardware-benchmarked. */
/* 2D contiguous transpose. Global (ceil(cols/T)*T,ceil(rows/T)*8); local (32,8). Each lane handles 4 rows. */
#define T 32
typedef size_t idx_t;
__attribute__((reqd_work_group_size(T,8,1)))
__kernel void transpose2d(__global const float* x,__global float* y,uint rows,uint cols){
 __local float tile[T][T+1];uint lx=get_local_id(0),ly=get_local_id(1);
 idx_t bx=(idx_t)get_group_id(0)*T,by=(idx_t)get_group_id(1)*T;
 for(uint j=ly;j<T;j+=8)if(bx+lx<cols && by+j<rows)tile[j][lx]=x[(by+j)*cols+bx+lx];
 barrier(CLK_LOCAL_MEM_FENCE);
 for(uint j=ly;j<T;j+=8)if(by+lx<rows && bx+j<cols)y[(bx+j)*rows+by+lx]=tile[lx][j];
}
