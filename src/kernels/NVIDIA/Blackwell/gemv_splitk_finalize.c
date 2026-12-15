/* OpenCL C 1.2 FP32; second pass, enqueue after partial kernel. */
__kernel void gemv_finalize(__global const float* partial,__global const float* bias,__global float* y,uint M,uint splits,uint has_bias){
 size_t row=get_global_id(0);if(row>=M)return;float a=0;for(uint i=0;i<splits;++i)a+=partial[row*splits+i];y[row]=a+(has_bias?bias[row]:0);
}
