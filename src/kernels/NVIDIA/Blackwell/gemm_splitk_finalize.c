/* OpenCL C 1.2 FP32; second pass, enqueue after partial kernel. */
/* Second pass: global (N*M,batches), local chosen by driver. Run after
 * partials complete. C is disjoint from scratch; sc>=M*N if batches>1. */
__kernel void gemm_finalize(__global const float* partial,__global float* C,
 uint M,uint N,uint batches,uint splits,ulong sc,float alpha,float beta){
 size_t i=get_global_id(0),b=get_global_id(1),plane=(size_t)M*N;
 if(i>=plane||b>=batches||!splits)return;
 float sum=0;
 for(uint j=0;j<splits;++j)sum+=partial[(b*splits+j)*plane+i];
 size_t dst=b*sc+i;
 C[dst]=alpha*sum+(beta==0?0:beta*C[dst]);
}
