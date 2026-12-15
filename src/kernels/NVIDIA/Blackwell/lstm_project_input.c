/* NVIDIA/Blackwell | OpenCL C 1.2 | FP32 | Experimental, not benchmarked. */
/*
 * IOFC LSTM input projection: X[T,B,I], W[D,4H,I], P[T,B,D,H,4].
 * One workgroup per (output hidden, timestep/batch, direction).
 * Global (H*WG,T*B,D), local (WG,1,1).
 * FP32; positive dims; D=1 or 2. No bias in this stage.
 * Disjoint buffers; checked indices, scratch 16*WG bytes local.
 */
#define WG 128
typedef size_t idx_t;
#define MAC(a,b,c) fma((b), (c), (a))

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void lstm_project_input(__global const float *x,
                                 __global const float *w,
                                 __global float *projection,
                                 uint T, uint B, uint I, uint H, uint D) {
    idx_t j = get_group_id(0), tb = get_group_id(1);
    idx_t d = get_group_id(2);
    uint lane = get_local_id(0);
    if (j >= H || tb >= (idx_t)T * B || d >= D)
        return;

    __local float4 sums[WG];
    float4 acc = (float4)(0.0f);
    for (idx_t k = lane; k < I;) {
        float4 weights;
        for (uint g = 0; g < 4; ++g)
            weights[g] = w[((d * 4 + g) * H + j) * I + k];
        acc = MAC(acc, (float4)(x[tb * I + k]), weights);
        if (I - k <= WG)
            break;
        k += WG;
    }
    sums[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = WG / 2; step != 0; step /= 2) {
        if (lane < step)
            sums[lane] += sums[lane + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0)
        vstore4(sums[0], 0, projection + ((tb * D + d) * H + j) * 4);
}
