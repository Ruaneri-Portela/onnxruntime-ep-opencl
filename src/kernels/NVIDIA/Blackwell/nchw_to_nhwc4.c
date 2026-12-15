/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * X[N,C,H,W] -> Y[N,H,W,ceil(C/4),4], padded lanes zero.
 * P=H*W; global (P,ceil(C/4),N), local unspecified.
 * FP32, positive dimensions, disjoint buffers, checked address products.
 * No local or scratch memory. Inverse conversion is a separate program.
 */
typedef size_t idx_t;
__kernel void nchw_to_nhwc4(__global const float *x, __global float *y,
                            uint N, uint C, uint P) {
    idx_t p = get_global_id(0), block = get_global_id(1), n = get_global_id(2);
    idx_t blocks = C / 4 + (C % 4 != 0);
    if (p >= P || block >= blocks || n >= N) return;
    idx_t c = block * 4;
    float4 v = (float4)(0.0f);
    for (uint i = 0; i < 4 && i < C - c; ++i)
        v[i] = x[(n * C + c + i) * P + p];
    vstore4(v, 0, y + ((n * P + p) * blocks + block) * 4);
}
