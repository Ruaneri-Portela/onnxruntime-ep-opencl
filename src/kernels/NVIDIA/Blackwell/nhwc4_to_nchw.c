/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * X[N,H,W,ceil(C/4),4] -> Y[N,C,H,W]. Ignore padded lanes.
 * Global (P,ceil(C/4),N), local unspecified; P=H*W.
 * FP32, positive dimensions, disjoint buffers, checked products; no scratch.
 */
typedef size_t idx_t;
__kernel void nhwc4_to_nchw(__global const float *x, __global float *y,
                            uint N, uint C, uint P) {
    idx_t p = get_global_id(0), block = get_global_id(1), n = get_global_id(2);
    idx_t blocks = C / 4 + (C % 4 != 0);
    if (p >= P || block >= blocks || n >= N) return;
    float4 v = vload4(0, x + ((n * P + p) * blocks + block) * 4);
    idx_t c = block * 4;
    for (uint i = 0; i < 4 && i < C - c; ++i)
        y[(n * C + c + i) * P + p] = v[i];
}
