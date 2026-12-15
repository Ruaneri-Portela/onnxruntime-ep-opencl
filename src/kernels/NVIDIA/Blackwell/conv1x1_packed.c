/* NVIDIA/Blackwell | OpenCL C 1.2 | FP32 | Experimental, not benchmarked. */
/*
 * NCHW pointwise Conv, OIHW weights packed by pack_conv1x1_weights.
 * Groups=1, stride=1, dilation=1, no padding; P=H*W.
 * Global (ceil(P/TX)*TX, ceil(ceil(OC/4)/TY)*TY, N).
 * Local (TX, TY, 1). Local bytes = 4*TK*(TX+1) + 16*TK*TY.
 * Output [N,OC,P]; optional bias [OC], optional SiLU. All buffers valid
 * and disjoint; dummy bias when absent. Finite FP32, positive dimensions,
 * checked address products; channel and K tails handled.
 */
#define TX 32
#define TY 4
#define TK 8
#define WG (TX * TY)
typedef size_t idx_t;
#define MAC(a,b,c) fma((b), (c), (a))

__attribute__((reqd_work_group_size(TX, TY, 1)))
__kernel void conv1x1_packed(__global const float *x,
                            __global const float *packed,
                            __global const float *bias,
                            __global float *y,
                            uint N, uint IC, uint OC, uint P,
                            uint has_bias, uint silu) {
    uint lx = get_local_id(0), ly = get_local_id(1);
    uint lid = ly * TX + lx;
    idx_t p0 = (idx_t)get_group_id(0) * TX;
    idx_t block0 = (idx_t)get_group_id(1) * TY;
    idx_t n = get_group_id(2);
    idx_t blocks = OC / 4 + (OC % 4 != 0);
    if (n >= N || p0 >= P || block0 >= blocks)
        return;

    __local float a[TK][TX + 1];
    __local float4 w[TK][TY];
    float4 acc = (float4)(0.0f);
    for (idx_t base = 0; base < IC;) {
        for (uint i = lid; i < TK * TX; i += WG) {
            uint k = i / TX, p = i % TX;
            a[k][p] = k < IC - base && p < P - p0
                ? x[(n * IC + base + k) * P + p0 + p] : 0.0f;
        }
        for (uint i = lid; i < TK * TY; i += WG) {
            uint k = i / TY, c = i % TY;
            w[k][c] = k < IC - base && c < blocks - block0
                ? vload4(0, packed + ((block0 + c) * IC + base + k) * 4)
                : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < TK; ++k)
            acc = MAC(acc, (float4)(a[k][lx]), w[k][ly]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (IC - base <= TK)
            break;
        base += TK;
    }

    if (lx < P - p0 && ly < blocks - block0) {
        idx_t oc = (block0 + ly) * 4;
        for (uint c = 0; c < 4 && c < OC - oc; ++c) {
            float z = acc[c] + (has_bias ? bias[oc + c] : 0.0f);
            y[(n * OC + oc + c) * P + p0 + lx] =
                silu ? z / (1.0f + exp(-z)) : z;
        }
    }
}
