/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * NHWC4 direct convolution, 3x3, stride 1, pad 1, dilation 1, groups 1.
 * X[N,H,W,ceil(IC/4),4], packed weights from pack_conv3x3_nhwc4.
 * Y[N,H,W,ceil(OC/4),4], padded output lanes zero, optional bias/SiLU.
 * Global (W*H,ceil(OC/4),N), local unspecified. No local or scratch memory.
 * Positive dimensions; finite inputs including zero padding lanes; checked
 * signed coordinates and products; disjoint buffers and valid dummy bias.
 */
typedef size_t idx_t;
typedef long coord_t;
#define MAC(a,b,c) fma((b),(c),(a))
__kernel void conv3x3_nhwc4(__global const float *x,
                           __global const float *packed,
                           __global const float *bias, __global float *y,
                           uint N, uint IC, uint OC, uint H, uint W,
                           uint has_bias, uint silu) {
    idx_t p = get_global_id(0), ob = get_global_id(1), n = get_global_id(2);
    idx_t P = (idx_t)H * W;
    idx_t iblocks = IC / 4 + (IC % 4 != 0);
    idx_t oblocks = OC / 4 + (OC % 4 != 0);
    if (p >= P || ob >= oblocks || n >= N) return;
    coord_t row = (coord_t)(p / W), col = (coord_t)(p % W);
    float4 acc = (float4)(0.0f);
    for (uint ky = 0; ky < 3; ++ky) {
        coord_t iy = row + (coord_t)ky - 1;
        if (iy < 0 || iy >= (coord_t)H) continue;
        for (uint kx = 0; kx < 3; ++kx) {
            coord_t ix = col + (coord_t)kx - 1;
            if (ix < 0 || ix >= (coord_t)W) continue;
            idx_t tap = ky * 3 + kx;
            for (idx_t ib = 0; ib < iblocks; ++ib) {
                float4 z = vload4(0, x + (((n * H + (idx_t)iy) * W +
                                           (idx_t)ix) * iblocks + ib) * 4);
                __global const float *w = packed + ((ob * 9 + tap) * iblocks + ib) * 16;
                acc = MAC(acc, (float4)(z.s0), vload4(0, w));
                acc = MAC(acc, (float4)(z.s1), vload4(1, w));
                acc = MAC(acc, (float4)(z.s2), vload4(2, w));
                acc = MAC(acc, (float4)(z.s3), vload4(3, w));
            }
        }
    }
    idx_t oc = ob * 4;
    for (uint j = 0; j < 4; ++j) {
        if (j >= OC - oc) acc[j] = 0.0f;
        else {
            float z = acc[j] + (has_bias ? bias[oc + j] : 0.0f);
            acc[j] = silu ? z / (1.0f + exp(-z)) : z;
        }
    }
    vstore4(acc, 0, y + ((n * P + p) * oblocks + ob) * 4);
}
