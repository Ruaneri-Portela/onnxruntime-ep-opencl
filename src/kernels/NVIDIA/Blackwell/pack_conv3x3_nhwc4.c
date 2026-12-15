/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * W[OC,IC,3,3] -> packed[ceil(OC/4),9,ceil(IC/4),4,4].
 * Last dimensions input lane, output lane. Zero padding in both axes.
 * Global (ceil(IC/4)*4,9,ceil(OC/4)), local unspecified.
 * Positive dimensions; checked products, disjoint FP32 buffers, no scratch.
 */
typedef size_t idx_t;
__kernel void pack_conv3x3_nhwc4(__global const float *w, __global float *packed,
                                uint IC, uint OC) {
    idx_t k = get_global_id(0), tap = get_global_id(1), ob = get_global_id(2);
    idx_t iblocks = IC / 4 + (IC % 4 != 0);
    idx_t oblocks = OC / 4 + (OC % 4 != 0);
    if (k >= iblocks * 4 || tap >= 9 || ob >= oblocks) return;
    float4 v = (float4)(0.0f);
    idx_t oc = ob * 4;
    if (k < IC)
        for (uint j = 0; j < 4 && j < OC - oc; ++j)
            v[j] = w[((oc + j) * IC + k) * 9 + tap];
    vstore4(v, 0, packed + ((ob * 9 + tap) * iblocks * 4 + k) * 4);
}
