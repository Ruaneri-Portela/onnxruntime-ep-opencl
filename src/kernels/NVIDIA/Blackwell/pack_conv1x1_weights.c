/* NVIDIA/Blackwell | OpenCL C 1.2 | FP32 | Experimental, not benchmarked. */
/*
 * Transform weights [OC, IC] into [ceil(OC/4), IC, 4].
 * Padded output channels are zero. Pack once per immutable weight version.
 * Global: (IC, ceil(OC/4)); local: implementation-selected.
 * Arguments: disjoint FP32 buffers, positive uint IC/OC; checked products.
 * No scratch or local memory; output capacity = ceil(OC/4)*IC*4 floats.
 */
typedef size_t idx_t;

__kernel void pack_conv1x1_weights(__global const float *weights,
                                  __global float *packed,
                                  uint IC, uint OC) {
    idx_t k = get_global_id(0);
    idx_t block = get_global_id(1);
    if (k >= IC || block >= OC / 4 + (OC % 4 != 0))
        return;

    idx_t oc = block * 4;
    float4 result = (float4)(0.0f);
    for (uint lane = 0; lane < 4 && lane < OC - oc; ++lane)
        result[lane] = weights[(oc + lane) * IC + k];

    vstore4(result, 0, packed + (block * IC + k) * 4);
}
