/* NVIDIA/Blackwell | OpenCL C 1.2 | FP32 | Experimental, not benchmarked. */
/*
 * ONNX IOFC recurrent weights R[D,4H,H] -> Rpacked[D,H,H,4].
 * Lane order I,O,F,C; each vector contains four gates for output j,
 * recurrent input k. Pack once per immutable weight version.
 * Global (H,H,D), local implementation-selected. D=1 or 2, H>0.
 * Disjoint buffers, finite FP32; exactly D*H*H*4 floats output.
 */
typedef size_t idx_t;

__kernel void lstm_pack_recurrent(__global const float *r,
                                  __global float *packed,
                                  uint H, uint D) {
    idx_t j = get_global_id(0);
    idx_t k = get_global_id(1);
    idx_t d = get_global_id(2);
    if (j >= H || k >= H || d >= D)
        return;

    float4 gates;
    for (uint g = 0; g < 4; ++g)
        gates[g] = r[((d * 4 + g) * H + j) * H + k];
    vstore4(gates, 0, packed + ((d * H + k) * H + j) * 4);
}
