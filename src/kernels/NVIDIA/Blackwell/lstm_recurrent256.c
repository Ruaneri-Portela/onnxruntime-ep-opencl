/* NVIDIA/Blackwell | OpenCL C 1.2 | FP32 | Experimental, not benchmarked. */
/*
 * Specialized ONNX LSTM, hidden=256, layout=0, IOFC, default activations,
 * no peepholes/clip/input-forget/sequence_lens. D=1 forward or D=2 bidirectional.
 * P[T,B,D,256,4], Rpacked[D,256,256,4], bias[D,8*256],
 * initial H/C[D,B,256], Y[T,D,B,256], Y_h/Y_c[D,B,256].
 * Global (256,B,D), local (256,1,1); local 1024 bytes.
 * Optional initial states and bias must be zero-filled by host when absent.
 * All buffers disjoint and valid; T,B>0; finite FP32; checked index products.
 * Requires actual kernel/device max workgroup >=256; not universal fallback.
 */
#define H 256
typedef size_t idx_t;
#define MAC(a,b,c) fma((b), (c), (a))

__attribute__((reqd_work_group_size(H, 1, 1)))
__kernel void lstm_recurrent256(__global const float *projection,
                                __global const float *r,
                                __global const float *bias,
                                __global const float *h0,
                                __global const float *c0,
                                __global float *y,
                                __global float *yh,
                                __global float *yc,
                                uint T, uint B, uint D) {
    uint j = get_local_id(0);
    idx_t b = get_group_id(1), d = get_group_id(2);
    if (b >= B || d >= D)
        return;

    __local float h[H];
    idx_t state = (d * B + b) * H + j;
    float cell = c0[state];
    h[j] = h0[state];
    float4 bv;
    for (uint g = 0; g < 4; ++g)
        bv[g] = bias[(d * 8 + g) * H + j]
              + bias[(d * 8 + g + 4) * H + j];

    for (uint step = 0; step < T; ++step) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint t = d == 1 ? T - 1 - step : step;
        float4 gates = vload4(0, projection + ((((idx_t)t * B + b) * D + d) * H + j) * 4);
        gates += bv;
        for (uint k = 0; k < H; ++k) {
            float4 w = vload4(0, r + ((d * H + k) * H + j) * 4);
            gates = MAC(gates, (float4)(h[k]), w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float i = 1.0f / (1.0f + exp(-gates.s0));
        float o = 1.0f / (1.0f + exp(-gates.s1));
        float f = 1.0f / (1.0f + exp(-gates.s2));
        cell = f * cell + i * tanh(gates.s3);
        float next = o * tanh(cell);
        h[j] = next;
        y[(((idx_t)t * D + d) * B + b) * H + j] = next;
    }
    yh[state] = h[j];
    yc[state] = cell;
}
