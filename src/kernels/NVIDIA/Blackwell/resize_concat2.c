/* NVIDIA/Blackwell | OpenCL C 1.2 | standalone candidate; not benchmarked. */
/*
 * NCHW: concatenate nearest-neighbor integer upsample A with B at channel axis.
 * A[N,CA,H,W], B[N,CB,H*SY,W*SX]; output [N,CA+CB,H*SY,W*SX].
 * Asymmetric/floor integer scale SX,SY>=1 only. Global (OH*OW,CA+CB,N).
 * Local unspecified. Positive dimensions, checked products/sums, disjoint
 * FP32 buffers; no scratch. Bit-preserving copy (no arithmetic on values).
 */
typedef size_t idx_t;
__kernel void resize_concat2(__global const float *a, __global const float *b,
                             __global float *y, uint N, uint CA, uint CB,
                             uint H, uint W, uint SY, uint SX) {
    idx_t p = get_global_id(0), c = get_global_id(1), n = get_global_id(2);
    idx_t oh = (idx_t)H * SY, ow = (idx_t)W * SX, P = oh * ow;
    idx_t channels = (idx_t)CA + CB;
    if (p >= P || c >= channels || n >= N) return;
    float z;
    if (c < CA) {
        idx_t iy = (p / ow) / SY, ix = (p % ow) / SX;
        z = a[((n * CA + c) * H + iy) * W + ix];
    } else z = b[(n * CB + c - CA) * P + p];
    y[(n * channels + c) * P + p] = z;
}
