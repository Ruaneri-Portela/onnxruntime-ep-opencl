# Why Winograd F(2×2,3×3) is not adopted yet

[English](winograd.md) · [Português (Brasil)](winograd.pt-BR.md)

[Home](../README.md) · [Results](yolo-performance.md) · [Log](iterations.md)

This is a design record, not a measured result. The conclusion is that the
simple Winograd variant is not projected to clearly beat the current implicit
GEMM, and that a complete implementation would need a larger register-blocked
kernel than this round's budget allows.

## The math

For a 3×3 convolution with `IC` input and `OC` output channels, the F(2,3)
decomposition replaces `4 outputs × 9 · IC` MACs with `16 · IC` MACs in the
transform domain, i.e. 2.25× fewer multiplies. The input transform
`V = BᵀdB` costs 32 adds per tile per channel; the output transform
`Y = AᵀMA` costs ~24 adds per tile per output channel.

## Evaluated layouts

| Layout | Accumulators per lane | Local V reads per channel | FMAs per channel | FMA/read ratio |
|---|---:|---:|---:|---:|
| lane = (p, tile) | 16 | 16 | 16 | 1.0 |
| lane = (p, 4 channels) | 64 | 16 | 64 | 3.2 |
| lane = (p, 8 channels) | 128 | 16 | 128 | 5.3 |
| Current GEMM | 64 | 4 X + 1 weight | 512 | ~12.8 |

The current implicit GEMM reuses X and weights in registers across 16 channel
rows; in Winograd each lane must re-read `V[p][tile]` for every channel, which
presses local memory and lowers FMA density. In addition, the V transform uses
only 16 of 128 lanes, and every channel needs synchronization barriers (2 per
channel block), against 2 per 8-channel tile today.

## Weight transform cost

The requested per-session cache would avoid repeating `U = GgGᵀ` every frame,
but it stores 16/9 ≈ 1.78× more values than the original weight (4×4 versus
3×3 per channel pair). On YOLO that would add hundreds of MiB of device
memory; the cache would have to be invalidated when ORT releases the weight
buffer, which requires integration with `release_resident_buffer`.

## Conclusion

The kernel was implemented behind `OPENCL_EP_WINOGRAD=1` and passed the FP32
models on both GPUs. In five interleaved pairs on the RTX, the median
direct/Winograd ratio was 0.925: about 8% slower. One earlier batch favored
it, but the machine varies a lot between processes. It also diverged on
quantized graphs (requantization amplifies rounding), so it is disabled when
a QuantizeLinear is present. It stays opt-in and direct GEMM remains the
default. To pay off it would need bank-padded V, explicit vectorization and
fewer barriers - a project of its own.
