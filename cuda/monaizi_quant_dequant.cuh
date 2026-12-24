#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace monaizi {

// Exact UE8M0 decode: 255 -> 0.0f, e -> 2^(e - 127)
__device__ __forceinline__ float decode_ue8m0(uint8_t e) {
    uint32_t bits = (e == 255u) ? 0u : (static_cast<uint32_t>(e) << 23);
    return __uint_as_float(bits);
}

// Branchless register-only FP4 E2M1 decode
__device__ __forceinline__ float decode_fp4_e2m1_fast(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag  = nib & 7u;
    uint32_t norm_bits = (((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22);
    uint32_t bits = (mag >= 2u) ? norm_bits : ((mag == 1u) ? (126u << 23) : 0u);
    return __uint_as_float(sign | bits);
}

// Exact branchless FP8 E4M3FN -> float (4 ALU instructions, zero branches, zero memory)
// Exact 0-ULP for all 254 finite FP8 E4M3FN byte values (0x7F/0xFF -> 0.0f).
__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t b) {
    uint32_t ab = static_cast<uint32_t>(b) & 0x7Fu;
    float v = __uint_as_float((ab + 0x3C0u) << 20);
    v = (ab < 8u) ? ((v - 0.0078125f) * 2.0f) : v;
    v = (ab == 0x7Fu) ? 0.0f : v;
    uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    return __uint_as_float(__float_as_uint(v) | sign);
}

__device__ __forceinline__ float fast_round_scale_pow2(float val) {
    uint32_t bits = __float_as_uint(val);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    int ceiled = exp + (mant != 0u ? 1 : 0);
    int out_e = max(1, min(254, ceiled + 127));
    return __uint_as_float(static_cast<uint32_t>(out_e) << 23);
}

__device__ __forceinline__ float quant_dequant_fp8_e4m3_scalar(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t bits = __float_as_uint(v);
    uint32_t sign = bits & 0x80000000u;
    float av = fabsf(v);
    if (av == 0.0f) return v;
    if (av < 0.015625f) {
        float q = rintf(av * 512.0f) * 0.001953125f;
        return (sign != 0u) ? -q : q;
    }
    uint32_t abits = bits & 0x7FFFFFFFu;
    uint32_t lsb = (abits >> 20) & 1u;
    uint32_t rounded = (abits + 0x7FFFFu + lsb) & 0xFFF00000u;
    if (rounded > 0x43E00000u) rounded = 0x43E00000u;
    return __uint_as_float(sign | rounded);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

} // namespace monaizi
