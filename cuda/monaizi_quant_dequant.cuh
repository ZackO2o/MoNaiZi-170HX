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

// 1-instruction warp-shuffle FP4 E2M1 LUT helper!
// Each lane initializes `lut_reg = init_fp4_shfl_lut(lane)` once before the loop.
__device__ __forceinline__ float init_fp4_shfl_lut(int lane) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[lane & 15];
}

__device__ __forceinline__ float decode_fp4_shfl(float lut_reg, uint32_t nib) {
    return __shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>(nib & 15u), 16);
}

// Branchless register-only FP4 E2M1 decode (for non-warp-uniform contexts like dequant kernel)
__device__ __forceinline__ float decode_fp4_e2m1_fast(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag  = nib & 7u;
    uint32_t norm_bits = (((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22);
    uint32_t bits = (mag >= 2u) ? norm_bits : ((mag == 1u) ? (126u << 23) : 0u);
    return __uint_as_float(sign | bits);
}

// Exact branchless FP8 E4M3FN -> float (4 ALU instructions, ZERO branches, ZERO memory!)
// Exact 0-ULP for all 254 finite FP8 E4M3FN byte values (0x7F/0xFF -> 0.0f).
__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t b) {
    uint32_t ab = static_cast<uint32_t>(b) & 0x7Fu;
    float v = __uint_as_float((ab + 0x3C0u) << 20);
    v = (ab < 8u) ? ((v - 0.0078125f) * 2.0f) : v;
    v = (ab == 0x7Fu) ? 0.0f : v;
    uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    return __uint_as_float(__float_as_uint(v) | sign);
}

__device__ __forceinline__ float dot4_fp8_bf16(uint32_t w4, __nv_bfloat162 x01, __nv_bfloat162 x23) {
    float2 f01 = __bfloat1622float2(x01);
    float2 f23 = __bfloat1622float2(x23);
    float acc = decode_fp8_e4m3fn(static_cast<uint8_t>(w4)) * f01.x;
    acc = fmaf(decode_fp8_e4m3fn(static_cast<uint8_t>(w4 >> 8)),  f01.y, acc);
    acc = fmaf(decode_fp8_e4m3fn(static_cast<uint8_t>(w4 >> 16)), f23.x, acc);
    acc = fmaf(decode_fp8_e4m3fn(static_cast<uint8_t>(w4 >> 24)), f23.y, acc);
    return acc;
}

__device__ __forceinline__ float dot8_fp4_shfl_bf16(
    float lut_reg,
    uint32_t w8,
    __nv_bfloat162 x01, __nv_bfloat162 x23,
    __nv_bfloat162 x45, __nv_bfloat162 x67
) {
    float2 f01 = __bfloat1622float2(x01);
    float2 f23 = __bfloat1622float2(x23);
    float2 f45 = __bfloat1622float2(x45);
    float2 f67 = __bfloat1622float2(x67);
    float acc = decode_fp4_shfl(lut_reg, w8) * f01.x;
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 4),  f01.y, acc);
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 8),  f23.x, acc);
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 12), f23.y, acc);
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 16), f45.x, acc);
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 20), f45.y, acc);
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 24), f67.x, acc);
    acc = fmaf(decode_fp4_shfl(lut_reg, w8 >> 28), f67.y, acc);
    return acc;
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

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

} // namespace monaizi
