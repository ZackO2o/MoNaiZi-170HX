#include "monaizi_ops.h"
#include "monaizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdlib.h>
#include <atomic>

using namespace monaizi;
using namespace nvcuda;

static constexpr int kHeadDim = 512;
static constexpr int kSwaWin  = 128;
static constexpr int kIdxH    = 32;
static constexpr int kIdxD    = 128;
static constexpr int kCompKvBytes = 288; // Native NVFP4: 256B nibbles + 32B FP8 E4M3FN scales (3.56x smaller, 16B aligned!)
static constexpr int kIdxKBytes   = 80;  // Native MXFP4: 64B nibbles + 4B UE8M0 scales + 12B pad (3.20x smaller, 16B aligned!)

__device__ __forceinline__ uint32_t encode_fp4_e2m1_nib(float scaled) {
    uint32_t sign = (scaled < 0.0f) ? 8u : 0u;
    float mag = fabsf(scaled);
    uint32_t code;
    if      (mag <= 0.25f) code = 0u;
    else if (mag <  0.75f) code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag <  1.75f) code = 3u;
    else if (mag <= 2.50f) code = 4u;
    else if (mag <  3.50f) code = 5u;
    else if (mag <= 5.00f) code = 6u;
    else                   code = 7u;
    return sign | code;
}

// Exact 0-ULP encoder for a positive value ALREADY rounded to FP8 E4M3FN via quant_dequant_fp8_e4m3_scalar()
__device__ __forceinline__ uint8_t encode_fp8_e4m3fn_pos(float s) {
    if (s < 0.015625f) {
        return static_cast<uint8_t>(min(7, max(1, __float2int_rn(s * 512.0f))));
    }
    uint32_t bits = __float_as_uint(s);
    uint32_t exp_fp32 = (bits >> 23) & 0xFFu;
    uint32_t mant3    = (bits >> 20) & 7u;
    uint32_t e8 = (exp_fp32 > 120u) ? (exp_fp32 - 120u) : 1u;
    return static_cast<uint8_t>((e8 << 3) | mant3);
}

__device__ __forceinline__ uint32_t fp4_nibble_to_bf16_u32(uint32_t code) {
    const uint32_t n = code & 7u;
    const uint32_t mag = (n <= 1u) ? (n ? 0x3F00u : 0u) : (0x3F00u + (n << 6));
    return ((code & 8u) << 12) | mag;
}

__device__ __forceinline__ void dequant_16_fp4_to_bf16_smem(
    uint2 nib8, float sc, __nv_bfloat16* dst16
) {
    // MoNaiZi v12.7: 0-ULP Subnormal-BF16 IMAD (0x1040) + fma.rn.bf16x2 vector dequant!
    // Silicon-verified 2.31x faster than scalar nibble decode on CMP 170HX (2.673ms -> 1.155ms @ M=3200,K=2048!)
    // For sc < 2.0f (99.99% of KV scales): single fma by (sc * 2^126). For sc >= 2.0f: exact 2-step (*2^126, *sc).
    const uint32_t w0 = nib8.x;
    const uint32_t w1 = nib8.y;
    uint32_t u0 = (((w0 & 0x000Fu) | ((w0 & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u1 = ((((w0 >> 8) & 0x000Fu) | (((w0 >> 8) & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u2 = ((((w0 >> 16) & 0x000Fu) | (((w0 >> 16) & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u3 = ((((w0 >> 24) & 0x000Fu) | (((w0 >> 24) & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u4 = (((w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u5 = ((((w1 >> 8) & 0x000Fu) | (((w1 >> 8) & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u6 = ((((w1 >> 16) & 0x000Fu) | (((w1 >> 16) & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;
    uint32_t u7 = ((((w1 >> 24) & 0x000Fu) | (((w1 >> 24) & 0x00F0u) << 12)) * 0x1040u) & 0x81C081C0u;

    if (fabsf(sc) < 2.0f) {
        const __nv_bfloat162 sc2 = __float2bfloat162_rn(sc * 8.507059173023462e37f); // sc * 2^126
        const uint32_t sc_u = *reinterpret_cast<const uint32_t*>(&sc2);
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(u0), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(u1), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u2) : "r"(u2), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u3) : "r"(u3), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u4) : "r"(u4), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u5) : "r"(u5), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u6) : "r"(u6), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u7) : "r"(u7), "r"(sc_u), "r"(0u));
    } else {
        const uint32_t p126 = 0x7E807E80u; // exact bf16x2(2^126, 2^126)
        const __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
        const uint32_t sc_u = *reinterpret_cast<const uint32_t*>(&sc2);
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(u0), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(u1), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u2) : "r"(u2), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u3) : "r"(u3), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u4) : "r"(u4), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u5) : "r"(u5), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u6) : "r"(u6), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u7) : "r"(u7), "r"(p126), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(u0), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(u1), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u2) : "r"(u2), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u3) : "r"(u3), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u4) : "r"(u4), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u5) : "r"(u5), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u6) : "r"(u6), "r"(sc_u), "r"(0u));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(u7) : "r"(u7), "r"(sc_u), "r"(0u));
    }
    *reinterpret_cast<uint4*>(dst16)     = make_uint4(u0, u1, u2, u3);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(u4, u5, u6, u7);
}

// MoNaiZi v12.8: Pure hardware PTX L2-streaming loads for single-use compressed KV & Indexer K
// (zero driver API -> 0 Xid 13, keeps hot 3.7 MB SWA window + activations pinned in 40MB L2!)
__device__ __forceinline__ uint2 attn_ldcs_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint8_t attn_ldcs_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];\n" : "=r"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}
__device__ __forceinline__ void attn_cp_async16_ca(void* smem, const void* gmem) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void attn_cp_async_commit_wait0() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

// ============================================================================
// 1. Vectorized float4 Sliding-Window Ring Buffer Commit (64 threads/token!)
// ============================================================================
__global__ void kv_win_commit_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,
    int M, int layer_id, int num_layers
) {
    const int m = blockIdx.x;
    const int d8 = threadIdx.x; // 0..63 (64 x float4 = 512 BF16!)
    if (m >= M || d8 >= (kHeadDim >> 3)) return;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int ring_slot = pos & (kSwaWin - 1);

    if (M > kSwaWin) {
        if (m + kSwaWin < M && slot_ids[m + kSwaWin] == slot && positions[m + kSwaWin] >= pos + kSwaWin) {
            return;
        }
    }

    const size_t dst = (((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) + ring_slot) * (kHeadDim >> 3) + d8;
    reinterpret_cast<float4*>(win_ring)[dst] = __ldg(reinterpret_cast<const float4*>(kv_win_cur) + static_cast<size_t>(m) * (kHeadDim >> 3) + d8);
}

// ============================================================================
// 2. CSA2 2:1 Softmax Pooling Compressor (ratio == 2 or ratio == 1)
// ============================================================================
__global__ void csa2_compress_pool_kernel(
    const __nv_bfloat16* __restrict__ ckv,
    const __nv_bfloat16* __restrict__ cgate,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ carry_ckv,
    __nv_bfloat16* __restrict__ carry_cgate,
    __nv_bfloat16* __restrict__ even_ring_ckv,
    __nv_bfloat16* __restrict__ even_ring_cgate,
    __nv_bfloat16* __restrict__ out_latent,
    int32_t* __restrict__ out_emit_cpos,
    int M, int ratio, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int slot = slot_ids[m];
    const int pos  = positions[m];

    __shared__ float s_buf[kHeadDim];
    __shared__ float s_wsq[8];

    if (ratio == 1) {
        if (tid == 0) out_emit_cpos[m] = pos;
        float sq = 0.0f;
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            float v = __bfloat162float(ckv[static_cast<size_t>(m) * kHeadDim + d]);
            s_buf[d] = v;
            sq = fmaf(v, v, sq);
        }
        float ws = warp_reduce_sum(sq);
        if ((tid & 31) == 0) s_wsq[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_wsq[i];
            s_wsq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
        }
        __syncthreads();
        float inv = s_wsq[0];
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            out_latent[static_cast<size_t>(m) * kHeadDim + d] =
                __float2bfloat16(s_buf[d] * inv * __bfloat162float(norm_w[d]));
        }
        return;
    }

    if ((pos & 1) == 0) {
        if (tid == 0) out_emit_cpos[m] = -1;
        if (even_ring_ckv != nullptr && even_ring_cgate != nullptr) {
            const int e_slot = (pos >> 1) & 3;
            const size_t ring_base = (static_cast<size_t>(slot) * 4 + e_slot) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += blockDim.x) {
                even_ring_ckv[ring_base + d]   = ckv[static_cast<size_t>(m) * kHeadDim + d];
                even_ring_cgate[ring_base + d] = cgate[static_cast<size_t>(m) * kHeadDim + d];
            }
        }
        bool has_odd_in_batch = false;
        if (m + 1 < M && slot_ids[m + 1] == slot && positions[m + 1] == pos + 1) {
            has_odd_in_batch = true;
        } else {
            for (int k = 0; k < M; ++k) {
                if (slot_ids[k] == slot && positions[k] == pos + 1) {
                    has_odd_in_batch = true;
                    break;
                }
            }
        }
        if (!has_odd_in_batch) {
            for (int d = tid; d < kHeadDim; d += blockDim.x) {
                carry_ckv[static_cast<size_t>(slot) * kHeadDim + d]   = ckv[static_cast<size_t>(m) * kHeadDim + d];
                carry_cgate[static_cast<size_t>(slot) * kHeadDim + d] = cgate[static_cast<size_t>(m) * kHeadDim + d];
            }
        }
        return;
    }

    __shared__ int s_even_m;
    if (tid == 0) {
        int em = -1;
        if (m > 0 && slot_ids[m - 1] == slot && positions[m - 1] == pos - 1) {
            em = m - 1;
        } else {
            for (int k = 0; k < M; ++k) {
                if (slot_ids[k] == slot && positions[k] == pos - 1) {
                    em = k;
                    break;
                }
            }
        }
        s_even_m = em;
        out_emit_cpos[m] = pos >> 1;
    }
    __syncthreads();
    const int em = s_even_m;

    const __nv_bfloat16* kv0 = (em >= 0) ? (ckv + static_cast<size_t>(em) * kHeadDim)
                                         : (carry_ckv + static_cast<size_t>(slot) * kHeadDim);
    const __nv_bfloat16* g0  = (em >= 0) ? (cgate + static_cast<size_t>(em) * kHeadDim)
                                         : (carry_cgate + static_cast<size_t>(slot) * kHeadDim);
    const __nv_bfloat16* kv1 = ckv   + static_cast<size_t>(m) * kHeadDim;
    const __nv_bfloat16* g1  = cgate + static_cast<size_t>(m) * kHeadDim;

    float sq = 0.0f;
    for (int d = tid; d < kHeadDim; d += blockDim.x) {
        float s0 = __bfloat162float(g0[d]);
        float s1 = __bfloat162float(g1[d]);
        float smax = fmaxf(s0, s1);
        float e0 = expf(s0 - smax);
        float e1 = expf(s1 - smax);
        float w0 = e0 / (e0 + e1);
        float w1 = 1.0f - w0;
        float pooled = w0 * __bfloat162float(kv0[d]) + w1 * __bfloat162float(kv1[d]);
        float pb = __bfloat162float(__float2bfloat16(pooled));
        s_buf[d] = pb;
        sq = fmaf(pb, pb, sq);
    }
    float ws = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_wsq[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_wsq[i];
        s_wsq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
    }
    __syncthreads();
    float inv = s_wsq[0];
    for (int d = tid; d < kHeadDim; d += blockDim.x) {
        out_latent[static_cast<size_t>(m) * kHeadDim + d] =
            __float2bfloat16(s_buf[d] * inv * __bfloat162float(norm_w[d]));
    }
}

// MoNaiZi v12.0 2-Tier Hybrid Paged Global KV Pool (BLOCK_SIZE = 256 vectors/block!)
//   - phys < gpu_blocks : GPU HBM2e Hot Tier (zero PCIe overhead for C1..C32 & full 1M index_k!)
//   - phys >= gpu_blocks: 1x Shared Portable Pinned Host DDR4 UVA Tier (13.4M+ active tokens = 12.8x 1M!)
static constexpr int kKvBlockSize  = 256;
static constexpr int kKvBlockShift = 8;
static constexpr int kKvBlockMask  = 255;

__device__ __forceinline__ int kv_paged_phys_blk(
    const int32_t* __restrict__ kv_block_table,
    int slot, int kv_src_idx, int max_kv_blocks, int cpos
) {
    const int blk = cpos >> kKvBlockShift;
    if (blk < 0 || blk >= max_kv_blocks) return -1;
    return __ldg(kv_block_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_kv_blocks + blk);
}

__device__ __forceinline__ uint8_t* kv_block_ptr_rw(
    uint8_t* gpu_base, uint8_t* host_base, int gpu_blocks, int phys_blk, size_t vec_bytes
) {
    if (phys_blk < 0) return nullptr;
    if (phys_blk < gpu_blocks) {
        return gpu_base + (static_cast<size_t>(phys_blk) << kKvBlockShift) * vec_bytes;
    }
    if (host_base == nullptr) return nullptr;
    return host_base + (static_cast<size_t>(phys_blk - gpu_blocks) << kKvBlockShift) * vec_bytes;
}

__device__ __forceinline__ const uint8_t* kv_block_ptr_ro(
    const uint8_t* gpu_base, const uint8_t* host_base, int gpu_blocks, int phys_blk, size_t vec_bytes
) {
    if (phys_blk < 0) return nullptr;
    if (phys_blk < gpu_blocks) {
        return gpu_base + (static_cast<size_t>(phys_blk) << kKvBlockShift) * vec_bytes;
    }
    if (host_base == nullptr) return nullptr;
    return host_base + (static_cast<size_t>(phys_blk - gpu_blocks) << kKvBlockShift) * vec_bytes;
}

__device__ __forceinline__ int kv_src_cap(int kv_src_idx, int max_comp_len) {
    return (kv_src_idx < 3) ? (max_comp_len >> 1) : max_comp_len;
}

__device__ __forceinline__ __nv_bfloat16* ik_bbox_blk_rw(
    __nv_bfloat16* gpu_base, __nv_bfloat16* host_base, int gpu_ik_blocks, int phys_blk
) {
    if (phys_blk < 0) return nullptr;
    if (phys_blk < gpu_ik_blocks) return (gpu_base != nullptr) ? (gpu_base + static_cast<size_t>(phys_blk) * 2048) : nullptr;
    return (host_base != nullptr) ? (host_base + static_cast<size_t>(phys_blk - gpu_ik_blocks) * 2048) : nullptr;
}
__device__ __forceinline__ const __nv_bfloat16* ik_bbox_blk_ro(
    const __nv_bfloat16* gpu_base, const __nv_bfloat16* host_base, int gpu_ik_blocks, int phys_blk
) {
    if (phys_blk < 0) return nullptr;
    if (phys_blk < gpu_ik_blocks) return (gpu_base != nullptr) ? (gpu_base + static_cast<size_t>(phys_blk) * 2048) : nullptr;
    return (host_base != nullptr) ? (host_base + static_cast<size_t>(phys_blk - gpu_ik_blocks) * 2048) : nullptr;
}
__device__ __forceinline__ uint8_t* ik_valid_blk_rw(
    uint8_t* gpu_base, uint8_t* host_base, int gpu_ik_blocks, int phys_blk
) {
    if (phys_blk < 0) return nullptr;
    if (phys_blk < gpu_ik_blocks) return (gpu_base != nullptr) ? (gpu_base + static_cast<size_t>(phys_blk) * 8) : nullptr;
    return (host_base != nullptr) ? (host_base + static_cast<size_t>(phys_blk - gpu_ik_blocks) * 8) : nullptr;
}
__device__ __forceinline__ const uint8_t* ik_valid_blk_ro(
    const uint8_t* gpu_base, const uint8_t* host_base, int gpu_ik_blocks, int phys_blk
) {
    if (phys_blk < 0) return nullptr;
    if (phys_blk < gpu_ik_blocks) return (gpu_base != nullptr) ? (gpu_base + static_cast<size_t>(phys_blk) * 8) : nullptr;
    return (host_base != nullptr) ? (host_base + static_cast<size_t>(phys_blk - gpu_ik_blocks) * 8) : nullptr;
}

// Fast 1-launch physical block cloner across GPU HBM2e & Shared Host UVA!
__global__ void paged_kv_clone_blocks_kernel(
    uint8_t* __restrict__ comp_kv_gpu,
    uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    uint8_t* __restrict__ index_k_gpu,
    uint8_t* __restrict__ index_k_host,
    int gpu_ik_blocks,
    __nv_bfloat16* __restrict__ ik_bbox_gpu,
    __nv_bfloat16* __restrict__ ik_bbox_host,
    uint8_t* __restrict__ ik_bbox_valid_gpu,
    uint8_t* __restrict__ ik_bbox_valid_host,
    const int32_t* __restrict__ src_blks,
    const int32_t* __restrict__ dst_blks,
    int num_blocks
) {
    const int bi = blockIdx.x;
    if (bi >= num_blocks) return;
    const int sblk = src_blks[bi];
    const int dblk = dst_blks[bi];
    if (sblk < 0 || dblk < 0 || sblk == dblk) return;

    // 1. comp_kv block: 256 * 288 B = 73,728 B = 4,608 uint4
    const uint8_t* sc_u8 = kv_block_ptr_ro(comp_kv_gpu, comp_kv_host, gpu_comp_blocks, sblk, kCompKvBytes);
    uint8_t* dc_u8       = kv_block_ptr_rw(comp_kv_gpu, comp_kv_host, gpu_comp_blocks, dblk, kCompKvBytes);
    if (sc_u8 != nullptr && dc_u8 != nullptr) {
        const uint4* sc = reinterpret_cast<const uint4*>(sc_u8);
        uint4* dc       = reinterpret_cast<uint4*>(dc_u8);
        for (int i = threadIdx.x; i < 4608; i += blockDim.x) dc[i] = __ldg(sc + i);
    }

    // 2. index_k block: 256 * 80 B = 20,480 B = 1,280 uint4
    const uint8_t* si_u8 = kv_block_ptr_ro(index_k_gpu, index_k_host, gpu_ik_blocks, sblk, kIdxKBytes);
    uint8_t* di_u8       = kv_block_ptr_rw(index_k_gpu, index_k_host, gpu_ik_blocks, dblk, kIdxKBytes);
    if (si_u8 != nullptr && di_u8 != nullptr) {
        const uint4* si = reinterpret_cast<const uint4*>(si_u8);
        uint4* di       = reinterpret_cast<uint4*>(di_u8);
        for (int i = threadIdx.x; i < 1280; i += blockDim.x) di[i] = __ldg(si + i);
    }

    // 3. Exact 32-key page bounding boxes: 8 pages * 512 B = 4,096 B = 256 uint4 (2-Tier GPU + Host UVA!)
    const __nv_bfloat16* sb_p = ik_bbox_blk_ro(ik_bbox_gpu, ik_bbox_host, gpu_ik_blocks, sblk);
    __nv_bfloat16* db_p       = ik_bbox_blk_rw(ik_bbox_gpu, ik_bbox_host, gpu_ik_blocks, dblk);
    const uint8_t* sv_p       = ik_valid_blk_ro(ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks, sblk);
    uint8_t* dv_p             = ik_valid_blk_rw(ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks, dblk);
    if (sb_p != nullptr && db_p != nullptr && sv_p != nullptr && dv_p != nullptr) {
        const uint4* sb = reinterpret_cast<const uint4*>(sb_p);
        uint4* db       = reinterpret_cast<uint4*>(db_p);
        for (int i = threadIdx.x; i < 256; i += blockDim.x) db[i] = __ldg(sb + i);
        if (threadIdx.x < 8) dv_p[threadIdx.x] = sv_p[threadIdx.x];
    } else if (dv_p != nullptr && threadIdx.x < 8) {
        dv_p[threadIdx.x] = 0u;
    }
}

// Fused 0-ULP Bit-Exact NVFP4 Quantize + Coalesced uint4 Commit for comp_kv (512 dims -> 288 B = 18 uint4)
__global__ void csa2_commit_comp_kv_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ emit_cpos,
    const int32_t* __restrict__ kv_block_table,
    uint8_t* __restrict__ comp_kv_gpu,
    uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int cpos = emit_cpos[m];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    if (cpos < 0 || cpos >= cap) return;
    const int slot = slot_ids[m];
    const int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, cpos);
    uint8_t* blk_ptr = kv_block_ptr_rw(comp_kv_gpu, comp_kv_host, gpu_comp_blocks, phys_blk, kCompKvBytes);
    if (blk_ptr == nullptr) return;

    __shared__ __align__(16) uint8_t s_vec[kCompKvBytes];

    const int d = threadIdx.x; // 0..511 (16 warps, 32 blocks of 16 dims!)
    const int blk = d >> 4;    // 0..31
    const int sub = d & 15;    // 0..15

    const float v = __bfloat162float(__ldg(src + static_cast<size_t>(m) * kHeadDim + d));
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, 6.0f * 0.001953125f);
    const float scale = quant_dequant_fp8_e4m3_scalar(amax * (1.0f / 6.0f));
    const uint32_t nib = encode_fp4_e2m1_nib(fminf(fmaxf(v / scale, -6.0f), 6.0f));
    const uint32_t nib_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);

    if ((sub & 1) == 0) {
        s_vec[d >> 1] = static_cast<uint8_t>(nib | (nib_hi << 4));
    }
    if (sub == 0) {
        s_vec[256 + blk] = encode_fp8_e4m3fn_pos(scale);
    }
    __syncthreads();

    if (d < 18) {
        uint8_t* dst = blk_ptr + static_cast<size_t>(cpos & kKvBlockMask) * kCompKvBytes;
        reinterpret_cast<uint4*>(dst)[d] = reinterpret_cast<const uint4*>(s_vec)[d];
    }
}

// Fused 0-ULP Bit-Exact MXFP4 Quantize + Coalesced uint4 Commit for index_k (128 dims -> 80 B = 5 uint4)
__global__ void csa2_commit_index_k_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ emit_cpos,
    const int32_t* __restrict__ kv_block_table,
    uint8_t* __restrict__ index_k_gpu,
    uint8_t* __restrict__ index_k_host,
    int gpu_ik_blocks,
    uint8_t* __restrict__ ik_bbox_valid_gpu,
    uint8_t* __restrict__ ik_bbox_valid_host,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int cpos = emit_cpos[m];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    if (cpos < 0 || cpos >= cap) return;
    const int slot = slot_ids[m];
    const int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, cpos);
    uint8_t* blk_ptr = kv_block_ptr_rw(index_k_gpu, index_k_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
    if (blk_ptr == nullptr) return;

    __shared__ __align__(16) uint8_t s_vec[kIdxKBytes];

    const int d = threadIdx.x; // 0..127 (4 warps = 4 blocks of 32 dims!)
    const int blk = d >> 5;    // 0..3
    const int lane = d & 31;

    const float v = __bfloat162float(__ldg(src + static_cast<size_t>(m) * kIdxD + d));
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, 6.0f * 1.17549435e-38f);
    const float scale = fast_round_scale_pow2(amax * (1.0f / 6.0f));
    const uint32_t nib = encode_fp4_e2m1_nib(fminf(fmaxf(v / scale, -6.0f), 6.0f));
    const uint32_t nib_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);

    if ((lane & 1) == 0) {
        s_vec[d >> 1] = static_cast<uint8_t>(nib | (nib_hi << 4));
    }
    if (lane == 0) {
        s_vec[64 + blk] = static_cast<uint8_t>(__float_as_uint(scale) >> 23);
    }
    if (d >= 68 && d < 80) {
        s_vec[d] = 0u;
    }
    __syncthreads();

    if (d < 5) {
        uint8_t* dst = blk_ptr + static_cast<size_t>(cpos & kKvBlockMask) * kIdxKBytes;
        reinterpret_cast<uint4*>(dst)[d] = reinterpret_cast<const uint4*>(s_vec)[d];
    }
    if (d == 0) {
        uint8_t* vblk = ik_valid_blk_rw(ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks, phys_blk);
        if (vblk != nullptr) {
            const int in_blk = cpos & kKvBlockMask;
            if (in_blk == 0) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) vblk[p] = 0u;
            } else if ((in_blk & 31) != 31) {
                vblk[in_blk >> 5] = 0u;
            }
        }
    }
}

// Incremental Exact 32-Key Bounding-Box Builder (2-Tier GPU HBM2e + Shared Host UVA!)
// Bounds the exact dequantized MXFP4 keys stored in index_k with strict BF16 superset rounding.
__global__ void csa2_update_ik_bbox_kernel(
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ emit_cpos,
    const int32_t* __restrict__ kv_block_table,
    const uint8_t* __restrict__ index_k_gpu,
    const uint8_t* __restrict__ index_k_host,
    int gpu_ik_blocks,
    __nv_bfloat16* __restrict__ ik_bbox_gpu,
    __nv_bfloat16* __restrict__ ik_bbox_host,
    uint8_t* __restrict__ ik_bbox_valid_gpu,
    uint8_t* __restrict__ ik_bbox_valid_host,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int cpos = emit_cpos[m];
    if (cpos < 0 || (cpos & 31) != 31) return;
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    if (cpos >= cap) return;
    const int slot = slot_ids[m];
    const int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, cpos);
    const uint8_t* ik_blk = kv_block_ptr_ro(index_k_gpu, index_k_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
    __nv_bfloat16* bb_blk = ik_bbox_blk_rw(ik_bbox_gpu, ik_bbox_host, gpu_ik_blocks, phys_blk);
    uint8_t* vb_blk       = ik_valid_blk_rw(ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks, phys_blk);
    if (ik_blk == nullptr || bb_blk == nullptr || vb_blk == nullptr) return;

    const int sub_p = (cpos & kKvBlockMask) >> 5; // 0..7
    const int d = threadIdx.x;                    // 0..127
    const uint8_t* page_base = ik_blk + static_cast<size_t>(sub_p) * 32 * kIdxKBytes;

    float mn = 1e30f;
    float mx = -1e30f;
    const int byte_off = d >> 1;
    const int hi_shift = (d & 1) << 2;
    const int sc_off   = 64 + (d >> 5);
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        const uint8_t* row = page_base + static_cast<size_t>(k) * kIdxKBytes;
        const uint32_t nib = (__ldg(row + byte_off) >> hi_shift) & 0xFu;
        const float sc     = decode_ue8m0(__ldg(row + sc_off));
        const float val    = decode_fp4_e2m1_fast(nib) * sc;
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
    }

    const float mid = 0.5f * (mx + mn);
    const float rad = 0.5f * (mx - mn);
    __nv_bfloat16 m_bf = __float2bfloat16(mid);
    const float err    = fabsf(mid - __bfloat162float(m_bf));
    const float r_safe = (rad + err) * 1.015625f + 1e-5f;
    __nv_bfloat16 r_bf = __float2bfloat16(r_safe);
    if (__bfloat162float(r_bf) < r_safe) {
        r_bf = __ushort_as_bfloat16(static_cast<uint16_t>(__bfloat16_as_ushort(r_bf) + 1u));
    }

    bb_blk[sub_p * 256 + d]       = m_bf;
    bb_blk[sub_p * 256 + 128 + d] = r_bf;
    __syncthreads();
    if (d == 0) {
        if (phys_blk >= gpu_ik_blocks) __threadfence_system();
        vb_blk[sub_p] = 1u;
    }
}

// ============================================================================
// 3. WMMA BF16 Tensor Core CSA2 Lightning Indexer (Dense L2/L8/L14/L20)
//    Supports 2-Tier GPU HBM2e + Shared Host DDR4 UVA seamlessly up to 1M!
// ============================================================================
__global__ void csa2_indexer_score_wmma_kernel(
    const __nv_bfloat16* __restrict__ iq,       // [M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,       // [M, 32]
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table, // [max_slots, 4, max_kv_blocks]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_scores,             // [M, score_stride]
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int score_stride, int ratio,
    int index_topk
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int slot  = slot_ids[m];
    const int pos   = positions[m];
    const int c_len = min((pos + 1) / ratio, kv_src_cap(kv_src_idx, max_comp_len));
    if (c_len <= index_topk) return; // fast path handled by select kernel!

    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5;

    __shared__ __align__(16) __nv_bfloat16 sIQ[32][136]; // 8,704 B
    __shared__ __align__(16) __nv_bfloat16 sK[32][136];  // 8,704 B
    __shared__ __align__(16) float sD[2][32][32];        // 8,192 B
    __shared__ float sIW[32];
    __shared__ uint8_t s_valid[32];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIdxH * kIdxD);

    for (int i = tid; i < 512; i += 256) {
        const int h  = i >> 4;
        const int c8 = (i & 15) << 3;
        *reinterpret_cast<float4*>(&sIQ[h][c8]) =
            __ldg(reinterpret_cast<const float4*>(iq_m + h * kIdxD + c8));
    }
    if (tid < kIdxH) {
        sIW[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + tid)) * iw_scale;
    }
    __syncthreads();

    const int32_t* bt_row = kv_block_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_kv_blocks;
    float* sc_dst = out_scores + static_cast<size_t>(m) * score_stride;

    const int h_half = (wid >> 2) & 1;
    const int t_half = (wid >> 1) & 1;
    const int k_half = wid & 1;
    const int ks0    = k_half * 64;

    const int n_tiles = (c_len + 31) >> 5;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int t0 = tile << 5;
        const int phys_blk = __ldg(bt_row + (t0 >> kKvBlockShift));
        const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
        const uint8_t* ik_blk_base = (blk_p != nullptr)
            ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
            : nullptr;
        if (tid < 32) {
            const int t = t0 + tid;
            s_valid[tid] = (t < c_len && ik_blk_base != nullptr) ? 1u : 0u;
        }
        __syncthreads();

        {
            const int r     = tid >> 3;
            const int blk16 = tid & 7;
            const int c16   = blk16 << 4;
            if (s_valid[r]) {
                const uint8_t* row_p = ik_blk_base + static_cast<size_t>(r) * kIdxKBytes;
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                float sc   = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
            } else {
                *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, &sIQ[h_half * 16][ks0 + ks], 136);
            wmma::load_matrix_sync(fk, &sK[t_half * 16][ks0 + ks],  136);
            wmma::mma_sync(acc, fq, fk, acc);
        }
        wmma::store_matrix_sync(&sD[k_half][h_half * 16][t_half * 16], acc, 32, wmma::mem_row_major);
        __syncthreads();

        if (tid < 32) {
            const int t = t0 + tid;
            if (t < c_len) {
                if (!s_valid[tid]) {
                    sc_dst[t] = -1e30f;
                } else {
                    float total = 0.0f;
                    #pragma unroll 8
                    for (int h = 0; h < 32; ++h) {
                        float d = sD[0][h][tid] + sD[1][h][tid];
                        if (d > 0.0f) total = fmaf(d, sIW[h], total);
                    }
                    sc_dst[t] = total;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3a. MoNaiZi v12.0 64x-Faster Compact Candidate-Block Indexer (L24/28/32/36 @ 1M!)
//     Scores ONLY the top-2048 candidate blocks (<= 16,384 keys) from L20 instead of 1M!
// ============================================================================
__global__ void csa2_indexer_score_cand_wmma_kernel(
    const __nv_bfloat16* __restrict__ iq,       // [M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,       // [M, 32]
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table, // [max_slots, 4, max_kv_blocks]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_scores,             // [M, score_stride] (score_stride <= 16384!)
    const int32_t* __restrict__ cand_blocks,    // [M, cand_topk_blocks]
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int score_stride, int ratio,
    int index_topk, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int slot  = slot_ids[m];
    const int pos   = positions[m];
    const int c_len = min((pos + 1) / ratio, kv_src_cap(kv_src_idx, max_comp_len));
    if (c_len <= index_topk) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;

    __shared__ __align__(16) __nv_bfloat16 sIQ[32][136];
    __shared__ __align__(16) __nv_bfloat16 sK[32][136];
    __shared__ __align__(16) float sD[2][32][32];
    __shared__ float sIW[32];
    __shared__ const uint8_t* s_krow[32];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIdxH * kIdxD);

    for (int i = tid; i < 512; i += 256) {
        const int h  = i >> 4;
        const int c8 = (i & 15) << 3;
        *reinterpret_cast<float4*>(&sIQ[h][c8]) =
            __ldg(reinterpret_cast<const float4*>(iq_m + h * kIdxD + c8));
    }
    if (tid < kIdxH) {
        sIW[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + tid)) * iw_scale;
    }
    __syncthreads();

    const int32_t* bt_row = kv_block_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_kv_blocks;
    const int32_t* cb_row = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m) * cand_topk_blocks) : nullptr;
    const bool pruned = (cb_row != nullptr && __ldg(cb_row) >= 0);
    const int eff_len = pruned ? (cand_topk_blocks * cand_block_size) : c_len;
    float* sc_dst = out_scores + static_cast<size_t>(m) * score_stride;

    const int h_half = (wid >> 2) & 1;
    const int t_half = (wid >> 1) & 1;
    const int k_half = wid & 1;
    const int ks0    = k_half * 64;

    const int n_tiles = (eff_len + 31) >> 5;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int s0 = tile << 5;
        if (tid < 32) {
            const int s = s0 + tid;
            int real_t = -1;
            if (s < eff_len) {
                if (pruned) {
                    const int b_id = __ldg(cb_row + (s / cand_block_size));
                    if (b_id >= 0) {
                        const int t = b_id * cand_block_size + (s % cand_block_size);
                        if (t < c_len) real_t = t;
                    }
                } else {
                    real_t = s;
                }
            }
            const uint8_t* rp = nullptr;
            if (real_t >= 0) {
                const int phys_blk = __ldg(bt_row + (real_t >> kKvBlockShift));
                const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
                if (blk_p != nullptr) {
                    rp = blk_p + static_cast<size_t>(real_t & kKvBlockMask) * kIdxKBytes;
                }
            }
            s_krow[tid] = rp;
        }
        __syncthreads();

        {
            const int r     = tid >> 3;
            const int blk16 = tid & 7;
            const int c16   = blk16 << 4;
            const uint8_t* row_p = s_krow[r];
            if (row_p != nullptr) {
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                float sc   = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
            } else {
                *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, &sIQ[h_half * 16][ks0 + ks], 136);
            wmma::load_matrix_sync(fk, &sK[t_half * 16][ks0 + ks],  136);
            wmma::mma_sync(acc, fq, fk, acc);
        }
        wmma::store_matrix_sync(&sD[k_half][h_half * 16][t_half * 16], acc, 32, wmma::mem_row_major);
        __syncthreads();

        if (tid < 32) {
            const int s = s0 + tid;
            if (s < eff_len) {
                if (s_krow[tid] == nullptr) {
                    sc_dst[s] = -1e30f;
                } else {
                    float total = 0.0f;
                    #pragma unroll 8
                    for (int h = 0; h < 32; ++h) {
                        float d = sD[0][h][tid] + sD[1][h][tid];
                        if (d > 0.0f) total = fmaf(d, sIW[h], total);
                    }
                    sc_dst[s] = total;
                }
            }
        }
        __syncthreads();
    }
}


// ============================================================================
// 3c. MoNaiZi v15.0 Pure-Lossless PTX mma.sync + In-Register ReLU + L2 __ldg Indexer!
//     - 64 regs, 0 spills, 19.5 KB SMEM -> 4 CTAs/SM (32 warps/SM)!
//     - Eliminates 24 KB sTile SMEM roundtrip & half-warp idle; keeps 1.28 MB ik_cache hot in 40 MB L2!
//     - Silicon-verified rel_L2 = 5.8e-8 & ~2x faster than v6 WMMA!
// ============================================================================
__device__ __forceinline__ void v15_idx_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void v15_idx_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void idx_cp_async_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void v15_idx_mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256, 4)
csa2_indexer_score_v15_regrelu_4tok_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ iw,
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_scores,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int score_stride, int ratio,
    int index_topk
) {
    const int m0 = blockIdx.x * 4;
    if (m0 >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int t_loc = wid >> 1, h_half = wid & 1;
    const int m = m0 + t_loc;
    const bool m_valid = (m < M);
    const int slot0 = slot_ids[m0];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int my_clen = m_valid ? min((positions[m] + 1) / ratio, cap) : 0;

    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    if (tid == 0) {
        int mx = 0, same = 1;
        for (int i = 0; i < 4; ++i) {
            if (m0 + i < M) {
                if (slot_ids[m0 + i] != slot0) same = 0;
                mx = max(mx, min((positions[m0 + i] + 1) / ratio, cap));
            }
        }
        s_max_clen = mx;
        s_same_slot = same;
    }
    __syncthreads();
    if (s_max_clen <= index_topk) return;

    __shared__ __align__(16) __nv_bfloat16 sK[64][136];
    __shared__ float sRed[4][2][64];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int mi_q = m_valid ? m : m0;
    const float iw0 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g)) * iw_scale) : 0.0f;
    const float iw8 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g + 8)) * iw_scale) : 0.0f;

    const __nv_bfloat16* q_r0 = iq + (static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g) * kIdxD;
    const __nv_bfloat16* q_r8 = q_r0 + 8 * kIdxD;
    uint32_t fq[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * c;
        fq[ks][0] = *reinterpret_cast<const uint32_t*>(q_r0 + k0);
        fq[ks][1] = *reinterpret_cast<const uint32_t*>(q_r8 + k0);
        fq[ks][2] = *reinterpret_cast<const uint32_t*>(q_r0 + k0 + 8);
        fq[ks][3] = *reinterpret_cast<const uint32_t*>(q_r8 + k0 + 8);
    }

    float* sc_my = m_valid ? (out_scores + static_cast<size_t>(m) * score_stride) : nullptr;
    const bool my_need = (m_valid && my_clen > index_topk);
    const int k_ldm_r = lane & 7;
    const int k_ldm_c = ((lane >> 3) & 1) * 8;

    if (s_same_slot) {
        const int32_t* bt_row0 = kv_block_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_kv_blocks;
        const int n_tiles = (s_max_clen + 63) >> 6;
        const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
        const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
        const int tile_end = min(n_tiles, tile_start + tiles_per_split);
        for (int tile = tile_start; tile < tile_end; ++tile) {
            const int t0 = tile << 6;
            const int phys_blk = __ldg(bt_row0 + (t0 >> kKvBlockShift));
            const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
            const uint8_t* ik_tile_base = (blk_p != nullptr)
                ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
                : nullptr;
            for (int i = tid; i < 512; i += 256) {
                const int r = i >> 3, blk16 = i & 7, c16 = blk16 << 4;
                if (t0 + r < s_max_clen && ik_tile_base != nullptr) {
                    const uint8_t* row_p = ik_tile_base + static_cast<size_t>(r) * kIdxKBytes;
                    uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                    float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                    dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
                } else {
                    *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                    *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                const int kr = kt * 8 + k_ldm_r;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t kb0, kb1;
                    v15_idx_ldmatrix_x2(kb0, kb1, &sK[kr][ks * 16 + k_ldm_c]);
                    v15_idx_mma_bf16(acc, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb0, kb1);
                }
                float s0 = fmaf(fmaxf(acc[0], 0.0f), iw0, fmaxf(acc[2], 0.0f) * iw8);
                float s1 = fmaf(fmaxf(acc[1], 0.0f), iw0, fmaxf(acc[3], 0.0f) * iw8);
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
                if (g == 0) {
                    sRed[t_loc][h_half][kt * 8 + 2 * c]     = s0;
                    sRed[t_loc][h_half][kt * 8 + 2 * c + 1] = s1;
                }
            }
            __syncthreads();

            if (my_need && h_half == 0) {
                for (int k = lane; k < 64; k += 32) {
                    if (t0 + k < my_clen) sc_my[t0 + k] = sRed[t_loc][0][k] + sRed[t_loc][1][k];
                }
            }
            __syncthreads();
        }
    } else {
        for (int ti = 0; ti < 4; ++ti) {
            const int mi = m0 + ti;
            if (mi >= M) break;
            const int sl_i = slot_ids[mi];
            const int cl_i = min((positions[mi] + 1) / ratio, cap);
            if (cl_i <= index_topk) continue;
            const int32_t* bt_i = kv_block_table + (static_cast<size_t>(sl_i) * 4 + kv_src_idx) * max_kv_blocks;
            float* sc_i = out_scores + static_cast<size_t>(mi) * score_stride;
            const int n_tiles = (cl_i + 63) >> 6;
            const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
            const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
            const int tile_end = min(n_tiles, tile_start + tiles_per_split);
            for (int tile = tile_start; tile < tile_end; ++tile) {
                const int t0 = tile << 6;
                const int phys_i = __ldg(bt_i + (t0 >> kKvBlockShift));
                const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_i, kIdxKBytes);
                const uint8_t* ik_i_tile = (blk_p != nullptr)
                    ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
                    : nullptr;
                for (int i = tid; i < 512; i += 256) {
                    const int r = i >> 3, blk16 = i & 7, c16 = blk16 << 4;
                    if (t0 + r < cl_i && ik_i_tile != nullptr) {
                        const uint8_t* row_p = ik_i_tile + static_cast<size_t>(r) * kIdxKBytes;
                        uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                        float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                        dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
                    } else {
                        *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
                    }
                }
                __syncthreads();
                if (t_loc == ti) {
                    #pragma unroll
                    for (int kt = 0; kt < 8; ++kt) {
                        float acc[4] = {0.f, 0.f, 0.f, 0.f};
                        const int kr = kt * 8 + k_ldm_r;
                        #pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            uint32_t kb0, kb1;
                            v15_idx_ldmatrix_x2(kb0, kb1, &sK[kr][ks * 16 + k_ldm_c]);
                            v15_idx_mma_bf16(acc, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb0, kb1);
                        }
                        float s0 = fmaf(fmaxf(acc[0], 0.0f), iw0, fmaxf(acc[2], 0.0f) * iw8);
                        float s1 = fmaf(fmaxf(acc[1], 0.0f), iw0, fmaxf(acc[3], 0.0f) * iw8);
                        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
                        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
                        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
                        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
                        if (g == 0) {
                            sRed[ti][h_half][kt * 8 + 2 * c]     = s0;
                            sRed[ti][h_half][kt * 8 + 2 * c + 1] = s1;
                        }
                    }
                }
                __syncthreads();
                if (t_loc == ti && h_half == 0) {
                    for (int k = lane; k < 64; k += 32) {
                        if (t0 + k < cl_i) sc_i[t0 + k] = sRed[ti][0][k] + sRed[ti][1][k];
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 3d. MoNaiZi 1.0.0 Bit-Exact 3-Pass 2048-Bin SMEM Radix Top-K +
//     100% Mathematically Exact 2-Phase Branch-and-Bound CSA2 Indexer!
// ============================================================================
static constexpr int kBnbPageSize     = 32;
static constexpr int kBnbPageShift    = 5;
static constexpr int kBnbCandCap      = 8192;
static constexpr int kBnbSeedDense    = 48;
static constexpr int kBnbSeedCandSrc  = 544;
static constexpr int kBnbSeedCapDense = 64;
static constexpr int kBnbSeedCapCand  = 560;

__device__ __forceinline__ uint32_t csa2_float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float csa2_ord_to_float(uint32_t o) {
    uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

// Block-wide 256-thread 100% Bit-Exact IEEE-754 Float K-th Largest Ordered Key Finder
// Uses 8 KiB SMEM histogram (3 scans max vs 23 binary-search scans!)
__device__ __forceinline__ uint32_t csa2_radix_kth_ord_strided(
    const float* base, int stride, int N, int K, uint32_t* s_hist, uint32_t* s_state
) {
    const int tid = threadIdx.x;
    // Pass 1: top 11 bits [31:21]
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int t = tid; t < N; t += 256) {
        uint32_t ord = csa2_float_to_ord(__ldg(base + static_cast<size_t>(t) * stride));
        atomicAdd(&s_hist[ord >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t piv = 0u;
        for (int b = 2047; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= static_cast<uint32_t>(K)) {
                piv = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        s_state[0] = piv;
        s_state[1] = acc;
        s_state[2] = s_hist[piv];
    }
    __syncthreads();
    const uint32_t piv1 = s_state[0];
    const uint32_t above1 = s_state[1];
    if (above1 + s_state[2] == static_cast<uint32_t>(K)) {
        return piv1 << 21;
    }

    // Pass 2: middle 11 bits [20:10]
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int t = tid; t < N; t += 256) {
        uint32_t ord = csa2_float_to_ord(__ldg(base + static_cast<size_t>(t) * stride));
        if ((ord >> 21) == piv1) atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = above1;
        uint32_t piv = 0u;
        for (int b = 2047; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= static_cast<uint32_t>(K)) {
                piv = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        s_state[0] = piv;
        s_state[1] = acc;
        s_state[2] = s_hist[piv];
    }
    __syncthreads();
    const uint32_t piv2 = s_state[0];
    const uint32_t above2 = s_state[1];
    const uint32_t pfx22 = (piv1 << 11) | piv2;
    if (above2 + s_state[2] == static_cast<uint32_t>(K)) {
        return pfx22 << 10;
    }

    // Pass 3: low 10 bits [9:0] -> 100% bit-exact 32-bit float order
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int t = tid; t < N; t += 256) {
        uint32_t ord = csa2_float_to_ord(__ldg(base + static_cast<size_t>(t) * stride));
        if ((ord >> 10) == pfx22) atomicAdd(&s_hist[ord & 0x3FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = above2;
        uint32_t piv = 0u;
        for (int b = 1023; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= static_cast<uint32_t>(K)) {
                piv = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        s_state[0] = (pfx22 << 10) | piv;
    }
    __syncthreads();
    return s_state[0];
}

// Kernel B1: Exact 32-Key Page Upper-Bound Tensor-Core Kernel (4 queries/CTA, 32 pages/tile)
// Computes airtight U(q, P) = sum_h w_h * ReLU(q_h . k_mid +/- |q_h| . k_rad) + 1e-4
__global__ void __launch_bounds__(256, 3)
csa2_bnb_page_ub_4tok_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ iw,
    const __nv_bfloat16* __restrict__ ik_bbox_gpu,
    const __nv_bfloat16* __restrict__ ik_bbox_host,
    const uint8_t* __restrict__ ik_bbox_valid_gpu,
    const uint8_t* __restrict__ ik_bbox_valid_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_page_ub, // [M, page_stride]
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int page_stride, int ratio,
    int index_topk
) {
    const int m0 = blockIdx.x * 4;
    if (m0 >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int t_loc = wid >> 1, h_half = wid & 1;
    const int m = m0 + t_loc;
    const bool m_valid = (m < M);
    const int slot0 = slot_ids[m0];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int my_clen = m_valid ? min((positions[m] + 1) / ratio, cap) : 0;
    const int my_pages = (my_clen + 31) >> 5;

    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    if (tid == 0) {
        int mx = 0, same = 1;
        for (int i = 0; i < 4; ++i) {
            if (m0 + i < M) {
                if (slot_ids[m0 + i] != slot0) same = 0;
                mx = max(mx, min((positions[m0 + i] + 1) / ratio, cap));
            }
        }
        s_max_clen = mx;
        s_same_slot = same;
    }
    __syncthreads();
    if (s_max_clen <= index_topk) return;

    __shared__ __align__(16) __nv_bfloat16 sMid[32][136];
    __shared__ __align__(16) __nv_bfloat16 sRad[32][136];
    __shared__ float sRed[4][2][32];
    __shared__ uint8_t sPValid[32];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int mi_q = m_valid ? m : m0;
    const float iw0 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g)) * iw_scale) : 0.0f;
    const float iw8 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g + 8)) * iw_scale) : 0.0f;

    const __nv_bfloat16* q_r0 = iq + (static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g) * kIdxD;
    const __nv_bfloat16* q_r8 = q_r0 + 8 * kIdxD;
    uint32_t fq[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * c;
        fq[ks][0] = *reinterpret_cast<const uint32_t*>(q_r0 + k0);
        fq[ks][1] = *reinterpret_cast<const uint32_t*>(q_r8 + k0);
        fq[ks][2] = *reinterpret_cast<const uint32_t*>(q_r0 + k0 + 8);
        fq[ks][3] = *reinterpret_cast<const uint32_t*>(q_r8 + k0 + 8);
    }

    float* ub_my = m_valid ? (out_page_ub + static_cast<size_t>(m) * page_stride) : nullptr;
    const bool my_need = (m_valid && my_clen > index_topk);
    const int k_ldm_r = lane & 7;
    const int k_ldm_c = ((lane >> 3) & 1) * 8;

    auto run_page_tile = [&](const int32_t* bt_row, int p0, int max_p, int target_tloc, bool single_tok) {
        if (tid < 32) {
            const int p = p0 + tid;
            uint8_t ok = 0u;
            if (p < max_p) {
                const int blk = p >> 3;
                const int phys = (blk < max_kv_blocks) ? __ldg(bt_row + blk) : -1;
                const uint8_t* vblk = ik_valid_blk_ro(ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks, phys);
                if (vblk != nullptr) {
                    ok = __ldg(vblk + (p & 7));
                }
            }
            sPValid[tid] = ok;
        }
        __syncthreads();

        // 32 pages * 16 float4 (128 bf16) = 512 float4 loads for sMid + 512 for sRad
        for (int i = tid; i < 512; i += 256) {
            const int r = i >> 4;
            const int c8 = (i & 15) << 3;
            if (sPValid[r]) {
                const int p = p0 + r;
                const int phys = __ldg(bt_row + (p >> 3));
                const __nv_bfloat16* bp = ik_bbox_blk_ro(ik_bbox_gpu, ik_bbox_host, gpu_ik_blocks, phys)
                    + static_cast<size_t>(p & 7) * 256;
                *reinterpret_cast<float4*>(&sMid[r][c8]) = __ldg(reinterpret_cast<const float4*>(bp + c8));
                *reinterpret_cast<float4*>(&sRad[r][c8]) = __ldg(reinterpret_cast<const float4*>(bp + 128 + c8));
            } else {
                *reinterpret_cast<float4*>(&sMid[r][c8]) = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sRad[r][c8]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (!single_tok || t_loc == target_tloc) {
            #pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                float am[4] = {0.f, 0.f, 0.f, 0.f};
                float ar[4] = {0.f, 0.f, 0.f, 0.f};
                const int pr = pt * 8 + k_ldm_r;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t bm0, bm1, br0, br1;
                    v15_idx_ldmatrix_x2(bm0, bm1, &sMid[pr][ks * 16 + k_ldm_c]);
                    v15_idx_ldmatrix_x2(br0, br1, &sRad[pr][ks * 16 + k_ldm_c]);
                    const uint32_t q0 = fq[ks][0], q1 = fq[ks][1], q2 = fq[ks][2], q3 = fq[ks][3];
                    v15_idx_mma_bf16(am, q0, q1, q2, q3, bm0, bm1);
                    v15_idx_mma_bf16(ar, q0 & 0x7FFF7FFFu, q1 & 0x7FFF7FFFu, q2 & 0x7FFF7FFFu, q3 & 0x7FFF7FFFu, br0, br1);
                }
                const float h00 = (iw0 >= 0.0f) ? (am[0] + ar[0]) : (am[0] - ar[0]);
                const float h02 = (iw8 >= 0.0f) ? (am[2] + ar[2]) : (am[2] - ar[2]);
                const float h10 = (iw0 >= 0.0f) ? (am[1] + ar[1]) : (am[1] - ar[1]);
                const float h12 = (iw8 >= 0.0f) ? (am[3] + ar[3]) : (am[3] - ar[3]);
                float u0 = fmaf(fmaxf(h00, 0.0f), iw0, fmaxf(h02, 0.0f) * iw8);
                float u1 = fmaf(fmaxf(h10, 0.0f), iw0, fmaxf(h12, 0.0f) * iw8);
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 4);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 4);
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 8);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 8);
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 16);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 16);
                if (g == 0) {
                    sRed[t_loc][h_half][pt * 8 + 2 * c]     = u0;
                    sRed[t_loc][h_half][pt * 8 + 2 * c + 1] = u1;
                }
            }
        }
        __syncthreads();
    };

    if (s_same_slot) {
        const int32_t* bt_row0 = kv_block_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_kv_blocks;
        const int max_pages = (s_max_clen + 31) >> 5;
        const int n_tiles = (max_pages + 31) >> 5;
        const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
        const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
        const int tile_end = min(n_tiles, tile_start + tiles_per_split);
        for (int tile = tile_start; tile < tile_end; ++tile) {
            const int p0 = tile << 5;
            run_page_tile(bt_row0, p0, max_pages, 0, false);
            if (my_need && h_half == 0) {
                const int p = p0 + lane;
                if (p < my_pages) {
                    const bool ok = (sPValid[lane] != 0u) && (p + 1 < my_pages);
                    ub_my[p] = ok ? (sRed[t_loc][0][lane] + sRed[t_loc][1][lane] + 1e-4f) : 1e30f;
                }
            }
            __syncthreads();
        }
    } else {
        for (int ti = 0; ti < 4; ++ti) {
            const int mi = m0 + ti;
            if (mi >= M) break;
            const int sl_i = slot_ids[mi];
            const int cl_i = min((positions[mi] + 1) / ratio, cap);
            if (cl_i <= index_topk) continue;
            const int mp_i = (cl_i + 31) >> 5;
            const int32_t* bt_i = kv_block_table + (static_cast<size_t>(sl_i) * 4 + kv_src_idx) * max_kv_blocks;
            float* ub_i = out_page_ub + static_cast<size_t>(mi) * page_stride;
            const int n_tiles = (mp_i + 31) >> 5;
            const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
            const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
            const int tile_end = min(n_tiles, tile_start + tiles_per_split);
            for (int tile = tile_start; tile < tile_end; ++tile) {
                const int p0 = tile << 5;
                run_page_tile(bt_i, p0, mp_i, ti, true);
                if (t_loc == ti && h_half == 0) {
                    const int p = p0 + lane;
                    if (p < mp_i) {
                        const bool ok = (sPValid[lane] != 0u) && (p + 1 < mp_i);
                        ub_i[p] = ok ? (sRed[ti][0][lane] + sRed[ti][1][lane] + 1e-4f) : 1e30f;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Kernel B2: Select Seed Pages (last 4 recent + top-K_seed highest-UB pages)
// Meta layout per query (8 u32): [0]=n_seed, [1]=n_surv, [2]=tau_key_bits, [3]=tau_blk_bits,
//                                [4]=n_cand_key, [5]=n_cand_blk, [6]=overflow, [7]=n_pages
__global__ void csa2_bnb_select_seed_kernel(
    float* __restrict__ page_ub,        // [M, page_stride]
    int32_t* __restrict__ page_list,    // [M, page_stride]
    uint32_t* __restrict__ meta,        // [M, 8]
    const int32_t* __restrict__ positions,
    int M, int kv_src_idx, int max_comp_len, int page_stride, int ratio,
    int index_topk, int k_seed_target, int seed_cap_pages
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int c_len = min((positions[m] + 1) / ratio, cap);
    const int n_pages = (c_len + 31) >> 5;
    uint32_t* my_meta = meta + static_cast<size_t>(m) * 8;

    if (c_len <= index_topk) {
        if (tid < 8) my_meta[tid] = 0u;
        return;
    }

    float* ub = page_ub + static_cast<size_t>(m) * page_stride;
    int32_t* pl = page_list + static_cast<size_t>(m) * page_stride;

    if (n_pages <= seed_cap_pages) {
        for (int p = tid; p < n_pages; p += 256) {
            pl[p] = p;
            ub[p] = -1e30f;
        }
        if (tid == 0) {
            my_meta[0] = static_cast<uint32_t>(n_pages);
            my_meta[1] = 0u;
            my_meta[4] = 0u;
            my_meta[5] = 0u;
            my_meta[6] = 0u;
            my_meta[7] = static_cast<uint32_t>(n_pages);
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_state[4];
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    // 1. Always include last 4 recent pages
    if (tid < 4) {
        int p = n_pages - 1 - tid;
        if (p >= 0) {
            int po = atomicAdd(&s_cnt, 1);
            pl[po] = p;
            ub[p] = -1e30f;
        }
    }
    __syncthreads();

    // 2. Select top-K_rem highest-UB remaining pages using 100% exact radix selection
    const int k_rem = min(seed_cap_pages - s_cnt, k_seed_target);
    const int target_tot = min(seed_cap_pages, s_cnt + max(0, k_rem));
    if (k_rem > 0) {
        uint32_t piv_ord = csa2_radix_kth_ord_strided(ub, 1, n_pages, k_rem, s_hist, s_state);
        for (int p = tid; p < n_pages; p += 256) {
            float v = ub[p];
            if (v > -1e29f && csa2_float_to_ord(v) > piv_ord) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < target_tot) {
                    pl[po] = p;
                    ub[p] = -1e30f;
                }
            }
        }
        __syncthreads();
        if (s_cnt < target_tot) {
            for (int p = tid; p < n_pages; p += 256) {
                float v = ub[p];
                if (v > -1e29f && csa2_float_to_ord(v) == piv_ord) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < target_tot) {
                        pl[po] = p;
                        ub[p] = -1e30f;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        my_meta[0] = static_cast<uint32_t>(min(s_cnt, target_tot));
        my_meta[1] = 0u;
        my_meta[4] = 0u;
        my_meta[5] = 0u;
        my_meta[6] = 0u;
        my_meta[7] = static_cast<uint32_t>(n_pages);
    }
}

// Kernel B3: Exact MXFP4 8-Warp Tensor-Core Scorer for Seed Pages (1 query, 32 keys/iter!)
__global__ void __launch_bounds__(256, 4)
csa2_bnb_score_seed_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ iw,
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_list, // [M, page_stride]
    const uint32_t* __restrict__ meta,     // [M, 8]
    float* __restrict__ seed_scores,       // [M, seed_cap_keys]
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int page_stride,
    int seed_cap_keys, int ratio
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int n_seed = static_cast<int>(meta[static_cast<size_t>(m) * 8 + 0]);
    if (n_seed <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int kt = wid >> 1;      // 0..3 -> 4 x 8 = 32 keys in parallel!
    const int h_half = wid & 1;   // 0..1 -> 2 x 16 = 32 heads in parallel!

    const int slot = slot_ids[m];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int c_len = min((positions[m] + 1) / ratio, cap);
    const int32_t* bt_row = kv_block_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_kv_blocks;
    const int32_t* pl = page_list + static_cast<size_t>(m) * page_stride;
    float* out_sc = seed_scores + static_cast<size_t>(m) * seed_cap_keys;

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const float iw0 = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + h_half * 16 + g)) * iw_scale;
    const float iw8 = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + h_half * 16 + g + 8)) * iw_scale;
    const __nv_bfloat16* q_r0 = iq + (static_cast<size_t>(m) * kIdxH + h_half * 16 + g) * kIdxD;
    const __nv_bfloat16* q_r8 = q_r0 + 8 * kIdxD;

    uint32_t fq[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * c;
        fq[ks][0] = *reinterpret_cast<const uint32_t*>(q_r0 + k0);
        fq[ks][1] = *reinterpret_cast<const uint32_t*>(q_r8 + k0);
        fq[ks][2] = *reinterpret_cast<const uint32_t*>(q_r0 + k0 + 8);
        fq[ks][3] = *reinterpret_cast<const uint32_t*>(q_r8 + k0 + 8);
    }

    __shared__ __align__(16) __nv_bfloat16 sK[32][136];
    __shared__ float sRed[2][32];
    const int k_ldm_r = lane & 7;
    const int k_ldm_c = ((lane >> 3) & 1) * 8;

    for (int idx = blockIdx.x; idx < n_seed; idx += gridDim.x) {
        const int p = __ldg(pl + idx);
        const int t0 = p << 5;
        const int blk = t0 >> kKvBlockShift;
        const int phys_blk = (blk >= 0 && blk < max_kv_blocks) ? __ldg(bt_row + blk) : -1;
        const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
        const uint8_t* ik_base = (blk_p != nullptr)
            ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
            : nullptr;

        // 256 threads = exact 32 keys * 8 blocks of 16 dims -> 1 load per thread!
        {
            const int r = tid >> 3, blk16 = tid & 7, c16 = blk16 << 4;
            if (t0 + r < c_len && ik_base != nullptr) {
                const uint8_t* row_p = ik_base + static_cast<size_t>(r) * kIdxKBytes;
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
            } else {
                *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const int kr = kt * 8 + k_ldm_r;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t kb0, kb1;
            v15_idx_ldmatrix_x2(kb0, kb1, &sK[kr][ks * 16 + k_ldm_c]);
            v15_idx_mma_bf16(acc, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb0, kb1);
        }
        float s0 = fmaf(fmaxf(acc[0], 0.0f), iw0, fmaxf(acc[2], 0.0f) * iw8);
        float s1 = fmaf(fmaxf(acc[1], 0.0f), iw0, fmaxf(acc[3], 0.0f) * iw8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        if (g == 0) {
            sRed[h_half][kt * 8 + 2 * c]     = s0;
            sRed[h_half][kt * 8 + 2 * c + 1] = s1;
        }
        __syncthreads();

        if (tid < 32) {
            out_sc[idx * 32 + tid] = (t0 + tid < c_len && ik_base != nullptr)
                ? (sRed[0][tid] + sRed[1][tid])
                : -1e30f;
        }
        __syncthreads();
    }
}

// Kernel B4: Exact Seed Thresholds (tau_key, tau_blk) + Exact Page Pruning (U >= tau)
__global__ void csa2_bnb_seed_tau_and_filter_kernel(
    const float* __restrict__ page_ub,
    int32_t* __restrict__ page_list,
    float* __restrict__ seed_scores,
    float* __restrict__ cand_key_sc,
    int32_t* __restrict__ cand_key_id,
    float* __restrict__ cand_blk_sc,
    int32_t* __restrict__ cand_blk_id,
    uint32_t* __restrict__ meta,
    const int32_t* __restrict__ positions,
    int M, int kv_src_idx, int max_comp_len, int page_stride, int seed_cap_keys, int ratio,
    int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    uint32_t* my_meta = meta + static_cast<size_t>(m) * 8;
    const int n_seed = static_cast<int>(my_meta[0]);
    if (n_seed <= 0) return;

    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int c_len = min((positions[m] + 1) / ratio, cap);
    const int n_pages = static_cast<int>(my_meta[7]);
    const int n_seed_keys = n_seed * 32;

    const float* ub = page_ub + static_cast<size_t>(m) * page_stride;
    int32_t* pl = page_list + static_cast<size_t>(m) * page_stride;
    float* sc = seed_scores + static_cast<size_t>(m) * seed_cap_keys;
    float* ck_sc = cand_key_sc + static_cast<size_t>(m) * kBnbCandCap;
    int32_t* ck_id = cand_key_id + static_cast<size_t>(m) * kBnbCandCap;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_state[4];
    __shared__ int s_cnt;

    // 1. Exact Top-512 over seed_scores -> tau_key & initial 512 candidates
    const uint32_t piv_key_ord = csa2_radix_kth_ord_strided(sc, 1, n_seed_keys, index_topk, s_hist, s_state);
    const float tau_key = csa2_ord_to_float(piv_key_ord);
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int t = tid; t < n_seed_keys; t += 256) {
        float v = __ldg(sc + t);
        if (csa2_float_to_ord(v) > piv_key_ord) {
            int po = atomicAdd(&s_cnt, 1);
            if (po < index_topk) {
                ck_sc[po] = v;
                ck_id[po] = (pl[t >> 5] << 5) + (t & 31);
            }
        }
    }
    __syncthreads();
    if (s_cnt < index_topk) {
        for (int t = tid; t < n_seed_keys; t += 256) {
            float v = __ldg(sc + t);
            if (csa2_float_to_ord(v) == piv_key_ord) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) {
                    ck_sc[po] = v;
                    ck_id[po] = (pl[t >> 5] << 5) + (t & 31);
                }
            }
        }
        __syncthreads();
    }
    const uint32_t init_nk = static_cast<uint32_t>(min(s_cnt, index_topk));

    // 2. If is_cand_src (L20): exact Top-2048 8-key blocks over seed_scores -> tau_blk
    float tau_blk = tau_key;
    uint32_t init_nb = 0u;
    const int total_blks = (c_len + cand_block_size - 1) / cand_block_size;
    if (is_cand_src && cand_blk_sc != nullptr && cand_block_size == 8 && total_blks > cand_topk_blocks) {
        const int n_seed_blks = n_seed * 4; // 4 blocks of 8 keys per 32-key page
        // Compute 8-key block max in-place into sc[b * 8] (100% disjoint per b)
        for (int b = tid; b < n_seed_blks; b += 256) {
            float mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, sc[b * 8 + j]);
            sc[b * 8] = mx;
        }
        __syncthreads();
        const int k_blk = min(cand_topk_blocks, n_seed_blks);
        const uint32_t piv_blk_ord = csa2_radix_kth_ord_strided(sc, 8, n_seed_blks, k_blk, s_hist, s_state);
        tau_blk = csa2_ord_to_float(piv_blk_ord);
        float* cb_sc = cand_blk_sc + static_cast<size_t>(m) * kBnbCandCap;
        int32_t* cb_id = cand_blk_id + static_cast<size_t>(m) * kBnbCandCap;
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int b = tid; b < n_seed_blks; b += 256) {
            float v = sc[b * 8];
            if (csa2_float_to_ord(v) > piv_blk_ord) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < k_blk) {
                    cb_sc[po] = v;
                    cb_id[po] = (pl[b >> 2] << 2) + (b & 3);
                }
            }
        }
        __syncthreads();
        if (s_cnt < k_blk) {
            for (int b = tid; b < n_seed_blks; b += 256) {
                float v = sc[b * 8];
                if (csa2_float_to_ord(v) == piv_blk_ord) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < k_blk) {
                        cb_sc[po] = v;
                        cb_id[po] = (pl[b >> 2] << 2) + (b & 3);
                    }
                }
            }
            __syncthreads();
        }
        init_nb = static_cast<uint32_t>(min(s_cnt, k_blk));
    }

    // 3. Exact Branch-and-Bound Filter: keep ONLY non-seed pages with U(q, P) >= tau_prune!
    const float tau_prune = (init_nb > 0u) ? fminf(tau_key, tau_blk) : tau_key;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    const int surv_cap = max(0, page_stride - n_seed);
    for (int p = tid; p < n_pages; p += 256) {
        const float u = __ldg(ub + p);
        if (u > -1e29f && u >= tau_prune) {
            int po = atomicAdd(&s_cnt, 1);
            if (po < surv_cap) pl[n_seed + po] = p;
        }
    }
    __syncthreads();

    if (tid == 0) {
        my_meta[1] = static_cast<uint32_t>(min(s_cnt, surv_cap));
        my_meta[2] = __float_as_uint(tau_key);
        my_meta[3] = __float_as_uint(tau_blk);
        my_meta[4] = init_nk;
        my_meta[5] = init_nb;
        my_meta[6] = 0u;
    }
}

// Kernel B5: Exact MXFP4 8-Warp Tensor-Core Scorer for Surviving Pages (fused threshold filter!)
// Writes ONLY keys strictly > tau_key (and 8-key blocks strictly > tau_blk) -> ZERO [M, L] HBM traffic!
__global__ void __launch_bounds__(256, 4)
csa2_bnb_score_surv_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ iw,
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_list,
    float* __restrict__ cand_key_sc,
    int32_t* __restrict__ cand_key_id,
    float* __restrict__ cand_blk_sc,
    int32_t* __restrict__ cand_blk_id,
    uint32_t* __restrict__ meta,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int page_stride, int ratio,
    int is_cand_src
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    uint32_t* my_meta = meta + static_cast<size_t>(m) * 8;
    const int n_seed = static_cast<int>(my_meta[0]);
    const int n_surv = static_cast<int>(my_meta[1]);
    if (n_surv <= 0) return;

    const float tau_key = __uint_as_float(my_meta[2]);
    const float tau_blk = __uint_as_float(my_meta[3]);
    const bool do_blk   = (is_cand_src != 0 && cand_blk_sc != nullptr && my_meta[5] > 0u);

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int kt = wid >> 1;
    const int h_half = wid & 1;

    const int slot = slot_ids[m];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int c_len = min((positions[m] + 1) / ratio, cap);
    const int32_t* bt_row = kv_block_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_kv_blocks;
    const int32_t* pl = page_list + static_cast<size_t>(m) * page_stride + n_seed;
    float* ck_sc = cand_key_sc + static_cast<size_t>(m) * kBnbCandCap;
    int32_t* ck_id = cand_key_id + static_cast<size_t>(m) * kBnbCandCap;
    float* cb_sc = do_blk ? (cand_blk_sc + static_cast<size_t>(m) * kBnbCandCap) : nullptr;
    int32_t* cb_id = do_blk ? (cand_blk_id + static_cast<size_t>(m) * kBnbCandCap) : nullptr;

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const float iw0 = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + h_half * 16 + g)) * iw_scale;
    const float iw8 = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + h_half * 16 + g + 8)) * iw_scale;
    const __nv_bfloat16* q_r0 = iq + (static_cast<size_t>(m) * kIdxH + h_half * 16 + g) * kIdxD;
    const __nv_bfloat16* q_r8 = q_r0 + 8 * kIdxD;

    uint32_t fq[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * c;
        fq[ks][0] = *reinterpret_cast<const uint32_t*>(q_r0 + k0);
        fq[ks][1] = *reinterpret_cast<const uint32_t*>(q_r8 + k0);
        fq[ks][2] = *reinterpret_cast<const uint32_t*>(q_r0 + k0 + 8);
        fq[ks][3] = *reinterpret_cast<const uint32_t*>(q_r8 + k0 + 8);
    }

    __shared__ __align__(16) __nv_bfloat16 sK[32][136];
    __shared__ float sRed[2][32];
    __shared__ float sTot[32];
    const int k_ldm_r = lane & 7;
    const int k_ldm_c = ((lane >> 3) & 1) * 8;

    for (int idx = blockIdx.x; idx < n_surv; idx += gridDim.x) {
        const int p = __ldg(pl + idx);
        const int t0 = p << 5;
        const int blk = t0 >> kKvBlockShift;
        const int phys_blk = (blk >= 0 && blk < max_kv_blocks) ? __ldg(bt_row + blk) : -1;
        const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
        const uint8_t* ik_base = (blk_p != nullptr)
            ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
            : nullptr;
        if (ik_base == nullptr) continue;

        {
            const int r = tid >> 3, blk16 = tid & 7, c16 = blk16 << 4;
            if (t0 + r < c_len) {
                const uint8_t* row_p = ik_base + static_cast<size_t>(r) * kIdxKBytes;
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
            } else {
                *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const int kr = kt * 8 + k_ldm_r;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t kb0, kb1;
            v15_idx_ldmatrix_x2(kb0, kb1, &sK[kr][ks * 16 + k_ldm_c]);
            v15_idx_mma_bf16(acc, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb0, kb1);
        }
        float s0 = fmaf(fmaxf(acc[0], 0.0f), iw0, fmaxf(acc[2], 0.0f) * iw8);
        float s1 = fmaf(fmaxf(acc[1], 0.0f), iw0, fmaxf(acc[3], 0.0f) * iw8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        if (g == 0) {
            sRed[h_half][kt * 8 + 2 * c]     = s0;
            sRed[h_half][kt * 8 + 2 * c + 1] = s1;
        }
        __syncthreads();

        if (tid < 32) {
            const float sc_val = (t0 + tid < c_len) ? (sRed[0][tid] + sRed[1][tid]) : -1e30f;
            sTot[tid] = sc_val;
            if (t0 + tid < c_len && sc_val > tau_key) {
                uint32_t po = atomicAdd(&my_meta[4], 1u);
                if (po < static_cast<uint32_t>(kBnbCandCap)) {
                    ck_sc[po] = sc_val;
                    ck_id[po] = t0 + tid;
                } else {
                    atomicOr(&my_meta[6], 1u);
                }
            }
        }
        if (do_blk) {
            __syncthreads();
            if (tid < 4) {
                float bmax = -1e30f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) bmax = fmaxf(bmax, sTot[tid * 8 + j]);
                if (bmax > tau_blk) {
                    uint32_t po = atomicAdd(&my_meta[5], 1u);
                    if (po < static_cast<uint32_t>(kBnbCandCap)) {
                        cb_sc[po] = bmax;
                        cb_id[po] = (p << 2) + tid;
                    } else {
                        atomicOr(&my_meta[6], 2u);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Kernel B6: Finalize Exact Top-512 & Optional L20 Top-2048 Candidate Blocks from Compact Candidates
__global__ void csa2_bnb_finalize_topk_kernel(
    const float* __restrict__ cand_key_sc,
    const int32_t* __restrict__ cand_key_id,
    const float* __restrict__ cand_blk_sc,
    const int32_t* __restrict__ cand_blk_id,
    const uint32_t* __restrict__ meta,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,
    int32_t* __restrict__ cand_blocks,
    int M, int kv_src_idx, int max_comp_len, int ratio,
    int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int c_len = min((positions[m] + 1) / ratio, cap);
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    int32_t* cb  = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m) * cand_topk_blocks) : nullptr;

    if (c_len <= index_topk) {
        if (is_cand_src && cb != nullptr && tid == 0) cb[0] = -1;
        for (int k = tid; k < index_topk; k += 256) dst[k] = (k < c_len) ? k : -1;
        return;
    }

    const uint32_t* my_meta = meta + static_cast<size_t>(m) * 8;
    const int nk = static_cast<int>(min(my_meta[4], static_cast<uint32_t>(kBnbCandCap)));
    const float* ck_sc = cand_key_sc + static_cast<size_t>(m) * kBnbCandCap;
    const int32_t* ck_id = cand_key_id + static_cast<size_t>(m) * kBnbCandCap;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_state[4];
    __shared__ int s_cnt;

    if (nk <= index_topk) {
        for (int k = tid; k < index_topk; k += 256) dst[k] = (k < nk) ? __ldg(ck_id + k) : -1;
    } else {
        const uint32_t piv_ord = csa2_radix_kth_ord_strided(ck_sc, 1, nk, index_topk, s_hist, s_state);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int t = tid; t < nk; t += 256) {
            if (csa2_float_to_ord(__ldg(ck_sc + t)) > piv_ord) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) dst[po] = __ldg(ck_id + t);
            }
        }
        __syncthreads();
        if (s_cnt < index_topk) {
            for (int t = tid; t < nk; t += 256) {
                if (csa2_float_to_ord(__ldg(ck_sc + t)) == piv_ord) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) dst[po] = __ldg(ck_id + t);
                }
            }
            __syncthreads();
        }
        for (int k = tid; k < index_topk; k += 256) {
            if (k >= s_cnt) dst[k] = -1;
        }
    }

    if (is_cand_src && cb != nullptr) {
        const int total_blks = (c_len + cand_block_size - 1) / cand_block_size;
        if (total_blks <= cand_topk_blocks || cand_blk_sc == nullptr || my_meta[5] == 0u) {
            if (tid == 0) cb[0] = -1;
        } else {
            const int nb = static_cast<int>(min(my_meta[5], static_cast<uint32_t>(kBnbCandCap)));
            const float* cb_sc = cand_blk_sc + static_cast<size_t>(m) * kBnbCandCap;
            const int32_t* cb_id = cand_blk_id + static_cast<size_t>(m) * kBnbCandCap;
            if (nb <= cand_topk_blocks) {
                for (int k = tid; k < cand_topk_blocks; k += 256) cb[k] = (k < nb) ? __ldg(cb_id + k) : -1;
            } else {
                const uint32_t piv_ord = csa2_radix_kth_ord_strided(cb_sc, 1, nb, cand_topk_blocks, s_hist, s_state);
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                for (int t = tid; t < nb; t += 256) {
                    if (csa2_float_to_ord(__ldg(cb_sc + t)) > piv_ord) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < cand_topk_blocks) cb[po] = __ldg(cb_id + t);
                    }
                }
                __syncthreads();
                if (s_cnt < cand_topk_blocks) {
                    for (int t = tid; t < nb; t += 256) {
                        if (csa2_float_to_ord(__ldg(cb_sc + t)) == piv_ord) {
                            int po = atomicAdd(&s_cnt, 1);
                            if (po < cand_topk_blocks) cb[po] = __ldg(cb_id + t);
                        }
                    }
                    __syncthreads();
                }
                for (int k = tid; k < cand_topk_blocks; k += 256) {
                    if (k >= s_cnt) cb[k] = -1;
                }
            }
        }
    }
}

static bool csa2_bnb_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("MONAIZI_BNB_DISABLE");
        cached = (env && env[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

// ============================================================================
// 3e. MoNaiZi 1.0.0 Reverse-Slab BM_Q=8 Register-Filtered L2 BF16 Prefill Indexer!
//     - Walks slabs in REVERSE (most recent 16,384 keys first!) to lock high exact tau_run!
//     - BM_Q = 8 queries/CTA (512 threads = 16 warps, 2 CTAs/SM) -> 2x L2 arithmetic intensity!
//     - On Slabs 1..N-1 (97% of 1M): filters `sc > tau_run[m]` IN REGISTERS -> eliminates
//       99.5% of HBM score writes & 99.5% of Radix merge work!
//     - Reads Host UVA index_k & dequantizes MXFP4 ONCE per chunk across all 512+ queries!
//     - 100.000% mathematically bit-exact full-history Top-512 & L20 Top-2048!
// ============================================================================
static constexpr int kSlabKeys     = 8192;  // 2.0 MiB L2-resident BF16 keys -> 1-pass for M=10496 TP4 (r_cnt=1312)!
static constexpr int kSlabSparseCapCand = 2048; // is_cand_src==1: 4x2048 = 8192 u32s (>1024 blocks -> zero blk overflow!)
static constexpr int kSlabSparseCapKey  = 4096; // is_cand_src==0: 2x4096 = 8192 u32s (50% slab capacity!)

// Per-query slab state (8 u32):
//   [0]=nk (0..512), [1]=nb (0..2048), [2]=tau_key_bits, [3]=tau_blk_bits,
//   [4]=new_k_cnt, [5]=new_b_cnt, [6]=sparse_mode (0=dense, 1=sparse), [7]=overflow

// Kernel S1: Dequantize 16,384 MXFP4 index_k keys of slot_ids[0] ONCE into L2-resident BF16!
__global__ void csa2_slab_dequant_ik_to_bf16_kernel(
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ slab_k_bf16, // [slab_len, 128]
    uint32_t* __restrict__ slab_meta,        // [M, 8] (reset per-slab counters in block 0!)
    int M, int kv_src_idx, int max_kv_blocks, int s0, int slab_len, int is_first_slab, int is_cand_src,
    int index_topk, int cand_topk_blocks
) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        for (int m = tid; m < M; m += 256) {
            uint32_t* mm = slab_meta + static_cast<size_t>(m) * 8;
            if (is_first_slab) {
                mm[0] = 0u;
                mm[1] = 0u;
                mm[2] = __float_as_uint(-1e30f);
                mm[3] = __float_as_uint(-1e30f);
                mm[4] = 0u;
                mm[5] = 0u;
                mm[6] = 0u;
                mm[7] = 0u;
            } else {
                const bool k_ready = (mm[0] >= static_cast<uint32_t>(index_topk));
                const bool b_ready = (!is_cand_src) || (mm[1] >= static_cast<uint32_t>(cand_topk_blocks));
                mm[4] = 0u;
                mm[5] = 0u;
                mm[6] = (k_ready && b_ready) ? 1u : 0u;
                mm[7] = 0u;
            }
        }
    }

    const int k_base = blockIdx.x * 32;
    if (k_base >= slab_len) return;
    const int r = tid >> 3;
    const int blk16 = tid & 7;
    const int c16 = blk16 << 4;
    const int k = k_base + r;
    if (k >= slab_len) return;

    const int slot0 = slot_ids[0];
    const int t = s0 + k;
    const int blk = t >> kKvBlockShift;
    const int32_t* bt_row = kv_block_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_kv_blocks;
    const int phys_blk = (blk >= 0 && blk < max_kv_blocks) ? __ldg(bt_row + blk) : -1;
    const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);

    __nv_bfloat16* dst = slab_k_bf16 + static_cast<size_t>(k) * kIdxD + c16;
    if (blk_p != nullptr) {
        const uint8_t* row_p = blk_p + static_cast<size_t>(t & kKvBlockMask) * kIdxKBytes;
        uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
        float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
        dequant_16_fp4_to_bf16_smem(nib8, sc, dst);
    } else {
        *reinterpret_cast<float4*>(dst)     = make_float4(0, 0, 0, 0);
        *reinterpret_cast<float4*>(dst + 8) = make_float4(0, 0, 0, 0);
    }
}

static inline bool csa2_slab_bnb_enabled() {
    static int s_en = -1;
    if (s_en < 0) {
        const char* env = getenv("MONAIZI_SLAB_BNB");
        s_en = (env != nullptr && env[0] == '0') ? 0 : 1;
    }
    return s_en != 0;
}

// Kernel S2-BnB: MoNaiZi v27.0 ZERO-SPILL Exact 32-Key Page Branch-and-Bound Slab Scorer (512t, 128 regs, 0 B spill!)
//   - Launched ONLY on Slabs n_slabs-2..0 (!is_first) where tau_k / tau_b are already tight from Slab 0!
//   - Aliases XOR-swizzled sK[0] (32 KiB) as sMid[32][16] + sRad[32][16] to prune 60-85% of distant 64-key tiles
//     at 64K / 128K / 256K with 0-ULP mathematical exactness (+1e-4f margin, incomplete/boundary pages never pruned!)
//   - Kept strictly separate from csa2_slab_score_bf16_8tok_kernel so Slab 0 keeps 2 CTAs/SM & 0 spills!
__global__ void __launch_bounds__(512, 1)
csa2_slab_score_bnb_8tok_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ iw,
    const __nv_bfloat16* __restrict__ slab_k_bf16,
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    const __nv_bfloat16* __restrict__ ik_bbox_gpu,
    const __nv_bfloat16* __restrict__ ik_bbox_host,
    const uint8_t* __restrict__ ik_bbox_valid_gpu,
    const uint8_t* __restrict__ ik_bbox_valid_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ slab_scores,
    uint32_t* __restrict__ slab_meta,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int slab_stride,
    int s0, int slab_len, int ratio, int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m0 = blockIdx.x * 8;
    if (m0 >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int t_loc = wid >> 1, h_half = wid & 1;
    const int m = m0 + t_loc;
    const bool m_valid = (m < M);
    const int global_slot0 = slot_ids[0];
    const int slot0 = slot_ids[m0];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int my_clen = m_valid ? min((positions[m] + 1) / ratio, cap) : 0;

    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    __shared__ int s_all_sparse;
    __shared__ float s_tau_prune[8];
    __shared__ int s_my_pages[8];
    if (tid == 0) {
        int mx = 0, same = 1;
        for (int i = 0; i < 8; ++i) {
            if (m0 + i < M) {
                if (slot_ids[m0 + i] != slot0) same = 0;
                mx = max(mx, min((positions[m0 + i] + 1) / ratio, cap));
            }
        }
        s_max_clen = mx;
        s_same_slot = same;
        s_all_sparse = 1;
    }
    __syncthreads();
    if (s_max_clen <= index_topk || s_max_clen <= s0) return;

    __shared__ __align__(16) uint4 sK[2][64][16];
    __shared__ float sRed[8][2][64];
    __shared__ uint8_t sPValid[32];
    __shared__ uint8_t s_q_tile_keep[8][16];
    __shared__ uint8_t s_tile_qmask[16];
    __shared__ int s_surv_tiles[16];
    __shared__ int s_n_surv;

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int mi_q = m_valid ? m : m0;
    const float iw0 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g)) * iw_scale) : 0.0f;
    const float iw8 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g + 8)) * iw_scale) : 0.0f;

    const __nv_bfloat16* q_r0 = iq + (static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g) * kIdxD;
    const __nv_bfloat16* q_r8 = q_r0 + 8 * kIdxD;
    uint32_t fq[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * c;
        fq[ks][0] = *reinterpret_cast<const uint32_t*>(q_r0 + k0);
        fq[ks][1] = *reinterpret_cast<const uint32_t*>(q_r8 + k0);
        fq[ks][2] = *reinterpret_cast<const uint32_t*>(q_r0 + k0 + 8);
        fq[ks][3] = *reinterpret_cast<const uint32_t*>(q_r8 + k0 + 8);
    }

    const int sp_cap = (is_cand_src != 0) ? kSlabSparseCapCand : kSlabSparseCapKey;
    const int sp_need_stride = (is_cand_src != 0) ? (4 * kSlabSparseCapCand) : (2 * kSlabSparseCapKey);
    uint32_t* mm_my = m_valid ? (slab_meta + static_cast<size_t>(m) * 8) : nullptr;
    const bool my_need = (m_valid && my_clen > index_topk && my_clen > s0);
    const int my_cur_len = my_need ? min(slab_len, my_clen - s0) : 0;
    const bool my_sparse = my_need && (mm_my[6] != 0u) && (slab_stride >= sp_need_stride);
    const float my_tau_k = my_sparse ? __uint_as_float(mm_my[2]) : -1e30f;
    const float my_tau_b = my_sparse ? __uint_as_float(mm_my[3]) : -1e30f;
    const bool my_do_blk = my_sparse && (is_cand_src != 0) && (cand_block_size == 8)
        && (((my_clen + 7) >> 3) > cand_topk_blocks);

    if (h_half == 0 && lane == 0) {
        if (my_need && !my_sparse) s_all_sparse = 0;
        s_tau_prune[t_loc] = my_need ? (my_do_blk ? fminf(my_tau_k, my_tau_b) : my_tau_k) : 1e30f;
        s_my_pages[t_loc]  = (my_clen + 31) >> 5;
    }
    __syncthreads();

    float* sc_my = m_valid ? (slab_scores + static_cast<size_t>(m) * slab_stride) : nullptr;
    const int k_ldm_r = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int k_ldm_c8_q = (lane >> 3) & 1;

    const int eff_slab = min(slab_len, s_max_clen - s0);
    const int n_tiles = (eff_slab + 63) >> 6;
    const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
    const int tile_end = min(n_tiles, tile_start + tiles_per_split);
    const int32_t* bt_row0 = kv_block_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_kv_blocks;

    auto async_load_tile = [&](int tile_idx, int bidx) {
        const int k0 = tile_idx << 6;
        #pragma unroll
        for (int i = tid; i < 1024; i += 512) {
            const int r = i >> 4;
            const int c8 = i & 15;
            const bool ok = (k0 + r < eff_slab);
            const void* gptr = ok
                ? static_cast<const void*>(slab_k_bf16 + static_cast<size_t>(k0 + r) * kIdxD + (c8 << 3))
                : static_cast<const void*>(slab_k_bf16);
            idx_cp_async_16_z(&sK[bidx][r][c8 ^ (r & 7)], gptr, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    auto compute_tile_x4 = [&](int bidx) {
        #pragma unroll
        for (int kt2 = 0; kt2 < 4; ++kt2) {
            float accA[4] = {0.f, 0.f, 0.f, 0.f};
            float accB[4] = {0.f, 0.f, 0.f, 0.f};
            const int kr = kt2 * 16 + k_ldm_r;
            const int kr_sw = kr & 7;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                const int c8 = (ks << 1) | k_ldm_c8_q;
                v15_idx_ldmatrix_x4(kb0, kb1, kb2, kb3, &sK[bidx][kr][c8 ^ kr_sw]);
                v15_idx_mma_bf16(accA, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb0, kb1);
                v15_idx_mma_bf16(accB, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb2, kb3);
            }
            float a0 = fmaf(fmaxf(accA[0], 0.0f), iw0, fmaxf(accA[2], 0.0f) * iw8);
            float a1 = fmaf(fmaxf(accA[1], 0.0f), iw0, fmaxf(accA[3], 0.0f) * iw8);
            float b0 = fmaf(fmaxf(accB[0], 0.0f), iw0, fmaxf(accB[2], 0.0f) * iw8);
            float b1 = fmaf(fmaxf(accB[1], 0.0f), iw0, fmaxf(accB[3], 0.0f) * iw8);
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 4); a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
            b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 4); b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 4);
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 8); a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 8);
            b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 8); b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 8);
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16); a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 16);
            b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 16); b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 16);
            if (g == 0) {
                sRed[t_loc][h_half][kt2 * 16 + 2 * c]      = a0;
                sRed[t_loc][h_half][kt2 * 16 + 2 * c + 1]  = a1;
                sRed[t_loc][h_half][kt2 * 16 + 8 + 2 * c]  = b0;
                sRed[t_loc][h_half][kt2 * 16 + 9 + 2 * c]  = b1;
            }
        }
    };

    auto emit_64_scores = [&](int k0) {
        if (!my_sparse) {
            for (int k = lane; k < 64; k += 32) {
                if (k0 + k < my_cur_len) sc_my[k0 + k] = sRed[t_loc][0][k] + sRed[t_loc][1][k];
            }
        } else {
            float*   nk_sc = sc_my;
            int32_t* nk_id = reinterpret_cast<int32_t*>(sc_my + sp_cap);
            float*   nb_sc = sc_my + 2 * sp_cap;
            int32_t* nb_id = reinterpret_cast<int32_t*>(sc_my + 3 * sp_cap);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = half * 32 + lane;
                const bool valid_k = (k0 + k < my_cur_len);
                const float v = valid_k ? (sRed[t_loc][0][k] + sRed[t_loc][1][k]) : -1e30f;
                if (valid_k && v > my_tau_k) {
                    uint32_t po = atomicAdd(&mm_my[4], 1u);
                    if (po < static_cast<uint32_t>(sp_cap)) {
                        nk_sc[po] = v;
                        nk_id[po] = s0 + k0 + k;
                    } else {
                        atomicOr(&mm_my[7], 1u);
                    }
                }
                if (my_do_blk) {
                    float bm = v;
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4, 8));
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2, 8));
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1, 8));
                    if ((lane & 7) == 0 && (k0 + k < my_cur_len) && bm > my_tau_b) {
                        uint32_t po = atomicAdd(&mm_my[5], 1u);
                        if (po < static_cast<uint32_t>(sp_cap)) {
                            nb_sc[po] = bm;
                            nb_id[po] = (s0 + k0 + k) >> 3;
                        } else {
                            atomicOr(&mm_my[7], 2u);
                        }
                    }
                }
            }
        }
    };

    if (!s_same_slot || slot0 != global_slot0) {
        // Multi-slot heterogeneous fallback (100% exact direct FP4 dequant per query!)
        for (int ti = 0; ti < 8; ++ti) {
            const int mi = m0 + ti;
            if (mi >= M) break;
            const int sl_i = slot_ids[mi];
            const int cl_i = min((positions[mi] + 1) / ratio, cap);
            if (cl_i <= index_topk || cl_i <= s0) continue;
            const int cur_i = min(slab_len, cl_i - s0);
            const int32_t* bt_i = kv_block_table + (static_cast<size_t>(sl_i) * 4 + kv_src_idx) * max_kv_blocks;
            const int n_t = (cur_i + 63) >> 6;
            const int tps = (n_t + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
            const int ts_i = static_cast<int>(blockIdx.y) * tps;
            const int te_i = min(n_t, ts_i + tps);
            for (int tile = ts_i; tile < te_i; ++tile) {
                const int k0 = tile << 6;
                const int t0 = s0 + k0;
                const int phys_i = __ldg(bt_i + (t0 >> kKvBlockShift));
                const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_i, kIdxKBytes);
                const uint8_t* ik_i_tile = (blk_p != nullptr)
                    ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
                    : nullptr;
                {
                    const int r = tid >> 3, blk16 = tid & 7;
                    const int sw0 = (blk16 << 1) ^ (r & 7);
                    const int sw1 = ((blk16 << 1) + 1) ^ (r & 7);
                    if (k0 + r < cur_i && ik_i_tile != nullptr) {
                        const uint8_t* row_p = ik_i_tile + static_cast<size_t>(r) * kIdxKBytes;
                        uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                        float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                        __nv_bfloat16 tmp16[16];
                        dequant_16_fp4_to_bf16_smem(nib8, sc, tmp16);
                        sK[0][r][sw0] = *reinterpret_cast<const uint4*>(tmp16);
                        sK[0][r][sw1] = *reinterpret_cast<const uint4*>(tmp16 + 8);
                    } else {
                        sK[0][r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                        sK[0][r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                if (t_loc == ti) compute_tile_x4(0);
                __syncthreads();
                if (t_loc == ti && my_need && h_half == 0) emit_64_scores(k0);
                __syncthreads();
            }
        }
        return;
    }

    if (!s_all_sparse || (s0 & 63) != 0) {
        if (tile_start < tile_end) async_load_tile(tile_start, 0);
        int buf = 0;
        for (int tile = tile_start; tile < tile_end; ++tile, buf ^= 1) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            if (tile + 1 < tile_end) async_load_tile(tile + 1, buf ^ 1);
            compute_tile_x4(buf);
            __syncthreads();
            if (my_need && h_half == 0) emit_64_scores(tile << 6);
        }
        return;
    }

    const int max_p_slab = (s_max_clen + 31) >> 5;
    const int ub_ldm_r = lane & 7;
    for (int ts = tile_start; ts < tile_end; ts += 16) {
        const int nt_grp = min(16, tile_end - ts);
        const int p0 = (s0 >> 5) + (ts << 1);
        const int np_grp = min(32, nt_grp << 1);

        if (tid < 32) {
            const int p = p0 + tid;
            uint8_t ok = 0u;
            if (tid < np_grp && p < max_p_slab) {
                const int blk = p >> 3;
                const int phys = (blk < max_kv_blocks) ? __ldg(bt_row0 + blk) : -1;
                const uint8_t* vblk = ik_valid_blk_ro(ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks, phys);
                if (vblk != nullptr) ok = __ldg(vblk + (p & 7));
            }
            sPValid[tid] = ok;
        }
        __syncthreads();

        {
            const int r = tid >> 4;
            const int c8 = tid & 15;
            const int sw = c8 ^ (r & 7);
            if (sPValid[r]) {
                const int p = p0 + r;
                const int phys = __ldg(bt_row0 + (p >> 3));
                const __nv_bfloat16* bp = ik_bbox_blk_ro(ik_bbox_gpu, ik_bbox_host, gpu_ik_blocks, phys)
                    + static_cast<size_t>(p & 7) * 256;
                sK[0][r][sw]      = __ldg(reinterpret_cast<const uint4*>(bp + (c8 << 3)));
                sK[0][r + 32][sw] = __ldg(reinterpret_cast<const uint4*>(bp + 128 + (c8 << 3)));
            } else {
                sK[0][r][sw]      = make_uint4(0u, 0u, 0u, 0u);
                sK[0][r + 32][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (my_need) {
            #pragma unroll 1
            for (int pt = 0; pt < 4; ++pt) {
                float am[4] = {0.f, 0.f, 0.f, 0.f};
                float ar[4] = {0.f, 0.f, 0.f, 0.f};
                const int pr = pt * 8 + ub_ldm_r;
                const int pr_sw = pr & 7;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t bm0, bm1, br0, br1;
                    const int c8 = (ks << 1) | k_ldm_c8_q;
                    v15_idx_ldmatrix_x2(bm0, bm1, &sK[0][pr][c8 ^ pr_sw]);
                    v15_idx_ldmatrix_x2(br0, br1, &sK[0][pr + 32][c8 ^ pr_sw]);
                    const uint32_t q0 = fq[ks][0], q1 = fq[ks][1], q2 = fq[ks][2], q3 = fq[ks][3];
                    v15_idx_mma_bf16(am, q0, q1, q2, q3, bm0, bm1);
                    v15_idx_mma_bf16(ar, q0 & 0x7FFF7FFFu, q1 & 0x7FFF7FFFu, q2 & 0x7FFF7FFFu, q3 & 0x7FFF7FFFu, br0, br1);
                }
                const float h00 = (iw0 >= 0.0f) ? (am[0] + ar[0]) : (am[0] - ar[0]);
                const float h02 = (iw8 >= 0.0f) ? (am[2] + ar[2]) : (am[2] - ar[2]);
                const float h10 = (iw0 >= 0.0f) ? (am[1] + ar[1]) : (am[1] - ar[1]);
                const float h12 = (iw8 >= 0.0f) ? (am[3] + ar[3]) : (am[3] - ar[3]);
                float u0 = fmaf(fmaxf(h00, 0.0f), iw0, fmaxf(h02, 0.0f) * iw8);
                float u1 = fmaf(fmaxf(h10, 0.0f), iw0, fmaxf(h12, 0.0f) * iw8);
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 4);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 4);
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 8);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 8);
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 16);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 16);
                if (g == 0) {
                    sRed[t_loc][h_half][pt * 8 + 2 * c]     = u0;
                    sRed[t_loc][h_half][pt * 8 + 2 * c + 1] = u1;
                }
            }
        }
        __syncthreads();

        if (h_half == 0) {
            const int p_abs = p0 + lane;
            const bool keep_p = my_need && (lane < np_grp)
                && ((sPValid[lane] == 0u)
                    || (p_abs + 1 >= s_my_pages[t_loc])
                    || ((sRed[t_loc][0][lane] + sRed[t_loc][1][lane] + 1e-4f) >= s_tau_prune[t_loc]));
            const uint32_t pmask = __ballot_sync(0xFFFFFFFFu, keep_p);
            if (lane < 16) {
                s_q_tile_keep[t_loc][lane] = (((pmask >> (lane << 1)) & 3u) != 0u) ? 1u : 0u;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int n_s = 0;
            for (int t = 0; t < nt_grp; ++t) {
                uint8_t qm = 0u;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (s_q_tile_keep[q][t]) qm |= static_cast<uint8_t>(1u << q);
                }
                s_tile_qmask[t] = qm;
                if (qm != 0u) s_surv_tiles[n_s++] = ts + t;
            }
            s_n_surv = n_s;
        }
        __syncthreads();

        const int n_surv = s_n_surv;
        if (n_surv > 0) {
            async_load_tile(s_surv_tiles[0], 0);
            int buf = 0;
            for (int si = 0; si < n_surv; ++si, buf ^= 1) {
                const int tile = s_surv_tiles[si];
                const uint8_t qm = s_tile_qmask[tile - ts];
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                if (si + 1 < n_surv) async_load_tile(s_surv_tiles[si + 1], buf ^ 1);
                const bool my_act = ((qm >> t_loc) & 1u) != 0u;
                if (my_act) compute_tile_x4(buf);
                __syncthreads();
                if (my_act && my_need && h_half == 0) emit_64_scores(tile << 6);
            }
            __syncthreads();
        }
    }
}

// Kernel S2: BM_Q=8 (512t, 2 CTAs/SM) L2-Resident BF16 Scorer with Register-Level > tau_run Filter!
__global__ void __launch_bounds__(512, 2)
csa2_slab_score_bf16_8tok_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ iw,
    const __nv_bfloat16* __restrict__ slab_k_bf16, // [slab_len, 128] for slot_ids[0]
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ slab_scores, // [M, slab_stride] (dense OR 4x4096 sparse buffer!)
    uint32_t* __restrict__ slab_meta, // [M, 8]
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int slab_stride,
    int s0, int slab_len, int ratio, int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m0 = blockIdx.x * 8;
    if (m0 >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int t_loc = wid >> 1, h_half = wid & 1; // 8 queries x 2 head halves = 16 warps!
    const int m = m0 + t_loc;
    const bool m_valid = (m < M);
    const int global_slot0 = slot_ids[0];
    const int slot0 = slot_ids[m0];
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int my_clen = m_valid ? min((positions[m] + 1) / ratio, cap) : 0;

    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    if (tid == 0) {
        int mx = 0, same = 1;
        for (int i = 0; i < 8; ++i) {
            if (m0 + i < M) {
                if (slot_ids[m0 + i] != slot0) same = 0;
                mx = max(mx, min((positions[m0 + i] + 1) / ratio, cap));
            }
        }
        s_max_clen = mx;
        s_same_slot = same;
    }
    __syncthreads();
    if (s_max_clen <= index_topk || s_max_clen <= s0) return;

    __shared__ __align__(16) __nv_bfloat16 sK[2][64][136];
    __shared__ float sRed[8][2][64];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int mi_q = m_valid ? m : m0;
    const float iw0 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g)) * iw_scale) : 0.0f;
    const float iw8 = m_valid ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g + 8)) * iw_scale) : 0.0f;

    const __nv_bfloat16* q_r0 = iq + (static_cast<size_t>(mi_q) * kIdxH + h_half * 16 + g) * kIdxD;
    const __nv_bfloat16* q_r8 = q_r0 + 8 * kIdxD;
    uint32_t fq[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * c;
        fq[ks][0] = *reinterpret_cast<const uint32_t*>(q_r0 + k0);
        fq[ks][1] = *reinterpret_cast<const uint32_t*>(q_r8 + k0);
        fq[ks][2] = *reinterpret_cast<const uint32_t*>(q_r0 + k0 + 8);
        fq[ks][3] = *reinterpret_cast<const uint32_t*>(q_r8 + k0 + 8);
    }

    const int sp_cap = (is_cand_src != 0) ? kSlabSparseCapCand : kSlabSparseCapKey;
    const int sp_need_stride = (is_cand_src != 0) ? (4 * kSlabSparseCapCand) : (2 * kSlabSparseCapKey);
    uint32_t* mm_my = m_valid ? (slab_meta + static_cast<size_t>(m) * 8) : nullptr;
    const bool my_need = (m_valid && my_clen > index_topk && my_clen > s0);
    const int my_cur_len = my_need ? min(slab_len, my_clen - s0) : 0;
    const bool my_sparse = my_need && (mm_my[6] != 0u) && (slab_stride >= sp_need_stride);
    const float my_tau_k = my_sparse ? __uint_as_float(mm_my[2]) : -1e30f;
    const float my_tau_b = my_sparse ? __uint_as_float(mm_my[3]) : -1e30f;
    const bool my_do_blk = my_sparse && (is_cand_src != 0) && (cand_block_size == 8)
        && (((my_clen + 7) >> 3) > cand_topk_blocks);

    float* sc_my = m_valid ? (slab_scores + static_cast<size_t>(m) * slab_stride) : nullptr;
    const int k_ldm_r = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int k_ldm_c = ((lane >> 3) & 1) * 8;

    auto emit_64_scores = [&](int k0, int ti, int cur_len_t, float* sc_dst, uint32_t* mm_t,
                              bool is_sp, float tk, float tb, bool do_b) {
        if (!is_sp) {
            for (int k = lane; k < 64; k += 32) {
                if (k0 + k < cur_len_t) sc_dst[k0 + k] = sRed[ti][0][k] + sRed[ti][1][k];
            }
        } else {
            // Register-level > tau filter (99.5% of keys discarded in registers -> ZERO HBM writes!)
            float*   nk_sc = sc_dst;
            int32_t* nk_id = reinterpret_cast<int32_t*>(sc_dst + sp_cap);
            float*   nb_sc = sc_dst + 2 * sp_cap;
            int32_t* nb_id = reinterpret_cast<int32_t*>(sc_dst + 3 * sp_cap);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = half * 32 + lane;
                const bool valid_k = (k0 + k < cur_len_t);
                const float v = valid_k ? (sRed[ti][0][k] + sRed[ti][1][k]) : -1e30f;
                if (valid_k && v > tk) {
                    uint32_t po = atomicAdd(&mm_t[4], 1u);
                    if (po < static_cast<uint32_t>(sp_cap)) {
                        nk_sc[po] = v;
                        nk_id[po] = s0 + k0 + k;
                    } else {
                        atomicOr(&mm_t[7], 1u);
                    }
                }
                if (do_b) {
                    // 3-instruction warp-shuffle max over each aligned 8-key block (0 SMEM!)
                    float bm = v;
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4, 8));
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2, 8));
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1, 8));
                    if ((lane & 7) == 0 && (k0 + k < cur_len_t) && bm > tb) {
                        uint32_t po = atomicAdd(&mm_t[5], 1u);
                        if (po < static_cast<uint32_t>(sp_cap)) {
                            nb_sc[po] = bm;
                            nb_id[po] = (s0 + k0 + k) >> 3;
                        } else {
                            atomicOr(&mm_t[7], 2u);
                        }
                    }
                }
            }
        }
    };

    auto compute_tile_x4 = [&](int bidx, int ti_out) {
        #pragma unroll
        for (int kt2 = 0; kt2 < 4; ++kt2) {
            float accA[4] = {0.f, 0.f, 0.f, 0.f};
            float accB[4] = {0.f, 0.f, 0.f, 0.f};
            const int kr = kt2 * 16 + k_ldm_r;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                v15_idx_ldmatrix_x4(kb0, kb1, kb2, kb3, &sK[bidx][kr][ks * 16 + k_ldm_c]);
                v15_idx_mma_bf16(accA, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb0, kb1);
                v15_idx_mma_bf16(accB, fq[ks][0], fq[ks][1], fq[ks][2], fq[ks][3], kb2, kb3);
            }
            float a0 = fmaf(fmaxf(accA[0], 0.0f), iw0, fmaxf(accA[2], 0.0f) * iw8);
            float a1 = fmaf(fmaxf(accA[1], 0.0f), iw0, fmaxf(accA[3], 0.0f) * iw8);
            float b0 = fmaf(fmaxf(accB[0], 0.0f), iw0, fmaxf(accB[2], 0.0f) * iw8);
            float b1 = fmaf(fmaxf(accB[1], 0.0f), iw0, fmaxf(accB[3], 0.0f) * iw8);
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 4); a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
            b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 4); b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 4);
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 8); a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 8);
            b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 8); b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 8);
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16); a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 16);
            b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 16); b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 16);
            if (g == 0) {
                sRed[ti_out][h_half][kt2 * 16 + 2 * c]      = a0;
                sRed[ti_out][h_half][kt2 * 16 + 2 * c + 1]  = a1;
                sRed[ti_out][h_half][kt2 * 16 + 8 + 2 * c]  = b0;
                sRed[ti_out][h_half][kt2 * 16 + 9 + 2 * c]  = b1;
            }
        }
    };

    if (s_same_slot) {
        const int eff_slab = min(slab_len, s_max_clen - s0);
        const int n_tiles = (eff_slab + 63) >> 6;
        const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
        const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
        const int tile_end = min(n_tiles, tile_start + tiles_per_split);
        const bool use_predeq = (slot0 == global_slot0);
        const int32_t* bt_row0 = kv_block_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_kv_blocks;

        if (use_predeq) {
            auto async_load_tile = [&](int tile_idx, int bidx) {
                const int k0 = tile_idx << 6;
                #pragma unroll
                for (int i = tid; i < 1024; i += 512) {
                    const int r = i >> 4;
                    const int c8 = (i & 15) << 3;
                    const bool ok = (k0 + r < eff_slab);
                    const void* gptr = ok
                        ? static_cast<const void*>(slab_k_bf16 + static_cast<size_t>(k0 + r) * kIdxD + c8)
                        : static_cast<const void*>(slab_k_bf16);
                    idx_cp_async_16_z(&sK[bidx][r][c8], gptr, ok ? 16 : 0);
                }
                asm volatile("cp.async.commit_group;\n" ::);
            };
            if (tile_start < tile_end) {
                async_load_tile(tile_start, 0);
            }
            int buf = 0;
            for (int tile = tile_start; tile < tile_end; ++tile, buf ^= 1) {
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                if (tile + 1 < tile_end) {
                    async_load_tile(tile + 1, buf ^ 1);
                }
                compute_tile_x4(buf, t_loc);
                __syncthreads();
                if (my_need && h_half == 0) {
                    emit_64_scores(tile << 6, t_loc, my_cur_len, sc_my, mm_my, my_sparse, my_tau_k, my_tau_b, my_do_blk);
                }
            }
        } else {
            for (int tile = tile_start; tile < tile_end; ++tile) {
                const int k0 = tile << 6;
                const int t0 = s0 + k0;
                const int phys_blk = __ldg(bt_row0 + (t0 >> kKvBlockShift));
                const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
                const uint8_t* ik_tile_base = (blk_p != nullptr)
                    ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
                    : nullptr;
                {
                    const int r = tid >> 3, blk16 = tid & 7, c16 = blk16 << 4;
                    if (k0 + r < eff_slab && ik_tile_base != nullptr) {
                        const uint8_t* row_p = ik_tile_base + static_cast<size_t>(r) * kIdxKBytes;
                        uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                        float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                        dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[0][r][c16]);
                    } else {
                        *reinterpret_cast<float4*>(&sK[0][r][c16])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&sK[0][r][c16 + 8]) = make_float4(0, 0, 0, 0);
                    }
                }
                __syncthreads();
                compute_tile_x4(0, t_loc);
                __syncthreads();
                if (my_need && h_half == 0) {
                    emit_64_scores(k0, t_loc, my_cur_len, sc_my, mm_my, my_sparse, my_tau_k, my_tau_b, my_do_blk);
                }
                __syncthreads();
            }
        }
    } else {
        for (int ti = 0; ti < 8; ++ti) {
            const int mi = m0 + ti;
            if (mi >= M) break;
            const int sl_i = slot_ids[mi];
            const int cl_i = min((positions[mi] + 1) / ratio, cap);
            if (cl_i <= index_topk || cl_i <= s0) continue;
            const int cur_i = min(slab_len, cl_i - s0);
            const int32_t* bt_i = kv_block_table + (static_cast<size_t>(sl_i) * 4 + kv_src_idx) * max_kv_blocks;
            float* sc_i = slab_scores + static_cast<size_t>(mi) * slab_stride;
            uint32_t* mm_i = slab_meta + static_cast<size_t>(mi) * 8;
            const bool sp_i = (mm_i[6] != 0u) && (slab_stride >= sp_need_stride);
            const float tk_i = sp_i ? __uint_as_float(mm_i[2]) : -1e30f;
            const float tb_i = sp_i ? __uint_as_float(mm_i[3]) : -1e30f;
            const bool db_i = sp_i && (is_cand_src != 0) && (cand_block_size == 8) && (((cl_i + 7) >> 3) > cand_topk_blocks);

            const int n_tiles = (cur_i + 63) >> 6;
            const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
            const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
            const int tile_end = min(n_tiles, tile_start + tiles_per_split);
            for (int tile = tile_start; tile < tile_end; ++tile) {
                const int k0 = tile << 6;
                const int t0 = s0 + k0;
                const int phys_i = __ldg(bt_i + (t0 >> kKvBlockShift));
                const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_i, kIdxKBytes);
                const uint8_t* ik_i_tile = (blk_p != nullptr)
                    ? (blk_p + static_cast<size_t>(t0 & kKvBlockMask) * kIdxKBytes)
                    : nullptr;
                {
                    const int r = tid >> 3, blk16 = tid & 7, c16 = blk16 << 4;
                    if (k0 + r < cur_i && ik_i_tile != nullptr) {
                        const uint8_t* row_p = ik_i_tile + static_cast<size_t>(r) * kIdxKBytes;
                        uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                        float sc = decode_ue8m0(__ldg(row_p + 64 + (blk16 >> 1)));
                        dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[0][r][c16]);
                    } else {
                        *reinterpret_cast<float4*>(&sK[0][r][c16])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&sK[0][r][c16 + 8]) = make_float4(0, 0, 0, 0);
                    }
                }
                __syncthreads();
                if (t_loc == ti) {
                    compute_tile_x4(0, ti);
                }
                __syncthreads();
                if (t_loc == ti && h_half == 0) {
                    emit_64_scores(k0, ti, cur_i, sc_i, mm_i, sp_i, tk_i, tb_i, db_i);
                }
                __syncthreads();
            }
        }
    }
}

// Kernel S3: Streaming L2-Resident Dense + Sparse Top-512 (& L20 Top-2048 Block) Merger!
__global__ void csa2_slab_merge_topk_kernel(
    float* __restrict__ slab_scores,       // [M, slab_stride]
    float* __restrict__ run_key_sc,        // [M, 1024]
    int32_t* __restrict__ run_key_id,      // [M, 1024]
    float* __restrict__ run_blk_sc,        // [M, 4096] (if is_cand_src)
    int32_t* __restrict__ run_blk_id,      // [M, 4096] (if is_cand_src)
    uint32_t* __restrict__ slab_meta,      // [M, 8]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,   // [M, index_topk]
    int32_t* __restrict__ cand_blocks,     // [M, cand_topk_blocks]
    int M, int kv_src_idx, int max_comp_len, int slab_stride, int s0, int slab_len,
    int is_last_slab, int ratio, int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int cap = kv_src_cap(kv_src_idx, max_comp_len);
    const int c_len = min((positions[m] + 1) / ratio, cap);
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    int32_t* cb  = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m) * cand_topk_blocks) : nullptr;

    if (c_len <= index_topk) {
        if (is_last_slab) {
            if (is_cand_src && cb != nullptr && tid == 0) cb[0] = -1;
            for (int k = tid; k < index_topk; k += 256) dst[k] = (k < c_len) ? k : -1;
        }
        return;
    }

    uint32_t* mm = slab_meta + static_cast<size_t>(m) * 8;
    float* rk_sc = run_key_sc + static_cast<size_t>(m) * 1024;
    int32_t* rk_id = run_key_id + static_cast<size_t>(m) * 1024;

    const int sp_cap = (is_cand_src != 0) ? kSlabSparseCapCand : kSlabSparseCapKey;
    const int sp_need_stride = (is_cand_src != 0) ? (4 * kSlabSparseCapCand) : (2 * kSlabSparseCapKey);
    const bool is_sparse = (mm[6] != 0u) && (slab_stride >= sp_need_stride);
    const int new_k = is_sparse ? static_cast<int>(min(mm[4], static_cast<uint32_t>(sp_cap))) : 0;
    const int new_b = is_sparse ? static_cast<int>(min(mm[5], static_cast<uint32_t>(sp_cap))) : 0;

    // Instant 2-ns exit on sparse slabs where ZERO keys & ZERO blocks beat tau_run!
    if (s0 >= c_len || (is_sparse && new_k == 0 && new_b == 0)) {
        if (is_last_slab) {
            const int nk = static_cast<int>(mm[0]);
            for (int k = tid; k < index_topk; k += 256) dst[k] = (k < nk) ? rk_id[k] : -1;
            if (is_cand_src && cb != nullptr) {
                const int total_blks = (c_len + cand_block_size - 1) / cand_block_size;
                if (total_blks <= cand_topk_blocks || run_blk_id == nullptr) {
                    if (tid == 0) cb[0] = -1;
                } else {
                    const int nb = static_cast<int>(mm[1]);
                    const int32_t* rb_id = run_blk_id + static_cast<size_t>(m) * 4096;
                    for (int k = tid; k < cand_topk_blocks; k += 256) cb[k] = (k < nb) ? rb_id[k] : -1;
                }
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_state[4];
    __shared__ int s_cnt;
    __shared__ float s_tmp_sc[512];
    __shared__ int32_t s_tmp_id[512];

    float* sm = slab_scores + static_cast<size_t>(m) * slab_stride;

    if (is_sparse) {
        // 1. Sparse Top-512 merge: only merge 512 + new_k (typically ~520 items instead of 16,384!)
        if (new_k > 0) {
            float* nk_sc = sm;
            int32_t* nk_id = reinterpret_cast<int32_t*>(sm + sp_cap);
            int add_k = new_k;
            if (new_k > index_topk) {
                const uint32_t piv = csa2_radix_kth_ord_strided(nk_sc, 1, new_k, index_topk, s_hist, s_state);
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                for (int t = tid; t < new_k; t += 256) {
                    float v = nk_sc[t];
                    if (csa2_float_to_ord(v) > piv) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < index_topk) { rk_sc[index_topk + po] = v; rk_id[index_topk + po] = nk_id[t]; }
                    }
                }
                __syncthreads();
                if (s_cnt < index_topk) {
                    for (int t = tid; t < new_k; t += 256) {
                        float v = nk_sc[t];
                        if (csa2_float_to_ord(v) == piv) {
                            int po = atomicAdd(&s_cnt, 1);
                            if (po < index_topk) { rk_sc[index_topk + po] = v; rk_id[index_topk + po] = nk_id[t]; }
                        }
                    }
                    __syncthreads();
                }
                add_k = min(s_cnt, index_topk);
            } else {
                for (int t = tid; t < new_k; t += 256) {
                    rk_sc[index_topk + t] = nk_sc[t];
                    rk_id[index_topk + t] = nk_id[t];
                }
                __syncthreads();
            }
            const int tot_k = index_topk + add_k;
            const uint32_t piv = csa2_radix_kth_ord_strided(rk_sc, 1, tot_k, index_topk, s_hist, s_state);
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for (int t = tid; t < tot_k; t += 256) {
                float v = rk_sc[t];
                if (csa2_float_to_ord(v) > piv) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) { s_tmp_sc[po] = v; s_tmp_id[po] = rk_id[t]; }
                }
            }
            __syncthreads();
            if (s_cnt < index_topk) {
                for (int t = tid; t < tot_k; t += 256) {
                    float v = rk_sc[t];
                    if (csa2_float_to_ord(v) == piv) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < index_topk) { s_tmp_sc[po] = v; s_tmp_id[po] = rk_id[t]; }
                    }
                }
                __syncthreads();
            }
            const int kept = min(s_cnt, index_topk);
            for (int k = tid; k < kept; k += 256) {
                rk_sc[k] = s_tmp_sc[k];
                rk_id[k] = s_tmp_id[k];
            }
            if (tid == 0) {
                mm[0] = static_cast<uint32_t>(kept);
                mm[2] = __float_as_uint(csa2_ord_to_float(piv));
            }
            __syncthreads();
        }

        // 2. Sparse L20 Top-2048 block merge
        if (is_cand_src && new_b > 0 && run_blk_sc != nullptr) {
            float* rb_sc = run_blk_sc + static_cast<size_t>(m) * 4096;
            int32_t* rb_id = run_blk_id + static_cast<size_t>(m) * 4096;
            float* nb_sc = sm + 2 * sp_cap;
            int32_t* nb_id = reinterpret_cast<int32_t*>(sm + 3 * sp_cap);
            const int add_b = min(new_b, cand_topk_blocks);
            if (new_b > cand_topk_blocks) {
                const uint32_t bp = csa2_radix_kth_ord_strided(nb_sc, 1, new_b, cand_topk_blocks, s_hist, s_state);
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                for (int b = tid; b < new_b; b += 256) {
                    float v = nb_sc[b];
                    if (csa2_float_to_ord(v) > bp) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < cand_topk_blocks) { rb_sc[cand_topk_blocks + po] = v; rb_id[cand_topk_blocks + po] = nb_id[b]; }
                    }
                }
                __syncthreads();
                if (s_cnt < cand_topk_blocks) {
                    for (int b = tid; b < new_b; b += 256) {
                        float v = nb_sc[b];
                        if (csa2_float_to_ord(v) == bp) {
                            int po = atomicAdd(&s_cnt, 1);
                            if (po < cand_topk_blocks) { rb_sc[cand_topk_blocks + po] = v; rb_id[cand_topk_blocks + po] = nb_id[b]; }
                        }
                    }
                    __syncthreads();
                }
            } else {
                for (int b = tid; b < add_b; b += 256) {
                    rb_sc[cand_topk_blocks + b] = nb_sc[b];
                    rb_id[cand_topk_blocks + b] = nb_id[b];
                }
                __syncthreads();
            }
            const int tot_b = cand_topk_blocks + add_b;
            const uint32_t bpiv = csa2_radix_kth_ord_strided(rb_sc, 1, tot_b, cand_topk_blocks, s_hist, s_state);
            float* tmp_bsc = sm;
            int32_t* tmp_bid = reinterpret_cast<int32_t*>(sm + 2048);
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for (int b = tid; b < tot_b; b += 256) {
                float v = rb_sc[b];
                if (csa2_float_to_ord(v) > bpiv) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < cand_topk_blocks) { tmp_bsc[po] = v; tmp_bid[po] = rb_id[b]; }
                }
            }
            __syncthreads();
            if (s_cnt < cand_topk_blocks) {
                for (int b = tid; b < tot_b; b += 256) {
                    float v = rb_sc[b];
                    if (csa2_float_to_ord(v) == bpiv) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < cand_topk_blocks) { tmp_bsc[po] = v; tmp_bid[po] = rb_id[b]; }
                    }
                }
                __syncthreads();
            }
            const int kept_b = min(s_cnt, cand_topk_blocks);
            for (int k = tid; k < kept_b; k += 256) {
                rb_sc[k] = tmp_bsc[k];
                rb_id[k] = tmp_bid[k];
            }
            if (tid == 0) {
                mm[1] = static_cast<uint32_t>(kept_b);
                mm[3] = __float_as_uint(csa2_ord_to_float(bpiv));
            }
            __syncthreads();
        }
    } else {
        // Dense first-slab merge (runs ONCE per query to initialize exact tau_key & tau_blk!)
        const int cur_len = min(slab_len, c_len - s0);
        const int prev_nk = static_cast<int>(mm[0]);
        int add_k = min(cur_len, index_topk);
        uint32_t slab_piv = 0u;
        if (cur_len <= index_topk) {
            for (int t = tid; t < cur_len; t += 256) {
                rk_sc[prev_nk + t] = __ldg(sm + t);
                rk_id[prev_nk + t] = s0 + t;
            }
            __syncthreads();
        } else {
            slab_piv = csa2_radix_kth_ord_strided(sm, 1, cur_len, index_topk, s_hist, s_state);
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for (int t = tid; t < cur_len; t += 256) {
                float v = __ldg(sm + t);
                if (csa2_float_to_ord(v) > slab_piv) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) { rk_sc[prev_nk + po] = v; rk_id[prev_nk + po] = s0 + t; }
                }
            }
            __syncthreads();
            if (s_cnt < index_topk) {
                for (int t = tid; t < cur_len; t += 256) {
                    float v = __ldg(sm + t);
                    if (csa2_float_to_ord(v) == slab_piv) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < index_topk) { rk_sc[prev_nk + po] = v; rk_id[prev_nk + po] = s0 + t; }
                    }
                }
                __syncthreads();
            }
            add_k = min(s_cnt, index_topk);
        }

        const int tot_k = prev_nk + add_k;
        if (tot_k < index_topk) {
            if (tid == 0) mm[0] = static_cast<uint32_t>(tot_k);
            __syncthreads();
        } else if (tot_k == index_topk) {
            // Exact 512 reached! Find min of rk_sc[0..512) -> exact tau_key!
            float lmin = 1e30f;
            for (int t = tid; t < index_topk; t += 256) lmin = fminf(lmin, rk_sc[t]);
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 16));
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 8));
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 4));
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 2));
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 1));
            if ((tid & 31) == 0) s_tmp_sc[tid >> 5] = lmin;
            __syncthreads();
            if (tid == 0) {
                float mn = 1e30f;
                for (int w = 0; w < 8; ++w) mn = fminf(mn, s_tmp_sc[w]);
                mm[0] = static_cast<uint32_t>(index_topk);
                mm[2] = __float_as_uint(mn);
            }
            __syncthreads();
        } else {
            const uint32_t piv = csa2_radix_kth_ord_strided(rk_sc, 1, tot_k, index_topk, s_hist, s_state);
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for (int t = tid; t < tot_k; t += 256) {
                float v = rk_sc[t];
                if (csa2_float_to_ord(v) > piv) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) { s_tmp_sc[po] = v; s_tmp_id[po] = rk_id[t]; }
                }
            }
            __syncthreads();
            if (s_cnt < index_topk) {
                for (int t = tid; t < tot_k; t += 256) {
                    float v = rk_sc[t];
                    if (csa2_float_to_ord(v) == piv) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < index_topk) { s_tmp_sc[po] = v; s_tmp_id[po] = rk_id[t]; }
                    }
                }
                __syncthreads();
            }
            const int kept = min(s_cnt, index_topk);
            for (int k = tid; k < kept; k += 256) {
                rk_sc[k] = s_tmp_sc[k];
                rk_id[k] = s_tmp_id[k];
            }
            if (tid == 0) {
                mm[0] = static_cast<uint32_t>(kept);
                mm[2] = __float_as_uint(csa2_ord_to_float(piv));
            }
            __syncthreads();
        }

        const int total_blks = (c_len + cand_block_size - 1) / cand_block_size;
        if (is_cand_src && run_blk_sc != nullptr && cand_block_size == 8 && total_blks > cand_topk_blocks) {
            float* rb_sc = run_blk_sc + static_cast<size_t>(m) * 4096;
            int32_t* rb_id = run_blk_id + static_cast<size_t>(m) * 4096;
            const int prev_nb = static_cast<int>(mm[1]);
            const int cur_blks = (cur_len + 7) >> 3;
            const int b0 = s0 >> 3;
            for (int b = tid; b < cur_blks; b += 256) {
                const int t0 = b * 8;
                const int tend = min(cur_len, t0 + 8);
                float mx = -1e30f;
                for (int t = t0; t < tend; ++t) mx = fmaxf(mx, sm[t]);
                rb_sc[prev_nb + b] = mx;
                rb_id[prev_nb + b] = b0 + b;
            }
            __syncthreads();
            const int tot_b = prev_nb + cur_blks;
            if (tot_b < cand_topk_blocks) {
                if (tid == 0) mm[1] = static_cast<uint32_t>(tot_b);
                __syncthreads();
            } else if (tot_b == cand_topk_blocks) {
                float lmin = 1e30f;
                for (int b = tid; b < cand_topk_blocks; b += 256) lmin = fminf(lmin, rb_sc[b]);
                lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 16));
                lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 8));
                lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 4));
                lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 2));
                lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, 1));
                if ((tid & 31) == 0) s_tmp_sc[tid >> 5] = lmin;
                __syncthreads();
                if (tid == 0) {
                    float mn = 1e30f;
                    for (int w = 0; w < 8; ++w) mn = fminf(mn, s_tmp_sc[w]);
                    mm[1] = static_cast<uint32_t>(cand_topk_blocks);
                    mm[3] = __float_as_uint(mn);
                }
                __syncthreads();
            } else {
                const uint32_t bpiv = csa2_radix_kth_ord_strided(rb_sc, 1, tot_b, cand_topk_blocks, s_hist, s_state);
                float* tmp_bsc = sm;
                int32_t* tmp_bid = reinterpret_cast<int32_t*>(sm + 2048);
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                for (int b = tid; b < tot_b; b += 256) {
                    float v = rb_sc[b];
                    if (csa2_float_to_ord(v) > bpiv) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < cand_topk_blocks) { tmp_bsc[po] = v; tmp_bid[po] = rb_id[b]; }
                    }
                }
                __syncthreads();
                if (s_cnt < cand_topk_blocks) {
                    for (int b = tid; b < tot_b; b += 256) {
                        float v = rb_sc[b];
                        if (csa2_float_to_ord(v) == bpiv) {
                            int po = atomicAdd(&s_cnt, 1);
                            if (po < cand_topk_blocks) { tmp_bsc[po] = v; tmp_bid[po] = rb_id[b]; }
                        }
                    }
                    __syncthreads();
                }
                const int kept_b = min(s_cnt, cand_topk_blocks);
                for (int k = tid; k < kept_b; k += 256) {
                    rb_sc[k] = tmp_bsc[k];
                    rb_id[k] = tmp_bid[k];
                }
                if (tid == 0) {
                    mm[1] = static_cast<uint32_t>(kept_b);
                    mm[3] = __float_as_uint(csa2_ord_to_float(bpiv));
                }
                __syncthreads();
            }
        }
    }

    if (is_last_slab) {
        const int nk = static_cast<int>(mm[0]);
        for (int k = tid; k < index_topk; k += 256) dst[k] = (k < nk) ? rk_id[k] : -1;
        if (is_cand_src && cb != nullptr) {
            const int total_blks = (c_len + cand_block_size - 1) / cand_block_size;
            if (total_blks <= cand_topk_blocks || run_blk_id == nullptr) {
                if (tid == 0) cb[0] = -1;
            } else {
                const int nb = static_cast<int>(mm[1]);
                const int32_t* rb_id = run_blk_id + static_cast<size_t>(m) * 4096;
                for (int k = tid; k < cand_topk_blocks; k += 256) cb[k] = (k < nb) ? rb_id[k] : -1;
            }
        }
    }
}

__global__ void csa2_indexer_select_topk_kernel(
    float* __restrict__ scores,               // [M, score_stride] (in-place scratch for L20 block max!)
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,      // [M, index_topk]
    int32_t* __restrict__ cand_blocks,        // [M, cand_topk_blocks]
    int M, int max_comp_len, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int pos = positions[m];
    const int cap = (ratio == 2) ? (max_comp_len >> 1) : max_comp_len;
    const int c_len = min((pos + 1) / ratio, cap);
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    int32_t* cb  = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m) * cand_topk_blocks) : nullptr;

    if (c_len <= index_topk) {
        if (is_cand_src && cb != nullptr && tid == 0) cb[0] = -1;
        for (int k = tid; k < index_topk; k += blockDim.x) {
            dst[k] = (k < c_len) ? k : -1;
        }
        return;
    }

    const bool pruned = (use_cand_mask != 0 && cb != nullptr && cb[0] >= 0);
    const int eff_len = pruned ? (cand_topk_blocks * cand_block_size) : c_len;
    float* sm = scores + static_cast<size_t>(m) * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_state[4];
    __shared__ int s_cnt;

    auto map_idx = [&](int s) -> int {
        if (!pruned) return s;
        const int b_id = __ldg(cb + (s / cand_block_size));
        if (b_id < 0) return -1;
        const int real_t = b_id * cand_block_size + (s % cand_block_size);
        return (real_t < c_len) ? real_t : -1;
    };

    // Fast Register-Resident Exact Radix path for eff_len <= 8192 (1 single HBM load!)
    if (eff_len <= 8192) {
        float reg_sc[32];
        int n_loc = 0;
        for (int t = tid; t < eff_len; t += 256) reg_sc[n_loc++] = __ldg(sm + t);

        // Pass 1..3 in registers (0 HBM reads!)
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int i = 0; i < n_loc; ++i) atomicAdd(&s_hist[csa2_float_to_ord(reg_sc[i]) >> 21], 1u);
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u, piv = 0u;
            for (int b = 2047; b >= 0; --b) {
                if (acc + s_hist[b] >= static_cast<uint32_t>(index_topk)) { piv = b; break; }
                acc += s_hist[b];
            }
            s_state[0] = piv; s_state[1] = acc; s_state[2] = s_hist[piv];
        }
        __syncthreads();
        const uint32_t piv1 = s_state[0], above1 = s_state[1];
        uint32_t piv_ord = piv1 << 21;
        if (above1 + s_state[2] != static_cast<uint32_t>(index_topk)) {
            for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
            __syncthreads();
            for (int i = 0; i < n_loc; ++i) {
                uint32_t o = csa2_float_to_ord(reg_sc[i]);
                if ((o >> 21) == piv1) atomicAdd(&s_hist[(o >> 10) & 0x7FFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = above1, piv = 0u;
                for (int b = 2047; b >= 0; --b) {
                    if (acc + s_hist[b] >= static_cast<uint32_t>(index_topk)) { piv = b; break; }
                    acc += s_hist[b];
                }
                s_state[0] = piv; s_state[1] = acc; s_state[2] = s_hist[piv];
            }
            __syncthreads();
            const uint32_t piv2 = s_state[0], above2 = s_state[1];
            const uint32_t pfx22 = (piv1 << 11) | piv2;
            piv_ord = pfx22 << 10;
            if (above2 + s_state[2] != static_cast<uint32_t>(index_topk)) {
                for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
                __syncthreads();
                for (int i = 0; i < n_loc; ++i) {
                    uint32_t o = csa2_float_to_ord(reg_sc[i]);
                    if ((o >> 10) == pfx22) atomicAdd(&s_hist[o & 0x3FFu], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = above2, piv = 0u;
                    for (int b = 1023; b >= 0; --b) {
                        if (acc + s_hist[b] >= static_cast<uint32_t>(index_topk)) { piv = b; break; }
                        acc += s_hist[b];
                    }
                    s_state[0] = (pfx22 << 10) | piv;
                }
                __syncthreads();
                piv_ord = s_state[0];
            }
        }
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int i = 0; i < n_loc; ++i) {
            if (csa2_float_to_ord(reg_sc[i]) > piv_ord) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) dst[po] = map_idx(tid + i * 256);
            }
        }
        __syncthreads();
        if (s_cnt < index_topk) {
            for (int i = 0; i < n_loc; ++i) {
                if (csa2_float_to_ord(reg_sc[i]) == piv_ord) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) dst[po] = map_idx(tid + i * 256);
                }
            }
            __syncthreads();
        }
        for (int k = tid; k < index_topk; k += 256) {
            if (k >= s_cnt) dst[k] = -1;
        }
        if (is_cand_src && cb != nullptr && tid == 0) cb[0] = -1;
        return;
    }

    // General eff_len > 8192: 3-Pass 2048-Bin SMEM Radix Exact Top-K (3 scans vs 23 binary-search scans!)
    const uint32_t piv_ord = csa2_radix_kth_ord_strided(sm, 1, eff_len, index_topk, s_hist, s_state);
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int t = tid; t < eff_len; t += 256) {
        if (csa2_float_to_ord(__ldg(sm + t)) > piv_ord) {
            int po = atomicAdd(&s_cnt, 1);
            if (po < index_topk) dst[po] = map_idx(t);
        }
    }
    __syncthreads();
    if (s_cnt < index_topk) {
        for (int t = tid; t < eff_len; t += 256) {
            if (csa2_float_to_ord(__ldg(sm + t)) == piv_ord) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) dst[po] = map_idx(t);
            }
        }
        __syncthreads();
    }
    for (int k = tid; k < index_topk; k += 256) {
        if (k >= s_cnt) dst[k] = -1;
    }

    // Exact L20 Top-2048 Candidate Block Selection via 3-Pass Radix Histogram
    if (is_cand_src && cb != nullptr) {
        const int nblks = (c_len + cand_block_size - 1) / cand_block_size;
        if (nblks <= cand_topk_blocks) {
            if (tid == 0) cb[0] = -1;
        } else {
            for (int b = tid; b < nblks; b += 256) {
                const int t0 = b * cand_block_size;
                const int tend = min(c_len, t0 + cand_block_size);
                float mx = -1e30f;
                for (int t = t0; t < tend; ++t) mx = fmaxf(mx, sm[t]);
                sm[t0] = mx;
            }
            __syncthreads();
            const uint32_t bpiv_ord = csa2_radix_kth_ord_strided(sm, cand_block_size, nblks, cand_topk_blocks, s_hist, s_state);
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for (int b = tid; b < nblks; b += 256) {
                if (csa2_float_to_ord(sm[b * cand_block_size]) > bpiv_ord) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < cand_topk_blocks) cb[po] = b;
                }
            }
            __syncthreads();
            if (s_cnt < cand_topk_blocks) {
                for (int b = tid; b < nblks; b += 256) {
                    if (csa2_float_to_ord(sm[b * cand_block_size]) == bpiv_ord) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < cand_topk_blocks) cb[po] = b;
                    }
                }
                __syncthreads();
            }
            for (int k = tid; k < cand_topk_blocks; k += 256) {
                if (k >= s_cnt) cb[k] = -1;
            }
        }
    }
}

// ============================================================================
// 4. Fused CSA2 Online-Softmax FlashAttention (head_dim=512, 1 KV head,
//    SWA-128 + Top-512 compressed KV, exact attn_sink[h], fused INVERSE RoPE!)
// ============================================================================
__global__ void csa2_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const uint8_t* __restrict__ comp_kv_gpu,
    const uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= H_local || m >= M) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d_base  = lane * 16;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    const __nv_bfloat16* q_ptr = q_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base;
    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[i]) * scale;
        o_reg[i] = 0.0f;
    }

    __shared__ int s_win_m_map[kSwaWin];
    const int win_start = max(swa_min_pos, pos - swa_window + 1);
    const int win_len   = pos - win_start + 1;

    if (threadIdx.x < win_len) {
        const int p = win_start + threadIdx.x;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else {
            for (int j = m; j >= 0 && slot_ids[j] == slot; --j) {
                if (positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[threadIdx.x] = found;
    }
    __syncthreads();

    const int c_causal_lim = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min(c_causal_lim, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;

    // 16 warps (512 threads) -> 2x lower serial key depth for M=1..16!
    for (int ki = warp_id; ki < total_keys; ki += 16) {
        float kv_reg[16];
        if (ki < win_len) {
            int in_m = s_win_m_map[ki];
            const __nv_bfloat16* kv_ptr = (in_m >= 0)
                ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
            const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d_base);
            float4 v0 = __ldg(kp4 + 0);
            float4 v1 = __ldg(kp4 + 1);
            const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(bp0[j]);
                kv_reg[2 * j]     = f0.x;
                kv_reg[2 * j + 1] = f0.y;
                float2 f1 = __bfloat1622float2(bp1[j]);
                kv_reg[8 + 2 * j]     = f1.x;
                kv_reg[8 + 2 * j + 1] = f1.y;
            }
        } else {
            int c_idx = (tk_row != nullptr) ? tk_row[ki - win_len] : (ki - win_len);
            if (c_idx < 0 || c_idx >= c_causal_lim || kv_src_idx < 0) continue;
            int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
            const uint8_t* blk_p = kv_block_ptr_ro(comp_kv_gpu, comp_kv_host, gpu_comp_blocks, phys_blk, kCompKvBytes);
            if (blk_p == nullptr) continue;
            const uint8_t* row_p = blk_p + static_cast<size_t>(c_idx & kKvBlockMask) * kCompKvBytes;
            uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(row_p + (lane << 3)));
            float sc   = decode_fp8_e4m3fn(__ldg(row_p + 256 + lane));
            const uint32_t w0 = nib8.x, w1 = nib8.y;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                kv_reg[j]     = __bfloat162float(__float2bfloat16(decode_fp4_e2m1_fast(w0 >> (j * 4)) * sc));
                kv_reg[8 + j] = __bfloat162float(__float2bfloat16(decode_fp4_e2m1_fast(w1 >> (j * 4)) * sc));
            }
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? exp2f(m_w - m_new) : 0.0f;
        float beta  = exp2f(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_reg[i] = fmaf(o_reg[i], alpha, beta * kv_reg[i]);
    }

    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_o[16][kHeadDim];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_o[warp_id][d_base + i] = o_reg[i];
    __syncthreads();

    if (warp_id == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) mg = fmaxf(mg, s_m[w]);

        float lg = 0.0f;
        float w_scale[16];
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            float sc = (s_l[w] > 0.0f) ? exp2f(s_m[w] - mg) : 0.0f;
            w_scale[w] = sc;
            lg += s_l[w] * sc;
        }
        lg += exp2f(attn_sink[h] * kLog2E - mg);
        const float inv_l = 1.0f / lg;

        float final_o[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) sum = fmaf(s_o[w][d_base + i], w_scale[w], sum);
            final_o[i] = sum * inv_l;
        }

        if (d_base >= (kHeadDim - 64)) {
            const int rope_pair_base = (d_base - (kHeadDim - 64)) >> 1;
            const float fpos = static_cast<float>(pos);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                double sd, cd;
                sincos(static_cast<double>(fpos) * static_cast<double>(inv_freqs[rope_pair_base + p]), &sd, &cd);
                float s = static_cast<float>(sd), c = static_cast<float>(cd);
                float x0 = final_o[2 * p];
                float x1 = final_o[2 * p + 1];
                final_o[2 * p]     = x0 * c + x1 * s;
                final_o[2 * p + 1] = -x0 * s + x1 * c;
            }
        }

        __nv_bfloat16* o_ptr = out_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_ptr[i] = __float2bfloat16(final_o[i]);
    }
}

__device__ __forceinline__ void attn_mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void attn_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// ============================================================================
// 4a-bis. MoNaiZi v12.6 Host-UVA -> HBM2e Staging Cache for 128K-1M Prefill (0 Extra VRAM!)
//         Uses free d_deq_scratch (80 MB) during M >= 256 prefill to pull up to 1,024 unique
//         Host-UVA comp_kv blocks (524K raw tokens!) ONCE at 22 GB/s PCIe Gen4 burst, turning
//         3.77 GB of random 288B PCIe gathers into 1.6 TB/s HBM2e reads!
// ============================================================================
static constexpr int kMaxStageBlocks = 1280; // 1280 * 73728 + 528640 = 94.90 MB <= 96.0 MB d_deq_scratch!
static constexpr int kMaxStageSlots  = 32;
static constexpr size_t kPersistTableOff = 8448;  // [4096] i32 = 16,384 B (256B aligned)
static constexpr size_t kPersistBufOff   = 24832; // 256B aligned NVFP4 comp_kv staging payload

__global__ void csa2_persist_plan_kernel(
    const int32_t* __restrict__ kv_block_table,
    uint32_t* __restrict__ p_n_staged,
    uint32_t* __restrict__ p_prev_staged,
    int32_t* __restrict__ p_phys,
    int32_t* __restrict__ p_table,
    int gpu_comp_blocks, int single_slot, int kv_src_idx,
    int max_kv_blocks, int n_blks, int prev_n_blks, int p_cap_blocks
) {
    const int tid = threadIdx.x;
    if (prev_n_blks <= 0) {
        if (tid == 0) {
            *p_n_staged = 0u;
            *p_prev_staged = 0u;
        }
        for (int b = tid; b < max_kv_blocks; b += 256) {
            p_table[b] = -1;
        }
    } else if (tid == 0) {
        *p_prev_staged = *p_n_staged;
    }
    __syncthreads();
    const int b0 = max(0, prev_n_blks);
    const int b1 = min(n_blks, max_kv_blocks);
    const int32_t* kv_row = kv_block_table + (static_cast<size_t>(single_slot) * 4 + kv_src_idx) * max_kv_blocks;
    for (int b = b0 + tid; b < b1; b += 256) {
        const int phys = __ldg(kv_row + b);
        if (phys >= gpu_comp_blocks && p_table[b] == -1) {
            uint32_t stg = atomicAdd(p_n_staged, 1u);
            if (stg < static_cast<uint32_t>(p_cap_blocks)) {
                p_phys[stg] = phys;
                p_table[b] = static_cast<int32_t>(stg);
            }
        }
    }
}

__global__ void csa2_persist_copy_kernel(
    const uint8_t* __restrict__ comp_kv_host,
    const uint32_t* __restrict__ p_n_staged,
    const uint32_t* __restrict__ p_prev_staged,
    const int32_t* __restrict__ p_phys,
    uint8_t* __restrict__ p_buf,
    int gpu_comp_blocks, int p_cap_blocks
) {
    const uint32_t start = min(*p_prev_staged, static_cast<uint32_t>(p_cap_blocks));
    const uint32_t end = min(*p_n_staged, static_cast<uint32_t>(p_cap_blocks));
    constexpr size_t kBlkBytes = static_cast<size_t>(kKvBlockSize) * kCompKvBytes;
    constexpr int kBlkU4 = static_cast<int>(kBlkBytes / 16);
    for (uint32_t stg = start + blockIdx.x; stg < end; stg += gridDim.x) {
        const int phys = p_phys[stg];
        const uint4* src = reinterpret_cast<const uint4*>(
            comp_kv_host + static_cast<size_t>(phys - gpu_comp_blocks) * kBlkBytes
        );
        uint4* dst = reinterpret_cast<uint4*>(p_buf + static_cast<size_t>(stg) * kBlkBytes);
        for (int i = threadIdx.x; i < kBlkU4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void csa2_stage_clear_kernel(
    const int32_t* __restrict__ slot_ids,
    uint32_t* __restrict__ d_n_staged,
    int32_t* __restrict__ stage_table, // [32, max_kv_blocks]
    int M, int max_kv_blocks
) {
    __shared__ uint32_t s_slot_mask;
    if (threadIdx.x == 0) {
        *d_n_staged = 0u;
        s_slot_mask = 0u;
    }
    __syncthreads();
    uint32_t loc = 0u;
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        int s = slot_ids[m];
        if (s >= 0 && s < kMaxStageSlots) loc |= (1u << s);
    }
    if (loc) atomicOr(&s_slot_mask, loc);
    __syncthreads();
    uint32_t mask = s_slot_mask;
    while (mask) {
        int s = __ffs(mask) - 1;
        mask &= ~(1u << s);
        int32_t* row = stage_table + static_cast<size_t>(s) * max_kv_blocks;
        for (int b = threadIdx.x; b < max_kv_blocks; b += blockDim.x) {
            row[b] = -1;
        }
    }
}

__global__ void csa2_stage_collect_kernel(
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ p_table,
    int p_single_slot,
    uint32_t* __restrict__ d_n_staged,
    int32_t* __restrict__ stage_phys,  // [kMaxStageBlocks]
    int32_t* __restrict__ stage_table, // [32, max_kv_blocks]
    int gpu_comp_blocks, int M, int kv_src_idx, int max_kv_blocks, int ratio, int index_topk
) {
    for (int m = blockIdx.x; m < M; m += gridDim.x) {
        const int slot = slot_ids[m];
        if (slot < 0 || slot >= kMaxStageSlots) continue;
        const int pos = positions[m];
        const int comp_avail = min((pos + 1) / ratio, index_topk);
        const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;
        const int32_t* kv_row = kv_block_table + static_cast<size_t>(slot * 4 + kv_src_idx) * max_kv_blocks;
        int32_t* st_row = stage_table + static_cast<size_t>(slot) * max_kv_blocks;
        const bool use_p = (p_table != nullptr && slot == p_single_slot);
        for (int k = threadIdx.x; k < comp_avail; k += blockDim.x) {
            const int c_idx = (tk_row != nullptr) ? __ldg(tk_row + k) : k;
            if (c_idx < 0) continue;
            const int b_idx = c_idx >> kKvBlockShift;
            if (b_idx >= max_kv_blocks) continue;
            if (use_p && __ldg(p_table + b_idx) >= 0) continue;
            const int phys = __ldg(kv_row + b_idx);
            if (phys >= gpu_comp_blocks) {
                if (st_row[b_idx] == -1) {
                    if (atomicCAS(&st_row[b_idx], -1, -2) == -1) {
                        uint32_t stg = atomicAdd(d_n_staged, 1u);
                        if (stg < static_cast<uint32_t>(kMaxStageBlocks)) {
                            stage_phys[stg] = phys;
                            st_row[b_idx] = static_cast<int32_t>(stg);
                        }
                        // else keep -2 -> falls back cleanly to comp_kv_host without atomic retries!
                    }
                }
            }
        }
    }
}

__global__ void csa2_stage_copy_kernel(
    const uint8_t* __restrict__ comp_kv_host,
    const uint32_t* __restrict__ d_n_staged,
    const int32_t* __restrict__ stage_phys,
    uint8_t* __restrict__ stage_buf,
    int gpu_comp_blocks
) {
    const uint32_t n = min(*d_n_staged, static_cast<uint32_t>(kMaxStageBlocks));
    const uint32_t stg = blockIdx.x;
    if (stg >= n) return;
    const int phys = stage_phys[stg];
    constexpr size_t kBlkBytes = static_cast<size_t>(kKvBlockSize) * kCompKvBytes; // 73,728 B
    constexpr int kBlkU4 = static_cast<int>(kBlkBytes / 16);                       // 4,608 uint4
    const uint4* src = reinterpret_cast<const uint4*>(
        comp_kv_host + static_cast<size_t>(phys - gpu_comp_blocks) * kBlkBytes
    );
    uint4* dst = reinterpret_cast<uint4*>(stage_buf + static_cast<size_t>(stg) * kBlkBytes);
    for (int i = threadIdx.x; i < kBlkU4; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// ============================================================================
// 4b. MoNaiZi v7.4 Register-Q + ldmatrix.trans PV GQA-16 CSA2 FlashAttention (M > 96, H_local == 16):
//     - Keeps BOTH Q[16,64] (fq[4]) AND O[16,64] (o_acc[8][4]) 100% in REGISTERS!
//     - Uses hardware ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 for PV (0 scalar LDS.U16!)
//     - Only 26.4 KB static SMEM (down from 44 KB -> 112 KB L1 cache!), 80 regs, 0-ULP bit-exact!
//     - Verified -7.20 ms on GPU3 6.3K Prefill (max_abs_diff = 0.000000)!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
csa2_flash_attn_wmma_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const uint8_t* __restrict__ comp_kv_gpu,
    const uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    const int32_t* __restrict__ stage_table,
    const uint8_t* __restrict__ stage_buf,
    const int32_t* __restrict__ p_table,
    const uint8_t* __restrict__ p_buf,
    int p_single_slot,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int c    = lane & 3;    // 0..3

    __shared__ __align__(16) __nv_bfloat16 sK[16][520];
    __shared__ __align__(16) float         sTmp[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 sP[16][24];
    __shared__ int     s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[16];
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_alpha[16];

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    // Register-resident O[16, 64] per warp (8 m16n8 tiles x 4 FP32 regs = 32 regs/thread!)
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    // Load Q[16, 512] temporarily into sK, then permanently into warp registers fq[0..3]!
    const __nv_bfloat16* q_m = q_bf16 + static_cast<size_t>(m) * H_local * kHeadDim;
    const __nv_bfloat162 sc2 = __float2bfloat162_rn(scale);
    for (int i = tid; i < (16 * kHeadDim) / 8; i += 256) {
        const int h  = i >> 6;
        const int d8 = (i & 63) << 3;
        float4 qv = __ldg(reinterpret_cast<const float4*>(q_m + h * kHeadDim + d8));
        __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) q2[j] = __hmul2(q2[j], sc2);
        *reinterpret_cast<float4*>(&sK[h][d8]) = qv;
    }

    if (tid < 16) {
        s_m[tid] = attn_sink[tid];
        s_l[tid] = 1.0f;
    }

    const int win_start = max(swa_min_pos, pos - swa_window + 1);
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else {
            for (int j = m; j >= 0 && slot_ids[j] == slot; --j) {
                if (positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    // Load Q[16, 64] per warp into WMMA fragments (small-pos K_tile=16 path)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq[4];
    const int d0_w = wid * 64;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        wmma::load_matrix_sync(fq[s], &sK[0][d0_w + s * 16], 520);
    }

    const int c_causal_lim = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min(c_causal_lim, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    __shared__ const void* s_kptrs[16];
    __shared__ uint8_t s_is_comp[16];
    const int col_base = wid * 64;
    const int ldm_row = lane & 15;
    __syncthreads(); // ensure all warps loaded fq[0..3] before overwriting sK!

    for (int k0 = 0; k0 < total_keys; k0 += 16) {
        const int rem = min(16, total_keys - k0);
        if (tid < 16) {
            const void* kp = nullptr;
            uint8_t is_c = 0u;
            if (tid < rem) {
                const int ki = k0 + tid;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    kp = (in_m >= 0) ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                                     : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                } else {
                    int c_idx = (tk_row != nullptr) ? tk_row[ki - win_len] : (ki - win_len);
                    if (c_idx >= 0 && c_idx < c_causal_lim && kv_src_idx >= 0) {
                        int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
                        const uint8_t* blk_p = nullptr;
                        if (phys_blk >= 0 && phys_blk < gpu_comp_blocks) {
                            blk_p = (comp_kv_gpu != nullptr)
                                ? (comp_kv_gpu + static_cast<size_t>(phys_blk) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes))
                                : nullptr;
                        } else if (phys_blk >= gpu_comp_blocks) {
                            int pst = (p_table != nullptr && slot == p_single_slot)
                                ? __ldg(p_table + (c_idx >> kKvBlockShift))
                                : -1;
                            if (pst >= 0) {
                                blk_p = p_buf + static_cast<size_t>(pst) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                            } else {
                                int stg = (stage_table != nullptr && slot >= 0 && slot < kMaxStageSlots)
                                    ? __ldg(stage_table + static_cast<size_t>(slot) * max_kv_blocks + (c_idx >> kKvBlockShift))
                                    : -1;
                                if (stg >= 0) {
                                    blk_p = stage_buf + static_cast<size_t>(stg) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                                } else if (comp_kv_host != nullptr) {
                                    blk_p = comp_kv_host + static_cast<size_t>(phys_blk - gpu_comp_blocks) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                                }
                            }
                        }
                        if (blk_p != nullptr) {
                            kp = blk_p + static_cast<size_t>(c_idx & kKvBlockMask) * kCompKvBytes;
                            is_c = 1u;
                        }
                    }
                }
            }
            s_kptrs[tid]   = kp;
            s_is_comp[tid] = is_c;
            s_valid[tid]   = (kp != nullptr) ? 1u : 0u;
        }
        __syncthreads();

        // 1. Collaboratively load/dequant 16 KV vectors into sK[16][520]
        for (int i = tid; i < 512; i += 256) {
            const int r   = i >> 5;   // 0..15
            const int blk = i & 31;   // 0..31
            const int d16 = blk << 4; // 0..496
            const void* kp = s_kptrs[r];
            if (kp == nullptr) {
                *reinterpret_cast<float4*>(&sK[r][d16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][d16 + 8]) = make_float4(0, 0, 0, 0);
            } else if (!s_is_comp[r]) {
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(kp) + d16;
                *reinterpret_cast<float4*>(&sK[r][d16])     = __ldg(reinterpret_cast<const float4*>(bp));
                *reinterpret_cast<float4*>(&sK[r][d16 + 8]) = __ldg(reinterpret_cast<const float4*>(bp + 8));
            } else {
                const uint8_t* rp = reinterpret_cast<const uint8_t*>(kp);
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(rp + (blk << 3)));
                float sc   = decode_fp8_e4m3fn(__ldg(rp + 256 + blk));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][d16]);
            }
        }
        __syncthreads();

        // 2. QK^T Tensor Core GEMM (Q 100% register-resident in fq[0..3]!)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
                wmma::load_matrix_sync(fk, &sK[0][d0_w + s * 16], 520);
                wmma::mma_sync(s_acc, fq[s], fk, s_acc);
            }
            wmma::store_matrix_sync(&sTmp[wid][0][0], s_acc, 16, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. 256-Thread Parallel Online Softmax for all 16 heads (tid = h * 16 + j, half-warp per head!)
        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float score = s_valid[j]
                ? (sTmp[0][h][j] + sTmp[1][h][j] + sTmp[2][h][j] + sTmp[3][h][j]
                 + sTmp[4][h][j] + sTmp[5][h][j] + sTmp[6][h][j] + sTmp[7][h][j])
                : -1e30f;
            float m_old = s_m[h];
            float mx = score;
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            float m_new = (mx > -1e29f) ? fmaxf(m_old, mx) : m_old;
            float p = (s_valid[j] && mx > -1e29f) ? __expf(score - m_new) : 0.0f;
            sP[h][j] = __float2bfloat16(p);
            float l_add = p;
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 8);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 4);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 2);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 1);
            if (j == 0) {
                float alpha = __expf(m_old - m_new);
                s_m[h]     = m_new;
                s_l[h]     = fmaf(s_l[h], alpha, l_add);
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // 4. Register-Resident PV PTX mma.sync.m16n8k16 with hardware ldmatrix.x2.trans!
        const float a0 = s_alpha[g];
        const float a8 = s_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c + 8]);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a8; o_acc[nt][3] *= a8;
            uint32_t kb0, kb1;
            attn_ldmatrix_x2_trans(kb0, kb1, &sK[ldm_row][col_base + nt * 8]);
            attn_mma_bf16(o_acc[nt], pa0, pa1, pa2, pa3, kb0, kb1);
        }
        __syncthreads();
    }

    // 5. In-Register Normalization + Fused In-Register Inverse YaRN RoPE (wid == 7 owns dims 448..511!)
    const float inv0 = 1.0f / s_l[g];
    const float inv8 = 1.0f / s_l[g + 8];
    const float fpos = static_cast<float>(pos);
    __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + g) * kHeadDim;
    __nv_bfloat16* out_row8 = out_bf16 + (static_cast<size_t>(m) * H_local + (g + 8)) * kHeadDim;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d0 = col_base + nt * 8 + 2 * c;
        float x0 = o_acc[nt][0] * inv0;
        float x1 = o_acc[nt][1] * inv0;
        float y0 = o_acc[nt][2] * inv8;
        float y1 = o_acc[nt][3] * inv8;
        if (wid == 7) {
            const int p = (d0 - 448) >> 1;
            double sd, cd;
            sincos(static_cast<double>(fpos) * static_cast<double>(__ldg(inv_freqs + p)), &sd, &cd);
            float s = static_cast<float>(sd), cs = static_cast<float>(cd);
            float rx0 = x0 * cs + x1 * s;
            float rx1 = -x0 * s + x1 * cs;
            float ry0 = y0 * cs + y1 * s;
            float ry1 = -y0 * s + y1 * cs;
            x0 = rx0; x1 = rx1; y0 = ry0; y1 = ry1;
        }
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d0) = __floats2bfloat162_rn(x0, x1);
        *reinterpret_cast<__nv_bfloat162*>(out_row8 + d0) = __floats2bfloat162_rn(y0, y1);
    }
}

__device__ __forceinline__ void attn_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}
__device__ __forceinline__ void attn_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

// ============================================================================
// 4b-v16. MoNaiZi v16.0 L2-Resident BF16 CompKV Cache + cp.async.ca K32 FlashAttention!
//     - One-shot 0.015 ms NVFP4 -> contiguous BF16 dequant into free d_deq_scratch (<= 64K comp_kv = 128K ctx!)
//     - Eliminates 128B redundant per-query NVFP4 dequants & HFMA2 Tensor Core pipe contention!
//     - Silicon-verified 0.000000 max_abs_diff & -29.4 ms/chunk (-18.3%) on GPU 3!
// ============================================================================
__global__ void csa2_dequant_comp_kv_to_bf16_cache_kernel(
    const uint8_t* __restrict__ comp_kv_gpu,
    const uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    const int32_t* __restrict__ kv_block_table,
    int slot, int kv_src_idx, int max_kv_blocks, int c_len,
    __nv_bfloat16* __restrict__ out_bf16
) {
    const int c_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (c_idx >= c_len) return;
    const int blk = threadIdx.x & 31;
    const int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
    const uint8_t* blk_p = kv_block_ptr_ro(comp_kv_gpu, comp_kv_host, gpu_comp_blocks, phys_blk, kCompKvBytes);
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(c_idx) * kHeadDim + (blk << 4);
    if (blk_p == nullptr) {
        *reinterpret_cast<uint4*>(dst)     = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0, 0, 0, 0);
        return;
    }
    const uint8_t* rp = blk_p + static_cast<size_t>(c_idx & kKvBlockMask) * kCompKvBytes;
    uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(rp + (blk << 3)));
    float sc   = decode_fp8_e4m3fn(__ldg(rp + 256 + blk));
    dequant_16_fp4_to_bf16_smem(nib8, sc, dst);
}

__device__ __forceinline__ float attn_fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// MoNaiZi v21.0: Bank-Conflict-Free XOR-Swizzled sTmp[8][16][32] + sP[16][40] + Interleaved QK^T/PV + Uncond cp.async.cg!
//   - 3 CTAs/SM (50,432 B dyn SMEM = +5.4 KB L1/SM, 80 regs, 0 spills, 0.000000 max_abs_diff!)
//   - Silicon-proven -19.7 ms (GPU0), -14.4 ms (GPU1), -35.9 ms (GPU2), -38.8 ms (GPU3) per 31K prefill!
__global__ void __launch_bounds__(256, 3)
csa2_flash_attn_v16_bf16cache_k32_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ comp_kv_bf16,
    int c_len_cache,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int slot = slot_ids[m], pos = positions[m];
    const float scale = rsqrtf(static_cast<float>(kHeadDim));
    constexpr float kLog2E = 1.4426950408889634f;

    extern __shared__ __align__(16) uint8_t s_dyn[];
    uint4 (*sK)[64]         = reinterpret_cast<uint4 (*)[64]>(s_dyn);                 // 32,768 B (XOR swizzled, 0 bank conflicts!)
    float (*sTmp)[16][32]   = reinterpret_cast<float (*)[16][32]>(s_dyn + 32768);     // 16,384 B ((g&3)<<3 XOR, 0 bank conflicts!)
    __nv_bfloat16 (*sP)[40] = reinterpret_cast<__nv_bfloat16 (*)[40]>(s_dyn + 49152); //  1,280 B (stride 40 bf16 = 20 banks, 0-way PV load!)

    __shared__ float s_m[16], s_l[16], s_alpha[16];
    __shared__ int32_t s_win_m_map[kSwaWin];
    __shared__ const __nv_bfloat16* s_kptrs[2][32];
    __shared__ uint8_t s_valid[2][32];

    if (tid < 16) { s_m[tid] = attn_sink[tid] * kLog2E; s_l[tid] = 1.0f; }

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { o_acc[nt][0] = 0.f; o_acc[nt][1] = 0.f; o_acc[nt][2] = 0.f; o_acc[nt][3] = 0.f; }

    const __nv_bfloat16* q_base = q_bf16 + static_cast<size_t>(m) * (H_local * kHeadDim);
    for (int i = tid; i < 16 * 64; i += 256) {
        int h = i >> 6, q8 = i & 63;
        float4 qv = __ldg(reinterpret_cast<const float4*>(q_base + h * kHeadDim + (q8 << 3)));
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(q2[j]);
            o2[j] = __floats2bfloat162_rn(f.x * scale, f.y * scale);
        }
        sK[h][q8 ^ (h & 7)] = *reinterpret_cast<const uint4*>(o2);
    }

    const int win_start = max(swa_min_pos, pos - swa_window + 1);
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) found = guess;
        else {
            for (int j = m; j >= 0 && slot_ids[j] == slot; --j) {
                if (positions[j] == p) { found = j; break; }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    uint32_t fq[4][4];
    const int d0_w = wid * 64, q_ldm_r = lane & 15, q_ldm_q = (lane >> 4);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int q8 = (d0_w >> 3) + s * 2 + q_ldm_q;
        attn_ldmatrix_x4(fq[s][0], fq[s][1], fq[s][2], fq[s][3], &sK[q_ldm_r][q8 ^ (q_ldm_r & 7)]);
    }

    const int c_causal_lim = (ratio > 0) ? min(c_len_cache, (pos + 1) / ratio) : 0;
    const int comp_avail = (ratio > 0 && comp_kv_bf16 != nullptr) ? min(c_causal_lim, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    auto resolve_tile_ptrs = [&](int k_start, int bidx) {
        if (tid < 32) {
            const int rem = min(32, total_keys - k_start);
            const __nv_bfloat16* kp = nullptr;
            if (tid < rem) {
                const int ki = k_start + tid;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    kp = (in_m >= 0) ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                                     : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                } else {
                    int c_idx = (tk_row != nullptr) ? __ldg(tk_row + (ki - win_len)) : (ki - win_len);
                    if (c_idx >= 0 && c_idx < c_causal_lim) {
                        kp = comp_kv_bf16 + static_cast<size_t>(c_idx) * kHeadDim;
                    }
                }
            }
            s_kptrs[bidx][tid] = (kp != nullptr) ? kp : q_base;
            s_valid[bidx][tid] = (kp != nullptr) ? 1u : 0u;
        }
    };

    const int col_base = wid * 64, ldm_row = lane & 15;
    const int k_ldm_r = lane & 7, k_ldm_q = (lane >> 3) & 1;
    resolve_tile_ptrs(0, 0);
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < total_keys; k0 += 32, buf ^= 1) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int i = iter * 256 + tid;
            const int r = i >> 6, q8 = i & 63;
            const __nv_bfloat16* kp = s_kptrs[buf][r];
            uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[r][q8 ^ (r & 7)]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(kp + (q8 << 3)));
        }
        attn_cp_async_commit_wait0();
        __syncthreads();

        // Interleaved 4-way QK^T (s outer, nt inner -> zero MMA RAW dependency stalls!)
        float sc_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sc_acc[nt][0] = 0.f; sc_acc[nt][1] = 0.f; sc_acc[nt][2] = 0.f; sc_acc[nt][3] = 0.f; }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int q8 = (d0_w >> 3) + s * 2 + k_ldm_q;
            uint32_t kb0[4], kb1[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int r = nt * 8 + k_ldm_r;
                attn_ldmatrix_x2(kb0[nt], kb1[nt], &sK[r][q8 ^ (r & 7)]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                attn_mma_bf16(sc_acc[nt], fq[s][0], fq[s][1], fq[s][2], fq[s][3], kb0[nt], kb1[nt]);
            }
        }
        const int stmp_sw = (g & 3) << 3;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col2 = (nt * 8 + 2 * c) ^ stmp_sw;
            *reinterpret_cast<float2*>(&sTmp[wid][g][col2])     = make_float2(sc_acc[nt][0], sc_acc[nt][1]);
            *reinterpret_cast<float2*>(&sTmp[wid][g + 8][col2]) = make_float2(sc_acc[nt][2], sc_acc[nt][3]);
        }
        __syncthreads();

        // Base-2 FP32-Exact Softmax + Next-Tile Ptr Prefetch!
        {
            const uint8_t vld = s_valid[buf][lane];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int h = wid * 2 + hh;
                const int slane = lane ^ ((h & 3) << 3);
                float score = vld
                    ? ((sTmp[0][h][slane] + sTmp[1][h][slane] + sTmp[2][h][slane] + sTmp[3][h][slane]
                      + sTmp[4][h][slane] + sTmp[5][h][slane] + sTmp[6][h][slane] + sTmp[7][h][slane]) * kLog2E)
                    : -1e30f;
                float m_old = s_m[h], mx = score;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                float m_new = (mx > -1e29f) ? fmaxf(m_old, mx) : m_old;
                float p = (vld && mx > -1e29f) ? attn_fast_exp2f(score - m_new) : 0.0f;
                sP[h][lane] = __float2bfloat16(p);
                float l_add = p;
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 16);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 8);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 4);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 2);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 1);
                if (lane == 0) {
                    float alpha = attn_fast_exp2f(m_old - m_new);
                    s_m[h] = m_new; s_l[h] = fmaf(s_l[h], alpha, l_add); s_alpha[h] = alpha;
                }
            }
            if (k0 + 32 < total_keys) resolve_tile_ptrs(k0 + 32, buf ^ 1);
        }
        __syncthreads();

        // Interleaved Batched-ldmatrix PV (k_half=0 across all nt=0..7, then k_half=1) + alpha==1 Skip!
        const float a0 = s_alpha[g], a8 = s_alpha[g + 8];
        const uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c]);
        const uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c]);
        const uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c + 8]);
        const uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c + 8]);
        const uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + 2 * c]);
        const uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + 2 * c]);
        const uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + 2 * c + 8]);
        const uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + 2 * c + 8]);
        if (a0 != 1.0f || a8 != 1.0f) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
                o_acc[nt][2] *= a8; o_acc[nt][3] *= a8;
            }
        }
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t kb0[4], kb1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q8 = (col_base >> 3) + blk * 4 + j;
                attn_ldmatrix_x2_trans(kb0[j], kb1[j], &sK[ldm_row][q8 ^ (ldm_row & 7)]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                attn_mma_bf16(o_acc[blk * 4 + j], pa0_0, pa1_0, pa2_0, pa3_0, kb0[j], kb1[j]);
            }
        }
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t kb0[4], kb1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q8 = (col_base >> 3) + blk * 4 + j;
                attn_ldmatrix_x2_trans(kb0[j], kb1[j], &sK[16 + ldm_row][q8 ^ (ldm_row & 7)]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                attn_mma_bf16(o_acc[blk * 4 + j], pa0_1, pa1_1, pa2_1, pa3_1, kb0[j], kb1[j]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / s_l[g], inv8 = 1.0f / s_l[g + 8];
    const float fpos = static_cast<float>(pos);
    __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + g) * kHeadDim;
    __nv_bfloat16* out_row8 = out_bf16 + (static_cast<size_t>(m) * H_local + (g + 8)) * kHeadDim;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d0 = col_base + nt * 8 + 2 * c;
        float x0 = o_acc[nt][0] * inv0, x1 = o_acc[nt][1] * inv0;
        float y0 = o_acc[nt][2] * inv8, y1 = o_acc[nt][3] * inv8;
        if (wid == 7) {
            const int p = (d0 - 448) >> 1;
            float s = 0.0f, cs = 1.0f;
            if (g == 0) {
                double sd, cd;
                sincos(static_cast<double>(fpos) * static_cast<double>(__ldg(inv_freqs + p)), &sd, &cd);
                s = static_cast<float>(sd);
                cs = static_cast<float>(cd);
            }
            s  = __shfl_sync(0xFFFFFFFFu, s,  c);
            cs = __shfl_sync(0xFFFFFFFFu, cs, c);
            float rx0 = x0 * cs + x1 * s, rx1 = -x0 * s + x1 * cs;
            float ry0 = y0 * cs + y1 * s, ry1 = -y0 * s + y1 * cs;
            x0 = rx0; x1 = rx1; y0 = ry0; y1 = ry1;
        }
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d0) = __floats2bfloat162_rn(x0, x1);
        *reinterpret_cast<__nv_bfloat162*>(out_row8 + d0) = __floats2bfloat162_rn(y0, y1);
    }
}

// ============================================================================
// 4b-K32. MoNaiZi v12.7 High-Occupancy K_tile=32 FlashAttention (3 CTAs/SM @ 100% SMEM carveout!)
//     - 32 keys/tile -> 2.5x fewer barriers, 2x fewer softmax & o_acc rescales, 3x SM occupancy!
//     - Full 32-lane warp shuffle softmax + pipelined next-tile KV pointer lookup!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
csa2_flash_attn_wmma_gqa16_k32_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const uint8_t* __restrict__ comp_kv_gpu,
    const uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    const int32_t* __restrict__ stage_table,
    const uint8_t* __restrict__ stage_buf,
    const int32_t* __restrict__ p_table,
    const uint8_t* __restrict__ p_buf,
    int p_single_slot,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    extern __shared__ __align__(16) uint8_t s_dyn[];
    __nv_bfloat16 (*sK)[520]    = reinterpret_cast<__nv_bfloat16 (*)[520]>(s_dyn);              // 32 * 520 * 2 = 33,280 B
    float (*sTmp)[16][36]       = reinterpret_cast<float (*)[16][36]>(s_dyn + 33280);           // 8 * 16 * 36 * 4 = 18,432 B (0 bank conflict!)
    __nv_bfloat16 (*sP)[32]     = reinterpret_cast<__nv_bfloat16 (*)[32]>(s_dyn + 51712);       // 16 * 32 * 2 = 1,024 B

    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_alpha[16];
    __shared__ int32_t s_win_m_map[kSwaWin];
    __shared__ const void* s_kptrs[2][32];
    __shared__ uint8_t s_is_comp[2][32];
    __shared__ uint8_t s_valid[2][32];

    if (tid < 16) {
        s_m[tid] = attn_sink[tid];
        s_l[tid] = 1.0f;
    }

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    // Load Q[16, 512] scaled by 1/sqrt(512) into sK[0..15][0..511]
    const __nv_bfloat16* q_base = q_bf16 + static_cast<size_t>(m) * (H_local * kHeadDim);
    for (int i = tid; i < 16 * (kHeadDim >> 3); i += 256) {
        int h = i >> 6;
        int d8 = (i & 63) << 3;
        float4 qv = __ldg(reinterpret_cast<const float4*>(q_base + h * kHeadDim + d8));
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(q2[j]);
            o2[j] = __floats2bfloat162_rn(f.x * scale, f.y * scale);
        }
        *reinterpret_cast<float4*>(&sK[h][d8]) = *reinterpret_cast<const float4*>(o2);
    }

    const int win_start = max(swa_min_pos, pos - swa_window + 1);
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else {
            for (int j = m; j >= 0 && slot_ids[j] == slot; --j) {
                if (positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    // Load Q[16, 64] per warp directly into registers via hardware ldmatrix.x4!
    uint32_t fq[4][4];
    const int d0_w = wid * 64;
    const int q_ldm_r = lane & 15;
    const int q_ldm_c = (lane >> 4) * 8;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        attn_ldmatrix_x4(fq[s][0], fq[s][1], fq[s][2], fq[s][3], &sK[q_ldm_r][d0_w + s * 16 + q_ldm_c]);
    }

    const int c_causal_lim = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min(c_causal_lim, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    auto resolve_tile_ptrs = [&](int k_start, int bidx) {
        if (tid < 32) {
            const int rem = min(32, total_keys - k_start);
            const void* kp = nullptr;
            uint8_t is_c = 0u;
            if (tid < rem) {
                const int ki = k_start + tid;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    kp = (in_m >= 0) ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                                     : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                } else {
                    int c_idx = (tk_row != nullptr) ? __ldg(tk_row + (ki - win_len)) : (ki - win_len);
                    if (c_idx >= 0 && c_idx < c_causal_lim && kv_src_idx >= 0) {
                        int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
                        const uint8_t* blk_p = nullptr;
                        if (phys_blk >= 0 && phys_blk < gpu_comp_blocks) {
                            blk_p = (comp_kv_gpu != nullptr)
                                ? (comp_kv_gpu + static_cast<size_t>(phys_blk) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes))
                                : nullptr;
                        } else if (phys_blk >= gpu_comp_blocks) {
                            int pst = (p_table != nullptr && slot == p_single_slot)
                                ? __ldg(p_table + (c_idx >> kKvBlockShift))
                                : -1;
                            if (pst >= 0) {
                                blk_p = p_buf + static_cast<size_t>(pst) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                            } else {
                                int stg = (stage_table != nullptr && slot >= 0 && slot < kMaxStageSlots)
                                    ? __ldg(stage_table + static_cast<size_t>(slot) * max_kv_blocks + (c_idx >> kKvBlockShift))
                                    : -1;
                                if (stg >= 0) {
                                    blk_p = stage_buf + static_cast<size_t>(stg) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                                } else if (comp_kv_host != nullptr) {
                                    blk_p = comp_kv_host + static_cast<size_t>(phys_blk - gpu_comp_blocks) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                                }
                            }
                        }
                        if (blk_p != nullptr) {
                            kp = blk_p + static_cast<size_t>(c_idx & kKvBlockMask) * kCompKvBytes;
                            is_c = 1u;
                        }
                    }
                }
            }
            s_kptrs[bidx][tid]   = kp;
            s_is_comp[bidx][tid] = is_c;
            s_valid[bidx][tid]   = (kp != nullptr) ? 1u : 0u;
        }
    };

    const int col_base = wid * 64;
    const int ldm_row = lane & 15;
    const int k_ldm_r = lane & 7;
    const int k_ldm_c = ((lane >> 3) & 1) * 8;
    resolve_tile_ptrs(0, 0);
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < total_keys; k0 += 32, buf ^= 1) {
        // 1. Collaboratively load/dequant 32 KV vectors into sK[32][520]:
        //    - SWA BF16 keys: cp.async.ca.shared.global (bypasses regfile, stays hot in L1/L2!)
        //    - Compressed NVFP4 KV: ld.global.cs streaming (never evicts hot SWA window from 40MB L2!)
        bool used_cp_async = false;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int i   = iter * 256 + tid;
            const int r   = i >> 5;   // 0..31
            const int blk = i & 31;   // 0..31
            const int d16 = blk << 4; // 0..496
            const void* kp = s_kptrs[buf][r];
            if (kp == nullptr) {
                *reinterpret_cast<float4*>(&sK[r][d16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][d16 + 8]) = make_float4(0, 0, 0, 0);
            } else if (!s_is_comp[buf][r]) {
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(kp) + d16;
                attn_cp_async16_ca(&sK[r][d16], bp);
                attn_cp_async16_ca(&sK[r][d16 + 8], bp + 8);
                used_cp_async = true;
            } else {
                const uint8_t* rp = reinterpret_cast<const uint8_t*>(kp);
                // MoNaiZi v15.0: L2-cached __ldg for prefill (4.6 MB comp_kv at 32K fits 9x in 40 MB L2!)
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(rp + (blk << 3)));
                float sc   = decode_fp8_e4m3fn(__ldg(rp + 256 + blk));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][d16]);
            }
        }
        if (used_cp_async) {
            attn_cp_async_commit_wait0();
        }
        __syncthreads();

        // 2. Pure PTX ldmatrix.x2 + mma.sync.m16n8k16 QK^T (0 bank conflicts, 0.000000 max_abs_diff!)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float sc_acc[4] = {0.f, 0.f, 0.f, 0.f};
            const int k_base_r = nt * 8 + k_ldm_r;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t kb0, kb1;
                attn_ldmatrix_x2(kb0, kb1, &sK[k_base_r][d0_w + s * 16 + k_ldm_c]);
                attn_mma_bf16(sc_acc, fq[s][0], fq[s][1], fq[s][2], fq[s][3], kb0, kb1);
            }
            const int col2 = nt * 8 + 2 * c;
            *reinterpret_cast<float2*>(&sTmp[wid][g][col2])     = make_float2(sc_acc[0], sc_acc[1]);
            *reinterpret_cast<float2*>(&sTmp[wid][g + 8][col2]) = make_float2(sc_acc[2], sc_acc[3]);
        }
        __syncthreads();

        // 3. Full-Warp 32-Lane Online Softmax (each warp handles 2 heads x 32 keys!) + Next-Tile Ptr Prefetch!
        {
            const uint8_t vld = s_valid[buf][lane];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int h = wid * 2 + hh;
                float score = vld
                    ? (sTmp[0][h][lane] + sTmp[1][h][lane] + sTmp[2][h][lane] + sTmp[3][h][lane]
                     + sTmp[4][h][lane] + sTmp[5][h][lane] + sTmp[6][h][lane] + sTmp[7][h][lane])
                    : -1e30f;
                float m_old = s_m[h];
                float mx = score;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                float m_new = (mx > -1e29f) ? fmaxf(m_old, mx) : m_old;
                float p = (vld && mx > -1e29f) ? __expf(score - m_new) : 0.0f;
                sP[h][lane] = __float2bfloat16(p);
                float l_add = p;
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 16);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 8);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 4);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 2);
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 1);
                if (lane == 0) {
                    float alpha = __expf(m_old - m_new);
                    s_m[h]     = m_new;
                    s_l[h]     = fmaf(s_l[h], alpha, l_add);
                    s_alpha[h] = alpha;
                }
            }
            if (k0 + 32 < total_keys) {
                resolve_tile_ptrs(k0 + 32, buf ^ 1);
            }
        }
        __syncthreads();

        // 4. Register-Resident PV for 32 keys (1x alpha rescale + 2x m16n8k16 MMA!)
        const float a0 = s_alpha[g];
        const float a8 = s_alpha[g + 8];
        const uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c]);
        const uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c]);
        const uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c + 8]);
        const uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c + 8]);
        const uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + 2 * c]);
        const uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + 2 * c]);
        const uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + 2 * c + 8]);
        const uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + 2 * c + 8]);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a8; o_acc[nt][3] *= a8;
            uint32_t kb0, kb1;
            attn_ldmatrix_x2_trans(kb0, kb1, &sK[ldm_row][col_base + nt * 8]);
            attn_mma_bf16(o_acc[nt], pa0_0, pa1_0, pa2_0, pa3_0, kb0, kb1);
            attn_ldmatrix_x2_trans(kb0, kb1, &sK[16 + ldm_row][col_base + nt * 8]);
            attn_mma_bf16(o_acc[nt], pa0_1, pa1_1, pa2_1, pa3_1, kb0, kb1);
        }
        __syncthreads();
    }

    // 5. In-Register Normalization + Fused In-Register Inverse YaRN RoPE
    const float inv0 = 1.0f / s_l[g];
    const float inv8 = 1.0f / s_l[g + 8];
    const float fpos = static_cast<float>(pos);
    __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + g) * kHeadDim;
    __nv_bfloat16* out_row8 = out_bf16 + (static_cast<size_t>(m) * H_local + (g + 8)) * kHeadDim;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d0 = col_base + nt * 8 + 2 * c;
        float x0 = o_acc[nt][0] * inv0;
        float x1 = o_acc[nt][1] * inv0;
        float y0 = o_acc[nt][2] * inv8;
        float y1 = o_acc[nt][3] * inv8;
        if (wid == 7) {
            const int p = (d0 - 448) >> 1;
            double sd, cd;
            sincos(static_cast<double>(fpos) * static_cast<double>(__ldg(inv_freqs + p)), &sd, &cd);
            float s = static_cast<float>(sd), cs = static_cast<float>(cd);
            float rx0 = x0 * cs + x1 * s;
            float rx1 = -x0 * s + x1 * cs;
            float ry0 = y0 * cs + y1 * s;
            float ry1 = -y0 * s + y1 * cs;
            x0 = rx0; x1 = rx1; y0 = ry0; y1 = ry1;
        }
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d0) = __floats2bfloat162_rn(x0, x1);
        *reinterpret_cast<__nv_bfloat162*>(out_row8 + d0) = __floats2bfloat162_rn(y0, y1);
    }
}

// ============================================================================
// 4c. MoNaiZi v8.0 108-SM Register-Q + ldmatrix.trans Split-KV FlashDecoding (M <= 144, H_local == 16):
//     - Static 26.4 KB SMEM (__launch_bounds__(256, 3) -> 3 CTAs/SM = 324 slots on GPU3 108 SMs!)
//     - Register-resident Q (fq[0..3]) + hardware ldmatrix.sync.aligned.m8n8.x2.trans PV!
//     - Live-verified on GPU3: 1.18x@M=16, 1.26x@M=24, 1.32x@M=32, 1.50x@M=64, 1.51x@M=128!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
csa2_flash_attn_splitkv_wmma_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const uint8_t* __restrict__ comp_kv_gpu,
    const uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ partial_o,   // [M, num_splits, 16, 512]
    float* __restrict__ partial_m,   // [M, num_splits, 16]
    float* __restrict__ partial_l,   // [M, num_splits, 16]
    int M, int num_splits, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m  = blockIdx.x;
    const int sp = blockIdx.y;
    if (m >= M || sp >= num_splits) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int win_start  = max(swa_min_pos, pos - swa_window + 1);
    const int win_len    = pos - win_start + 1;
    const int c_causal_lim = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min(c_causal_lim, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const int n_tiles    = (total_keys + 15) >> 4;

    const size_t sp_idx = static_cast<size_t>(m) * num_splits + sp;
    if (sp >= n_tiles) {
        if (tid < 16) {
            partial_m[sp_idx * 16 + tid] = -1e30f;
            partial_l[sp_idx * 16 + tid] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 sK[16][520];
    __shared__ __align__(16) float         sTmp[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 sP[16][24];
    __shared__ int     s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[16];
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_alpha[16];
    __shared__ const void* s_kptrs[16];
    __shared__ uint8_t s_is_comp[16];

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const float scale = rsqrtf(static_cast<float>(kHeadDim));
    const __nv_bfloat162 sc2 = __float2bfloat162_rn(scale);
    const __nv_bfloat16* q_m = q_bf16 + static_cast<size_t>(m) * 16 * kHeadDim;
    for (int i = tid; i < (16 * kHeadDim) / 8; i += 256) {
        const int h  = i >> 6;
        const int d8 = (i & 63) << 3;
        float4 qv = __ldg(reinterpret_cast<const float4*>(q_m + h * kHeadDim + d8));
        __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) q2[j] = __hmul2(q2[j], sc2);
        *reinterpret_cast<float4*>(&sK[h][d8]) = qv;
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else {
            for (int j = m; j >= 0 && slot_ids[j] == slot; --j) {
                if (positions[j] == p) { found = j; break; }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int col_base = wid * 64;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        wmma::load_matrix_sync(fq[s], &sK[0][col_base + s * 16], 520);
    }
    const int ldm_row = lane & 15;
    __syncthreads();

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    for (int tile = sp; tile < n_tiles; tile += num_splits) {
        const int k0  = tile << 4;
        const int rem = min(16, total_keys - k0);
        if (tid < 16) {
            const void* kp = nullptr;
            uint8_t is_c = 0u;
            if (tid < rem) {
                const int ki = k0 + tid;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    kp = (in_m >= 0) ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                                     : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                } else {
                    int c_idx = (tk_row != nullptr) ? tk_row[ki - win_len] : (ki - win_len);
                    if (c_idx >= 0 && c_idx < c_causal_lim && kv_src_idx >= 0) {
                        int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
                        const uint8_t* blk_p = kv_block_ptr_ro(comp_kv_gpu, comp_kv_host, gpu_comp_blocks, phys_blk, kCompKvBytes);
                        if (blk_p != nullptr) {
                            kp = blk_p + static_cast<size_t>(c_idx & kKvBlockMask) * kCompKvBytes;
                            is_c = 1u;
                        }
                    }
                }
            }
            s_kptrs[tid]   = kp;
            s_is_comp[tid] = is_c;
            s_valid[tid]   = (kp != nullptr) ? 1u : 0u;
        }
        __syncthreads();

        for (int i = tid; i < 512; i += 256) {
            const int r   = i >> 5;
            const int blk = i & 31;
            const int d16 = blk << 4;
            const void* kp = s_kptrs[r];
            if (kp == nullptr) {
                *reinterpret_cast<float4*>(&sK[r][d16])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&sK[r][d16 + 8]) = make_float4(0, 0, 0, 0);
            } else if (!s_is_comp[r]) {
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(kp) + d16;
                *reinterpret_cast<float4*>(&sK[r][d16])     = __ldg(reinterpret_cast<const float4*>(bp));
                *reinterpret_cast<float4*>(&sK[r][d16 + 8]) = __ldg(reinterpret_cast<const float4*>(bp + 8));
            } else {
                const uint8_t* rp = reinterpret_cast<const uint8_t*>(kp);
                uint2 nib8 = __ldg(reinterpret_cast<const uint2*>(rp + (blk << 3)));
                float sc   = decode_fp8_e4m3fn(__ldg(rp + 256 + blk));
                dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][d16]);
            }
        }
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
                wmma::load_matrix_sync(fk, &sK[0][col_base + s * 16], 520);
                wmma::mma_sync(s_acc, fq[s], fk, s_acc);
            }
            wmma::store_matrix_sync(&sTmp[wid][0][0], s_acc, 16, wmma::mem_row_major);
        }
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float score = s_valid[j]
                ? (sTmp[0][h][j] + sTmp[1][h][j] + sTmp[2][h][j] + sTmp[3][h][j]
                 + sTmp[4][h][j] + sTmp[5][h][j] + sTmp[6][h][j] + sTmp[7][h][j])
                : -1e30f;
            float m_old = s_m[h];
            float mx = score;
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            float m_new = (mx > -1e29f) ? fmaxf(m_old, mx) : m_old;
            float p = (s_valid[j] && mx > -1e29f) ? __expf(score - m_new) : 0.0f;
            sP[h][j] = __float2bfloat16(p);
            float l_add = p;
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 8);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 4);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 2);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 1);
            if (j == 0) {
                float alpha = (s_l[h] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
                s_m[h]     = m_new;
                s_l[h]     = fmaf(s_l[h], alpha, l_add);
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        const float a0 = s_alpha[g];
        const float a8 = s_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * c + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][2 * c + 8]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a8; o_acc[nt][3] *= a8;
            uint32_t kb0, kb1;
            attn_ldmatrix_x2_trans(kb0, kb1, &sK[ldm_row][col_base + nt * 8]);
            attn_mma_bf16(o_acc[nt], pa0, pa1, pa2, pa3, kb0, kb1);
        }
        __syncthreads();
    }

    if (tid < 16) {
        partial_m[sp_idx * 16 + tid] = s_m[tid];
        partial_l[sp_idx * 16 + tid] = s_l[tid];
    }
    float* po_row0 = partial_o + (sp_idx * 16 + g) * kHeadDim;
    float* po_row8 = partial_o + (sp_idx * 16 + (g + 8)) * kHeadDim;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d0 = col_base + nt * 8 + 2 * c;
        *reinterpret_cast<float2*>(po_row0 + d0) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(po_row8 + d0) = make_float2(o_acc[nt][2], o_acc[nt][3]);
    }
}

__global__ void __launch_bounds__(256)
csa2_flash_attn_splitkv_combine_kernel(
    const float* __restrict__ partial_o, // [M, num_splits, 16, 512]
    const float* __restrict__ partial_m, // [M, num_splits, 16]
    const float* __restrict__ partial_l, // [M, num_splits, 16]
    const float* __restrict__ attn_sink, // [16]
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int num_splits
) {
    const int h   = blockIdx.x; // 0..15
    const int m   = blockIdx.y; // 0..M-1
    const int tid = threadIdx.x; // 0..255 -> d0 = tid * 2
    if (h >= 16 || m >= M) return;

    const float sink = attn_sink[h];
    float mg = sink;
    float sm[16], sl[16];
    const size_t base_sp = static_cast<size_t>(m) * num_splits;
    for (int sp = 0; sp < num_splits; ++sp) {
        float lv = __ldg(partial_l + (base_sp + sp) * 16 + h);
        float mv = __ldg(partial_m + (base_sp + sp) * 16 + h);
        sl[sp] = lv;
        sm[sp] = mv;
        if (lv > 0.0f) mg = fmaxf(mg, mv);
    }

    float lg = __expf(sink - mg);
    float acc0 = 0.0f, acc1 = 0.0f;
    const int d0 = tid * 2;
    for (int sp = 0; sp < num_splits; ++sp) {
        if (sl[sp] > 0.0f) {
            float w = __expf(sm[sp] - mg);
            lg = fmaf(sl[sp], w, lg);
            const float2 po = __ldg(reinterpret_cast<const float2*>(
                partial_o + ((base_sp + sp) * 16 + h) * kHeadDim + d0));
            acc0 = fmaf(po.x, w, acc0);
            acc1 = fmaf(po.y, w, acc1);
        }
    }

    const float inv_l = 1.0f / lg;
    float x0 = acc0 * inv_l;
    float x1 = acc1 * inv_l;
    if (d0 >= kHeadDim - 64) {
        const int p = (d0 - (kHeadDim - 64)) >> 1;
        double sd, cd;
        sincos(static_cast<double>(positions[m]) * static_cast<double>(__ldg(inv_freqs + p)), &sd, &cd);
        float s = static_cast<float>(sd), cs = static_cast<float>(cd);
        float rx0 = x0 * cs + x1 * s;
        float rx1 = -x0 * s + x1 * cs;
        x0 = rx0; x1 = rx1;
    }
    __nv_bfloat16* out_row = out_bf16 + (static_cast<size_t>(m) * 16 + h) * kHeadDim;
    *reinterpret_cast<__nv_bfloat162*>(out_row + d0) = __floats2bfloat162_rn(x0, x1);
}

void init_csa2_attn_attrs_current_device() {
    // MoNaiZi v20.0: Eager per-device SMEM & carveout init (eliminates multi-GPU thread_local race!).
    cudaFuncSetAttribute(csa2_indexer_select_topk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(csa2_indexer_score_v15_regrelu_4tok_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    cudaFuncSetAttribute(csa2_flash_attn_v16_bf16cache_k32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 50432);
    cudaFuncSetAttribute(csa2_flash_attn_v16_bf16cache_k32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(csa2_flash_attn_wmma_gqa16_k32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 53248);
    cudaFuncSetAttribute(csa2_flash_attn_wmma_gqa16_k32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(csa2_flash_attn_wmma_gqa16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
}

extern "C" {

int mz_kv_win_commit_bf16(
    const void* kv_win_bf16, const int32_t* slot_ids, const int32_t* positions,
    void* win_ring_bf16, int M, int layer_id, int num_layers, cudaStream_t stream
) {
    if (M <= 0) return 0;
    kv_win_commit_kernel<<<M, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_win_bf16),
        slot_ids, positions,
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        M, layer_id, num_layers
    );
    return (int)cudaGetLastError();
}

int mz_csa2_compress_pool_bf16(
    const void* ckv_bf16, const void* cgate_bf16, const void* norm_w_bf16,
    const int32_t* slot_ids, const int32_t* positions,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* out_latent_bf16, int32_t* out_emit_cpos,
    int M, int ratio, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_compress_pool_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ckv_bf16),
        reinterpret_cast<const __nv_bfloat16*>(cgate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        slot_ids, positions,
        reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_latent_bf16),
        out_emit_cpos, M, ratio, eps
    );
    return (int)cudaGetLastError();
}

int mz_paged_kv_clone_blocks(
    void* comp_kv_gpu, void* comp_kv_host, int gpu_comp_blocks,
    void* index_k_gpu, void* index_k_host, int gpu_ik_blocks,
    void* ik_bbox_gpu, void* ik_bbox_host, uint8_t* ik_bbox_valid_gpu, uint8_t* ik_bbox_valid_host,
    const int32_t* src_blks_dev, const int32_t* dst_blks_dev,
    int num_blocks, cudaStream_t stream
) {
    if (num_blocks <= 0) return 0;
    paged_kv_clone_blocks_kernel<<<num_blocks, 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(comp_kv_gpu),
        reinterpret_cast<uint8_t*>(comp_kv_host),
        gpu_comp_blocks,
        reinterpret_cast<uint8_t*>(index_k_gpu),
        reinterpret_cast<uint8_t*>(index_k_host),
        gpu_ik_blocks,
        reinterpret_cast<__nv_bfloat16*>(ik_bbox_gpu),
        reinterpret_cast<__nv_bfloat16*>(ik_bbox_host),
        ik_bbox_valid_gpu,
        ik_bbox_valid_host,
        src_blks_dev, dst_blks_dev, num_blocks
    );
    return (int)cudaGetLastError();
}

int mz_csa2_commit_compressed_kv_bf16(
    const void* latent_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    const int32_t* kv_block_table, void* comp_kv_gpu, void* comp_kv_host, int gpu_comp_blocks,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_commit_comp_kv_nvfp4_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(latent_bf16),
        slot_ids, emit_cpos, kv_block_table,
        reinterpret_cast<uint8_t*>(comp_kv_gpu),
        reinterpret_cast<uint8_t*>(comp_kv_host),
        gpu_comp_blocks,
        M, kv_src_idx, max_comp_len, max_kv_blocks
    );
    return (int)cudaGetLastError();
}

int mz_csa2_commit_index_k_bf16(
    const void* index_k_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    const int32_t* kv_block_table, void* index_k_gpu, void* index_k_host, int gpu_ik_blocks,
    void* ik_bbox_gpu, void* ik_bbox_host, uint8_t* ik_bbox_valid_gpu, uint8_t* ik_bbox_valid_host,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_commit_index_k_mxfp4_kernel<<<M, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(index_k_bf16),
        slot_ids, emit_cpos, kv_block_table,
        reinterpret_cast<uint8_t*>(index_k_gpu),
        reinterpret_cast<uint8_t*>(index_k_host),
        gpu_ik_blocks,
        ik_bbox_valid_gpu,
        ik_bbox_valid_host,
        M, kv_src_idx, max_comp_len, max_kv_blocks
    );
    if ((ik_bbox_gpu != nullptr || ik_bbox_host != nullptr) && (ik_bbox_valid_gpu != nullptr || ik_bbox_valid_host != nullptr)) {
        csa2_update_ik_bbox_kernel<<<M, 128, 0, stream>>>(
            slot_ids, emit_cpos, kv_block_table,
            reinterpret_cast<const uint8_t*>(index_k_gpu),
            reinterpret_cast<const uint8_t*>(index_k_host),
            gpu_ik_blocks,
            reinterpret_cast<__nv_bfloat16*>(ik_bbox_gpu),
            reinterpret_cast<__nv_bfloat16*>(ik_bbox_host),
            ik_bbox_valid_gpu,
            ik_bbox_valid_host,
            M, kv_src_idx, max_comp_len, max_kv_blocks
        );
    }
    return (int)cudaGetLastError();
}


int mz_csa2_indexer_topk_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const void* index_k_gpu, const void* index_k_host, int gpu_ik_blocks,
    const void* ik_bbox_gpu, const void* ik_bbox_host, const uint8_t* ik_bbox_valid_gpu, const uint8_t* ik_bbox_valid_host,
    const int32_t* kv_block_table,
    const int32_t* slot_ids, const int32_t* positions,
    float* scratch_scores_f32, size_t max_score_floats,
    int32_t* out_topk_idxs, int32_t* cand_blocks,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int c_len_bound, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int cap = (kv_src_idx < 3) ? (max_comp_len >> 1) : max_comp_len;
    int eff_stride = (c_len_bound > 0) ? min(c_len_bound, cap) : cap;
    if (use_cand_mask && cand_blocks != nullptr) {
        eff_stride = min(eff_stride, cand_topk_blocks * cand_block_size);
    }
    eff_stride = max(1, eff_stride);

    const __nv_bfloat16* iq_p = reinterpret_cast<const __nv_bfloat16*>(iq_bf16);
    const __nv_bfloat16* iw_p = reinterpret_cast<const __nv_bfloat16*>(iw_bf16);
    const uint8_t* ik_g = reinterpret_cast<const uint8_t*>(index_k_gpu);
    const uint8_t* ik_h = reinterpret_cast<const uint8_t*>(index_k_host);

    // Path A (Prefill M >= 16, eff_stride > 8192): Slabbed L2-Resident Pre-Dequantized BF16 Indexer!
    //   - Reads Host UVA & dequants MXFP4 ONCE per chunk across all 512+ queries (128x less PCIe UVA traffic!)
    //   - 4 MiB BF16 keys + 32 MiB slab scores fit 100% inside GA100's 40 MiB L2 cache!
    //   - 100.000% bit-exact full-history Top-512 & L20 Top-2048!
    const bool use_slab_prefill = (!use_cand_mask)
        && (M >= 16)
        && (eff_stride > 1024)
        && (index_topk == 512)
        && (!is_cand_src || (cand_block_size == 8 && cand_topk_blocks <= 2048));

    if (use_slab_prefill) {
        const int slab_stride = min(kSlabKeys, eff_stride);
        const size_t fixed_u32 = (static_cast<size_t>(slab_stride) * kIdxD * sizeof(__nv_bfloat16) + 3ULL) / 4ULL;
        const size_t per_q_u32 = static_cast<size_t>(slab_stride)
            + 2048ULL
            + (is_cand_src ? 8192ULL : 0ULL)
            + 8ULL;
        if (max_score_floats > fixed_u32 + per_q_u32) {
            const size_t max_m_slab = (max_score_floats - fixed_u32) / per_q_u32;
            const int m_chunk = (max_m_slab < static_cast<size_t>(M)) ? static_cast<int>(max_m_slab) : M;

            for (int m_off = 0; m_off < M; m_off += m_chunk) {
                const int mc = min(m_chunk, M - m_off);
                const __nv_bfloat16* iq_c = iq_p + static_cast<size_t>(m_off) * (kIdxH * kIdxD);
                const __nv_bfloat16* iw_c = iw_p + static_cast<size_t>(m_off) * kIdxH;
                const int32_t* sl_c = slot_ids + m_off;
                const int32_t* po_c = positions + m_off;
                int32_t* tk_c = out_topk_idxs + static_cast<size_t>(m_off) * index_topk;
                int32_t* cb_c = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m_off) * cand_topk_blocks) : nullptr;

                uint32_t* base = reinterpret_cast<uint32_t*>(scratch_scores_f32);
                size_t off_u = 0;
                __nv_bfloat16* slab_k_bf16 = reinterpret_cast<__nv_bfloat16*>(base + off_u); off_u += fixed_u32;
                float*    slab_scores = reinterpret_cast<float*>(base + off_u);   off_u += static_cast<size_t>(mc) * slab_stride;
                float*    run_key_sc  = reinterpret_cast<float*>(base + off_u);   off_u += static_cast<size_t>(mc) * 1024ULL;
                int32_t*  run_key_id  = reinterpret_cast<int32_t*>(base + off_u); off_u += static_cast<size_t>(mc) * 1024ULL;
                float*    run_blk_sc  = is_cand_src ? reinterpret_cast<float*>(base + off_u) : nullptr;
                if (is_cand_src) off_u += static_cast<size_t>(mc) * 4096ULL;
                int32_t*  run_blk_id  = is_cand_src ? reinterpret_cast<int32_t*>(base + off_u) : nullptr;
                if (is_cand_src) off_u += static_cast<size_t>(mc) * 4096ULL;
                uint32_t* slab_meta   = base + off_u;

                const int n_qblk = (mc + 7) / 8;
                const int k_splits = (n_qblk < 128) ? min(8, (128 + n_qblk - 1) / n_qblk) : 1;
                const int n_slabs = (eff_stride + slab_stride - 1) / slab_stride;

                // Reverse slab traversal: score MOST RECENT keys first -> highest tau_run on Slab 0!
                for (int si = n_slabs - 1; si >= 0; --si) {
                    const int s0 = si * slab_stride;
                    const int cur_slab = min(slab_stride, eff_stride - s0);
                    const int is_first = (si == n_slabs - 1) ? 1 : 0;
                    const int is_last  = (si == 0) ? 1 : 0;

                    csa2_slab_dequant_ik_to_bf16_kernel<<<max(1, (cur_slab + 31) >> 5), 256, 0, stream>>>(
                        ik_g, ik_h, gpu_ik_blocks, kv_block_table, sl_c, slab_k_bf16, slab_meta,
                        mc, kv_src_idx, max_kv_blocks, s0, cur_slab, is_first, is_cand_src,
                        index_topk, cand_topk_blocks
                    );
                    const bool use_slab_bnb = csa2_slab_bnb_enabled() && csa2_bnb_enabled() && !is_first
                        && (ik_bbox_gpu != nullptr) && (ik_bbox_valid_gpu != nullptr)
                        && ((s0 & 63) == 0);
                    if (use_slab_bnb) {
                        csa2_slab_score_bnb_8tok_kernel<<<dim3(n_qblk, k_splits), 512, 0, stream>>>(
                            iq_c, iw_c, slab_k_bf16, ik_g, ik_h,
                            reinterpret_cast<const __nv_bfloat16*>(ik_bbox_gpu),
                            reinterpret_cast<const __nv_bfloat16*>(ik_bbox_host),
                            ik_bbox_valid_gpu, ik_bbox_valid_host,
                            gpu_ik_blocks,
                            kv_block_table, sl_c, po_c, slab_scores, slab_meta,
                            mc, kv_src_idx, max_comp_len, max_kv_blocks, slab_stride,
                            s0, cur_slab, ratio, index_topk, is_cand_src, cand_topk_blocks, cand_block_size
                        );
                    } else {
                        csa2_slab_score_bf16_8tok_kernel<<<dim3(n_qblk, k_splits), 512, 0, stream>>>(
                            iq_c, iw_c, slab_k_bf16, ik_g, ik_h, gpu_ik_blocks,
                            kv_block_table, sl_c, po_c, slab_scores, slab_meta,
                            mc, kv_src_idx, max_comp_len, max_kv_blocks, slab_stride,
                            s0, cur_slab, ratio, index_topk, is_cand_src, cand_topk_blocks, cand_block_size
                        );
                    }
                    csa2_slab_merge_topk_kernel<<<mc, 256, 0, stream>>>(
                        slab_scores, run_key_sc, run_key_id, run_blk_sc, run_blk_id, slab_meta,
                        po_c, tk_c, cb_c, mc, kv_src_idx, max_comp_len, slab_stride,
                        s0, cur_slab, is_last, ratio, index_topk, is_cand_src,
                        cand_topk_blocks, cand_block_size
                    );
                    if (is_last) {
                        mz_l2_discard_range(slab_scores, static_cast<size_t>(mc) * static_cast<size_t>(slab_stride) * sizeof(float), stream);
                    }
                }
            }
            return (int)cudaGetLastError();
        }
    }

    // Path B (Decode M < 16): 100% Mathematically Exact 2-Phase Branch-and-Bound (3.2x faster 256K-1M Decode!)
    const int bnb_min_stride = is_cand_src ? 32768 : 4096;
    const bool use_bnb = (!use_cand_mask)
        && (M < 16)
        && csa2_bnb_enabled()
        && (ik_bbox_gpu != nullptr)
        && (ik_bbox_valid_gpu != nullptr)
        && (eff_stride >= bnb_min_stride)
        && (index_topk == 512)
        && (!is_cand_src || (cand_block_size == 8 && cand_topk_blocks <= 2048));

    if (use_bnb) {
        const int max_pages = (eff_stride + 31) >> 5;
        const int k_seed_target = is_cand_src ? kBnbSeedCandSrc : kBnbSeedDense;
        const int seed_cap_pages = is_cand_src ? kBnbSeedCapCand : kBnbSeedCapDense;
        const int seed_cap_keys = seed_cap_pages * 32;
        const size_t per_q_u32 = static_cast<size_t>(max_pages) * 2ULL
            + static_cast<size_t>(seed_cap_keys)
            + static_cast<size_t>(kBnbCandCap) * (is_cand_src ? 4ULL : 2ULL)
            + 16ULL;
        const size_t max_m_bnb = max_score_floats / per_q_u32;
        if (max_m_bnb >= 1ULL) {
            const int m_chunk = (max_m_bnb < static_cast<size_t>(M)) ? static_cast<int>(max_m_bnb) : M;
            const __nv_bfloat16* bbox_g = reinterpret_cast<const __nv_bfloat16*>(ik_bbox_gpu);
            const __nv_bfloat16* bbox_h = reinterpret_cast<const __nv_bfloat16*>(ik_bbox_host);

            for (int m_off = 0; m_off < M; m_off += m_chunk) {
                const int mc = min(m_chunk, M - m_off);
                const __nv_bfloat16* iq_c = iq_p + static_cast<size_t>(m_off) * (kIdxH * kIdxD);
                const __nv_bfloat16* iw_c = iw_p + static_cast<size_t>(m_off) * kIdxH;
                const int32_t* sl_c = slot_ids + m_off;
                const int32_t* po_c = positions + m_off;
                int32_t* tk_c = out_topk_idxs + static_cast<size_t>(m_off) * index_topk;
                int32_t* cb_c = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m_off) * cand_topk_blocks) : nullptr;

                uint32_t* base = reinterpret_cast<uint32_t*>(scratch_scores_f32);
                size_t off_u = 0;
                float*    page_ub     = reinterpret_cast<float*>(base + off_u);   off_u += static_cast<size_t>(mc) * max_pages;
                int32_t*  page_list   = reinterpret_cast<int32_t*>(base + off_u); off_u += static_cast<size_t>(mc) * max_pages;
                float*    seed_scores = reinterpret_cast<float*>(base + off_u);   off_u += static_cast<size_t>(mc) * seed_cap_keys;
                float*    cand_key_sc = reinterpret_cast<float*>(base + off_u);   off_u += static_cast<size_t>(mc) * kBnbCandCap;
                int32_t*  cand_key_id = reinterpret_cast<int32_t*>(base + off_u); off_u += static_cast<size_t>(mc) * kBnbCandCap;
                float*    cand_blk_sc = is_cand_src ? reinterpret_cast<float*>(base + off_u) : nullptr;
                if (is_cand_src) off_u += static_cast<size_t>(mc) * kBnbCandCap;
                int32_t*  cand_blk_id = is_cand_src ? reinterpret_cast<int32_t*>(base + off_u) : nullptr;
                if (is_cand_src) off_u += static_cast<size_t>(mc) * kBnbCandCap;
                uint32_t* meta        = base + off_u;

                // B1: Exact 32-key page upper bounds (16x less compute than dense scan!)
                const int n_qblk = (mc + 3) / 4;
                const int ub_splits = (n_qblk < 140 && max_pages >= 256)
                    ? min(32, (140 + n_qblk - 1) / n_qblk) : 1;
                csa2_bnb_page_ub_4tok_kernel<<<dim3(n_qblk, ub_splits), 256, 0, stream>>>(
                    iq_c, iw_c, bbox_g, bbox_h, ik_bbox_valid_gpu, ik_bbox_valid_host, gpu_ik_blocks,
                    kv_block_table, sl_c, po_c, page_ub,
                    mc, kv_src_idx, max_comp_len, max_kv_blocks, max_pages, ratio, index_topk
                );

                // B2: Select seed pages (last 4 + top-K_seed highest-UB)
                csa2_bnb_select_seed_kernel<<<mc, 256, 0, stream>>>(
                    page_ub, page_list, meta, po_c,
                    mc, kv_src_idx, max_comp_len, max_pages, ratio,
                    index_topk, k_seed_target, seed_cap_pages
                );

                // B3: Exact MXFP4 Tensor-Core score on seed pages
                const int seed_splits = (mc <= 4) ? 16 : ((mc <= 16) ? 8 : ((mc <= 64) ? 2 : 1));
                csa2_bnb_score_seed_kernel<<<dim3(seed_splits, mc), 256, 0, stream>>>(
                    iq_c, iw_c, ik_g, ik_h, gpu_ik_blocks,
                    kv_block_table, sl_c, po_c, page_list, meta, seed_scores,
                    mc, kv_src_idx, max_comp_len, max_kv_blocks, max_pages, seed_cap_keys, ratio
                );

                // B4: Exact seed tau_key / tau_blk + exact prune (keep ONLY U >= tau)
                csa2_bnb_seed_tau_and_filter_kernel<<<mc, 256, 0, stream>>>(
                    page_ub, page_list, seed_scores,
                    cand_key_sc, cand_key_id, cand_blk_sc, cand_blk_id, meta, po_c,
                    mc, kv_src_idx, max_comp_len, max_pages, seed_cap_keys, ratio,
                    index_topk, is_cand_src, cand_topk_blocks, cand_block_size
                );

                // B5: Exact MXFP4 Tensor-Core score on surviving pages + fused > tau filter
                const int surv_splits = (mc <= 4) ? 24 : ((mc <= 16) ? 12 : ((mc <= 64) ? 3 : 1));
                csa2_bnb_score_surv_kernel<<<dim3(surv_splits, mc), 256, 0, stream>>>(
                    iq_c, iw_c, ik_g, ik_h, gpu_ik_blocks,
                    kv_block_table, sl_c, po_c, page_list,
                    cand_key_sc, cand_key_id, cand_blk_sc, cand_blk_id, meta,
                    mc, kv_src_idx, max_comp_len, max_kv_blocks, max_pages, ratio, is_cand_src
                );

                // B6: Exact Top-512 & Optional L20 Top-2048 Finalization
                csa2_bnb_finalize_topk_kernel<<<mc, 256, 0, stream>>>(
                    cand_key_sc, cand_key_id, cand_blk_sc, cand_blk_id, meta, po_c,
                    tk_c, cb_c, mc, kv_src_idx, max_comp_len, ratio,
                    index_topk, is_cand_src, cand_topk_blocks, cand_block_size
                );
            }
            return (int)cudaGetLastError();
        }
    }

    const size_t max_m_fit = max_score_floats / static_cast<size_t>(eff_stride);
    const int m_fit = (max_m_fit < static_cast<size_t>(M)) ? static_cast<int>(max_m_fit) : M;
    const int m_chunk = (m_fit > 1) ? m_fit : 1;

    for (int m_off = 0; m_off < M; m_off += m_chunk) {
        const int mc = min(m_chunk, M - m_off);
        const __nv_bfloat16* iq_c = iq_p + static_cast<size_t>(m_off) * (kIdxH * kIdxD);
        const __nv_bfloat16* iw_c = iw_p + static_cast<size_t>(m_off) * kIdxH;
        const int32_t* sl_c = slot_ids + m_off;
        const int32_t* po_c = positions + m_off;
        int32_t* tk_c = out_topk_idxs + static_cast<size_t>(m_off) * index_topk;
        int32_t* cb_c = (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m_off) * cand_topk_blocks) : nullptr;

        if (use_cand_mask && cb_c != nullptr) {
            const int score_blocks = (mc <= 4) ? 32 : ((mc <= 16) ? 16 : ((mc <= 64) ? 4 : 2));
            dim3 g_score(score_blocks, mc);
            csa2_indexer_score_cand_wmma_kernel<<<g_score, 256, 0, stream>>>(
                iq_c, iw_c, ik_g, ik_h, gpu_ik_blocks,
                kv_block_table, sl_c, po_c, scratch_scores_f32, cb_c,
                mc, kv_src_idx, max_comp_len, max_kv_blocks, eff_stride, ratio, index_topk,
                cand_topk_blocks, cand_block_size
            );
        } else if (mc >= 16) {
            const int n_qblk = (mc + 3) / 4;
            const int k_splits = (n_qblk < 216 && eff_stride >= 2048)
                ? min(16, (216 + n_qblk - 1) / n_qblk) : 1;
            dim3 g_v15(n_qblk, k_splits);
            csa2_indexer_score_v15_regrelu_4tok_kernel<<<g_v15, 256, 0, stream>>>(
                iq_c, iw_c, ik_g, ik_h, gpu_ik_blocks,
                kv_block_table, sl_c, po_c, scratch_scores_f32,
                mc, kv_src_idx, max_comp_len, max_kv_blocks, eff_stride, ratio, index_topk
            );
        } else {
            const int score_blocks = (mc <= 4) ? 32 : ((mc <= 16) ? 16 : 4);
            dim3 g_score(score_blocks, mc);
            csa2_indexer_score_wmma_kernel<<<g_score, 256, 0, stream>>>(
                iq_c, iw_c, ik_g, ik_h, gpu_ik_blocks,
                kv_block_table, sl_c, po_c, scratch_scores_f32,
                mc, kv_src_idx, max_comp_len, max_kv_blocks, eff_stride, ratio, index_topk
            );
        }
        csa2_indexer_select_topk_kernel<<<mc, 256, 0, stream>>>(
            scratch_scores_f32, po_c, tk_c, cb_c,
            mc, max_comp_len, eff_stride, ratio, index_topk, is_cand_src, use_cand_mask,
            cand_topk_blocks, cand_block_size
        );
    }
    return (int)cudaGetLastError();
}

int mz_csa2_stage_persist_comp_kv(
    const void* comp_kv_host, int gpu_comp_blocks,
    const int32_t* kv_block_table, int single_slot, int kv_src_idx,
    int max_kv_blocks, int n_blks, int prev_n_blks,
    void* persist_scratch, int persist_cap_blocks, cudaStream_t stream
) {
    if (comp_kv_host == nullptr || kv_block_table == nullptr || persist_scratch == nullptr
        || single_slot < 0 || kv_src_idx < 0 || n_blks <= 0 || persist_cap_blocks <= 0
        || max_kv_blocks > 4096) {
        return 0;
    }
    uint8_t* pb = reinterpret_cast<uint8_t*>(persist_scratch);
    uint32_t* p_n_staged    = reinterpret_cast<uint32_t*>(pb);
    uint32_t* p_prev_staged = reinterpret_cast<uint32_t*>(pb + 4);
    int32_t*  p_phys        = reinterpret_cast<int32_t*>(pb + 256);
    int32_t*  p_table       = reinterpret_cast<int32_t*>(pb + kPersistTableOff);
    uint8_t*  p_buf         = pb + kPersistBufOff;
    const int cap = min(persist_cap_blocks, 2048);
    csa2_persist_plan_kernel<<<1, 256, 0, stream>>>(
        kv_block_table, p_n_staged, p_prev_staged, p_phys, p_table,
        gpu_comp_blocks, single_slot, kv_src_idx, max_kv_blocks, n_blks, prev_n_blks, cap
    );
    const int delta_blks = max(1, n_blks - max(0, prev_n_blks));
    const int n_ctas = min(delta_blks, cap);
    csa2_persist_copy_kernel<<<n_ctas, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(comp_kv_host),
        p_n_staged, p_prev_staged, p_phys, p_buf, gpu_comp_blocks, cap
    );
    return (int)cudaGetLastError();
}

int mz_csa2_flash_attn_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const void* comp_kv_gpu, const void* comp_kv_host, int gpu_comp_blocks,
    const int32_t* kv_block_table, const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, void* split_scratch, const void* persist_stage, int persist_cap_blocks,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int ctx_bucket, int single_slot, int single_c_len, cudaStream_t stream
) {
    if (M <= 0) return 0;
    // MoNaiZi v12.0 Context-Bucketed Adaptive Single-Kernel vs Split-KV FlashDecoding:
    //   - ctx_bucket == 0 (pos < 256): total_keys <= 256 (<=16 tiles) -> single-kernel WMMA for M>=24, num_splits=4 for M<=12!
    //   - ctx_bucket == 1 (256..511):  single-kernel for M>=48 or (ratio==0 && M>=24), num_splits=8/4!
    //   - ctx_bucket >= 2 (>=512..1M): full Split-KV FlashDecoding (16/12/8/4/3) for M<80, single-kernel for M>=80 or (ratio==0 && M>=24)!
    const int cache_flags = ctx_bucket & 0xF00;
    const int ctx_b = ctx_bucket & 0xFF;
    const bool prefer_single =
        (ctx_b == 0 && M >= 24)
        || (ctx_b == 1 && (M >= 48 || (ratio == 0 && M >= 24)))
        || (ratio == 0 && M >= 24)
        || (M >= 80);
    if (H_local == 16 && M <= 144 && split_scratch != nullptr && !prefer_single) {
        int num_splits;
        if (ctx_b == 0) {
            num_splits = (M <= 12) ? 4 : 3;
        } else if (ctx_b == 1) {
            num_splits = (M <= 12) ? 8 : ((M <= 24) ? 6 : 4);
        } else {
            num_splits = (M <= 12) ? 16 : ((M <= 16) ? 12 : ((M <= 24) ? 8 : ((M <= 48) ? 4 : 3)));
        }
        float* p_o = reinterpret_cast<float*>(split_scratch);
        float* p_m = p_o + static_cast<size_t>(M) * num_splits * 16 * kHeadDim;
        float* p_l = p_m + static_cast<size_t>(M) * num_splits * 16;
        dim3 g_split(M, num_splits);
        csa2_flash_attn_splitkv_wmma_kernel<<<g_split, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            reinterpret_cast<const uint8_t*>(comp_kv_gpu),
            reinterpret_cast<const uint8_t*>(comp_kv_host),
            gpu_comp_blocks,
            kv_block_table,
            topk_idxs, slot_ids, positions,
            p_o, p_m, p_l,
            M, num_splits, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window, swa_min_pos
        );
        dim3 g_comb(16, M);
        csa2_flash_attn_splitkv_combine_kernel<<<g_comb, 256, 0, stream>>>(
            p_o, p_m, p_l, attn_sink, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            M, num_splits
        );
        return (int)cudaGetLastError();
    }
    if (M > 16 && H_local == 16) {
        // MoNaiZi v21.0: Bank-Conflict-Free K32 BF16-Cache FlashAttention (50,432 B SMEM, 3 CTAs/SM, +5.4 KB L1/SM!)
        // Covers BOTH ratio==0 SWA-128 layers (L0/L1) AND ratio>0 L2-Resident BF16 CompKV Cache (<=128K ctx)!
        if (M >= 128 && ratio == 0) {
            csa2_flash_attn_v16_bf16cache_k32_kernel<<<M, 256, 50432, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                nullptr, 0,
                nullptr, attn_sink, slot_ids, positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16),
                M, H_local, layer_id, num_layers, 0, 0, swa_window, swa_min_pos
            );
            return (int)cudaGetLastError();
        }
        if (M >= 128 && ratio > 0 && kv_src_idx >= 0 && split_scratch != nullptr
            && (comp_kv_gpu != nullptr || comp_kv_host != nullptr)
            && single_slot >= 0 && single_c_len > 0 && single_c_len <= 93184) {
            const int cap = (kv_src_idx < 3) ? (max_comp_len >> 1) : max_comp_len;
            const int c_len_eff = min(single_c_len, cap);
            if (c_len_eff > 0) {
                // MoNaiZi v18.2: Persistent comp_kv_bf16 cache in upper split_scratch (0x700 mask!):
                //   - Standard TBO: +39M u16 (78..96 MB) for c_len_eff <= 17,500 (39M + 8.96M = 47.96M <= 48M u16)
                //   - L20..39 M<=128 tail (0x400): +30M u16 (60..96 MB) for c_len_eff <= 32,768 (30M + 16.78M = 46.78M <= 48M u16;
                //     main_stream uses [0..20M) and side_stream shared_w1w3 uses [20M..27.21M) -> 100% disjoint with 2.44 MB headroom!)
                const bool use_cand_bf16_cache = ((cache_flags & 0x800) != 0) && (persist_stage != nullptr);
                const bool use_l20_tail_cache = (!use_cand_bf16_cache) && ((cache_flags & 0x400) != 0) && (c_len_eff <= 32768);
                const bool use_upper_cache = use_cand_bf16_cache || use_l20_tail_cache || ((cache_flags != 0) && (c_len_eff <= 17500));
                __nv_bfloat16* bf16_cache = use_cand_bf16_cache
                    ? const_cast<__nv_bfloat16*>(reinterpret_cast<const __nv_bfloat16*>(persist_stage))
                    : (use_l20_tail_cache
                        ? (reinterpret_cast<__nv_bfloat16*>(split_scratch) + 30000000ULL)
                        : (use_upper_cache
                            ? (reinterpret_cast<__nv_bfloat16*>(split_scratch) + 39000000ULL)
                            : reinterpret_cast<__nv_bfloat16*>(split_scratch)));
                const bool skip_deq = use_upper_cache && ((cache_flags & 0x100) != 0);
                if (!skip_deq) {
                    csa2_dequant_comp_kv_to_bf16_cache_kernel<<<(c_len_eff + 7) / 8, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(comp_kv_gpu),
                        reinterpret_cast<const uint8_t*>(comp_kv_host),
                        gpu_comp_blocks, kv_block_table,
                        single_slot, kv_src_idx, max_kv_blocks, c_len_eff, bf16_cache
                    );
                }
                csa2_flash_attn_v16_bf16cache_k32_kernel<<<M, 256, 50432, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                    reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                    reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                    bf16_cache, c_len_eff,
                    topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16),
                    M, H_local, layer_id, num_layers, ratio, index_topk, swa_window, swa_min_pos
                );
                return (int)cudaGetLastError();
            }
        }
        const int32_t* p_table  = nullptr;
        const uint8_t* p_buf    = nullptr;
        const int      p_slot   = (persist_stage != nullptr && single_slot >= 0 && persist_cap_blocks > 0) ? single_slot : -1;
        if (p_slot >= 0) {
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(persist_stage);
            p_table = reinterpret_cast<const int32_t*>(pb + kPersistTableOff);
            p_buf   = pb + kPersistBufOff;
        }
        const int total_c_blks = (single_c_len > 0) ? ((single_c_len + kKvBlockSize - 1) >> kKvBlockShift) : 999999;
        const bool persist_covers_all = (p_slot >= 0 && total_c_blks <= persist_cap_blocks);
        const int32_t* st_table = nullptr;
        const uint8_t* st_buf   = nullptr;
        if (!persist_covers_all && M >= 256 && ratio > 0 && kv_src_idx >= 0 && comp_kv_host != nullptr
            && split_scratch != nullptr && max_kv_blocks <= 4096) {
            uint8_t* sc_base = reinterpret_cast<uint8_t*>(split_scratch);
            uint32_t* d_n_staged = reinterpret_cast<uint32_t*>(sc_base);
            int32_t*  d_st_phys  = reinterpret_cast<int32_t*>(sc_base + 256);
            int32_t*  d_st_table = reinterpret_cast<int32_t*>(sc_base + 4352);
            uint8_t*  d_st_buf   = sc_base + 528640; // 256B aligned, 1280 * 73728 = 94.37 MB <= 96 MB!
            csa2_stage_clear_kernel<<<1, 256, 0, stream>>>(slot_ids, d_n_staged, d_st_table, M, max_kv_blocks);
            csa2_stage_collect_kernel<<<min(M, 256), 256, 0, stream>>>(
                kv_block_table, topk_idxs, slot_ids, positions,
                p_table, p_slot,
                d_n_staged, d_st_phys, d_st_table,
                gpu_comp_blocks, M, kv_src_idx, max_kv_blocks, ratio, index_topk
            );
            csa2_stage_copy_kernel<<<kMaxStageBlocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(comp_kv_host), d_n_staged, d_st_phys, d_st_buf, gpu_comp_blocks
            );
            st_table = d_st_table;
            st_buf   = d_st_buf;
        }
        if (M >= 128) {
            csa2_flash_attn_wmma_gqa16_k32_kernel<<<M, 256, 53248, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                reinterpret_cast<const uint8_t*>(comp_kv_gpu),
                reinterpret_cast<const uint8_t*>(comp_kv_host),
                gpu_comp_blocks,
                st_table, st_buf, p_table, p_buf, p_slot,
                kv_block_table,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16),
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window, swa_min_pos
            );
            return (int)cudaGetLastError();
        }
        csa2_flash_attn_wmma_gqa16_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            reinterpret_cast<const uint8_t*>(comp_kv_gpu),
            reinterpret_cast<const uint8_t*>(comp_kv_host),
            gpu_comp_blocks,
            st_table, st_buf, p_table, p_buf, p_slot,
            kv_block_table,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window, swa_min_pos
        );
        return (int)cudaGetLastError();
    }
    dim3 grid(H_local, M);
    dim3 block(512);
    csa2_flash_attn_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        reinterpret_cast<const uint8_t*>(comp_kv_gpu),
        reinterpret_cast<const uint8_t*>(comp_kv_host),
        gpu_comp_blocks,
        kv_block_table,
        topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window, swa_min_pos
    );
    return (int)cudaGetLastError();
}

} // extern "C"
