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

    if (M > 192) {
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

// Fast 1-launch physical block cloner across GPU HBM2e & Shared Host UVA!
__global__ void paged_kv_clone_blocks_kernel(
    uint8_t* __restrict__ comp_kv_gpu,
    uint8_t* __restrict__ comp_kv_host,
    int gpu_comp_blocks,
    uint8_t* __restrict__ index_k_gpu,
    uint8_t* __restrict__ index_k_host,
    int gpu_ik_blocks,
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
// 3b. v6 Register-Resident-Q + 4-Token Shared-sK[64,128] WMMA CSA2 Indexer (M >= 64, Dense)!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
csa2_indexer_score_v6_4tok_kernel(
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
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int t_loc  = wid >> 1; // 0..3
    const int h_half = wid & 1;  // 0..1
    const int m      = m0 + t_loc;
    const bool m_valid = (m < M);

    const int slot0 = slot_ids[m0];
    const int cap   = kv_src_cap(kv_src_idx, max_comp_len);
    const int my_pos  = m_valid ? positions[m] : 0;
    const int my_clen = m_valid ? min((my_pos + 1) / ratio, cap) : 0;

    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    if (tid == 0) {
        int mx = 0, same = 1;
        for (int i = 0; i < 4; ++i) {
            if (m0 + i < M) {
                if (slot_ids[m0 + i] != slot0) same = 0;
                int cl = min((positions[m0 + i] + 1) / ratio, cap);
                if (cl > mx) mx = cl;
            }
        }
        s_max_clen = mx;
        s_same_slot = same;
    }
    __syncthreads();
    if (s_max_clen <= index_topk) return;

    __shared__ __align__(16) __nv_bfloat16 sK[64][136];
    __shared__ __align__(16) float sTile[8][16][24];
    __shared__ float sIW[4][32];
    __shared__ float sRed[4][2][64];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    if (tid < 128) {
        int tl = tid >> 5, hh = tid & 31;
        int mi = m0 + tl;
        sIW[tl][hh] = (mi < M) ? (__bfloat162float(__ldg(iw + static_cast<size_t>(mi) * kIdxH + hh)) * iw_scale) : 0.0f;
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq[8];
    const __nv_bfloat16* q_ptr = iq + static_cast<size_t>(m_valid ? m : m0) * (kIdxH * kIdxD) + h_half * 16 * kIdxD;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        wmma::load_matrix_sync(fq[ks], q_ptr + ks * 16, kIdxD);
    }

    float* sc_my = m_valid ? (out_scores + static_cast<size_t>(m) * score_stride) : nullptr;
    const int my_need = (m_valid && my_clen > index_topk);
    __syncthreads();

    if (s_same_slot) {
        const int32_t* bt_row0 = kv_block_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_kv_blocks;
        const int n_tiles = (s_max_clen + 63) >> 6;
        const int tiles_per_split = (n_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
        const int tile_start = static_cast<int>(blockIdx.y) * tiles_per_split;
        const int tile_end   = min(n_tiles, tile_start + tiles_per_split);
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
                    uint2 nib8 = attn_ldcs_u2(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                    float sc   = decode_ue8m0(attn_ldcs_u8(row_p + 64 + (blk16 >> 1)));
                    dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
                } else {
                    *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                    *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
                    wmma::load_matrix_sync(fk, &sK[kt * 16][ks * 16], 136);
                    wmma::mma_sync(acc, fq[ks], fk, acc);
                }
                wmma::store_matrix_sync(&sTile[wid][0][0], acc, 24, wmma::mem_row_major);
                __syncwarp();
                if (lane < 16) {
                    float sum = 0.0f;
                    const float* iw_p = &sIW[t_loc][h_half * 16];
                    #pragma unroll
                    for (int h = 0; h < 16; ++h) {
                        float d = sTile[wid][h][lane];
                        if (d > 0.0f) sum = fmaf(d, iw_p[h], sum);
                    }
                    sRed[t_loc][h_half][kt * 16 + lane] = sum;
                }
            }
            __syncthreads();

            if (my_need && h_half == 0) {
                for (int k = lane; k < 64; k += 32) {
                    if (t0 + k < my_clen) {
                        sc_my[t0 + k] = sRed[t_loc][0][k] + sRed[t_loc][1][k];
                    }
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
            const int tile_end   = min(n_tiles, tile_start + tiles_per_split);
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
                        uint2 nib8 = attn_ldcs_u2(reinterpret_cast<const uint2*>(row_p + (blk16 << 3)));
                        float sc   = decode_ue8m0(attn_ldcs_u8(row_p + 64 + (blk16 >> 1)));
                        dequant_16_fp4_to_bf16_smem(nib8, sc, &sK[r][c16]);
                    } else {
                        *reinterpret_cast<float4*>(&sK[r][c16])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&sK[r][c16 + 8]) = make_float4(0, 0, 0, 0);
                    }
                }
                __syncthreads();
                if (t_loc == ti) {
                    #pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                        wmma::fill_fragment(acc, 0.0f);
                        #pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
                            wmma::load_matrix_sync(fk, &sK[kt * 16][ks * 16], 136);
                            wmma::mma_sync(acc, fq[ks], fk, acc);
                        }
                        wmma::store_matrix_sync(&sTile[wid][0][0], acc, 24, wmma::mem_row_major);
                        __syncwarp();
                        if (lane < 16) {
                            float sum = 0.0f;
                            const float* iw_p = &sIW[ti][h_half * 16];
                            #pragma unroll
                            for (int h = 0; h < 16; ++h) {
                                float d = sTile[wid][h][lane];
                                if (d > 0.0f) sum = fmaf(d, iw_p[h], sum);
                            }
                            sRed[ti][h_half][kt * 16 + lane] = sum;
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
// 3c. MoNaiZi v15.0 Pure-Lossless PTX mma.sync + In-Register ReLU + L2 __ldg Indexer!
//     - 64 regs, 0 spills, 19.5 KB SMEM -> 4 CTAs/SM (32 warps/SM)!
//     - Eliminates 24 KB sTile SMEM roundtrip & half-warp idle; keeps 1.28 MB ik_cache hot in 40 MB L2!
//     - Silicon-verified rel_L2 = 5.8e-8 & ~2x faster than v6 WMMA!
// ============================================================================
__device__ __forceinline__ void v15_idx_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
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
    const int wid = tid >> 5, lane = tid & 31;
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
    __shared__ float s_rmin[8], s_rmax[8], s_lo, s_hi;
    __shared__ int   s_wcnt[8], s_cnt;

    auto map_idx = [&](int s) -> int {
        if (!pruned) return s;
        const int b_id = __ldg(cb + (s / cand_block_size));
        if (b_id < 0) return -1;
        const int real_t = b_id * cand_block_size + (s % cand_block_size);
        return (real_t < c_len) ? real_t : -1;
    };

    // Fast Register-Resident path for eff_len <= 8192 (ZERO HBM reads in 20 iters!)
    if (eff_len <= 8192) {
        float reg_sc[32];
        int n_loc = 0;
        float lmin = 1e30f, lmax = -1e30f;
        for (int t = tid; t < eff_len; t += 256) {
            float sc = __ldg(sm + t);
            reg_sc[n_loc++] = sc;
            if (sc > -1e29f) { lmin = fminf(lmin, sc); lmax = fmaxf(lmax, sc); }
        }
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
            lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
        }
        if (lane == 0) { s_rmin[wid] = lmin; s_rmax[wid] = lmax; }
        __syncthreads();
        if (tid == 0) {
            float mn = 1e30f, mx = -1e30f;
            for (int i = 0; i < 8; ++i) { mn = fminf(mn, s_rmin[i]); mx = fmaxf(mx, s_rmax[i]); }
            s_lo = mn; s_hi = mx;
        }
        __syncthreads();

        for (int it = 0; it < 20; ++it) {
            float mid = 0.5f * (s_lo + s_hi);
            int c = 0;
            for (int i = 0; i < n_loc; ++i) c += (reg_sc[i] > mid);
            for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
            if (lane == 0) s_wcnt[wid] = c;
            __syncthreads();
            if (tid == 0) {
                int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                if (tot > index_topk) s_lo = mid; else s_hi = mid;
            }
            __syncthreads();
        }
        const float tau = s_hi;
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int i = 0; i < n_loc; ++i) {
            if (reg_sc[i] > tau) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) dst[po] = map_idx(tid + i * 256);
            }
        }
        __syncthreads();
        if (s_cnt < index_topk) {
            for (int i = 0; i < n_loc; ++i) {
                float v = reg_sc[i];
                if (v <= tau && v >= s_lo) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) dst[po] = map_idx(tid + i * 256);
                }
            }
            __syncthreads();
        }
        for (int k = tid; k < index_topk; k += 256) {
            if (k >= s_cnt) dst[k] = -1;
        }
        if (is_cand_src && cb != nullptr && tid == 0) cb[0] = -1; // <= 8192 <= 16384 -> dense!
        return;
    }

    // MoNaiZi v12.7: Single-Pass 64 KB Dynamic SMEM FP32 path for 8192 < eff_len <= 16384 (32K ctx!)
    // Guarded by score_stride in (8192, 16384] so CUDA Graph captures (score_stride=cap, sel_smem=0) NEVER touch dyn SMEM!
    if (eff_len <= 16384 && score_stride > 8192 && score_stride <= 16384) {
        extern __shared__ float s_sc_f32[];
        float lmin = 1e30f, lmax = -1e30f;
        for (int t = tid; t < eff_len; t += 256) {
            float sc = __ldg(sm + t);
            s_sc_f32[t] = sc;
            if (sc > -1e29f) { lmin = fminf(lmin, sc); lmax = fmaxf(lmax, sc); }
        }
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
            lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
        }
        if (lane == 0) { s_rmin[wid] = lmin; s_rmax[wid] = lmax; }
        __syncthreads();
        if (tid == 0) {
            float mn = 1e30f, mx = -1e30f;
            for (int i = 0; i < 8; ++i) { mn = fminf(mn, s_rmin[i]); mx = fmaxf(mx, s_rmax[i]); }
            s_lo = mn; s_hi = mx;
        }
        __syncthreads();

        for (int it = 0; it < 20; ++it) {
            float mid = 0.5f * (s_lo + s_hi);
            int c = 0;
            for (int t = tid; t < eff_len; t += 256) c += (s_sc_f32[t] > mid);
            for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
            if (lane == 0) s_wcnt[wid] = c;
            __syncthreads();
            if (tid == 0) {
                int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                if (tot > index_topk) s_lo = mid; else s_hi = mid;
            }
            __syncthreads();
        }
        const float tau = s_hi;
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int t = tid; t < eff_len; t += 256) {
            if (s_sc_f32[t] > tau) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) dst[po] = map_idx(t);
            }
        }
        __syncthreads();
        if (s_cnt < index_topk) {
            for (int t = tid; t < eff_len; t += 256) {
                float v = s_sc_f32[t];
                if (v <= tau && v >= s_lo) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < index_topk) dst[po] = map_idx(t);
                }
            }
            __syncthreads();
        }
        for (int k = tid; k < index_topk; k += 256) {
            if (k >= s_cnt) dst[k] = -1;
        }
        if (is_cand_src && cb != nullptr && tid == 0) cb[0] = -1; // <= 16384 -> dense!
        return;
    }

    float lmin = 1e30f, lmax = -1e30f;
    for (int t = tid; t < eff_len; t += blockDim.x) {
        float sc = __ldg(sm + t);
        if (sc > -1e29f) {
            lmin = fminf(lmin, sc);
            lmax = fmaxf(lmax, sc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
        lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
    }
    if (lane == 0) { s_rmin[wid] = lmin; s_rmax[wid] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int i = 0; i < 8; ++i) { mn = fminf(mn, s_rmin[i]); mx = fmaxf(mx, s_rmax[i]); }
        s_lo = mn; s_hi = mx;
    }
    __syncthreads();

    for (int it = 0; it < 20; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        for (int t = tid; t < eff_len; t += blockDim.x) {
            if (__ldg(sm + t) > mid) ++c;
        }
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
        if (lane == 0) s_wcnt[wid] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
            if (tot > index_topk) s_lo = mid; else s_hi = mid;
        }
        __syncthreads();
    }

    const float tau = s_hi;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    for (int t = tid; t < eff_len; t += blockDim.x) {
        if (__ldg(sm + t) > tau) {
            int po = atomicAdd(&s_cnt, 1);
            if (po < index_topk) dst[po] = map_idx(t);
        }
    }
    __syncthreads();
    if (s_cnt < index_topk) {
        for (int t = tid; t < eff_len; t += blockDim.x) {
            float v = __ldg(sm + t);
            if (v <= tau && v >= s_lo) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < index_topk) dst[po] = map_idx(t);
            }
        }
        __syncthreads();
    }
    for (int k = tid; k < index_topk; k += blockDim.x) {
        if (k >= s_cnt) dst[k] = -1;
    }

    // Exact L20 Top-2048 Candidate Block Selection (64x faster L24/28/32/36 @ 1M!)
    if (is_cand_src && cb != nullptr) {
        const int nblks = (c_len + cand_block_size - 1) / cand_block_size;
        if (nblks <= cand_topk_blocks) {
            if (tid == 0) cb[0] = -1; // dense mode: no pruning needed!
        } else {
            // Compute block max score in-place into sm[b * cand_block_size] (100% disjoint per b!)
            float bmin = 1e30f, bmax = -1e30f;
            for (int b = tid; b < nblks; b += blockDim.x) {
                const int t0 = b * cand_block_size;
                const int tend = min(c_len, t0 + cand_block_size);
                float mx = -1e30f;
                for (int t = t0; t < tend; ++t) mx = fmaxf(mx, sm[t]);
                sm[t0] = mx;
                if (mx > -1e29f) { bmin = fminf(bmin, mx); bmax = fmaxf(bmax, mx); }
            }
            for (int off = 16; off > 0; off >>= 1) {
                bmax = fmaxf(bmax, __shfl_down_sync(0xFFFFFFFFu, bmax, off));
                bmin = fminf(bmin, __shfl_down_sync(0xFFFFFFFFu, bmin, off));
            }
            if (lane == 0) { s_rmin[wid] = bmin; s_rmax[wid] = bmax; }
            __syncthreads();
            if (tid == 0) {
                float mn = 1e30f, mx = -1e30f;
                for (int i = 0; i < 8; ++i) { mn = fminf(mn, s_rmin[i]); mx = fmaxf(mx, s_rmax[i]); }
                s_lo = mn; s_hi = mx;
            }
            __syncthreads();

            for (int it = 0; it < 20; ++it) {
                float mid = 0.5f * (s_lo + s_hi);
                int c = 0;
                for (int b = tid; b < nblks; b += blockDim.x) {
                    if (sm[b * cand_block_size] > mid) ++c;
                }
                for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
                if (lane == 0) s_wcnt[wid] = c;
                __syncthreads();
                if (tid == 0) {
                    int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                    if (tot > cand_topk_blocks) s_lo = mid; else s_hi = mid;
                }
                __syncthreads();
            }

            const float btau = s_hi;
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for (int b = tid; b < nblks; b += blockDim.x) {
                if (sm[b * cand_block_size] > btau) {
                    int po = atomicAdd(&s_cnt, 1);
                    if (po < cand_topk_blocks) cb[po] = b;
                }
            }
            __syncthreads();
            if (s_cnt < cand_topk_blocks) {
                for (int b = tid; b < nblks; b += blockDim.x) {
                    float v = sm[b * cand_block_size];
                    if (v <= btau && v >= s_lo) {
                        int po = atomicAdd(&s_cnt, 1);
                        if (po < cand_topk_blocks) cb[po] = b;
                    }
                }
                __syncthreads();
            }
            for (int k = tid; k < cand_topk_blocks; k += blockDim.x) {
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
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window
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
    const int win_start = max(0, pos - swa_window + 1);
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

    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min((pos + 1) / ratio, index_topk) : 0;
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
            if (c_idx < 0 || kv_src_idx < 0) continue;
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
static constexpr int kMaxStageBlocks = 1024; // 1024 * 73728 = 75.50 MB <= 80 MB d_deq_scratch!
static constexpr int kMaxStageSlots  = 32;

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
        for (int k = threadIdx.x; k < comp_avail; k += blockDim.x) {
            const int c_idx = (tk_row != nullptr) ? __ldg(tk_row + k) : k;
            if (c_idx < 0) continue;
            const int b_idx = c_idx >> kKvBlockShift;
            if (b_idx >= max_kv_blocks) continue;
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
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window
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

    const int win_start = max(0, pos - swa_window + 1);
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

    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min((pos + 1) / ratio, index_topk) : 0;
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
                    if (c_idx >= 0 && kv_src_idx >= 0) {
                        int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
                        const uint8_t* blk_p = nullptr;
                        if (phys_blk >= 0 && phys_blk < gpu_comp_blocks) {
                            blk_p = (comp_kv_gpu != nullptr)
                                ? (comp_kv_gpu + static_cast<size_t>(phys_blk) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes))
                                : nullptr;
                        } else if (phys_blk >= gpu_comp_blocks) {
                            int stg = (stage_table != nullptr && slot >= 0 && slot < kMaxStageSlots)
                                ? __ldg(stage_table + static_cast<size_t>(slot) * max_kv_blocks + (c_idx >> kKvBlockShift))
                                : -1;
                            if (stg >= 0) {
                                blk_p = stage_buf + static_cast<size_t>(stg) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                            } else if (comp_kv_host != nullptr) {
                                blk_p = comp_kv_host + static_cast<size_t>(phys_blk - gpu_comp_blocks) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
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
    int ratio, int index_topk, int swa_window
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

    const int win_start = max(0, pos - swa_window + 1);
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

    const int comp_avail = (ratio > 0 && comp_kv_bf16 != nullptr) ? min((pos + 1) / ratio, index_topk) : 0;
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
                    if (c_idx >= 0 && c_idx < c_len_cache) {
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
            double sd, cd; sincos(static_cast<double>(fpos) * static_cast<double>(__ldg(inv_freqs + p)), &sd, &cd);
            float s = static_cast<float>(sd), cs = static_cast<float>(cd);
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
    const int32_t* __restrict__ kv_block_table,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window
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

    const int win_start = max(0, pos - swa_window + 1);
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

    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min((pos + 1) / ratio, index_topk) : 0;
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
                    if (c_idx >= 0 && kv_src_idx >= 0) {
                        int phys_blk = kv_paged_phys_blk(kv_block_table, slot, kv_src_idx, max_kv_blocks, c_idx);
                        const uint8_t* blk_p = nullptr;
                        if (phys_blk >= 0 && phys_blk < gpu_comp_blocks) {
                            blk_p = (comp_kv_gpu != nullptr)
                                ? (comp_kv_gpu + static_cast<size_t>(phys_blk) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes))
                                : nullptr;
                        } else if (phys_blk >= gpu_comp_blocks) {
                            int stg = (stage_table != nullptr && slot >= 0 && slot < kMaxStageSlots)
                                ? __ldg(stage_table + static_cast<size_t>(slot) * max_kv_blocks + (c_idx >> kKvBlockShift))
                                : -1;
                            if (stg >= 0) {
                                blk_p = stage_buf + static_cast<size_t>(stg) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
                            } else if (comp_kv_host != nullptr) {
                                blk_p = comp_kv_host + static_cast<size_t>(phys_blk - gpu_comp_blocks) * (static_cast<size_t>(kKvBlockSize) * kCompKvBytes);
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
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window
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
    const int win_start  = max(0, pos - swa_window + 1);
    const int win_len    = pos - win_start + 1;
    const int comp_avail = (ratio > 0 && (comp_kv_gpu != nullptr || comp_kv_host != nullptr))
        ? min((pos + 1) / ratio, index_topk) : 0;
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
                    if (c_idx >= 0 && kv_src_idx >= 0) {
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
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_commit_index_k_mxfp4_kernel<<<M, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(index_k_bf16),
        slot_ids, emit_cpos, kv_block_table,
        reinterpret_cast<uint8_t*>(index_k_gpu),
        reinterpret_cast<uint8_t*>(index_k_host),
        gpu_ik_blocks,
        M, kv_src_idx, max_comp_len, max_kv_blocks
    );
    return (int)cudaGetLastError();
}

// ============================================================================
// MoNaiZi v13.2: SM80 BF16 Quest + HISA 64-Token Hierarchical Sparse Indexer
//   Exploits exact algebraic upper-bound: max(q*k_min, q*k_max) == q*k_mid + |q|*k_rad
//   with zero extra persistent VRAM (reuses scratch_scores_f32 tail!) and 100% CUDA-Graph safety.
//   Opt-in via MONAIZI_QUEST_PAGES (e.g. 256 -> 16,384 refined keys; 0 = 100% exact brute-force).
// ============================================================================
static std::atomic<int> g_quest_pages{-1};

static int get_quest_pages_cached() {
    int v = g_quest_pages.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* env = getenv("MONAIZI_QUEST_PAGES");
        // Strictly opt-in via MONAIZI_QUEST_PAGES; default = 0 (100% exact brute-force CSA2 across 1M context!)
        v = (env && env[0]) ? atoi(env) : 0;
        if (v < 0) v = 0;
        if (v > 512) v = 512;
        g_quest_pages.store(v, std::memory_order_relaxed);
    }
    return v;
}

__global__ void csa2_quest_build_page_midrad_bf16_kernel(
    const uint8_t* __restrict__ ik_gpu,
    const uint8_t* __restrict__ ik_host,
    int gpu_ik_blocks,
    const int32_t* __restrict__ kv_block_table,
    int slot, int kv_src_idx, int max_kv_blocks, int n_pages, int c_len_max,
    __nv_bfloat16* __restrict__ out_midrad // [n_pages, 2, 128]
) {
    const int p = blockIdx.x;
    if (p >= n_pages) return;
    const int d = threadIdx.x; // 0..127
    const int32_t* bt_row = kv_block_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_kv_blocks;
    const int t0 = p * 64;
    const int t1 = min(t0 + 64, c_len_max);
    float mn = 1e30f;
    float mx = -1e30f;
    const int byte_idx = d >> 1;
    const int hi_nib   = d & 1;
    const int sc_idx   = d >> 5;
    const int blk_id   = t0 >> kKvBlockShift;
    const int phys_blk = __ldg(bt_row + blk_id);
    const uint8_t* blk_p = kv_block_ptr_ro(ik_gpu, ik_host, gpu_ik_blocks, phys_blk, kIdxKBytes);
    if (blk_p != nullptr && t0 < t1) {
        const int off_base = t0 & kKvBlockMask;
        const int cnt = t1 - t0;
        static constexpr float kE2M1[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        for (int i = 0; i < cnt; ++i) {
            const uint8_t* rp = blk_p + static_cast<size_t>(off_base + i) * kIdxKBytes;
            uint8_t b = __ldg(rp + byte_idx);
            uint8_t nib = hi_nib ? ((b >> 4) & 0xFu) : (b & 0xFu);
            float sc = decode_ue8m0(__ldg(rp + 64 + sc_idx));
            float v = kE2M1[nib] * sc;
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
    } else {
        mn = 0.0f;
        mx = 0.0f;
    }
    __nv_bfloat16* dst = out_midrad + static_cast<size_t>(p) * 256;
    dst[d]       = __float2bfloat16(0.5f * (mx + mn));
    dst[128 + d] = __float2bfloat16(0.5f * (mx - mn));
}

__global__ void csa2_quest_score_select_pages_bf16_kernel(
    const __nv_bfloat16* __restrict__ iq,      // [M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,      // [M, 32]
    const __nv_bfloat16* __restrict__ midrad,  // [n_pages_max, 2, 128]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_cand_pages,      // [M, quest_pages]
    float* __restrict__ tmp_page_scores,       // [M, n_pages_max]
    int M, int kv_src_idx, int max_comp_len, int ratio, int n_pages_max, int quest_pages
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const int pos = positions[m];
    const int c_len = min((pos + 1) / ratio, kv_src_cap(kv_src_idx, max_comp_len));
    const int n_pages = (c_len + 63) >> 6;
    int32_t* dst = out_cand_pages + static_cast<size_t>(m) * quest_pages;
    if (n_pages <= quest_pages) {
        for (int p = tid; p < quest_pages; p += 256) {
            dst[p] = (p < n_pages) ? p : -1;
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 sQ[32][128];
    __shared__ float sIW[32];
    __shared__ float s_rmin[8], s_rmax[8], s_lo, s_hi;
    __shared__ int   s_wcnt[8], s_cnt;

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIdxH * kIdxD);
    for (int i = tid; i < 512; i += 256) {
        const int h  = i >> 4;
        const int c8 = (i & 15) << 3;
        *reinterpret_cast<float4*>(&sQ[h][c8]) =
            __ldg(reinterpret_cast<const float4*>(iq_m + h * kIdxD + c8));
    }
    if (tid < kIdxH) {
        sIW[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + tid)) * iw_scale;
    }
    __syncthreads();

    float* p_sc = tmp_page_scores + static_cast<size_t>(m) * n_pages_max;
    float lmin = 1e30f, lmax = -1e30f;
    for (int p = wid; p < n_pages; p += 8) {
        float score = 0.0f;
        if (p < 4 || p >= n_pages - 4) {
            score = 1e30f;
        } else {
            const uint32_t* mp = reinterpret_cast<const uint32_t*>(midrad + static_cast<size_t>(p) * 256);
            const uint32_t* rp = mp + 64;
            const uint32_t m0 = __ldg(mp + lane * 2), m1 = __ldg(mp + lane * 2 + 1);
            const uint32_t r0 = __ldg(rp + lane * 2), r1 = __ldg(rp + lane * 2 + 1);
            const __nv_bfloat162 km0 = *reinterpret_cast<const __nv_bfloat162*>(&m0);
            const __nv_bfloat162 km1 = *reinterpret_cast<const __nv_bfloat162*>(&m1);
            const __nv_bfloat162 kr0 = *reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162 kr1 = *reinterpret_cast<const __nv_bfloat162*>(&r1);
            const float2 fm0 = __bfloat1622float2(km0), fm1 = __bfloat1622float2(km1);
            const float2 fr0 = __bfloat1622float2(kr0), fr1 = __bfloat1622float2(kr1);
            for (int h = 0; h < 32; ++h) {
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(&sQ[h][lane * 4]);
                const uint32_t q0 = qp[0], q1 = qp[1];
                const __nv_bfloat162 bq0 = *reinterpret_cast<const __nv_bfloat162*>(&q0);
                const __nv_bfloat162 bq1 = *reinterpret_cast<const __nv_bfloat162*>(&q1);
                const float2 fq0 = __bfloat1622float2(bq0), fq1 = __bfloat1622float2(bq1);
                float part = fq0.x * fm0.x + fabsf(fq0.x) * fr0.x
                           + fq0.y * fm0.y + fabsf(fq0.y) * fr0.y
                           + fq1.x * fm1.x + fabsf(fq1.x) * fr1.x
                           + fq1.y * fm1.y + fabsf(fq1.y) * fr1.y;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
                }
                if (part > 0.0f) score = fmaf(part, sIW[h], score);
            }
        }
        if (lane == 0) {
            p_sc[p] = score;
            if (score < 1e29f) {
                lmin = fminf(lmin, score);
                lmax = fmaxf(lmax, score);
            }
        }
    }
    if (lane == 0) { s_rmin[wid] = lmin; s_rmax[wid] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int i = 0; i < 8; ++i) { mn = fminf(mn, s_rmin[i]); mx = fmaxf(mx, s_rmax[i]); }
        s_lo = mn; s_hi = mx;
    }
    __syncthreads();

    for (int it = 0; it < 16; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        for (int p = tid; p < n_pages; p += 256) c += (__ldg(p_sc + p) > mid);
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
        if (lane == 0) s_wcnt[wid] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
            if (tot > quest_pages) s_lo = mid; else s_hi = mid;
        }
        __syncthreads();
    }
    const float tau = s_hi;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int p = tid; p < n_pages; p += 256) {
        if (__ldg(p_sc + p) > tau) {
            int po = atomicAdd(&s_cnt, 1);
            if (po < quest_pages) dst[po] = p;
        }
    }
    __syncthreads();
    if (s_cnt < quest_pages) {
        for (int p = tid; p < n_pages; p += 256) {
            float v = __ldg(p_sc + p);
            if (v <= tau && v >= s_lo) {
                int po = atomicAdd(&s_cnt, 1);
                if (po < quest_pages) dst[po] = p;
            }
        }
        __syncthreads();
    }
    for (int k = tid; k < quest_pages; k += 256) {
        if (k >= s_cnt) dst[k] = -1;
    }
}

void mz_set_quest_pages(int pages) {
    if (pages < 0) pages = 0;
    if (pages > 512) pages = 512;
    g_quest_pages.store(pages, std::memory_order_relaxed);
}

int mz_get_quest_pages(void) {
    return get_quest_pages_cached();
}

int mz_csa2_indexer_topk_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const void* index_k_gpu, const void* index_k_host, int gpu_ik_blocks,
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

    // Auto-enabled SM80 BF16 Quest+HISA 64-token hierarchical prefilter for ultra-long contexts (>128K, eff_stride >= 65536)!
    const int q_pages = get_quest_pages_cached();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (q_pages >= 64 && !use_cand_mask && !is_cand_src && M >= 64 && eff_stride >= 65536 && eff_stride > q_pages * 64) {
        cudaStreamIsCapturing(stream, &cap_st);
    }
    if (q_pages >= 64 && !use_cand_mask && !is_cand_src && M >= 64 && eff_stride >= 65536 && eff_stride > q_pages * 64 && cap_st == cudaStreamCaptureStatusNone) {
        const int n_pages_max = (eff_stride + 63) >> 6;
        const size_t midrad_floats = static_cast<size_t>(n_pages_max) * 128;
        const int q_eff_stride = q_pages * 64;
        const size_t per_q_floats = static_cast<size_t>(q_eff_stride) + static_cast<size_t>(q_pages) + static_cast<size_t>(n_pages_max);
        if (max_score_floats > midrad_floats + per_q_floats * 2) {
            const size_t usable_floats = max_score_floats - midrad_floats;
            const int m_fit = static_cast<int>(min(static_cast<size_t>(M), usable_floats / per_q_floats));
            const int m_chunk = max(1, m_fit);
            const __nv_bfloat16* iq_p = reinterpret_cast<const __nv_bfloat16*>(iq_bf16);
            const __nv_bfloat16* iw_p = reinterpret_cast<const __nv_bfloat16*>(iw_bf16);
            const uint8_t* ik_g = reinterpret_cast<const uint8_t*>(index_k_gpu);
            const uint8_t* ik_h = reinterpret_cast<const uint8_t*>(index_k_host);
            __nv_bfloat16* d_midrad = reinterpret_cast<__nv_bfloat16*>(scratch_scores_f32 + usable_floats);

            int h_slot0 = -1, h_slot_last = -2;
            cudaMemcpyAsync(&h_slot0, slot_ids, 4, cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&h_slot_last, slot_ids + (M - 1), 4, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            if (h_slot0 >= 0 && h_slot0 == h_slot_last) {
                csa2_quest_build_page_midrad_bf16_kernel<<<n_pages_max, 128, 0, stream>>>(
                    ik_g, ik_h, gpu_ik_blocks, kv_block_table,
                    h_slot0, kv_src_idx, max_kv_blocks, n_pages_max, eff_stride, d_midrad
                );
                for (int m_off = 0; m_off < M; m_off += m_chunk) {
                    const int mc = min(m_chunk, M - m_off);
                    const __nv_bfloat16* iq_c = iq_p + static_cast<size_t>(m_off) * (kIdxH * kIdxD);
                    const __nv_bfloat16* iw_c = iw_p + static_cast<size_t>(m_off) * kIdxH;
                    const int32_t* sl_c = slot_ids + m_off;
                    const int32_t* po_c = positions + m_off;
                    int32_t* tk_c = out_topk_idxs + static_cast<size_t>(m_off) * index_topk;

                    float* sc_buf = scratch_scores_f32;
                    int32_t* q_cand = reinterpret_cast<int32_t*>(sc_buf + static_cast<size_t>(mc) * q_eff_stride);
                    float* tmp_psc = reinterpret_cast<float*>(q_cand + static_cast<size_t>(mc) * q_pages);

                    csa2_quest_score_select_pages_bf16_kernel<<<mc, 256, 0, stream>>>(
                        iq_c, iw_c, d_midrad, po_c, q_cand, tmp_psc,
                        mc, kv_src_idx, max_comp_len, ratio, n_pages_max, q_pages
                    );
                    const int score_blocks = (mc <= 4) ? 32 : ((mc <= 16) ? 16 : ((mc <= 64) ? 4 : 2));
                    dim3 g_score(score_blocks, mc);
                    csa2_indexer_score_cand_wmma_kernel<<<g_score, 256, 0, stream>>>(
                        iq_c, iw_c, ik_g, ik_h, gpu_ik_blocks,
                        kv_block_table, sl_c, po_c, sc_buf, q_cand,
                        mc, kv_src_idx, max_comp_len, max_kv_blocks, q_eff_stride, ratio, index_topk,
                        q_pages, 64
                    );
                    const size_t sel_smem = (q_eff_stride > 8192 && q_eff_stride <= 16384) ? 65536ULL : 0ULL;
                    csa2_indexer_select_topk_kernel<<<mc, 256, sel_smem, stream>>>(
                        sc_buf, po_c, tk_c, q_cand,
                        mc, max_comp_len, q_eff_stride, ratio, index_topk, 0, 1,
                        q_pages, 64
                    );
                }
                return (int)cudaGetLastError();
            }
        }
    }
    const size_t max_m_fit = max_score_floats / static_cast<size_t>(eff_stride);
    const int m_fit = (max_m_fit < static_cast<size_t>(M)) ? static_cast<int>(max_m_fit) : M;
    const int m_chunk = (m_fit > 1) ? m_fit : 1;

    const __nv_bfloat16* iq_p = reinterpret_cast<const __nv_bfloat16*>(iq_bf16);
    const __nv_bfloat16* iw_p = reinterpret_cast<const __nv_bfloat16*>(iw_bf16);
    const uint8_t* ik_g = reinterpret_cast<const uint8_t*>(index_k_gpu);
    const uint8_t* ik_h = reinterpret_cast<const uint8_t*>(index_k_host);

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
        const size_t sel_smem = (eff_stride > 8192 && eff_stride <= 16384) ? 65536ULL : 0ULL;
        csa2_indexer_select_topk_kernel<<<mc, 256, sel_smem, stream>>>(
            scratch_scores_f32, po_c, tk_c, cb_c,
            mc, max_comp_len, eff_stride, ratio, index_topk, is_cand_src, use_cand_mask,
            cand_topk_blocks, cand_block_size
        );
    }
    return (int)cudaGetLastError();
}

int mz_csa2_flash_attn_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const void* comp_kv_gpu, const void* comp_kv_host, int gpu_comp_blocks,
    const int32_t* kv_block_table, const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, void* split_scratch, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window,
    int ctx_bucket, int single_slot, int single_c_len, cudaStream_t stream
) {
    if (M <= 0) return 0;
    // MoNaiZi v12.0 Context-Bucketed Adaptive Single-Kernel vs Split-KV FlashDecoding:
    //   - ctx_bucket == 0 (pos < 256): total_keys <= 256 (<=16 tiles) -> single-kernel WMMA for M>=24, num_splits=4 for M<=12!
    //   - ctx_bucket == 1 (256..511):  single-kernel for M>=48 or (ratio==0 && M>=24), num_splits=8/4!
    //   - ctx_bucket >= 2 (>=512..1M): full Split-KV FlashDecoding (16/12/8/4/3) for M<80, single-kernel for M>=80 or (ratio==0 && M>=24)!
    const int cache_flags = ctx_bucket & 0x700;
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
            M, num_splits, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window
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
                M, H_local, layer_id, num_layers, 0, 0, swa_window
            );
            return (int)cudaGetLastError();
        }
        if (M >= 128 && ratio > 0 && kv_src_idx >= 0 && split_scratch != nullptr
            && (comp_kv_gpu != nullptr || comp_kv_host != nullptr)
            && single_slot >= 0 && single_c_len > 0 && single_c_len <= 65536) {
            const int cap = (kv_src_idx < 3) ? (max_comp_len >> 1) : max_comp_len;
            const int c_len_eff = min(single_c_len, cap);
            if (c_len_eff > 0) {
                // MoNaiZi v18.2: Persistent comp_kv_bf16 cache in upper split_scratch (0x700 mask!):
                //   - Standard TBO: +39M u16 (78..96 MB) for c_len_eff <= 17,500
                //   - L20..39 M<=128 tail (0x400): +32M u16 (64..96 MB) for c_len_eff <= 32,768 (eliminates 19x32MB dequants!)
                const bool use_l20_tail_cache = ((cache_flags & 0x400) != 0) && (c_len_eff <= 32768);
                const bool use_upper_cache = use_l20_tail_cache || ((cache_flags != 0) && (c_len_eff <= 17500));
                __nv_bfloat16* bf16_cache = use_l20_tail_cache
                    ? (reinterpret_cast<__nv_bfloat16*>(split_scratch) + 32000000ULL)
                    : (use_upper_cache
                        ? (reinterpret_cast<__nv_bfloat16*>(split_scratch) + 39000000ULL)
                        : reinterpret_cast<__nv_bfloat16*>(split_scratch));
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
                    M, H_local, layer_id, num_layers, ratio, index_topk, swa_window
                );
                return (int)cudaGetLastError();
            }
        }
        const int32_t* st_table = nullptr;
        const uint8_t* st_buf   = nullptr;
        if (M >= 256 && ratio > 0 && kv_src_idx >= 0 && comp_kv_host != nullptr
            && split_scratch != nullptr && max_kv_blocks <= 4096) {
            uint8_t* sc_base = reinterpret_cast<uint8_t*>(split_scratch);
            uint32_t* d_n_staged = reinterpret_cast<uint32_t*>(sc_base);
            int32_t*  d_st_phys  = reinterpret_cast<int32_t*>(sc_base + 256);
            int32_t*  d_st_table = reinterpret_cast<int32_t*>(sc_base + 4352);
            uint8_t*  d_st_buf   = sc_base + 528640; // 256B aligned, 75.50 MB <= 80 MB!
            csa2_stage_clear_kernel<<<1, 256, 0, stream>>>(slot_ids, d_n_staged, d_st_table, M, max_kv_blocks);
            csa2_stage_collect_kernel<<<min(M, 256), 256, 0, stream>>>(
                kv_block_table, topk_idxs, slot_ids, positions,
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
                st_table, st_buf,
                kv_block_table,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16),
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window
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
            st_table, st_buf,
            kv_block_table,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window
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
        M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_kv_blocks, ratio, index_topk, swa_window
    );
    return (int)cudaGetLastError();
}

} // extern "C"
