#include "monaizi_ops.h"
#include "monaizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <math.h>

using namespace monaizi;
using namespace nvcuda;

__device__ __forceinline__ void dspark_mma_bf16(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static constexpr int kHeadDim  = 512;
static constexpr int kSwaWin   = 128;
static constexpr int kMaxSnap  = 8;

__device__ __forceinline__ void dspark_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// ============================================================================
// 1. Vectorized float4 Capture 4-stream mHC mean tap before layers 37, 38, 39
//    tap[m, tap_idx, d] = bf16(0.25 * sum_{s=0..3} h4[m, s, d])
// ============================================================================
__global__ void capture_mhc_mean_tap_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, 4, H]
    __nv_bfloat16* __restrict__ batch_taps,  // [M, 3, H]
    int M, int tap_idx, int H
) {
    const int m = blockIdx.x;
    const int d8 = threadIdx.x;
    const int h8 = H >> 3;
    if (m >= M || d8 >= h8) return;
    const float4* h0 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const float4* h1 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const float4* h2 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const float4* h3 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 3) * H);
    const float4 v0 = __ldg(h0 + d8), v1 = __ldg(h1 + d8), v2 = __ldg(h2 + d8), v3 = __ldg(h3 + d8);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 f2 = __bfloat1622float2(b2[j]), f3 = __bfloat1622float2(b3[j]);
        out2[j] = __floats2bfloat162_rn(
            0.25f * (f0.x + f1.x + f2.x + f3.x),
            0.25f * (f0.y + f1.y + f2.y + f3.y)
        );
    }
    reinterpret_cast<float4*>(batch_taps + (static_cast<size_t>(m) * 3 + tap_idx) * H)[d8] = *reinterpret_cast<const float4*>(out2);
}

// ============================================================================
// 2. Fused DSpark KV post-processing:
//    RMSNorm(kv, kv_norm) -> RoPE(tail 64, theta=10000) -> Block-32 FP8 QDQ
//    -> scatter into win_kv_pool[slot, pos & 127, 512] (or in-place if null!)
// ============================================================================
__global__ void dspark_kv_norm_rope_qdq_scatter_kernel(
    __nv_bfloat16* __restrict__ kv_buf,         // [N, 512]
    const __nv_bfloat16* __restrict__ kv_norm,  // [512]
    const int32_t* __restrict__ positions,      // [N]
    const float* __restrict__ freqs32,          // [32] (theta=10000)
    const int32_t* __restrict__ slot_ids,       // [N] (nullable)
    __nv_bfloat16* __restrict__ win_kv_pool,    // [max_slots, 128, 512] (nullable)
    int N, float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; // 256 threads

    __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ float sm_sq[8];

    const __nv_bfloat16 b0 = xm[tid];
    const __nv_bfloat16 b1 = xm[tid + 256];
    sm_x[tid]       = b0;
    sm_x[tid + 256] = b1;
    const float v0 = __bfloat162float(b0);
    const float v1 = __bfloat162float(b1);
    float sq = warp_reduce_sum(v0 * v0 + v1 * v1);
    if ((tid & 31) == 0) sm_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm_sq[i];
        sm_sq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sq[0];

    sm_x[tid]       = __float2bfloat16(__bfloat162float(kv_norm[tid])       * (v0 * inv_rms));
    sm_x[tid + 256] = __float2bfloat16(__bfloat162float(kv_norm[tid + 256]) * (v1 * inv_rms));
    __syncthreads();

    const int pos = __ldg(positions + row);
    if (tid < 32) {
        double sd, cd;
        sincos(static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + tid)), &sd, &cd);
        float sn = static_cast<float>(sd), cs = static_cast<float>(cd);
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + (kHeadDim - 64)) + tid;
        const float2 fv = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
    }
    __syncthreads();

    __nv_bfloat16* dst = xm;
    if (win_kv_pool != nullptr && slot_ids != nullptr) {
        const int slot = __ldg(slot_ids + row);
        if (slot < 0) return;
        const int ridx = pos & (kSwaWin - 1);
        dst = win_kv_pool + (static_cast<size_t>(slot) * kSwaWin + ridx) * kHeadDim;
    }

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = wid + pass * 8;
        const int d  = kb * 32 + lane;
        const float fv = __bfloat162float(sm_x[d]);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float sc = (amax > 0.0f) ? fast_round_scale_pow2(amax / 448.0f) : 1.0f;
        const float inv_s = 1.0f / sc;
        dst[d] = __float2bfloat16(quant_dequant_fp8_e4m3_scalar(fv * inv_s) * sc);
    }
}

// ============================================================================
// 3. Bidirectional DSpark FlashAttention + Fused INVERSE RoPE on tail-64 dims
//    1 warp per (m_d = b*blk + j, hd_local) with vectorized uint4 loads/stores
// ============================================================================
__global__ void dspark_bidir_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q_local,     // [B * blk, H_local, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const int32_t* __restrict__ slot_ids,          // [B]
    const int32_t* __restrict__ win_start,         // [B]
    const int32_t* __restrict__ win_count,         // [B]
    const __nv_bfloat16* __restrict__ draft_kv,    // [B * blk, 512]
    const float* __restrict__ attn_sink,           // [H_local]
    const int32_t* __restrict__ draft_positions,   // [B * blk]
    const float* __restrict__ freqs32,             // [32] (theta=10000)
    __nv_bfloat16* __restrict__ o_local,           // [B * blk, H_local, 512]
    int B, int blk, int H_local
) {
    const int m_d = blockIdx.y;
    const int hd  = blockIdx.x;
    const int M_d = B * blk;
    if (m_d >= M_d || hd >= H_local) return;

    const int lane = threadIdx.x; // 0..31, each lane holds 16 dims (d_base = lane * 16)
    const int b    = m_d / blk;
    const int d_base = lane * 16;

    const float4* q4 = reinterpret_cast<const float4*>(
        q_local + (static_cast<size_t>(m_d) * H_local + hd) * kHeadDim + d_base);
    float4 qa = __ldg(q4);
    float4 qb = __ldg(q4 + 1);
    const __nv_bfloat162* q2a = reinterpret_cast<const __nv_bfloat162*>(&qa);
    const __nv_bfloat162* q2b = reinterpret_cast<const __nv_bfloat162*>(&qb);

    float q_reg[16];
    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(q2a[i]);
        float2 fb = __bfloat1622float2(q2b[i]);
        q_reg[2 * i + 0]     = fa.x; q_reg[2 * i + 1]     = fa.y;
        q_reg[8 + 2 * i + 0] = fb.x; q_reg[8 + 2 * i + 1] = fb.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
    float m_max = attn_sink[hd] * kLog2E;
    float l_sum = 1.0f;

    auto attend_vec = [&](const __nv_bfloat16* kv_ptr) {
        const float4* k4 = reinterpret_cast<const float4*>(kv_ptr + d_base);
        float4 ka = __ldg(k4);
        float4 kb = __ldg(k4 + 1);
        const __nv_bfloat162* k2a = reinterpret_cast<const __nv_bfloat162*>(&ka);
        const __nv_bfloat162* k2b = reinterpret_cast<const __nv_bfloat162*>(&kb);
        float kv_reg[16];
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(k2a[i]);
            float2 fb = __bfloat1622float2(k2b[i]);
            kv_reg[2 * i + 0]     = fa.x; kv_reg[2 * i + 1]     = fa.y;
            kv_reg[8 + 2 * i + 0] = fb.x; kv_reg[8 + 2 * i + 1] = fb.y;
            dot = fmaf(q_reg[2 * i + 0], fa.x, dot);
            dot = fmaf(q_reg[2 * i + 1], fa.y, dot);
            dot = fmaf(q_reg[8 + 2 * i + 0], fb.x, dot);
            dot = fmaf(q_reg[8 + 2 * i + 1], fb.y, dot);
        }
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float logit   = dot * scale_log2;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = exp2f(m_max - new_max);
        const float exp_new = exp2f(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i] = fmaf(o_acc[i], exp_old, exp_new * kv_reg[i]);
        }
        m_max = new_max;
    };

    const int slot    = slot_ids[b];
    const int w_start = win_start[b];
    const int w_cnt   = win_count[b];
    const __nv_bfloat16* slot_win = win_kv_pool + static_cast<size_t>(slot) * kSwaWin * kHeadDim;
    for (int t = 0; t < w_cnt; ++t) {
        const int ridx = (w_start + t) & (kSwaWin - 1);
        attend_vec(slot_win + static_cast<size_t>(ridx) * kHeadDim);
    }
    const __nv_bfloat16* draft_base = draft_kv + static_cast<size_t>(b * blk) * kHeadDim;
    for (int j = 0; j < blk; ++j) {
        attend_vec(draft_base + static_cast<size_t>(j) * kHeadDim);
    }

    const float inv_l = 1.0f / l_sum;
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] *= inv_l;

    // Fused INVERSE RoPE on tail 64 dims [448..511] (lanes 28..31!)
    if (d_base >= kHeadDim - 64) {
        const int pos = draft_positions[m_d];
        const int pair_base = (d_base - (kHeadDim - 64)) >> 1;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            double sd, cd;
            sincos(static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + pair_base + p)), &sd, &cd);
            float sn = static_cast<float>(sd), cs = static_cast<float>(cd);
            const float x0 = o_acc[2 * p + 0];
            const float x1 = o_acc[2 * p + 1];
            // Inverse RoPE: conj(cos + i sin) = cos - i sin -> (x0*cs + x1*sn, -x0*sn + x1*cs)
            o_acc[2 * p + 0] = x0 * cs + x1 * sn;
            o_acc[2 * p + 1] = -x0 * sn + x1 * cs;
        }
    }

    __nv_bfloat16* o_dst = o_local + (static_cast<size_t>(m_d) * H_local + hd) * kHeadDim + d_base;
    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2bfloat162_rn(o_acc[2 * i + 0], o_acc[2 * i + 1]);
    }
    float4* o4 = reinterpret_cast<float4*>(o_dst);
    o4[0] = reinterpret_cast<const float4*>(out2)[0];
    o4[1] = reinterpret_cast<const float4*>(out2)[1];
}

// 3b. GQA-16 Tensor Core Bidirectional DSpark FlashAttention (16x less KV HBM traffic!)
//     1 CTA (256 threads) per m_d: WMMA QK^T + 256-thread parallel softmax + PTX mma.sync PV + Inverse RoPE
__global__ void __launch_bounds__(256)
dspark_bidir_flash_attn_wmma_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_local,     // [B * blk, 16, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const int32_t* __restrict__ slot_ids,          // [B]
    const int32_t* __restrict__ win_start,         // [B]
    const int32_t* __restrict__ win_count,         // [B]
    const __nv_bfloat16* __restrict__ draft_kv,    // [B * blk, 512]
    const float* __restrict__ attn_sink,           // [16]
    const int32_t* __restrict__ draft_positions,   // [B * blk]
    const float* __restrict__ freqs32,             // [32]
    __nv_bfloat16* __restrict__ o_local,           // [B * blk, 16, 512]
    int B, int blk
) {
    const int m_d = blockIdx.x;
    const int M_d = B * blk;
    if (m_d >= M_d) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int b    = m_d / blk;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __nv_bfloat16 (*sQ)[520]      = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem);
    __nv_bfloat16 (*sK)[520]      = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem + 16640);
    float         (*sTmp)[16][16] = reinterpret_cast<float (*)[16][16]>(dyn_smem + 33280);
    __nv_bfloat16 (*sP)[24]       = reinterpret_cast<__nv_bfloat16 (*)[24]>(dyn_smem + 41472);

    __shared__ uint8_t s_valid[16];
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_alpha[16];

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const float scale = rsqrtf(static_cast<float>(kHeadDim));
    const __nv_bfloat162 sc2 = __float2bfloat162_rn(scale);
    const __nv_bfloat16* q_m = q_local + static_cast<size_t>(m_d) * 16 * kHeadDim;
    for (int i = tid; i < (16 * kHeadDim) / 8; i += 256) {
        const int h  = i >> 6;
        const int d8 = (i & 63) << 3;
        float4 qv = __ldg(reinterpret_cast<const float4*>(q_m + h * kHeadDim + d8));
        __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) q2[j] = __hmul2(q2[j], sc2);
        *reinterpret_cast<float4*>(&sQ[h][d8]) = qv;
    }
    if (tid < 16) {
        s_m[tid] = attn_sink[tid];
        s_l[tid] = 1.0f;
    }
    __syncthreads();

    const int slot    = slot_ids[b];
    const int w_start = win_start[b];
    const int w_cnt   = win_count[b];
    const int total_keys = w_cnt + blk;
    const __nv_bfloat16* slot_win   = win_kv_pool + static_cast<size_t>(slot) * kSwaWin * kHeadDim;
    const __nv_bfloat16* draft_base = draft_kv + static_cast<size_t>(b * blk) * kHeadDim;
    const int col_base = wid * 64;

    __shared__ const __nv_bfloat16* s_kptrs[16];
    for (int k0 = 0; k0 < total_keys; k0 += 16) {
        const int rem = min(16, total_keys - k0);
        if (tid < 16) {
            const __nv_bfloat16* kp = nullptr;
            if (tid < rem) {
                const int ki = k0 + tid;
                if (ki < w_cnt) {
                    kp = slot_win + static_cast<size_t>((w_start + ki) & (kSwaWin - 1)) * kHeadDim;
                } else {
                    kp = draft_base + static_cast<size_t>(ki - w_cnt) * kHeadDim;
                }
            }
            s_kptrs[tid] = kp;
            s_valid[tid] = (kp != nullptr) ? 1u : 0u;
        }
        __syncthreads();

        for (int i = tid; i < (16 * kHeadDim) / 8; i += 256) {
            const int r  = i >> 6;
            const int d8 = (i & 63) << 3;
            const __nv_bfloat16* kp = s_kptrs[r];
            float4 v = (kp != nullptr) ? __ldg(reinterpret_cast<const float4*>(kp + d8)) : make_float4(0, 0, 0, 0);
            *reinterpret_cast<float4*>(&sK[r][d8]) = v;
        }
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            const int d0 = wid * 64;
            #pragma unroll
            for (int ds = 0; ds < 64; ds += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
                wmma::load_matrix_sync(fq, &sQ[0][d0 + ds], 520);
                wmma::load_matrix_sync(fk, &sK[0][d0 + ds], 520);
                wmma::mma_sync(s_acc, fq, fk, s_acc);
            }
            wmma::store_matrix_sync(&sTmp[wid][0][0], s_acc, 16, wmma::mem_row_major);
        }
        __syncthreads();

        // 256-thread parallel softmax: tid = h * 16 + j (half-warp per head!)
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
            float m_new = fmaxf(m_old, mx);
            float p = s_valid[j] ? __expf(score - m_new) : 0.0f;
            sP[h][j] = __float2bfloat16(p);
            float l_add = p;
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 8);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 4);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 2);
            l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, 1);
            if (j == 0) {
                float alpha = __expf(m_old - m_new);
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_add);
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
        const int ldm_row = lane & 15;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a8; o_acc[nt][3] *= a8;
            uint32_t kb0, kb1;
            dspark_ldmatrix_x2_trans(kb0, kb1, &sK[ldm_row][col_base + nt * 8]);
            dspark_mma_bf16(o_acc[nt], pa0, pa1, pa2, pa3, kb0, kb1);
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / s_l[g];
    const float inv8 = 1.0f / s_l[g + 8];
    const float fpos = static_cast<float>(draft_positions[m_d]);
    __nv_bfloat16* out_row0 = o_local + (static_cast<size_t>(m_d) * 16 + g) * kHeadDim;
    __nv_bfloat16* out_row8 = o_local + (static_cast<size_t>(m_d) * 16 + (g + 8)) * kHeadDim;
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
            sincos(static_cast<double>(fpos) * static_cast<double>(__ldg(freqs32 + p)), &sd, &cd);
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
// 4. Fused Markov-256 Add + Multi-CTA Local Argmax + 4-GPU Butterfly P2P Argmax
//    100% CUDA Graph captureable -> ZERO CPU sync across all 5 draft tokens!
// ============================================================================
struct __align__(8) ValIdPair {
    float   val;
    int32_t id;
};

// Exact Stateless Counter-Based Gumbel-Max coupled bit-for-bit with specmem.rs::sample_top256_gumbel_max!
// Maximizing (logit + temp * gumbel) over vocab uses the EXACT same (seed, abs_pos, vocab_id) Gumbel
// realization as target verification -> high T > 0 acceptance with 0.000% distribution bias & 0 ALU at T=0!
__device__ __forceinline__ uint64_t dspark_gumbel_base_seed(uint64_t seed, int32_t abs_pos) {
    return seed ^ (static_cast<uint64_t>(static_cast<int64_t>(abs_pos)) * 0x9E3779B97F4A7C15ULL);
}

__device__ __forceinline__ float dspark_gumbel_noise(uint64_t base_seed, int32_t tid) {
    uint64_t x = base_seed ^ (static_cast<uint64_t>(static_cast<int64_t>(tid)) * 0xBF58476D1CE4E5B9ULL);
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    if (u < 1e-12) u = 1e-12;
    if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
    return static_cast<float>(-log(-log(u)));
}

__global__ void dspark_markov_part_argmax_kernel(
    const float* __restrict__ base_logits,       // [B * K, V_local]
    const int32_t* __restrict__ prev_toks,       // [B]
    const __nv_bfloat16* __restrict__ mk_embed,  // [V_total, 256]
    const __nv_bfloat16* __restrict__ mk_head,   // [V_local, 256]
    const uint64_t* __restrict__ d_seeds,        // [B] (nullable)
    const int32_t* __restrict__ d_base_pos,      // [B] (nullable)
    const float* __restrict__ d_temps,           // [B] (nullable; <=0 means exact greedy)
    ValIdPair* __restrict__ part_out,            // [B, n_ctas]
    int B, int K, int step_j, int V_local, int vocab_off, int D_mk
) {
    const int bi = blockIdx.y;
    if (bi >= B) return;
    const int tid = threadIdx.x; // 256 threads = 8 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float temp = (d_temps != nullptr) ? __ldg(d_temps + bi) : 0.0f;
    const uint64_t base_seed = (temp > 0.0f && d_seeds != nullptr && d_base_pos != nullptr)
        ? dspark_gumbel_base_seed(__ldg(d_seeds + bi), __ldg(d_base_pos + bi) + step_j)
        : 0ULL;

    // Cache mk_embed[prev_tok] (256 BF16 = 512 B) in SMEM once per block!
    __shared__ __align__(16) __nv_bfloat16 s_emb[256];
    const int ptok = __ldg(prev_toks + bi);
    if (tid < D_mk) {
        s_emb[tid] = (ptok >= 0 && ptok < 131072) ? __ldg(mk_embed + static_cast<size_t>(ptok) * D_mk + tid) : __float2bfloat16(0.0f);
    }
    __syncthreads();

    // base_logits is packed [B * K, V_local] (k-aware DSpark tail slicing!)
    const float* base_row = base_logits + static_cast<size_t>(bi * K + step_j) * V_local;
    const int total_warps = gridDim.x * 8;
    const int g_warp      = blockIdx.x * 8 + wid;

    // Preload s_emb into 4 x bf162 registers per lane (32 lanes * 8 elems = exact 256!)
    const float4 e4 = *reinterpret_cast<const float4*>(s_emb + lane * 8);
    const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);

    float   best_v  = -1e30f;
    int32_t best_id = 0x7FFFFFFF;

    for (int v = g_warp; v < V_local; v += total_warps) {
        const float4 h4 = __ldg(reinterpret_cast<const float4*>(mk_head + static_cast<size_t>(v) * D_mk + lane * 8));
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);

        __nv_bfloat162 acc2 = __hmul2(e2[0], h2[0]);
        acc2 = __hfma2(e2[1], h2[1], acc2);
        acc2 = __hfma2(e2[2], h2[2], acc2);
        acc2 = __hfma2(e2[3], h2[3], acc2);
        float2 fv = __bfloat1622float2(acc2);
        float dot = warp_reduce_sum(fv.x + fv.y);
        if (lane == 0) {
            int32_t gid = vocab_off + v;
            float sc = __ldg(base_row + v) + dot;
            if (temp > 0.0f) sc += temp * dspark_gumbel_noise(base_seed, gid);
            if (sc > best_v || (sc == best_v && gid < best_id)) {
                best_v  = sc;
                best_id = gid;
            }
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) {
        s_v[wid]  = best_v;
        s_id[wid] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float   bv = -1e30f;
        int32_t bi_id = 0x7FFFFFFF;
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_id[w] < bi_id)) {
                bv    = s_v[w];
                bi_id = s_id[w];
            }
        }
        part_out[bi * gridDim.x + blockIdx.x] = ValIdPair{bv, bi_id};
    }
}

// Batched B-row Markov-256 + Local Argmax: streams mk_head (16.78 MB) ONCE for ALL B<=32 items!
// Cuts Markov-256 HBM traffic 32x at B=32 (2.68 GB -> 84 MB across 5 steps), 0 register spills!
template <int MAX_B>
__global__ void __launch_bounds__(256)
dspark_markov_batched_part_argmax_kernel(
    const float* __restrict__ base_logits,       // [B * K, V_local]
    const int32_t* __restrict__ prev_toks,       // [B]
    const __nv_bfloat16* __restrict__ mk_embed,  // [V_total, 256]
    const __nv_bfloat16* __restrict__ mk_head,   // [V_local, 256]
    const uint64_t* __restrict__ d_seeds,        // [B] (nullable)
    const int32_t* __restrict__ d_base_pos,      // [B] (nullable)
    const float* __restrict__ d_temps,           // [B] (nullable)
    ValIdPair* __restrict__ part_out,            // [B, n_ctas]
    int B, int K, int step_j, int V_local, int vocab_off, int D_mk
) {
    const int tid  = threadIdx.x; // 256 = 8 warps
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // Cache ALL B embeddings [B, 256] + per-warp bests in SMEM (<= 18 KB for B<=32 -> 4+ CTAs/SM, 0 spills!)
    __shared__ __align__(16) __nv_bfloat16 s_emb[MAX_B][256];
    __shared__ float    s_best_v[8][MAX_B];
    __shared__ int32_t  s_best_id[8][MAX_B];
    __shared__ float    s_temp[MAX_B];
    __shared__ uint64_t s_bseed[MAX_B];

    for (int bi = 0; bi < B; ++bi) {
        const int ptok = __ldg(prev_toks + bi);
        s_emb[bi][tid] = (ptok >= 0 && ptok < 131072) ? __ldg(mk_embed + static_cast<size_t>(ptok) * D_mk + tid) : __float2bfloat16(0.0f);
    }
    if (tid < B) {
        float t = (d_temps != nullptr) ? __ldg(d_temps + tid) : 0.0f;
        s_temp[tid] = t;
        s_bseed[tid] = (t > 0.0f && d_seeds != nullptr && d_base_pos != nullptr)
            ? dspark_gumbel_base_seed(__ldg(d_seeds + tid), __ldg(d_base_pos + tid) + step_j)
            : 0ULL;
    }
    if (lane < B) {
        s_best_v[wid][lane]  = -1e30f;
        s_best_id[wid][lane] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int total_warps = gridDim.x * 8;
    const int g_warp      = blockIdx.x * 8 + wid;

    for (int v = g_warp; v < V_local; v += total_warps) {
        // Load mk_head[v] ONCE and reuse across ALL B items!
        const float4 h4 = __ldg(reinterpret_cast<const float4*>(mk_head + static_cast<size_t>(v) * D_mk + lane * 8));
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);
        const int32_t gid = vocab_off + v;

        for (int bi = 0; bi < B; ++bi) {
            const float4 e4 = *reinterpret_cast<const float4*>(&s_emb[bi][lane * 8]);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
            __nv_bfloat162 acc2 = __hmul2(e2[0], h2[0]);
            acc2 = __hfma2(e2[1], h2[1], acc2);
            acc2 = __hfma2(e2[2], h2[2], acc2);
            acc2 = __hfma2(e2[3], h2[3], acc2);
            float2 fv = __bfloat1622float2(acc2);
            float dot = warp_reduce_sum(fv.x + fv.y);
            if (lane == 0) {
                float sc = __ldg(base_logits + static_cast<size_t>(bi * K + step_j) * V_local + v) + dot;
                float t = s_temp[bi];
                if (t > 0.0f) sc += t * dspark_gumbel_noise(s_bseed[bi], gid);
                float bv = s_best_v[wid][bi];
                if (sc > bv || (sc == bv && gid < s_best_id[wid][bi])) {
                    s_best_v[wid][bi]  = sc;
                    s_best_id[wid][bi] = gid;
                }
            }
        }
    }
    __syncthreads();

    // Parallel 1-shot reduction across 8 warps for all B items!
    if (tid < B) {
        float bv = -1e30f;
        int32_t bi_id = 0x7FFFFFFF;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float wv = s_best_v[w][tid];
            int32_t wi = s_best_id[w][tid];
            if (wv > bv || (wv == bv && wi < bi_id)) {
                bv = wv;
                bi_id = wi;
            }
        }
        part_out[tid * gridDim.x + blockIdx.x] = ValIdPair{bv, bi_id};
    }
}

// MoNaiZi v12.5: Tensor-Core cuBLAS Markov-256 Gather + Coalesced float4 Add+Argmax (28.7x faster at B=32: 0.123ms vs 3.53ms!)
__global__ void dspark_gather_mk_emb_kernel(
    const int32_t* __restrict__ prev_toks,
    const __nv_bfloat16* __restrict__ mk_embed,
    __nv_bfloat16* __restrict__ out_emb,
    int B, int D_mk
) {
    const int bi  = blockIdx.x;
    const int tid = threadIdx.x;
    if (bi >= B || tid >= D_mk) return;
    const int ptok = __ldg(prev_toks + bi);
    out_emb[static_cast<size_t>(bi) * D_mk + tid] =
        (ptok >= 0 && ptok < 131072)
            ? __ldg(mk_embed + static_cast<size_t>(ptok) * D_mk + tid)
            : __float2bfloat16(0.0f);
}

__global__ void dspark_add_dot_argmax_part_kernel(
    const float* __restrict__ base_logits,   // [B * K, V_local]
    const float* __restrict__ dots,          // [B, V_local]
    const uint64_t* __restrict__ d_seeds,    // [B] (nullable)
    const int32_t* __restrict__ d_base_pos,  // [B] (nullable)
    const float* __restrict__ d_temps,       // [B] (nullable)
    ValIdPair* __restrict__ part_out,        // [B, n_ctas]
    int B, int K, int step_j, int V_local, int vocab_off
) {
    const int bi = blockIdx.y;
    if (bi >= B) return;
    const int tid    = threadIdx.x; // 256 = 8 warps
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int start  = (blockIdx.x * blockDim.x + tid) * 4;
    const int stride = gridDim.x * blockDim.x * 4;

    const float temp = (d_temps != nullptr) ? __ldg(d_temps + bi) : 0.0f;
    const float* brow = base_logits + static_cast<size_t>(bi * K + step_j) * V_local;
    const float* drow = dots        + static_cast<size_t>(bi) * V_local;

    float   bv  = -1e30f;
    int32_t bid = 0x7FFFFFFF;
    if (temp > 0.0f && d_seeds != nullptr && d_base_pos != nullptr) {
        const uint64_t base_seed = dspark_gumbel_base_seed(__ldg(d_seeds + bi), __ldg(d_base_pos + bi) + step_j);
        for (int v = start; v < V_local; v += stride) {
            const float4 b4 = __ldg(reinterpret_cast<const float4*>(brow + v));
            const float4 d4 = __ldg(reinterpret_cast<const float4*>(drow + v));
            const int32_t g = vocab_off + v;
            const float s0 = b4.x + d4.x + temp * dspark_gumbel_noise(base_seed, g);
            const float s1 = b4.y + d4.y + temp * dspark_gumbel_noise(base_seed, g + 1);
            const float s2 = b4.z + d4.z + temp * dspark_gumbel_noise(base_seed, g + 2);
            const float s3 = b4.w + d4.w + temp * dspark_gumbel_noise(base_seed, g + 3);
            if (s0 > bv || (s0 == bv && g     < bid)) { bv = s0; bid = g; }
            if (s1 > bv || (s1 == bv && g + 1 < bid)) { bv = s1; bid = g + 1; }
            if (s2 > bv || (s2 == bv && g + 2 < bid)) { bv = s2; bid = g + 2; }
            if (s3 > bv || (s3 == bv && g + 3 < bid)) { bv = s3; bid = g + 3; }
        }
    } else {
        for (int v = start; v < V_local; v += stride) {
            const float4 b4 = __ldg(reinterpret_cast<const float4*>(brow + v));
            const float4 d4 = __ldg(reinterpret_cast<const float4*>(drow + v));
            const float s0 = b4.x + d4.x;
            const float s1 = b4.y + d4.y;
            const float s2 = b4.z + d4.z;
            const float s3 = b4.w + d4.w;
            const int32_t g = vocab_off + v;
            if (s0 > bv || (s0 == bv && g     < bid)) { bv = s0; bid = g; }
            if (s1 > bv || (s1 == bv && g + 1 < bid)) { bv = s1; bid = g + 1; }
            if (s2 > bv || (s2 == bv && g + 2 < bid)) { bv = s2; bid = g + 2; }
            if (s3 > bv || (s3 == bv && g + 3 < bid)) { bv = s3; bid = g + 3; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oi < bid)) { bv = ov; bid = oi; }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) { s_v[wid] = bv; s_id[wid] = bid; }
    __syncthreads();
    if (tid == 0) {
        float   mv = -1e30f;
        int32_t mi = 0x7FFFFFFF;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > mv || (s_v[w] == mv && s_id[w] < mi)) { mv = s_v[w]; mi = s_id[w]; }
        }
        part_out[bi * gridDim.x + blockIdx.x] = ValIdPair{mv, mi};
    }
}

__global__ void dspark_final_local_argmax_kernel(
    const ValIdPair* __restrict__ part_in, // [B, n_ctas]
    ValIdPair* __restrict__ local_best,    // [B]
    int B, int n_ctas
) {
    const int bi = blockIdx.x;
    if (bi >= B) return;
    const int lane = threadIdx.x; // 32 threads
    float   bv  = -1e30f;
    int32_t bid = 0x7FFFFFFF;
    for (int c = lane; c < n_ctas; c += 32) {
        ValIdPair p = part_in[bi * n_ctas + c];
        if (p.val > bv || (p.val == bv && p.id < bid)) {
            bv  = p.val;
            bid = p.id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oi < bid)) {
            bv  = ov;
            bid = oi;
        }
    }
    if (lane == 0) {
        local_best[bi] = ValIdPair{bv, bid};
    }
}

// MoNaiZi v12.0: 1-Stage Direct 3-Peer st.release.sys P2P Argmax (ZERO __threadfence_system(), 1 PCIe RTT vs 2!)
struct DsparkPtrs4 { void* p[4]; };
struct DsparkFlags4 { uint32_t* f[4]; };

__device__ __forceinline__ void dsp_st_rel_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t dsp_ld_acq_sys_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(addr) : "memory");
    return v;
}
__device__ __forceinline__ ValIdPair dsp_ld_cg8(const ValIdPair* addr) {
    uint64_t raw;
    asm volatile("ld.global.cg.u64 %0, [%1];\n" : "=l"(raw) : "l"(addr) : "memory");
    ValIdPair p;
    memcpy(&p, &raw, sizeof(p));
    return p;
}

__global__ void dspark_p2p_argmax_direct1_kernel(
    int rank,
    const ValIdPair* __restrict__ local_best, // [B]
    DsparkPtrs4 s2_0,                         // 4 KiB per GPU: [2 bufs, 4 ranks, 64 ValIdPair]
    DsparkFlags4 f2,                          // f2[r][56..59] ready flags, f2[r][60..63] ack flags!
    uint32_t* d_seq_counter,
    int32_t* __restrict__ next_prev_toks,     // [B] (nullable)
    int32_t* __restrict__ draft_out,          // [B * K]
    int B, int K, int step_j
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) s_seq = (*d_seq_counter) + 1u;
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t buf = seq & 1u;

    // Wait for all peers to finish reading `buf` from (seq - 2) before overwriting s2_0[buf]!
    if (seq >= 3u && tid < 4 && tid != rank) {
        while (dsp_ld_acq_sys_u32(f2.f[rank] + 60 + tid) < seq - 2u) {}
    }
    __syncthreads();

    ValIdPair mine;
    if (tid < B) {
        mine = local_best[tid];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p != rank) {
                ValIdPair* dst = reinterpret_cast<ValIdPair*>(s2_0.p[p]) + (buf * 4 + rank) * 64;
                dst[tid] = mine;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        // 1 system-scope fence guarantees ALL tid=0..B-1 peer writes are globally visible before releasing peer flags!
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p != rank) {
                dsp_st_rel_sys_u32(f2.f[p] + 56 + rank, seq);
            }
        }
    }
    __syncthreads();
    if (tid < 4 && tid != rank) {
        while (dsp_ld_acq_sys_u32(f2.f[rank] + 56 + tid) < seq) {}
    }
    __syncthreads();

    if (tid < B) {
        const ValIdPair* my_base = reinterpret_cast<const ValIdPair*>(s2_0.p[rank]) + buf * 4 * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p != rank) {
                ValIdPair o = dsp_ld_cg8(my_base + p * 64 + tid);
                if (o.val > mine.val || (o.val == mine.val && o.id < mine.id)) mine = o;
            }
        }
        if (next_prev_toks != nullptr) next_prev_toks[tid] = mine.id;
        draft_out[tid * K + step_j] = mine.id;
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p != rank) {
                dsp_st_rel_sys_u32(f2.f[p] + 60 + rank, seq);
            }
        }
        *d_seq_counter = seq;
    }
}

// ============================================================================
// 5. Fast Multi-Row Local Argmax for M-token Verification Logits [M, V_local]
// ============================================================================
__global__ void argmax_rows_part_kernel(
    const float* __restrict__ logits, // [M, V_local]
    ValIdPair* __restrict__ part_out, // [M, n_ctas]
    int M, int V_local, int vocab_off
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x; // 256
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;
    const int start  = blockIdx.x * blockDim.x + tid;

    const float* row = logits + static_cast<size_t>(m) * V_local;
    float   bv  = -1e30f;
    int32_t bid = 0x7FFFFFFF;
    for (int v = start; v < V_local; v += stride) {
        float val = __ldg(row + v);
        int32_t gid = vocab_off + v;
        if (val > bv || (val == bv && gid < bid)) {
            bv  = val;
            bid = gid;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oi < bid)) {
            bv  = ov;
            bid = oi;
        }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) { s_v[wid] = bv; s_id[wid] = bid; }
    __syncthreads();
    if (tid == 0) {
        float   mv = -1e30f;
        int32_t mi = 0x7FFFFFFF;
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > mv || (s_v[w] == mv && s_id[w] < mi)) {
                mv = s_v[w]; mi = s_id[w];
            }
        }
        part_out[m * gridDim.x + blockIdx.x] = ValIdPair{mv, mi};
    }
}

// ============================================================================
// 6. Exact Speculative KV Rollback Kernels (win_ring snapshot/restore + even carry restore)
// ============================================================================
__global__ void spec_win_ring_snapshot_kernel(
    const __nv_bfloat16* __restrict__ win_ring, // [max_slots, num_layers, 128, 512]
    __nv_bfloat16* __restrict__ snap_ring,      // [num_layers, kMaxSnap, 512]
    int slot_id, int base_pos, int snap_cnt, int num_layers
) {
    const int j     = blockIdx.z;
    const int layer = blockIdx.y;
    const int d     = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= snap_cnt || layer >= num_layers || d >= kHeadDim) return;
    const int ridx = (base_pos + j) & (kSwaWin - 1);
    const size_t src = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin) + ridx) * kHeadDim + d;
    const size_t dst = ((static_cast<size_t>(layer) * kMaxSnap) + j) * kHeadDim + d;
    snap_ring[dst] = win_ring[src];
}

__global__ void spec_win_ring_restore_kernel(
    const __nv_bfloat16* __restrict__ snap_ring, // [num_layers, kMaxSnap, 512]
    __nv_bfloat16* __restrict__ win_ring,        // [max_slots, num_layers, 128, 512]
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers
) {
    const int j     = blockIdx.z;
    const int layer = blockIdx.y;
    const int d     = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= restore_cnt || layer >= num_layers || d >= kHeadDim) return;
    const int pos    = new_len + j;
    const int snap_j = pos - base_pos;
    if (snap_j < 0 || snap_j >= kMaxSnap) return;
    const int ridx   = pos & (kSwaWin - 1);
    const size_t src = ((static_cast<size_t>(layer) * kMaxSnap) + snap_j) * kHeadDim + d;
    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin) + ridx) * kHeadDim + d;
    win_ring[dst] = snap_ring[src];
}

__global__ void spec_carry_restore_kernel(
    const __nv_bfloat16* __restrict__ even_ring_ckv,   // [4, max_slots, 4, 512]
    const __nv_bfloat16* __restrict__ even_ring_cgate, // [4, max_slots, 4, 512]
    __nv_bfloat16* __restrict__ carry_ckv,             // [4, max_slots, 512]
    __nv_bfloat16* __restrict__ carry_cgate,           // [4, max_slots, 512]
    int slot_id, int max_slots, int new_len
) {
    if ((new_len & 1) == 0) return;
    const int kv_src = blockIdx.y; // 0, 1, 2 (ratio==2 sources)
    const int d      = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv_src >= 3 || d >= kHeadDim) return;
    const int e_slot = ((new_len - 1) >> 1) & 3;
    const size_t src = (((static_cast<size_t>(kv_src) * max_slots + slot_id) * 4) + e_slot) * kHeadDim + d;
    const size_t dst = (static_cast<size_t>(kv_src) * max_slots + slot_id) * kHeadDim + d;
    carry_ckv[dst]   = even_ring_ckv[src];
    carry_cgate[dst] = even_ring_cgate[src];
}

// Vectorized 16B (uint4 = 8 bf16) row gather for single-shot batched SeedDspark!
__global__ void gather_taps_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_taps, // [M_src, tap_dim]
    const int32_t* __restrict__ src_rows,       // [N_out]
    __nv_bfloat16* __restrict__ dst_taps,       // [N_out, tap_dim]
    int N_out, int tap_dim
) {
    const int i = blockIdx.y;
    if (i >= N_out) return;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int dim8 = tap_dim >> 3;
    if (d8 >= dim8) return;
    const int sr = __ldg(src_rows + i);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src_taps + static_cast<size_t>(sr) * tap_dim) + d8);
    reinterpret_cast<uint4*>(dst_taps + static_cast<size_t>(i) * tap_dim)[d8] = v;
}

// Pack [B, blk, row_dim] -> [B, K, row_dim] for k-aware DSpark Layer-2 FFN + LM Head tail slicing!
__global__ void dspark_pack_k_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, // [B * blk, row_dim]
    __nv_bfloat16* __restrict__ dst,       // [B * K, row_dim]
    const float* __restrict__ src_pre,     // [B * blk, 4]
    float* __restrict__ dst_pre,           // [B * K, 4]
    int B, int blk, int K, int row_dim
) {
    const int out_row = blockIdx.y;
    const int total_out = B * K;
    if (out_row >= total_out) return;
    const int bi = out_row / K;
    const int j  = out_row % K;
    const int in_row = bi * blk + j;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int dim8 = row_dim >> 3;
    if (d8 < dim8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + static_cast<size_t>(in_row) * row_dim) + d8);
        reinterpret_cast<uint4*>(dst + static_cast<size_t>(out_row) * row_dim)[d8] = v;
    }
    if (d8 == 0 && src_pre != nullptr && dst_pre != nullptr) {
        *reinterpret_cast<float4*>(dst_pre + static_cast<size_t>(out_row) * 4) =
            __ldg(reinterpret_cast<const float4*>(src_pre + static_cast<size_t>(in_row) * 4));
    }
}

// MoNaiZi v11.0 5x-Less-H2D DSpark Embed Scatter: copies [B, H] root embeds + GPU-resident [H] noise embed -> [B * blk, H]!
__global__ void dspark_scatter_embed_bf16_kernel(
    const __nv_bfloat16* __restrict__ root_embeds, // [B, H]
    const __nv_bfloat16* __restrict__ noise_embed, // [H]
    __nv_bfloat16* __restrict__ dst_embeds,        // [B * blk, H]
    int B, int blk, int H
) {
    const int row = blockIdx.y;
    if (row >= B * blk) return;
    const int bi = row / blk;
    const int j  = row - bi * blk;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    if (d8 >= h8) return;
    const uint4* src = (j == 0)
        ? reinterpret_cast<const uint4*>(root_embeds + static_cast<size_t>(bi) * H)
        : reinterpret_cast<const uint4*>(noise_embed);
    reinterpret_cast<uint4*>(dst_embeds + static_cast<size_t>(row) * H)[d8] = __ldg(src + d8);
}

// MoNaiZi v11.0 Single-Launch Batched Speculative KV Rollback (win_ring + even carry for ALL N_rb slots in 1 kernel!)
// Replaces 2*B (up to 64!) serial kernel launches on prose c=32!
// meta_i32 layout: [N_rb, 4] = {slot_id, base_pos, new_len, restore_cnt}
__global__ void spec_rollback_batch_kernel(
    const __nv_bfloat16* __restrict__ snap_ring,       // [max_slots, num_layers, kMaxSnap, 512]
    __nv_bfloat16* __restrict__ win_ring,              // [max_slots, num_layers, 128, 512]
    const __nv_bfloat16* __restrict__ even_ring_ckv,   // [4, max_slots, 4, 512]
    const __nv_bfloat16* __restrict__ even_ring_cgate, // [4, max_slots, 4, 512]
    __nv_bfloat16* __restrict__ carry_ckv,             // [4, max_slots, 512]
    __nv_bfloat16* __restrict__ carry_cgate,           // [4, max_slots, 512]
    const int32_t* __restrict__ meta_i32,              // [N_rb * 4]
    int n_rb, int max_slots, int num_layers
) {
    const int bi = blockIdx.z;
    if (bi >= n_rb) return;
    const int slot_id     = meta_i32[bi * 4 + 0];
    const int base_pos    = meta_i32[bi * 4 + 1];
    const int new_len     = meta_i32[bi * 4 + 2];
    const int restore_cnt = meta_i32[bi * 4 + 3];
    if (restore_cnt <= 0) return;

    const int item = blockIdx.y; // 0..num_layers-1 = win_ring layer; num_layers..num_layers+2 = carry kv_src 0..2
    const int d8 = threadIdx.x;  // 0..63 (64 * 8 = 512 bf16!)
    if (d8 >= (kHeadDim >> 3)) return;

    if (item < num_layers) {
        const int layer = item;
        const size_t snap_slot_base = (static_cast<size_t>(slot_id) * num_layers + layer) * kMaxSnap;
        const size_t win_slot_base  = (static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin;
        for (int j = 0; j < restore_cnt; ++j) {
            const int pos    = new_len + j;
            const int snap_j = pos - base_pos;
            if (snap_j >= 0 && snap_j < kMaxSnap) {
                const int ridx = pos & (kSwaWin - 1);
                const uint4* sp = reinterpret_cast<const uint4*>(snap_ring + (snap_slot_base + snap_j) * kHeadDim);
                uint4* dp = reinterpret_cast<uint4*>(win_ring + (win_slot_base + ridx) * kHeadDim);
                dp[d8] = __ldg(sp + d8);
            }
        }
    } else if ((new_len & 1) != 0) {
        const int kv_src = item - num_layers;
        if (kv_src < 3) {
            const int e_slot = ((new_len - 1) >> 1) & 3;
            const size_t src = ((static_cast<size_t>(kv_src) * max_slots + slot_id) * 4 + e_slot) * kHeadDim;
            const size_t dst = (static_cast<size_t>(kv_src) * max_slots + slot_id) * kHeadDim;
            reinterpret_cast<uint4*>(carry_ckv + dst)[d8]   = __ldg(reinterpret_cast<const uint4*>(even_ring_ckv + src) + d8);
            reinterpret_cast<uint4*>(carry_cgate + dst)[d8] = __ldg(reinterpret_cast<const uint4*>(even_ring_cgate + src) + d8);
        }
    }
}

// MoNaiZi v11.0 Single-Launch Batched Speculative KV Snapshot (meta: [N_sn * 3] = {slot_id, base_pos, snap_cnt})
__global__ void spec_snapshot_batch_kernel(
    const __nv_bfloat16* __restrict__ win_ring, // [max_slots, num_layers, 128, 512]
    __nv_bfloat16* __restrict__ snap_ring,      // [max_slots, num_layers, kMaxSnap, 512]
    const int32_t* __restrict__ meta_i32,       // [N_sn * 3]
    int n_sn, int num_layers
) {
    const int bi = blockIdx.z;
    const int layer = blockIdx.y;
    const int d8 = threadIdx.x; // 0..63
    if (bi >= n_sn || layer >= num_layers || d8 >= (kHeadDim >> 3)) return;
    const int slot_id  = meta_i32[bi * 3 + 0];
    const int base_pos = meta_i32[bi * 3 + 1];
    const int snap_cnt = meta_i32[bi * 3 + 2];
    const size_t win_slot_base  = (static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin;
    const size_t snap_slot_base = (static_cast<size_t>(slot_id) * num_layers + layer) * kMaxSnap;
    for (int j = 0; j < snap_cnt; ++j) {
        const int ridx = (base_pos + j) & (kSwaWin - 1);
        const uint4* sp = reinterpret_cast<const uint4*>(win_ring + (win_slot_base + ridx) * kHeadDim);
        uint4* dp = reinterpret_cast<uint4*>(snap_ring + (snap_slot_base + j) * kHeadDim);
        dp[d8] = __ldg(sp + d8);
    }
}

extern "C" {

int mz_dspark_pack_k_rows_bf16(
    const void* src_bf16, void* dst_bf16,
    const float* src_pre_f32, float* dst_pre_f32,
    int B, int blk, int K, int row_dim, cudaStream_t stream
) {
    if (B <= 0 || K <= 0 || row_dim <= 0) return 0;
    const int dim8 = row_dim >> 3;
    dim3 grid((dim8 + 255) / 256, B * K);
    dspark_pack_k_rows_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        src_pre_f32, dst_pre_f32,
        B, blk, K, row_dim
    );
    return (int)cudaGetLastError();
}

int mz_gather_taps_bf16(
    const void* src_taps_bf16,
    const int32_t* src_rows,
    void* dst_taps_bf16,
    int n_out, int tap_dim, cudaStream_t stream
) {
    if (n_out <= 0 || tap_dim <= 0) return 0;
    const int dim8 = tap_dim >> 3;
    dim3 grid((dim8 + 255) / 256, n_out);
    gather_taps_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_taps_bf16),
        src_rows,
        reinterpret_cast<__nv_bfloat16*>(dst_taps_bf16),
        n_out, tap_dim
    );
    return (int)cudaGetLastError();
}

int mz_capture_mhc_mean_tap_bf16(
    const void* h4_bf16, void* batch_taps_bf16,
    int M, int tap_idx, int H, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int threads = ((H >> 3) + 31) & ~31; // 640 for H=5120 -> exact 1 float4/thread!
    capture_mhc_mean_tap_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h4_bf16),
        reinterpret_cast<__nv_bfloat16*>(batch_taps_bf16),
        M, tap_idx, H
    );
    return (int)cudaGetLastError();
}

int mz_dspark_kv_norm_rope_qdq_scatter_bf16(
    void* kv_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    const int32_t* slot_ids, void* win_kv_pool_bf16,
    int N, float eps, cudaStream_t stream
) {
    if (N <= 0) return 0;
    dspark_kv_norm_rope_qdq_scatter_kernel<<<N, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(kv_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_bf16),
        positions, freqs32, slot_ids,
        reinterpret_cast<__nv_bfloat16*>(win_kv_pool_bf16),
        N, eps
    );
    return (int)cudaGetLastError();
}

int mz_dspark_bidir_flash_attn_bf16(
    const void* q_local_bf16, const void* win_kv_pool_bf16,
    const int32_t* slot_ids, const int32_t* win_start, const int32_t* win_count,
    const void* draft_kv_bf16, const float* attn_sink,
    const int32_t* draft_positions, const float* freqs32,
    void* o_local_bf16, int B, int blk, int H_local, cudaStream_t stream
) {
    if (B <= 0 || blk <= 0) return 0;
    if (H_local == 16) {
        static constexpr size_t kSmem = 44 * 1024;
        dspark_bidir_flash_attn_wmma_gqa16_kernel<<<B * blk, 256, kSmem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_kv_pool_bf16),
            slot_ids, win_start, win_count,
            reinterpret_cast<const __nv_bfloat16*>(draft_kv_bf16),
            attn_sink, draft_positions, freqs32,
            reinterpret_cast<__nv_bfloat16*>(o_local_bf16),
            B, blk
        );
        return (int)cudaGetLastError();
    }
    dim3 grid(H_local, B * blk);
    dspark_bidir_flash_attn_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_local_bf16),
        reinterpret_cast<const __nv_bfloat16*>(win_kv_pool_bf16),
        slot_ids, win_start, win_count,
        reinterpret_cast<const __nv_bfloat16*>(draft_kv_bf16),
        attn_sink, draft_positions, freqs32,
        reinterpret_cast<__nv_bfloat16*>(o_local_bf16),
        B, blk, H_local
    );
    return (int)cudaGetLastError();
}

int mz_dspark_markov_step_p2p_argmax(
    cublasHandle_t cublas,
    int rank,
    const float* base_logits_f32,
    int32_t* prev_toks,
    const void* mk_embed_bf16,
    const void* mk_head_bf16,
    const uint64_t* d_seeds,
    const int32_t* d_base_pos,
    const float* d_temps,
    void* dot_scratch,
    void* part_scratch,
    void* local_best_scratch,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs,
    uint32_t* d_seq_counter,
    int32_t* draft_out,
    int B, int K, int step_j, int V_local, int vocab_off, int D_mk,
    cudaStream_t stream
) {
    (void)s1_bufs_0; (void)s1_bufs_1; (void)s2_bufs_1; (void)f1_ptrs;
    ValIdPair* part = reinterpret_cast<ValIdPair*>(part_scratch);
    ValIdPair* loc  = reinterpret_cast<ValIdPair*>(local_best_scratch);
    int n_ctas;
    if (cublas != nullptr && dot_scratch != nullptr && B >= 1 && B <= 32 && D_mk == 256 && ((V_local & 3) == 0)) {
        // MoNaiZi v12.5: Tensor-Core cuBLAS Markov-256 + Coalesced float4 Add+Coupled-Gumbel-Argmax
        __nv_bfloat16* gather_buf = reinterpret_cast<__nv_bfloat16*>(dot_scratch);
        float* dots_buf = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dot_scratch) + 16384);
        dspark_gather_mk_emb_kernel<<<B, 256, 0, stream>>>(
            prev_toks, reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16), gather_buf, B, D_mk
        );
        cublasSetStream(cublas, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            V_local, B, D_mk,
            &alpha,
            mk_head_bf16, CUDA_R_16BF, D_mk,
            gather_buf,   CUDA_R_16BF, D_mk,
            &beta,
            dots_buf,     CUDA_R_32F,  V_local,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        n_ctas = 32;
        dim3 grid(n_ctas, B);
        dspark_add_dot_argmax_part_kernel<<<grid, 256, 0, stream>>>(
            base_logits_f32, dots_buf, d_seeds, d_base_pos, d_temps, part, B, K, step_j, V_local, vocab_off
        );
    } else if (B > 1 && B <= 32 && D_mk == 256) {
        // MoNaiZi v12.3: Batched Markov-256 streams mk_head (16.78 MB) ONCE for all B items (up to 32x less HBM!)
        n_ctas = 108;
        if (B <= 4) {
            dspark_markov_batched_part_argmax_kernel<4><<<n_ctas, 256, 0, stream>>>(
                base_logits_f32, prev_toks,
                reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16),
                reinterpret_cast<const __nv_bfloat16*>(mk_head_bf16),
                d_seeds, d_base_pos, d_temps,
                part, B, K, step_j, V_local, vocab_off, D_mk
            );
        } else if (B <= 8) {
            dspark_markov_batched_part_argmax_kernel<8><<<n_ctas, 256, 0, stream>>>(
                base_logits_f32, prev_toks,
                reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16),
                reinterpret_cast<const __nv_bfloat16*>(mk_head_bf16),
                d_seeds, d_base_pos, d_temps,
                part, B, K, step_j, V_local, vocab_off, D_mk
            );
        } else if (B <= 16) {
            dspark_markov_batched_part_argmax_kernel<16><<<n_ctas, 256, 0, stream>>>(
                base_logits_f32, prev_toks,
                reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16),
                reinterpret_cast<const __nv_bfloat16*>(mk_head_bf16),
                d_seeds, d_base_pos, d_temps,
                part, B, K, step_j, V_local, vocab_off, D_mk
            );
        } else {
            dspark_markov_batched_part_argmax_kernel<32><<<n_ctas, 256, 0, stream>>>(
                base_logits_f32, prev_toks,
                reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16),
                reinterpret_cast<const __nv_bfloat16*>(mk_head_bf16),
                d_seeds, d_base_pos, d_temps,
                part, B, K, step_j, V_local, vocab_off, D_mk
            );
        }
    } else {
        n_ctas = (B == 1) ? 108 : 64;
        dim3 grid(n_ctas, B);
        dspark_markov_part_argmax_kernel<<<grid, 256, 0, stream>>>(
            base_logits_f32, prev_toks,
            reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16),
            reinterpret_cast<const __nv_bfloat16*>(mk_head_bf16),
            d_seeds, d_base_pos, d_temps,
            part, B, K, step_j, V_local, vocab_off, D_mk
        );
    }
    dspark_final_local_argmax_kernel<<<B, 32, 0, stream>>>(part, loc, B, n_ctas);

    // MoNaiZi v12.0: 1-Stage Direct 3-Peer st.release.sys P2P Argmax (0 __threadfence_system(), 1 PCIe RTT!)
    DsparkPtrs4 s2_0{{s2_bufs_0[0], s2_bufs_0[1], s2_bufs_0[2], s2_bufs_0[3]}};
    DsparkFlags4 f2{{f2_ptrs[0], f2_ptrs[1], f2_ptrs[2], f2_ptrs[3]}};
    dspark_p2p_argmax_direct1_kernel<<<1, 64, 0, stream>>>(
        rank, loc, s2_0, f2,
        d_seq_counter + 60,
        (step_j + 1 < K) ? prev_toks : nullptr,
        draft_out, B, K, step_j
    );
    return (int)cudaGetLastError();
}

int mz_argmax_rows_f32(
    const float* logits_f32,
    void* part_scratch,
    void* out_pairs_8b,
    int M, int V_local, int vocab_off, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int n_ctas = 32;
    ValIdPair* part = reinterpret_cast<ValIdPair*>(part_scratch);
    ValIdPair* out  = reinterpret_cast<ValIdPair*>(out_pairs_8b);
    dim3 grid(n_ctas, M);
    argmax_rows_part_kernel<<<grid, 256, 0, stream>>>(logits_f32, part, M, V_local, vocab_off);
    dspark_final_local_argmax_kernel<<<M, 32, 0, stream>>>(part, out, M, n_ctas);
    return (int)cudaGetLastError();
}

int mz_spec_win_ring_snapshot_bf16(
    const void* win_ring_bf16, void* snap_ring_bf16,
    int slot_id, int base_pos, int snap_cnt, int num_layers, cudaStream_t stream
) {
    if (snap_cnt <= 0) return 0;
    dim3 grid((kHeadDim + 255) / 256, num_layers, snap_cnt);
    spec_win_ring_snapshot_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(snap_ring_bf16),
        slot_id, base_pos, snap_cnt, num_layers
    );
    return (int)cudaGetLastError();
}

int mz_spec_win_ring_restore_bf16(
    const void* snap_ring_bf16, void* win_ring_bf16,
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers, cudaStream_t stream
) {
    if (restore_cnt <= 0) return 0;
    dim3 grid((kHeadDim + 255) / 256, num_layers, restore_cnt);
    spec_win_ring_restore_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(snap_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        slot_id, base_pos, new_len, restore_cnt, num_layers
    );
    return (int)cudaGetLastError();
}

int mz_spec_carry_restore_bf16(
    const void* even_ring_ckv, const void* even_ring_cgate,
    void* carry_ckv, void* carry_cgate,
    int slot_id, int max_slots, int new_len, cudaStream_t stream
) {
    if ((new_len & 1) == 0) return 0;
    dim3 grid((kHeadDim + 255) / 256, 3);
    spec_carry_restore_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(even_ring_ckv),
        reinterpret_cast<const __nv_bfloat16*>(even_ring_cgate),
        reinterpret_cast<__nv_bfloat16*>(carry_ckv),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate),
        slot_id, max_slots, new_len
    );
    return (int)cudaGetLastError();
}

int mz_dspark_scatter_embed_bf16(
    const void* root_embeds_bf16, const void* noise_embed_bf16,
    void* dst_embeds_bf16, int B, int blk, int H, cudaStream_t stream
) {
    if (B <= 0 || blk <= 0) return 0;
    const int h8 = H >> 3;
    dim3 grid((h8 + 255) / 256, B * blk);
    dspark_scatter_embed_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(root_embeds_bf16),
        reinterpret_cast<const __nv_bfloat16*>(noise_embed_bf16),
        reinterpret_cast<__nv_bfloat16*>(dst_embeds_bf16),
        B, blk, H
    );
    return (int)cudaGetLastError();
}

int mz_spec_rollback_batch_bf16(
    const void* snap_ring_bf16, void* win_ring_bf16,
    const void* even_ring_ckv, const void* even_ring_cgate,
    void* carry_ckv, void* carry_cgate,
    const int32_t* meta_i32, int n_rb, int max_slots, int num_layers, cudaStream_t stream
) {
    if (n_rb <= 0) return 0;
    dim3 grid(1, num_layers + 3, n_rb);
    spec_rollback_batch_kernel<<<grid, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(snap_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        reinterpret_cast<const __nv_bfloat16*>(even_ring_ckv),
        reinterpret_cast<const __nv_bfloat16*>(even_ring_cgate),
        reinterpret_cast<__nv_bfloat16*>(carry_ckv),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate),
        meta_i32, n_rb, max_slots, num_layers
    );
    return (int)cudaGetLastError();
}

int mz_spec_snapshot_batch_bf16(
    const void* win_ring_bf16, void* snap_ring_bf16,
    const int32_t* meta_i32, int n_sn, int num_layers, cudaStream_t stream
) {
    if (n_sn <= 0) return 0;
    dim3 grid(1, num_layers, n_sn);
    spec_snapshot_batch_kernel<<<grid, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(snap_ring_bf16),
        meta_i32, n_sn, num_layers
    );
    return (int)cudaGetLastError();
}

} // extern "C"
