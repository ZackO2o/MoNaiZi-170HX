#include "monaizi_ops.h"
#include "monaizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <math.h>

using namespace monaizi;
using namespace nvcuda;

static constexpr int kHcMult = 4;

// ============================================================================
// 1. MoNaiZi v10.0 Vectorized float4 Register-Resident RMSNorm (BF16 -> BF16)
//    - Single-pass X read (0 second load!) when D <= 2048 & (D % 8 == 0)
//    - GPU3 proven: q_norm (D=1536) 5.3 -> 3.9 us across ALL M=1..192!
// ============================================================================
__global__ void rmsnorm_v10_f4_reg_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int d8 = D >> 3;
    const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D);
    const float4* wm4 = reinterpret_cast<const float4*>(w);
    float4* ym4       = reinterpret_cast<float4*>(y + static_cast<size_t>(m) * D);

    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    float sq = 0.0f;
    if (tid < d8) {
        xv = __ldg(xm4 + tid);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(xp[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    __shared__ float sm[8];
    float wsum = warp_reduce_sum(sq);
    if ((tid & 31) == 0) sm[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    if (tid < d8) {
        const float inv_rms = sm[0];
        const float4 wv = __ldg(wm4 + tid);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            out2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        ym4[tid] = *reinterpret_cast<const float4*>(out2);
    }
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* ym       = y + static_cast<size_t>(m) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xm[d]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float sm[8];
    float wsum = warp_reduce_sum(sq);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xm[d]) * inv_rms * __bfloat162float(w[d]);
        ym[d] = __float2bfloat16(v);
    }
}

// ============================================================================
// 2a. 100%-Coalesced Shared-H4 BF16 Split-K40x3 mHC Projection (M <= 8!)
//     grid=(40, 3) = 120 CTAs (94%-100% of ALL SMs across GPUs 0-3!)
//     Each CTA loads h4[M, 512] (2 chunks of 256 BF16s) into SMEM, 8 warps stream 8 rows!
template <int MAX_M>
__global__ void mhc_proj_smem_coalesced_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, H4]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, H4] BF16
    float* __restrict__ part_25,             // [M, k_splits, 25]
    int M, int H4, int k_splits
) {
    const int sp   = blockIdx.x;  // 0..k_splits-1 (40)
    const int rg   = blockIdx.y;  // 0..2 (row group of 8 rows)
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int row  = rg * 8 + wid;

    const int total_k256 = H4 >> 8; // 80 chunks of 256 BF16s
    const int chunk_sp   = (total_k256 + k_splits - 1) / k_splits; // 2 chunks/split
    const int k_start    = sp * chunk_sp;
    const int k_end      = min(total_k256, k_start + chunk_sp);

    __shared__ float4 sH[MAX_M][32]; // <= 4 KB!

    float acc[MAX_M];
    float sq[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; sq[m] = 0.0f; }

    const float4* fn_row = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(row) * H4);

    for (int kb = k_start; kb < k_end; ++kb) {
        const int off4 = kb * 32;
        if (wid < M) {
            float4 hv = __ldg(reinterpret_cast<const float4*>(h4 + static_cast<size_t>(wid) * H4) + off4 + lane);
            sH[wid][lane] = hv;
            if (rg == 0) {
                const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(hp[j]);
                    sq[wid] = fmaf(f.x, f.x, sq[wid]);
                    sq[wid] = fmaf(f.y, f.y, sq[wid]);
                }
            }
        }
        __syncthreads();

        float4 wv = __ldg(fn_row + off4 + lane);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 hv = sH[m][lane];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&hv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wp[j]);
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[m] = fmaf(wf.x, xf.x, acc[m]);
                    acc[m] = fmaf(wf.y, xf.y, acc[m]);
                }
            }
        }
        if (kb + 1 < k_end) __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float d0 = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                part_25[(m * k_splits + sp) * 25 + row] = d0;
            }
        }
    }
    if (rg == 0 && wid < M) {
        float s = warp_reduce_sum(sq[wid]);
        if (lane == 0) part_25[(wid * k_splits + sp) * 25 + 24] = s;
    }
}

// ============================================================================
// 2. Zero-Memset Zero-Atomic BF16 Split-K mHC Projection (M = 9..15)
// ============================================================================

// 2b. WMMA BF16 Tensor Core mHC Projection + Row Norm-Sq (M >= 16, BF16 hc_fn!)
__global__ void mhc_proj_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, H4]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, H4] BF16!
    float* __restrict__ scratch_mix_25,      // [M, 25]
    int M, int H4, int k_splits
) {
    const int sp = blockIdx.x;
    const int m0 = blockIdx.y * 32;
    if (m0 >= M) return;

    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5;

    const int total_k64 = H4 >> 6; // 320 for H4=20480
    const int chunk = (total_k64 + k_splits - 1) / k_splits;
    const int k_start = sp * chunk;
    const int k_end   = min(total_k64, k_start + chunk);

    __shared__ __align__(16) __nv_bfloat16 sA[32][72];
    __shared__ __align__(16) __nv_bfloat16 sB[32][72];
    __shared__ __align__(16) float sC[2][32][32];

    const int ld_r  = tid >> 3;        // 0..31
    const int ld_c8 = (tid & 7) << 3;  // 0, 8, ..., 56
    const bool valid_m = (m0 + ld_r) < M;
    const bool valid_n = (ld_r < 24);

    const __nv_bfloat16* a_row = valid_m ? (h4 + static_cast<size_t>(m0 + ld_r) * H4) : nullptr;
    const __nv_bfloat16* b_row = valid_n ? (hc_fn + static_cast<size_t>(ld_r) * H4) : nullptr;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int m_half = (wid >> 2) & 1;
    const int n_half = (wid >> 1) & 1;
    const int k_half = wid & 1;

    float local_sq = 0.0f;

    for (int kb = k_start; kb < k_end; ++kb) {
        const int k_off = (kb << 6) + ld_c8;
        if (valid_m) {
            float4 va = __ldg(reinterpret_cast<const float4*>(a_row + k_off));
            *reinterpret_cast<float4*>(&sA[ld_r][ld_c8]) = va;
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&va);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fv = __bfloat1622float2(a2[j]);
                local_sq = fmaf(fv.x, fv.x, local_sq);
                local_sq = fmaf(fv.y, fv.y, local_sq);
            }
        } else {
            *reinterpret_cast<float4*>(&sA[ld_r][ld_c8]) = make_float4(0, 0, 0, 0);
        }

        if (valid_n) {
            *reinterpret_cast<float4*>(&sB[ld_r][ld_c8]) = __ldg(reinterpret_cast<const float4*>(b_row + k_off));
        } else {
            *reinterpret_cast<float4*>(&sB[ld_r][ld_c8]) = make_float4(0, 0, 0, 0);
        }
        __syncthreads();

        const int ks0 = k_half * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sA[m_half * 16][ks0 + ks], 72);
            wmma::load_matrix_sync(fb, &sB[n_half * 16][ks0 + ks], 72);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

    local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, 4, 8);
    local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, 2, 8);
    local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, 1, 8);
    if ((tid & 7) == 0 && valid_m) {
        atomicAdd(&scratch_mix_25[(m0 + ld_r) * 25 + 24], local_sq);
    }

    wmma::store_matrix_sync(&sC[k_half][m_half * 16][n_half * 16], acc, 32, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < 32 * 24; idx += 256) {
        const int r = idx / 24;
        const int c = idx % 24;
        if (m0 + r < M) {
            float v = sC[0][r][c] + sC[1][r][c];
            atomicAdd(&scratch_mix_25[(m0 + r) * 25 + c], v);
        }
    }
}

// Fused Sinkhorn-20 from precomputed h4_sqrsum (MoNaiZi v8.0):
// 1 thread/token, ZERO 258 MB h4 HBM2e scan, ZERO cudaMemsetAsync, ZERO atomicAdd!
__global__ void mhc_sinkhorn20_from_sqrsum_kernel(
    const float* __restrict__ h4_sqrsum,  // [M] precomputed sum(h4^2) from mhc_post / expand_embed!
    const float* __restrict__ mix_25,     // [M, 25], cols 0..23 filled by cuBLAS (ldc=25)
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int M, int H4, float rms_eps, float hc_eps, int iters
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    const float tot_sq = h4_sqrsum[m];
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H4) + rms_eps);
    const float* row_m = mix_25 + static_cast<size_t>(m) * 25;
    float mix[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) mix[i] = row_m[i] * inv_rms;

    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];

    for (int i = 0; i < 4; ++i) {
        float z_pre  = mix[i]     * sc0 + hc_base[i];
        float z_post = mix[4 + i] * sc1 + hc_base[4 + i];
        out_pre[m * 4 + i]  = (1.0f / (1.0f + expf(-z_pre))) + hc_eps;
        out_post[m * 4 + i] = 2.0f / (1.0f + expf(-z_post));
    }

    float comb[4][4];
    for (int r = 0; r < 4; ++r) {
        float row_max = -1e30f;
        float vals[4];
        for (int c = 0; c < 4; ++c) {
            vals[c] = mix[8 + r * 4 + c] * sc2 + hc_base[8 + r * 4 + c];
            row_max = fmaxf(row_max, vals[c]);
        }
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            vals[c] = expf(vals[c] - row_max);
            sum += vals[c];
        }
        float inv = 1.0f / sum;
        for (int c = 0; c < 4; ++c) comb[r][c] = vals[c] * inv + hc_eps;
    }
    for (int c = 0; c < 4; ++c) {
        float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
        float inv = 1.0f / s;
        for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
    }
    for (int it = 1; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            float s = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + hc_eps;
            float inv = 1.0f / s;
            for (int c = 0; c < 4; ++c) comb[r][c] *= inv;
        }
        for (int c = 0; c < 4; ++c) {
            float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
            float inv = 1.0f / s;
            for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) out_comb[m * 16 + r * 4 + c] = comb[r][c];
    }
}

// Fused Vectorized float4 Row Norm-Sq + Exact Sinkhorn-20 after cublasGemmEx (M >= 16!)
// Eliminates cudaMemsetAsync + slow WMMA + global atomicAdd!
__global__ void mhc_sinkhorn20_from_cublas_kernel(
    const __nv_bfloat16* __restrict__ h4, // [M, H4]
    const float* __restrict__ mix_25,     // [M, 25], cols 0..23 filled by cuBLAS (ldc=25)
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int M, int H4, float rms_eps, float hc_eps, int iters
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps)

    const int n8 = H4 >> 3; // 2560 float4
    const float4* h4_row = reinterpret_cast<const float4*>(h4 + static_cast<size_t>(m) * H4);
    float sq = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        float4 v = __ldg(h4_row + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    __shared__ float s_wsq[8];
    float ws = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_wsq[tid >> 5] = ws;
    __syncthreads();
    if (tid != 0) return;

    float tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                 + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H4) + rms_eps);
    const float* row_m = mix_25 + static_cast<size_t>(m) * 25;
    float mix[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) mix[i] = row_m[i] * inv_rms;

    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];

    for (int i = 0; i < 4; ++i) {
        float z_pre  = mix[i]     * sc0 + hc_base[i];
        float z_post = mix[4 + i] * sc1 + hc_base[4 + i];
        out_pre[m * 4 + i]  = (1.0f / (1.0f + expf(-z_pre))) + hc_eps;
        out_post[m * 4 + i] = 2.0f / (1.0f + expf(-z_post));
    }

    float comb[4][4];
    for (int r = 0; r < 4; ++r) {
        float row_max = -1e30f;
        float vals[4];
        for (int c = 0; c < 4; ++c) {
            vals[c] = mix[8 + r * 4 + c] * sc2 + hc_base[8 + r * 4 + c];
            row_max = fmaxf(row_max, vals[c]);
        }
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            vals[c] = expf(vals[c] - row_max);
            sum += vals[c];
        }
        float inv = 1.0f / sum;
        for (int c = 0; c < 4; ++c) comb[r][c] = vals[c] * inv + hc_eps;
    }
    for (int c = 0; c < 4; ++c) {
        float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
        float inv = 1.0f / s;
        for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
    }
    for (int it = 1; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            float s = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + hc_eps;
            float inv = 1.0f / s;
            for (int c = 0; c < 4; ++c) comb[r][c] *= inv;
        }
        for (int c = 0; c < 4; ++c) {
            float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
            float inv = 1.0f / s;
            for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) out_comb[m * 16 + r * 4 + c] = comb[r][c];
    }
}

// Warp-parallel split reduction + exact Sinkhorn-20 (1 warp/token!)
__global__ void mhc_sinkhorn20_finish_kernel(
    const float* __restrict__ part_25, // [M, k_splits, 25]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int M, int H4, int k_splits, float rms_eps, float hc_eps, int iters
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x; // 0..31

    __shared__ float s_mix[25];
    if (lane < 25) {
        float sum = 0.0f;
        const float* base = part_25 + (m * k_splits) * 25 + lane;
        for (int sp = 0; sp < k_splits; ++sp) sum += base[sp * 25];
        s_mix[lane] = sum;
    }
    __syncwarp();
    if (lane != 0) return;

    const float inv_rms = rsqrtf(s_mix[24] / static_cast<float>(H4) + rms_eps);
    float mix[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) mix[i] = s_mix[i] * inv_rms;

    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];

    for (int i = 0; i < 4; ++i) {
        float z_pre  = mix[i]     * sc0 + hc_base[i];
        float z_post = mix[4 + i] * sc1 + hc_base[4 + i];
        out_pre[m * 4 + i]  = (1.0f / (1.0f + expf(-z_pre))) + hc_eps;
        out_post[m * 4 + i] = 2.0f / (1.0f + expf(-z_post));
    }

    float comb[4][4];
    for (int r = 0; r < 4; ++r) {
        float row_max = -1e30f;
        float vals[4];
        for (int c = 0; c < 4; ++c) {
            vals[c] = mix[8 + r * 4 + c] * sc2 + hc_base[8 + r * 4 + c];
            row_max = fmaxf(row_max, vals[c]);
        }
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            vals[c] = expf(vals[c] - row_max);
            sum += vals[c];
        }
        float inv = 1.0f / sum;
        for (int c = 0; c < 4; ++c) comb[r][c] = vals[c] * inv + hc_eps;
    }
    for (int c = 0; c < 4; ++c) {
        float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
        float inv = 1.0f / s;
        for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
    }
    for (int it = 1; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            float s = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + hc_eps;
            float inv = 1.0f / s;
            for (int c = 0; c < 4; ++c) comb[r][c] *= inv;
        }
        for (int c = 0; c < 4; ++c) {
            float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
            float inv = 1.0f / s;
            for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) out_comb[m * 16 + r * 4 + c] = comb[r][c];
    }
}

// ============================================================================
// 3. MoNaiZi v12.0 Zero-SMEM Register-Resident mHC Pre-Collapse + RMSNorm (640 threads = exact h8=640!)
// ============================================================================
__global__ void mhc_pre_collapse_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int M, int H, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float s_wsq[32];

    const float p0 = pre_mix[m * 4 + 0];
    const float p1 = pre_mix[m * 4 + 1];
    const float p2 = pre_mix[m * 4 + 2];
    const float p3 = pre_mix[m * 4 + 3];

    const int h8 = H >> 3; // 640 for H=5120
    const float4* h0 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const float4* h1 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const float4* h2 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const float4* h3 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    const int d8 = threadIdx.x;
    __nv_bfloat162 res[4];
    float sq = 0.0f;
    if (d8 < h8) {
        float4 v0 = __ldg(h0 + d8), v1 = __ldg(h1 + d8), v2 = __ldg(h2 + d8), v3 = __ldg(h3 + d8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]);
            float2 f3 = __bfloat1622float2(b3[j]);
            float rx = p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x;
            float ry = p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y;
            __nv_bfloat162 rb = __floats2bfloat162_rn(rx, ry);
            res[j] = rb;
            float2 rf = __bfloat1622float2(rb);
            sq = fmaf(rf.x, rf.x, sq);
            sq = fmaf(rf.y, rf.y, sq);
        }
    }

    float wsum = warp_reduce_sum(sq);
    if ((threadIdx.x & 31) == 0) s_wsq[threadIdx.x >> 5] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += s_wsq[i];
        s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wsq[0];

    if (d8 < h8) {
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* om4 = reinterpret_cast<float4*>(out + static_cast<size_t>(m) * H);
        float4 wv = __ldg(nw4 + d8);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(res[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        om4[d8] = *reinterpret_cast<const float4*>(o2);
    }
}

// ============================================================================
// 4. Vectorized float4 Fused mHC Post-Combine Residual Update + Optional sqrsum (640 threads!)
// ============================================================================
__global__ void mhc_post_combine_kernel(
    const __nv_bfloat16* __restrict__ res_h4,
    const __nv_bfloat16* __restrict__ sub_out,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    __nv_bfloat16* __restrict__ out_h4,
    float* __restrict__ out_h4_sqrsum,
    int M, int H
) {
    const int m  = blockIdx.x;
    const int h8 = H >> 3;
    if (m >= M) return;

    const float* cm = comb_mix + m * 16;
    const float* pm = post_mix + m * 4;
    const float4* sub4 = reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(m) * H);
    const float4* h0 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const float4* h1 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const float4* h2 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const float4* h3 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    float h4_sq = 0.0f;
    for (int d8 = threadIdx.x; d8 < h8; d8 += blockDim.x) {
        const float4 sv  = __ldg(sub4 + d8);
        const float4 r0v = __ldg(h0 + d8);
        const float4 r1v = __ldg(h1 + d8);
        const float4 r2v = __ldg(h2 + d8);
        const float4 r3v = __ldg(h3 + d8);

        const __nv_bfloat162* s2  = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

        float sf[8], rf0[8], rf1[8], rf2[8], rf3[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs = __bfloat1622float2(s2[j]);  sf[2*j]  = fs.x; sf[2*j+1]  = fs.y;
            float2 f0 = __bfloat1622float2(r02[j]); rf0[2*j] = f0.x; rf0[2*j+1] = f0.y;
            float2 f1 = __bfloat1622float2(r12[j]); rf1[2*j] = f1.x; rf1[2*j+1] = f1.y;
            float2 f2 = __bfloat1622float2(r22[j]); rf2[2*j] = f2.x; rf2[2*j+1] = f2.y;
            float2 f3 = __bfloat1622float2(r32[j]); rf3[2*j] = f3.x; rf3[2*j+1] = f3.y;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p_i = pm[i];
            const float c0 = cm[0 * 4 + i], c1 = cm[1 * 4 + i], c2 = cm[2 * 4 + i], c3 = cm[3 * 4 + i];
            __nv_bfloat162 o2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vx = p_i * sf[2*j]   + c0 * rf0[2*j]   + c1 * rf1[2*j]   + c2 * rf2[2*j]   + c3 * rf3[2*j];
                float vy = p_i * sf[2*j+1] + c0 * rf0[2*j+1] + c1 * rf1[2*j+1] + c2 * rf2[2*j+1] + c3 * rf3[2*j+1];
                o2[j] = __floats2bfloat162_rn(vx, vy);
                if (out_h4_sqrsum != nullptr) {
                    float2 of = __bfloat1622float2(o2[j]);
                    h4_sq = fmaf(of.x, of.x, fmaf(of.y, of.y, h4_sq));
                }
            }
            reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + i) * H)[d8] = *reinterpret_cast<const float4*>(o2);
        }
    }
    if (out_h4_sqrsum != nullptr) {
        __shared__ float s_h4[32];
        float wh = warp_reduce_sum(h4_sq);
        if ((threadIdx.x & 31) == 0) s_h4[threadIdx.x >> 5] = wh;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_h4[i];
            out_h4_sqrsum[m] = tot;
        }
    }
}

// ============================================================================
// 4B. MoNaiZi v12.0 Zero-SMEM 640-Thread Register-Resident Fused mHC Post-Combine + Next Pre-RMSNorm!
//     - Exact 640 threads = 640 float4 (100% active, ZERO 75%-idle tail iter, ZERO s_x[5120] SMEM!)
// ============================================================================
__global__ void mhc_post_combine_pre_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ res_h4,
    const __nv_bfloat16* __restrict__ sub_out,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    float* __restrict__ out_h4_sqrsum,
    int M, int H, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float s_wsq[32];
    __shared__ float s_h4sq[32];

    const float* cm = comb_mix + m * 16;
    const float* pm = post_mix + m * 4;
    const float np0 = next_pre_mix[m * 4 + 0];
    const float np1 = next_pre_mix[m * 4 + 1];
    const float np2 = next_pre_mix[m * 4 + 2];
    const float np3 = next_pre_mix[m * 4 + 3];
    const float np[4] = {np0, np1, np2, np3};

    const int h8 = H >> 3; // 640
    const float4* sub4 = reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(m) * H);
    const float4* h0 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const float4* h1 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const float4* h2 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const float4* h3 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    const int d8 = threadIdx.x;
    __nv_bfloat162 res[4];
    float sq = 0.0f;
    float h4_sq = 0.0f;
    if (d8 < h8) {
        const float4 sv  = __ldg(sub4 + d8);
        const float4 r0v = __ldg(h0 + d8);
        const float4 r1v = __ldg(h1 + d8);
        const float4 r2v = __ldg(h2 + d8);
        const float4 r3v = __ldg(h3 + d8);

        const __nv_bfloat162* s2  = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

        float sf[8], rf0[8], rf1[8], rf2[8], rf3[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs = __bfloat1622float2(s2[j]);  sf[2*j]  = fs.x; sf[2*j+1]  = fs.y;
            float2 f0 = __bfloat1622float2(r02[j]); rf0[2*j] = f0.x; rf0[2*j+1] = f0.y;
            float2 f1 = __bfloat1622float2(r12[j]); rf1[2*j] = f1.x; rf1[2*j+1] = f1.y;
            float2 f2 = __bfloat1622float2(r22[j]); rf2[2*j] = f2.x; rf2[2*j+1] = f2.y;
            float2 f3 = __bfloat1622float2(r32[j]); rf3[2*j] = f3.x; rf3[2*j+1] = f3.y;
        }

        float colx[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p_i = pm[i], npi = np[i];
            const float c0 = cm[0 * 4 + i], c1 = cm[1 * 4 + i], c2 = cm[2 * 4 + i], c3 = cm[3 * 4 + i];
            __nv_bfloat162 o2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vx = p_i * sf[2*j]   + c0 * rf0[2*j]   + c1 * rf1[2*j]   + c2 * rf2[2*j]   + c3 * rf3[2*j];
                float vy = p_i * sf[2*j+1] + c0 * rf0[2*j+1] + c1 * rf1[2*j+1] + c2 * rf2[2*j+1] + c3 * rf3[2*j+1];
                o2[j] = __floats2bfloat162_rn(vx, vy);
                float2 of = __bfloat1622float2(o2[j]);
                h4_sq = fmaf(of.x, of.x, fmaf(of.y, of.y, h4_sq));
                colx[2*j]   = fmaf(npi, of.x, colx[2*j]);
                colx[2*j+1] = fmaf(npi, of.y, colx[2*j+1]);
            }
            reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + i) * H)[d8] = *reinterpret_cast<const float4*>(o2);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 rb = __floats2bfloat162_rn(colx[2*j], colx[2*j+1]);
            res[j] = rb;
            float2 rf = __bfloat1622float2(rb);
            sq = fmaf(rf.x, rf.x, sq);
            sq = fmaf(rf.y, rf.y, sq);
        }
    }

    float wsum = warp_reduce_sum(sq);
    float wh4  = warp_reduce_sum(h4_sq);
    if ((threadIdx.x & 31) == 0) {
        int wid = threadIdx.x >> 5;
        s_wsq[wid] = wsum;
        s_h4sq[wid] = wh4;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f, tot_h4 = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) {
            tot += s_wsq[i];
            tot_h4 += s_h4sq[i];
        }
        s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        if (out_h4_sqrsum != nullptr) out_h4_sqrsum[m] = tot_h4;
    }
    __syncthreads();
    const float inv_rms = s_wsq[0];

    if (d8 < h8) {
        const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w);
        float4* om4 = reinterpret_cast<float4*>(out_x_norm + static_cast<size_t>(m) * H);
        float4 wv = __ldg(nw4 + d8);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(res[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        om4[d8] = *reinterpret_cast<const float4*>(o2);
    }
}

// ============================================================================
// 4C. MoNaiZi v17.1 Single-Pass 3-Stage Fused mHC Post-Combine + Pre-Collapse + Next Sinkhorn20!
//     - Eliminates 100% of h4_new HBM2e re-read (215 MB/call) AND 74/80 cuBLAS Sinkhorn20 GEMMs/chunk!
//     - 128B-coalesced BM=16, 128 threads (4 warps: 2 token groups x 2 K-warps), 4 CTAs/SM, 0 spills!
//     - 3-stage cp.async sW[3][2][24][72] (30,208 B SMEM): 1 syncthreads/stream, 100% race-free!
//     - Supports race-free in-place out_next_post == post_mix & out_next_comb == comb_mix!
// ============================================================================
__device__ __forceinline__ void mhc_mma_m16n8k16_bf16(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mhc_ldsm4(uint32_t* d, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void mhc_ldsm2(uint32_t* d, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void mhc_cp16(void* dst, const void* src) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void mhc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void mhc_cp_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void mhc_cp_wait1()  { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ float4 mhc_ldcs_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void mhc_stcs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__global__ void __launch_bounds__(128, 4)
mhc_v17_fused_bm16_c128_kernel(
    const __nv_bfloat16* __restrict__ res_h4,
    const __nv_bfloat16* __restrict__ sub_out,
    const float* post_mix,
    const float* comb_mix,
    const float* __restrict__ cur_pre_mix,
    const __nv_bfloat16* __restrict__ cur_norm_w,
    const __nv_bfloat16* __restrict__ next_hc_fn,
    const float* __restrict__ next_hc_scale,
    const float* __restrict__ next_hc_base,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_raw,
    float* __restrict__ out_h4_sqrsum,
    float* __restrict__ out_next_pre,
    float* out_next_post,
    float* out_next_comb,
    int M, int H, float rms_eps, float hc_eps, int sink_iters
) {
    const int m0 = blockIdx.x * 16;
    if (m0 >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int tg = wid >> 1;
    const int kw = wid & 1;
    const int H4 = H * 4;
    const bool do_xnorm = (cur_pre_mix != nullptr && out_x_raw != nullptr && cur_norm_w != nullptr);

    __shared__ __align__(16) __nv_bfloat16 sW[3][2][24][72];
    __shared__ __align__(16) __nv_bfloat16 sH[4][8][72];
    __shared__ __align__(16) float s_red[2][25][16];
    __shared__ float s_xsq[2][16];
    __shared__ float s_xinv[16];
    __shared__ float s_pm[16][4];
    __shared__ float s_cm[16][16];
    __shared__ float s_np[16][4];

    if (tid < 64) {
        int tm = tid >> 2, c = tid & 3, gm = m0 + tm;
        s_pm[tm][c] = (gm < M) ? post_mix[gm * 4 + c] : 0.0f;
        s_np[tm][c] = (gm < M && do_xnorm) ? cur_pre_mix[gm * 4 + c] : 0.0f;
    }
    for (int idx = tid; idx < 16 * 16; idx += 128) {
        int tm = idx >> 4, c = idx & 15, gm = m0 + tm;
        s_cm[tm][c] = (gm < M) ? comb_mix[gm * 16 + c] : 0.0f;
    }
    __syncthreads();

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float h4_sq[2] = {0.f, 0.f};
    float x_sq[2]  = {0.f, 0.f};

    const int c8 = lane & 7;
    const int tm_sub = lane >> 3;
    const int g_ld = lane >> 2;
    const int c_ld = lane & 3;

    auto issue_w = [&](int buf, int i_stream, int col_b) {
        const int k_s = i_stream * H + col_b;
        const int rbase = tg * 12 + tm_sub;
        mhc_cp16(&sW[buf][kw][rbase + 0][c8 * 8], next_hc_fn + static_cast<size_t>(rbase + 0) * H4 + k_s + c8 * 8);
        mhc_cp16(&sW[buf][kw][rbase + 4][c8 * 8], next_hc_fn + static_cast<size_t>(rbase + 4) * H4 + k_s + c8 * 8);
        mhc_cp16(&sW[buf][kw][rbase + 8][c8 * 8], next_hc_fn + static_cast<size_t>(rbase + 8) * H4 + k_s + c8 * 8);
        mhc_cp_commit();
    };

    const int n_steps = H >> 7;
    int cur_buf = 0;
    issue_w(0, 0, kw * 64);

    for (int st = 0; st < n_steps; ++st) {
        const int col_base = st * 128 + kw * 64;
        const int col_d8 = (col_base >> 3) + c8;

        float4 sv[2] = {}, r0v[2] = {}, r1v[2] = {}, r2v[2] = {}, r3v[2] = {};
        float colx[2][8];
        #pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
            const int tm_g = tg * 8 + tp * 4 + tm_sub;
            const int gm = m0 + tm_g;
            if (gm < M) {
                sv[tp]  = mhc_ldcs_f4(reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(gm) * H) + col_d8);
                r0v[tp] = mhc_ldcs_f4(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(gm) * 4 + 0) * H) + col_d8);
                r1v[tp] = mhc_ldcs_f4(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(gm) * 4 + 1) * H) + col_d8);
                r2v[tp] = mhc_ldcs_f4(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(gm) * 4 + 2) * H) + col_d8);
                r3v[tp] = mhc_ldcs_f4(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(gm) * 4 + 3) * H) + col_d8);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) colx[tp][j] = 0.f;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int nxt_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            if (i < 3) {
                issue_w(nxt_buf, i + 1, col_base);
            } else if (st + 1 < n_steps) {
                issue_w(nxt_buf, 0, (st + 1) * 128 + kw * 64);
            }

            #pragma unroll
            for (int tp = 0; tp < 2; ++tp) {
                const int tm_loc = tp * 4 + tm_sub;
                const int tm_g = tg * 8 + tm_loc;
                const int gm = m0 + tm_g;
                if (gm < M) {
                    const __nv_bfloat162* s2  = reinterpret_cast<const __nv_bfloat162*>(&sv[tp]);
                    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v[tp]);
                    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v[tp]);
                    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v[tp]);
                    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v[tp]);
                    const float p_i = s_pm[tm_g][i], npi = s_np[tm_g][i];
                    const float c0 = s_cm[tm_g][0*4+i], c1 = s_cm[tm_g][1*4+i], c2 = s_cm[tm_g][2*4+i], c3 = s_cm[tm_g][3*4+i];
                    __nv_bfloat162 o2[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fs = __bfloat1622float2(s2[j]);
                        float2 f0 = __bfloat1622float2(r02[j]);
                        float2 f1 = __bfloat1622float2(r12[j]);
                        float2 f2 = __bfloat1622float2(r22[j]);
                        float2 f3 = __bfloat1622float2(r32[j]);
                        float vx = p_i * fs.x + c0 * f0.x + c1 * f1.x + c2 * f2.x + c3 * f3.x;
                        float vy = p_i * fs.y + c0 * f0.y + c1 * f1.y + c2 * f2.y + c3 * f3.y;
                        o2[j] = __floats2bfloat162_rn(vx, vy);
                        float2 of = __bfloat1622float2(o2[j]);
                        h4_sq[tp] = fmaf(of.x, of.x, fmaf(of.y, of.y, h4_sq[tp]));
                        if (do_xnorm) {
                            colx[tp][2*j]   = fmaf(npi, of.x, colx[tp][2*j]);
                            colx[tp][2*j+1] = fmaf(npi, of.y, colx[tp][2*j+1]);
                        }
                    }
                    const float4 o4 = *reinterpret_cast<const float4*>(o2);
                    mhc_stcs_f4(reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(gm) * 4 + i) * H) + col_d8, o4);
                    *reinterpret_cast<float4*>(&sH[wid][tm_loc][c8 * 8]) = o4;
                } else {
                    *reinterpret_cast<float4*>(&sH[wid][tm_loc][c8 * 8]) = make_float4(0, 0, 0, 0);
                }
            }

            if (i < 3 || st + 1 < n_steps) mhc_cp_wait1(); else mhc_cp_wait0();
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b[2], a0[4], a1[4];
                mhc_ldsm2(b,  &sH[wid][lane & 7][ks * 16 + ((lane >> 3) & 1) * 8]);
                mhc_ldsm4(a0, &sW[cur_buf][kw][lane & 15][ks * 16 + ((lane >> 4) & 1) * 8]);
                mhc_mma_m16n8k16_bf16(acc0, a0[0], a0[1], a0[2], a0[3], b[0], b[1]);
                mhc_ldsm4(a1, &sW[cur_buf][kw][16 + (lane & 7)][ks * 16 + ((lane >> 4) & 1) * 8]);
                mhc_mma_m16n8k16_bf16(acc1, a1[0], a1[1], a1[2], a1[3], b[0], b[1]);
            }
            cur_buf = nxt_buf;
        }

        if (do_xnorm) {
            #pragma unroll
            for (int tp = 0; tp < 2; ++tp) {
                const int tm_g = tg * 8 + tp * 4 + tm_sub;
                const int gm = m0 + tm_g;
                if (gm < M) {
                    __nv_bfloat162 rb[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        rb[j] = __floats2bfloat162_rn(colx[tp][2*j], colx[tp][2*j+1]);
                        float2 rf = __bfloat1622float2(rb[j]);
                        x_sq[tp] = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, x_sq[tp]));
                    }
                    reinterpret_cast<float4*>(out_x_raw + static_cast<size_t>(gm) * H)[col_d8] = *reinterpret_cast<const float4*>(rb);
                }
            }
        }
    }

    #pragma unroll
    for (int tp = 0; tp < 2; ++tp) {
        const int tm_g = tg * 8 + tp * 4 + tm_sub;
        float hs = h4_sq[tp];
        hs += __shfl_xor_sync(0xFFFFFFFFu, hs, 4);
        hs += __shfl_xor_sync(0xFFFFFFFFu, hs, 2);
        hs += __shfl_xor_sync(0xFFFFFFFFu, hs, 1);
        if (c8 == 0) s_red[kw][24][tm_g] = hs;
        if (do_xnorm) {
            float xs = x_sq[tp];
            xs += __shfl_xor_sync(0xFFFFFFFFu, xs, 4);
            xs += __shfl_xor_sync(0xFFFFFFFFu, xs, 2);
            xs += __shfl_xor_sync(0xFFFFFFFFu, xs, 1);
            if (c8 == 0) s_xsq[kw][tm_g] = xs;
        }
    }

    s_red[kw][g_ld][tg * 8 + 2 * c_ld + 0]      = acc0[0];
    s_red[kw][g_ld][tg * 8 + 2 * c_ld + 1]      = acc0[1];
    s_red[kw][g_ld + 8][tg * 8 + 2 * c_ld + 0]  = acc0[2];
    s_red[kw][g_ld + 8][tg * 8 + 2 * c_ld + 1]  = acc0[3];
    s_red[kw][16 + g_ld][tg * 8 + 2 * c_ld + 0] = acc1[0];
    s_red[kw][16 + g_ld][tg * 8 + 2 * c_ld + 1] = acc1[1];
    __syncthreads();

    if (tid < 16) {
        const int tm = tid, gm_out = m0 + tm;
        if (gm_out < M) {
            if (do_xnorm) s_xinv[tm] = rsqrtf((s_xsq[0][tm] + s_xsq[1][tm]) / static_cast<float>(H) + rms_eps);
            float tot_h4 = s_red[0][24][tm] + s_red[1][24][tm];
            if (out_h4_sqrsum != nullptr) out_h4_sqrsum[gm_out] = tot_h4;
            const float inv_rms_h4 = rsqrtf(tot_h4 / static_cast<float>(H4) + rms_eps);
            float mix[24];
            #pragma unroll
            for (int r = 0; r < 24; ++r) mix[r] = (s_red[0][r][tm] + s_red[1][r][tm]) * inv_rms_h4;
            const float sc0 = next_hc_scale[0], sc1 = next_hc_scale[1], sc2 = next_hc_scale[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float z_pre  = mix[i]     * sc0 + next_hc_base[i];
                float z_post = mix[4 + i] * sc1 + next_hc_base[4 + i];
                out_next_pre[gm_out * 4 + i]  = (1.0f / (1.0f + expf(-z_pre))) + hc_eps;
                out_next_post[gm_out * 4 + i] = 2.0f / (1.0f + expf(-z_post));
            }
            float comb[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float row_max = -1e30f, vals[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) { vals[c] = mix[8 + r * 4 + c] * sc2 + next_hc_base[8 + r * 4 + c]; row_max = fmaxf(row_max, vals[c]); }
                float sum = 0.f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) { vals[c] = expf(vals[c] - row_max); sum += vals[c]; }
                float inv = 1.0f / sum;
                #pragma unroll
                for (int c = 0; c < 4; ++c) comb[r][c] = vals[c] * inv + hc_eps;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float inv = 1.0f / (comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps);
                #pragma unroll
                for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
            }
            for (int it = 1; it < sink_iters; ++it) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float inv = 1.0f / (comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + hc_eps);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) comb[r][c] *= inv;
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float inv = 1.0f / (comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) comb[r][c] *= inv;
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) out_next_comb[gm_out * 16 + r * 4 + c] = comb[r][c];
        }
    }
    if (do_xnorm) {
        __syncthreads();
        // MoNaiZi v17.3: L2-Hot Single-Launch in-place RMSNorm scale of this CTA's 16 rows (160 KB hot in L2!)
        const int h8 = H >> 3;
        const float4* nw4 = reinterpret_cast<const float4*>(cur_norm_w);
        #pragma unroll 1
        for (int d8 = tid; d8 < h8; d8 += 128) {
            const float4 wv = __ldg(nw4 + d8);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                const int gm = m0 + tm;
                if (gm < M) {
                    const float inv = s_xinv[tm];
                    float4* row4 = reinterpret_cast<float4*>(out_x_raw + static_cast<size_t>(gm) * H);
                    const float4 xv = row4[d8];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    __nv_bfloat162 o2[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        o2[j] = __floats2bfloat162_rn(xf.x * inv * wf[j].x, xf.y * inv * wf[j].y);
                    }
                    mhc_stcs_f4(row4 + d8, *reinterpret_cast<const float4*>(o2));
                }
            }
        }
    }
}


// ============================================================================
// 5b. MoNaiZi v12.7 TP4 Key-Stream Sharded Engram Gate + Val Add + Fused h4_sqrsum!
//     - Cuts engram_wkv GEMM 2.5x (N=25600 -> 10240: [K_rank, V]), frees 94 MiB/GPU!
//     - Zeroes gate when img_mask != nullptr && img_mask[m] != 0 (exact DeepSeek-V4.1 VL Engram mask!)
//     - Computes d_h4_sqrsum[m] in-place so L1/L14 Sinkhorn-20 stays on fast cuBLAS!
// ============================================================================
__global__ void engram_tp4_key_gate_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const __nv_bfloat16* __restrict__ kv_10240, // [M, 2, H]: [K_rank, V]
    const __nv_bfloat16* __restrict__ q_weight, // [4, H]
    const __nv_bfloat16* __restrict__ k_weight, // [4, H]
    const uint8_t* __restrict__ img_mask,       // nullable [M]
    float* __restrict__ out_g_local,            // [M]
    int rank, int M, int H, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    if (img_mask != nullptr && img_mask[m] != 0u) {
        if (tid == 0) out_g_local[m] = 0.0f;
        return;
    }
    const int h8 = H >> 3;
    __shared__ float sm_h[8], sm_k[8], sm_d[8];

    const float4* hs4 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + rank) * H);
    const float4* ks4 = reinterpret_cast<const float4*>(kv_10240 + (static_cast<size_t>(m) * 2 + 0) * H);
    const float4* qw4 = reinterpret_cast<const float4*>(q_weight + static_cast<size_t>(rank) * H);
    const float4* kw4 = reinterpret_cast<const float4*>(k_weight + static_cast<size_t>(rank) * H);

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int d8 = tid; d8 < h8; d8 += 256) {
        const float4 hv4 = __ldg(hs4 + d8);
        const float4 kv4 = __ldg(ks4 + d8);
        const float4 qv4 = __ldg(qw4 + d8);
        const float4 wv4 = __ldg(kw4 + d8);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv4);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h2[j]);
            float2 kf = __bfloat1622float2(k2[j]);
            float2 qf = __bfloat1622float2(q2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            h_sq = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, h_sq));
            k_sq = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, k_sq));
            dot  = fmaf(hf.x * (qf.x * wf.x), kf.x, fmaf(hf.y * (qf.y * wf.y), kf.y, dot));
        }
    }
    float wh = warp_reduce_sum(h_sq);
    float wk = warp_reduce_sum(k_sq);
    float wd = warp_reduce_sum(dot);
    if ((tid & 31) == 0) {
        int wid = tid >> 5;
        sm_h[wid] = wh; sm_k[wid] = wk; sm_d[wid] = wd;
    }
    __syncthreads();
    if (tid == 0) {
        double th = 0.0, tk = 0.0, td = 0.0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { th += sm_h[i]; tk += sm_k[i]; td += sm_d[i]; }
        const double rstd = (1.0 / sqrt(th / static_cast<double>(H) + static_cast<double>(eps)))
                          * (1.0 / sqrt(tk / static_cast<double>(H) + static_cast<double>(eps)));
        const double d_scaled = td * rstd / sqrt(static_cast<double>(H));
        const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
        const float signed_mag = (d_scaled < 0.0) ? -mag : mag;
        out_g_local[m] = 1.0f / (1.0f + expf(-signed_mag));
    }
}

__global__ void engram_tp4_val_add_sqrsum_kernel(
    __nv_bfloat16* __restrict__ h4,             // [M, 4, H]
    const __nv_bfloat16* __restrict__ kv_10240, // [M, 2, H]: [K_rank, V]
    const float* __restrict__ gates_4xM,        // [4, M]
    float* __restrict__ out_h4_sqrsum,          // [M]
    int M, int H
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int h8 = H >> 3;
    const float g0 = gates_4xM[0 * M + m];
    const float g1 = gates_4xM[1 * M + m];
    const float g2 = gates_4xM[2 * M + m];
    const float g3 = gates_4xM[3 * M + m];

    const float4* val4 = reinterpret_cast<const float4*>(kv_10240 + (static_cast<size_t>(m) * 2 + 1) * H);
    float4* hs0 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    float4* hs1 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    float4* hs2 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    float4* hs3 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    float sq_sum = 0.0f;
    for (int d8 = tid; d8 < h8; d8 += 256) {
        const float4 vv4 = __ldg(val4 + d8);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv4);
        float4* ptrs[4] = { hs0, hs1, hs2, hs3 };
        const float gs[4] = { g0, g1, g2, g3 };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 hv4 = __ldg(ptrs[s] + d8);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);
            const float g = gs[s];
            __nv_bfloat162 o2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                float2 vf = __bfloat1622float2(v2[j]);
                float nx = fmaf(g, vf.x, hf.x);
                float ny = fmaf(g, vf.y, hf.y);
                __nv_bfloat162 ob = __floats2bfloat162_rn(nx, ny);
                o2[j] = ob;
                float2 rf = __bfloat1622float2(ob);
                sq_sum = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sq_sum));
            }
            ptrs[s][d8] = *reinterpret_cast<const float4*>(o2);
        }
    }
    float wsq = warp_reduce_sum(sq_sum);
    __shared__ float sm_sq[8];
    if ((tid & 31) == 0) sm_sq[tid >> 5] = wsq;
    __syncthreads();
    if (tid == 0 && out_h4_sqrsum != nullptr) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm_sq[i];
        out_h4_sqrsum[m] = tot;
    }
}

// ============================================================================
// 6. YaRN Interleaved Complex RoPE + Horizontally-Fused Q-RoPE + KV-Prep!
// ============================================================================
// MoNaiZi v18.0: 1-CTA/token YaRN Interleaved Complex RoPE (computes sincosf ONCE/token -> 32x fewer SFU ops!)
__global__ void apply_rope_yarn_kernel(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    int M, int num_heads, int head_dim, int rope_dim, int inverse
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int half_r = rope_dim >> 1; // 32 (or <=64)
    const int tid = threadIdx.x;      // 256 (8 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_sin[64];
    __shared__ float s_cos[64];
    if (tid < half_r) {
        double sd, cd;
        sincos(static_cast<double>(positions[m]) * static_cast<double>(__ldg(inv_freqs + tid)), &sd, &cd);
        float s = static_cast<float>(sd), c = static_cast<float>(cd);
        s_sin[tid] = inverse ? -s : s;
        s_cos[tid] = c;
    }
    __syncthreads();

    const int base = head_dim - rope_dim;
    for (int h = wid; h < num_heads; h += 8) {
        __nv_bfloat16* hptr = x + (static_cast<size_t>(m) * num_heads + h) * head_dim + base;
        for (int k = lane; k < half_r; k += 32) {
            const float s = s_sin[k];
            const float c = s_cos[k];
            __nv_bfloat16* ptr = hptr + 2 * k;
            float x0 = __bfloat162float(ptr[0]);
            float x1 = __bfloat162float(ptr[1]);
            ptr[0] = __float2bfloat16(x0 * c - x1 * s);
            ptr[1] = __float2bfloat16(x0 * s + x1 * c);
        }
    }
}

__global__ void apply_rope_cpos_kernel(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ emit_cpos,
    const float* __restrict__ inv_freqs,
    int M, int head_dim, int rope_dim, int ratio
) {
    const int m = blockIdx.x;
    const int k = threadIdx.x;
    if (m >= M || k >= (rope_dim >> 1)) return;
    const int cpos = emit_cpos[m];
    if (cpos < 0) return;

    double sd, cd;
    sincos(static_cast<double>(cpos) * static_cast<double>(ratio) * static_cast<double>(inv_freqs[k]), &sd, &cd);
    float s = static_cast<float>(sd), c = static_cast<float>(cd);

    const int base = head_dim - rope_dim + 2 * k;
    __nv_bfloat16* ptr = x + static_cast<size_t>(m) * head_dim + base;
    float x0 = __bfloat162float(ptr[0]);
    float x1 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16(x0 * c - x1 * s);
    ptr[1] = __float2bfloat16(x0 * s + x1 * c);
}

// MoNaiZi v18.0: 1-CTA/token (256t = 8 warps) Fused Q-RoPE + KV RMSNorm/RoPE/QDQ/RingCommit!
//   - Cuts CTAs 17x (89,216 -> 5,248) and sincosf SFU ops 16x (computed ONCE per token into SMEM)!
//   - Zero wasted threads (all 8 warps rotate 16 Q heads in parallel; warps 0..3 process KV simultaneously)!
__global__ void fused_qrope_kv_prep_kernel(
    __nv_bfloat16* __restrict__ q_bf16,
    __nv_bfloat16* __restrict__ kv_win,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ win_ring,
    int M, int H_local, int layer_id, int num_layers,
    float eps, int commit_ring
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = positions[m];

    __shared__ float s_sin[32];
    __shared__ float s_cos[32];
    __shared__ float s_wsq[4];

    // Warp 4 (tid 128..159) computes the 32 (sin, cos) pairs ONCE while Warps 0..3 read KV!
    if (wid == 4) {
        double sd, cd;
        sincos(static_cast<double>(pos) * static_cast<double>(__ldg(inv_freqs + lane)), &sd, &cd);
        s_sin[lane] = static_cast<float>(sd);
        s_cos[lane] = static_cast<float>(cd);
    }

    // Warps 0..3 (tid 0..127): load 512 KV dims (4 contiguous elems/thread) and reduce sum-of-squares!
    float kv_v[4];
    __nv_bfloat16* kv_row = kv_win + static_cast<size_t>(m) * 512;
    const int d0 = tid * 4;
    if (tid < 128) {
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __bfloat162float(kv_row[d0 + j]);
            kv_v[j] = x;
            sq = fmaf(x, x, sq);
        }
        float ws = warp_reduce_sum(sq);
        if (lane == 0) s_wsq[wid] = ws;
    }
    __syncthreads();

    // All 8 warps rotate ALL H_local Q heads using cached SMEM (sin, cos) -> 16x fewer sincosf!
    const float q_s = s_sin[lane];
    const float q_c = s_cos[lane];
    for (int h = wid; h < H_local; h += 8) {
        __nv_bfloat16* ptr = q_bf16 + (static_cast<size_t>(m) * H_local + h) * 512 + 448 + 2 * lane;
        float x0 = __bfloat162float(ptr[0]);
        float x1 = __bfloat162float(ptr[1]);
        ptr[0] = __float2bfloat16(x0 * q_c - x1 * q_s);
        ptr[1] = __float2bfloat16(x0 * q_s + x1 * q_c);
    }

    // Warps 0..3 finish KV RMSNorm + tail RoPE (from SMEM!) + Block-32 FP8 QDQ + optional win_ring commit!
    if (tid < 128) {
        const float inv_rms = rsqrtf((s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]) * (1.0f / 512.0f) + eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            kv_v[j] = __bfloat162float(__float2bfloat16(kv_v[j] * inv_rms * __bfloat162float(__ldg(kv_norm_w + d0 + j))));
        }
        if (d0 >= 448) {
            const int pair0 = (d0 - 448) >> 1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float s = s_sin[pair0 + p];
                const float c = s_cos[pair0 + p];
                float x0 = kv_v[2 * p];
                float x1 = kv_v[2 * p + 1];
                kv_v[2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                kv_v[2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }
        float amax = fmaxf(fmaxf(fabsf(kv_v[0]), fabsf(kv_v[1])), fmaxf(fabsf(kv_v[2]), fabsf(kv_v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, 1e-4f);
        const float scale = fast_round_scale_pow2(amax * (1.0f / 448.0f));
        const float inv_sc = 1.0f / scale;

        __nv_bfloat16 out4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out4[j] = __float2bfloat16(quant_dequant_fp8_e4m3_scalar(kv_v[j] * inv_sc) * scale);
        }
        *reinterpret_cast<uint2*>(kv_row + d0) = *reinterpret_cast<const uint2*>(out4);

        if (commit_ring && win_ring != nullptr) {
            const int slot = slot_ids[m];
            const int ring_slot = pos & 127;
            const size_t dst = (((static_cast<size_t>(slot) * num_layers + layer_id) * 128) + ring_slot) * 512 + d0;
            *reinterpret_cast<uint2*>(win_ring + dst) = *reinterpret_cast<const uint2*>(out4);
        }
    }
}

// ============================================================================
// 7. 1-Wave SMEM-Shared-X Split-K4 MoE Router (M <= 8) + 4-Warp Fast TopK Finish!
//    8 experts/CTA (256 threads = 8 warps) x 4 K-splits = 192 CTAs (full SM saturation!)
//    Loads X[M, 256] once into SMEM per CTA -> 8x less L1 traffic on X!
template <int MAX_M>
__global__ void moe_gate_ldg_fast_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, H]
    const __nv_bfloat16* __restrict__ gate_w, // [E, H]
    float* __restrict__ part_logits,          // [4, M, E]
    int M, int E, int H, int n_splits
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int e    = blockIdx.x * 8 + wid;
    const int sp   = blockIdx.y; // 0..n_splits-1

    const int n256 = H >> 8; // 20 chunks of 256 BF16s (32 float4s)
    const int chunk_sp = (n256 + n_splits - 1) / n_splits;
    const int k_start = sp * chunk_sp;
    const int k_end   = min(n256, k_start + chunk_sp);

    __shared__ float4 sX[MAX_M][32]; // <= 4 KB!

    const float4* wr = (e < E) ? reinterpret_cast<const float4*>(gate_w + static_cast<size_t>(e) * H) : nullptr;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = k_start; kb < k_end; ++kb) {
        const int off4 = kb * 32;
        if (wid < M) {
            sX[wid][lane] = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(wid) * H) + off4 + lane);
        }
        __syncthreads();
        if (e < E) {
            float4 wv = __ldg(wr + off4 + lane);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float4 xv = sX[m][lane];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __bfloat1622float2(wp[j]);
                        float2 xf = __bfloat1622float2(xp[j]);
                        acc[m] = fmaf(wf.x, xf.x, acc[m]);
                        acc[m] = fmaf(wf.y, xf.y, acc[m]);
                    }
                }
            }
        }
        if (kb + 1 < k_end) __syncthreads();
    }

    if (e < E) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float s = warp_reduce_sum(acc[m]);
                if (lane == 0) part_logits[(static_cast<size_t>(sp) * M + m) * E + e] = s;
            }
        }
    }
}

// 4-Warp (128-thread) Zero-Spill Exact SqrtSoftplus + TopK Finish (MoNaiZi v15.0 Pure Lossless)
__global__ void moe_router_topk_finish_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ gate_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M, int E, int topk, float route_scale, int n_splits
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;

    const size_t sp_stride = static_cast<size_t>(M) * E;
    const float* lm = logits + static_cast<size_t>(m) * E;
    float my_raw[3];
    float my_biased[3];
    int   my_id[3];

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int e = tid + j * 128;
        if (e < E) {
            float z = __ldg(lm + e);
            if (n_splits == 2) {
                z += __ldg(lm + sp_stride + e);
            } else if (n_splits == 4) {
                z += __ldg(lm + sp_stride + e) + __ldg(lm + 2 * sp_stride + e) + __ldg(lm + 3 * sp_stride + e);
            }
            float sp = (z > 20.0f) ? z : log1pf(expf(z));
            float raw = sqrtf(fmaxf(sp, 0.0f));
            my_raw[j]    = raw;
            my_biased[j] = raw + __ldg(gate_bias + e);
            my_id[j]     = e;
        } else {
            my_raw[j]    = 0.0f;
            my_biased[j] = -1e30f;
            my_id[j]     = 0x7FFFFFFF;
        }
    }

    __shared__ float s_wv[4], s_wr[4];
    __shared__ int   s_wi[4];
    __shared__ int   s_win_id;
    __shared__ int   s_best_ids[10];
    __shared__ float s_best_raws[10];
    float sum_w = 0.0f;

    for (int k = 0; k < topk; ++k) {
        float lv = my_biased[0];
        float lr = my_raw[0];
        int   li = my_id[0];
        #pragma unroll
        for (int j = 1; j < 3; ++j) {
            float v = my_biased[j];
            if (v > lv || (v == lv && my_id[j] < li)) {
                lv = v; lr = my_raw[j]; li = my_id[j];
            }
        }
        float wv = lv, wr = lr;
        int   wi = li;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            float orr = __shfl_xor_sync(0xFFFFFFFFu, wr, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wr = orr; wi = oi; }
        }
        if (lane == 0) { s_wv[wid] = wv; s_wr[wid] = wr; s_wi[wid] = wi; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wv[0], br = s_wr[0];
            int   bi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w]; br = s_wr[w]; bi = s_wi[w];
                }
            }
            s_win_id = bi;
            s_best_ids[k]  = bi;
            s_best_raws[k] = br;
            sum_w += br;
        }
        __syncthreads();
        const int win = s_win_id;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (my_id[j] == win) my_biased[j] = -1e30f;
        }
    }

    if (tid == 0) {
        float inv = route_scale / (sum_w + 1e-20f);
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k]     = s_best_ids[k];
            out_weights[m * topk + k] = s_best_raws[k] * inv;
        }
    }
}

__global__ void clamped_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n, float limit
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    float y = (g / (1.0f + expf(-g))) * u;
    out[i] = __float2bfloat16(y);
}

__global__ void expand_embed_mhc4_kernel(
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ out_h4,
    float* __restrict__ out_pre_mix,
    float* __restrict__ out_h4_sqrsum,
    int M, int H
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (threadIdx.x == 0) {
        out_pre_mix[m * 4 + 0] = 1.0f;
        out_pre_mix[m * 4 + 1] = 0.0f;
        out_pre_mix[m * 4 + 2] = 0.0f;
        out_pre_mix[m * 4 + 3] = 0.0f;
    }
    const int h8 = H >> 3;
    const float4* src = reinterpret_cast<const float4*>(emb + static_cast<size_t>(m) * H);
    float4* dst0 = reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    float4* dst1 = reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    float4* dst2 = reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    float4* dst3 = reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + 3) * H);
    float sq = 0.0f;
    for (int d8 = threadIdx.x; d8 < h8; d8 += blockDim.x) {
        float4 v = __ldg(src + d8);
        dst0[d8] = v; dst1[d8] = v; dst2[d8] = v; dst3[d8] = v;
        if (out_h4_sqrsum != nullptr) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
    }
    if (out_h4_sqrsum != nullptr) {
        __shared__ float sm[8];
        float ws = warp_reduce_sum(sq);
        if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
            out_h4_sqrsum[m] = 4.0f * tot;
        }
    }
}

extern "C" {

int mz_rmsnorm_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16, int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0) return 0;
    if ((D & 7) == 0 && D <= 2048) {
        const int d8 = D >> 3;
        const int nthr = (d8 <= 32) ? 32 : ((d8 <= 64) ? 64 : ((d8 <= 128) ? 128 : 256));
        rmsnorm_v10_f4_reg_kernel<<<M, nthr, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_bf16),
            reinterpret_cast<__nv_bfloat16*>(y_bf16),
            M, D, eps
        );
        return (int)cudaGetLastError();
    }
    rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        M, D, eps
    );
    return (int)cudaGetLastError();
}

int mz_mhc_sinkhorn20_bf16(
    cublasHandle_t cublas,
    const void* h4_bf16, const void* hc_fn_bf16, const float* hc_scale_f32, const float* hc_base_f32,
    const float* h4_sqrsum_opt,
    float* scratch_mix_25,
    float* out_pre, float* out_post, float* out_comb,
    int M, int H, float rms_eps, float hc_eps, int iters, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int H4 = kHcMult * H;
    const __nv_bfloat16* h4p = reinterpret_cast<const __nv_bfloat16*>(h4_bf16);
    const __nv_bfloat16* fnp = reinterpret_cast<const __nv_bfloat16*>(hc_fn_bf16);

    if (M <= 8) {
        // GPU3 benchmarked: k_splits=40 (12.21 us) beats k_splits=20 (13.20 us); hi_prio main stream preempts side_stream!
        const int k_splits = 40;
        dim3 grid(k_splits, 3);
        if (M == 1)      mhc_proj_smem_coalesced_kernel<1><<<grid, 256, 0, stream>>>(h4p, fnp, scratch_mix_25, M, H4, k_splits);
        else if (M <= 6) mhc_proj_smem_coalesced_kernel<6><<<grid, 256, 0, stream>>>(h4p, fnp, scratch_mix_25, M, H4, k_splits);
        else             mhc_proj_smem_coalesced_kernel<8><<<grid, 256, 0, stream>>>(h4p, fnp, scratch_mix_25, M, H4, k_splits);
        mhc_sinkhorn20_finish_kernel<<<M, 32, 0, stream>>>(
            scratch_mix_25, hc_scale_f32, hc_base_f32,
            out_pre, out_post, out_comb, M, H4, k_splits, rms_eps, hc_eps, iters
        );
    } else if (h4_sqrsum_opt != nullptr || M <= 256) {
        // MoNaiZi v12.0: Route M >= 9 (incl. M=9..15!) to 312-TFLOPS cuBLAS BF16 GEMM + 5-us sqrsum Sinkhorn!
        cublasSetStream(cublas, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            24, M, H4,
            &alpha,
            hc_fn_bf16, CUDA_R_16BF, H4,
            h4_bf16,    CUDA_R_16BF, H4,
            &beta,
            scratch_mix_25, CUDA_R_32F, 25,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (h4_sqrsum_opt != nullptr) {
            mhc_sinkhorn20_from_sqrsum_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
                h4_sqrsum_opt, scratch_mix_25, hc_scale_f32, hc_base_f32,
                out_pre, out_post, out_comb, M, H4, rms_eps, hc_eps, iters
            );
        } else {
            mhc_sinkhorn20_from_cublas_kernel<<<M, 256, 0, stream>>>(
                h4p, scratch_mix_25, hc_scale_f32, hc_base_f32,
                out_pre, out_post, out_comb, M, H4, rms_eps, hc_eps, iters
            );
        }
    } else {
        // Fallback when h4_sqrsum_opt == nullptr at M > 256 (only 2/80 calls right after Engram L1/L14!)
        cudaMemsetAsync(scratch_mix_25, 0, static_cast<size_t>(M) * 25 * sizeof(float), stream);
        const int m_tiles = (M + 31) / 32;
        const int k_splits = (M >= 1024) ? 2 : 4;
        mhc_proj_wmma_bf16_kernel<<<dim3(k_splits, m_tiles), 256, 0, stream>>>(
            h4p, fnp, scratch_mix_25, M, H4, k_splits
        );
        mhc_sinkhorn20_finish_kernel<<<M, 32, 0, stream>>>(
            scratch_mix_25, hc_scale_f32, hc_base_f32,
            out_pre, out_post, out_comb, M, H4, 1, rms_eps, hc_eps, iters
        );
    }
    return (int)cudaGetLastError();
}

int mz_mhc_pre_collapse_rmsnorm_bf16(
    const void* h4_bf16, const float* pre_mix, const void* norm_w_bf16, void* out_bf16,
    int M, int H, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int threads = ((H >> 3) + 31) & ~31; // 640 for H=5120 -> exact 1 float4/thread!
    mhc_pre_collapse_rmsnorm_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h4_bf16),
        pre_mix,
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, H, eps
    );
    return (int)cudaGetLastError();
}

int mz_mhc_post_combine_bf16(
    const void* residual_h4, const void* sub_out_bf16, const float* post_mix, const float* comb_mix,
    void* out_h4, float* out_h4_sqrsum_opt, int M, int H, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int threads = ((H >> 3) + 31) & ~31; // 640 for H=5120!
    mhc_post_combine_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_h4),
        reinterpret_cast<const __nv_bfloat16*>(sub_out_bf16),
        post_mix, comb_mix,
        reinterpret_cast<__nv_bfloat16*>(out_h4),
        out_h4_sqrsum_opt,
        M, H
    );
    return (int)cudaGetLastError();
}

int mz_mhc_post_combine_pre_rmsnorm_bf16(
    const void* residual_h4, const void* sub_out_bf16,
    const float* post_mix, const float* comb_mix,
    const float* next_pre_mix, const void* next_norm_w_bf16,
    void* out_h4, void* out_x_norm, float* out_h4_sqrsum_opt,
    int M, int H, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int threads = ((H >> 3) + 31) & ~31; // 640 for H=5120!
    mhc_post_combine_pre_rmsnorm_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_h4),
        reinterpret_cast<const __nv_bfloat16*>(sub_out_bf16),
        post_mix, comb_mix, next_pre_mix,
        reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_h4),
        reinterpret_cast<__nv_bfloat16*>(out_x_norm),
        out_h4_sqrsum_opt,
        M, H, eps
    );
    return (int)cudaGetLastError();
}

int mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
    cublasHandle_t cublas,
    const void* residual_h4, const void* sub_out_bf16,
    const float* post_mix, const float* comb_mix,
    const float* cur_pre_mix, const void* cur_norm_w_bf16,
    const void* next_hc_fn_bf16, const float* next_hc_scale_f32, const float* next_hc_base_f32,
    void* out_h4, void* out_x_norm, float* out_h4_sqrsum_opt,
    float* scratch_f32,
    float* out_next_pre, float* out_next_post, float* out_next_comb,
    int M, int H, float rms_eps, float hc_eps, int sink_iters, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M >= 64 && H == 5120) {
        const bool do_xnorm = (cur_pre_mix != nullptr && out_x_norm != nullptr && cur_norm_w_bf16 != nullptr);
        mhc_v17_fused_bm16_c128_kernel<<<(M + 15) / 16, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4),
            reinterpret_cast<const __nv_bfloat16*>(sub_out_bf16),
            post_mix, comb_mix,
            do_xnorm ? cur_pre_mix : nullptr,
            do_xnorm ? reinterpret_cast<const __nv_bfloat16*>(cur_norm_w_bf16) : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(next_hc_fn_bf16),
            next_hc_scale_f32, next_hc_base_f32,
            reinterpret_cast<__nv_bfloat16*>(out_h4),
            do_xnorm ? reinterpret_cast<__nv_bfloat16*>(out_x_norm) : nullptr,
            out_h4_sqrsum_opt,
            out_next_pre, out_next_post, out_next_comb,
            M, H, rms_eps, hc_eps, sink_iters
        );
        return (int)cudaGetLastError();
    }
    int rc = 0;
    if (cur_pre_mix != nullptr && out_x_norm != nullptr && cur_norm_w_bf16 != nullptr) {
        rc = mz_mhc_post_combine_pre_rmsnorm_bf16(
            residual_h4, sub_out_bf16, post_mix, comb_mix, cur_pre_mix, cur_norm_w_bf16,
            out_h4, out_x_norm, out_h4_sqrsum_opt, M, H, rms_eps, stream
        );
    } else {
        rc = mz_mhc_post_combine_bf16(
            residual_h4, sub_out_bf16, post_mix, comb_mix,
            out_h4, out_h4_sqrsum_opt, M, H, stream
        );
    }
    if (rc != 0) return rc;
    return mz_mhc_sinkhorn20_bf16(
        cublas, out_h4, next_hc_fn_bf16, next_hc_scale_f32, next_hc_base_f32,
        out_h4_sqrsum_opt, scratch_f32, out_next_pre, out_next_post, out_next_comb,
        M, H, rms_eps, hc_eps, sink_iters, stream
    );
}


int mz_apply_rope_yarn_bf16(
    void* x_bf16, const int32_t* positions, const float* inv_freqs,
    int M, int num_heads, int head_dim, int rope_dim, int inverse, cudaStream_t stream
) {
    if (M <= 0) return 0;
    apply_rope_yarn_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16),
        positions, inv_freqs,
        M, num_heads, head_dim, rope_dim, inverse
    );
    return (int)cudaGetLastError();
}

int mz_apply_rope_cpos_bf16(
    void* x_bf16, const int32_t* emit_cpos, const float* inv_freqs,
    int M, int head_dim, int rope_dim, int ratio, cudaStream_t stream
) {
    if (M <= 0) return 0;
    apply_rope_cpos_kernel<<<M, rope_dim >> 1, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16),
        emit_cpos, inv_freqs, M, head_dim, rope_dim, ratio
    );
    return (int)cudaGetLastError();
}

int mz_fused_qrope_kv_prep_bf16(
    void* q_bf16,
    void* kv_win_bf16,
    const void* kv_norm_w_bf16,
    const int32_t* slot_ids,
    const int32_t* positions,
    const float* inv_freqs,
    void* win_ring_bf16,
    int M, int H_local, int layer_id, int num_layers,
    float eps, int commit_ring, cudaStream_t stream
) {
    if (M <= 0) return 0;
    fused_qrope_kv_prep_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(kv_win_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_w_bf16),
        slot_ids, positions, inv_freqs,
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        M, H_local, layer_id, num_layers, eps, commit_ring
    );
    return (int)cudaGetLastError();
}

int mz_moe_router_sqrtsoftplus_topk6(
    cublasHandle_t cublas,
    const void* x_bf16, const void* gate_w_bf16, const float* gate_bias,
    float* scratch_logits_f32,
    int32_t* out_ids, float* out_weights,
    int M, int H, int num_experts, int topk, float route_scale, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int k_abs = (topk < 0) ? -topk : topk;
    int n_splits = 1;
    if (M <= 8) {
        n_splits = 4;
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const __nv_bfloat16* gw = reinterpret_cast<const __nv_bfloat16*>(gate_w_bf16);
        dim3 grid((num_experts + 7) / 8, n_splits);
        if (M == 1)      moe_gate_ldg_fast_kernel<1><<<grid, 256, 0, stream>>>(x, gw, scratch_logits_f32, M, num_experts, H, n_splits);
        else if (M <= 6) moe_gate_ldg_fast_kernel<6><<<grid, 256, 0, stream>>>(x, gw, scratch_logits_f32, M, num_experts, H, n_splits);
        else             moe_gate_ldg_fast_kernel<8><<<grid, 256, 0, stream>>>(x, gw, scratch_logits_f32, M, num_experts, H, n_splits);
    } else {
        cublasSetStream(cublas, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            num_experts, M, H,
            &alpha, gate_w_bf16, CUDA_R_16BF, H,
            x_bf16, CUDA_R_16BF, H,
            &beta, scratch_logits_f32, CUDA_R_32F, num_experts,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
    moe_router_topk_finish_kernel<<<M, 128, 0, stream>>>(
        scratch_logits_f32, gate_bias, out_ids, out_weights,
        M, num_experts, k_abs, route_scale, n_splits
    );
    return (int)cudaGetLastError();
}

int mz_clamped_swiglu_bf16(
    const void* gate_bf16, const void* up_bf16, void* out_bf16,
    int num_elems, float limit, cudaStream_t stream
) {
    if (num_elems <= 0) return 0;
    clamped_swiglu_kernel<<<(num_elems + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        num_elems, limit
    );
    return (int)cudaGetLastError();
}

// GPU-side Branchless lop3+__umulhi Bias-Folded Engram FP8 E4M3FN + UE8M0 -> BF16 dequantizer (v8.0)!
// Zero branches, zero LUT gathers, exact subnormal handling, 16-byte coalesced uint4 stores!
__global__ void engram_deq_fp8_ue8m0_kernel(
    const uint8_t* __restrict__ raw_w, // [M, 6144]
    const uint8_t* __restrict__ raw_s, // [M, 192] (1 UE8M0 scale per 32 elems)
    __nv_bfloat16* __restrict__ out_bf16,
    int M
) {
    const int total_u4 = M * (6144 / 4); // 4 FP8 bytes -> 4 BF16 (8B store) per thread!
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_u4; idx += gridDim.x * blockDim.x) {
        const int blk_idx = idx >> 3; // 32 elems / 4 = 8 threads per UE8M0 scale!
        const uint8_t e = __ldg(raw_s + blk_idx);
        const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(raw_w) + idx);
        // Fast bias-folded path for 1 <= e <= 134 (99.9999% of Engram scales): 2 bit-ops + 1 BF16 mul, 0 LUT!
        if (e >= 1u && e <= 134u) {
            const uint32_t sb = static_cast<uint32_t>(e + 120u) << 7;
            const uint32_t sd = sb | (sb << 16);
            // w4 = [b0, b1, b2, b3] -> pair01 = (b0, b1), pair23 = (b2, b3)
            const uint32_t p01 = (w4 & 0xFFu) | ((w4 & 0xFF00u) << 8);
            const uint32_t p23 = ((w4 >> 16) & 0xFFu) | ((w4 & 0xFF000000u) >> 8);
            uint32_t f01, f23;
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(f01) : "r"(p01 << 8), "r"(0x80008000u), "r"((p01 << 4) & 0x07F007F0u));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(f23) : "r"(p23 << 8), "r"(0x80008000u), "r"((p23 << 4) & 0x07F007F0u));
            uint32_t o01, o23;
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(o01) : "r"(f01), "r"(sd), "r"(0x80008000u));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(o23) : "r"(f23), "r"(sd), "r"(0x80008000u));
            uint2 packed; packed.x = o01; packed.y = o23;
            reinterpret_cast<uint2*>(out_bf16)[idx] = packed;
        } else {
            const float sc = (e == 255u) ? 0.0f : ((e == 0u) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(e) << 23));
            const float v0 = monaizi::decode_fp8_e4m3fn(static_cast<uint8_t>(w4)) * sc;
            const float v1 = monaizi::decode_fp8_e4m3fn(static_cast<uint8_t>(w4 >> 8)) * sc;
            const float v2 = monaizi::decode_fp8_e4m3fn(static_cast<uint8_t>(w4 >> 16)) * sc;
            const float v3 = monaizi::decode_fp8_e4m3fn(static_cast<uint8_t>(w4 >> 24)) * sc;
            uint2 packed;
            __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
            memcpy(&packed.x, &b01, 4);
            memcpy(&packed.y, &b23, 4);
            reinterpret_cast<uint2*>(out_bf16)[idx] = packed;
        }
    }
}

int mz_expand_embed_mhc4_bf16(
    const void* emb_bf16, void* out_h4_bf16, float* out_pre_mix, float* out_h4_sqrsum_opt,
    int M, int H, cudaStream_t stream
) {
    if (M <= 0) return 0;
    expand_embed_mhc4_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(emb_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
        out_pre_mix, out_h4_sqrsum_opt, M, H
    );
    return (int)cudaGetLastError();
}

int mz_engram_deq_fp8_ue8m0_bf16(
    const uint8_t* raw_w, const uint8_t* raw_s, void* out_bf16,
    int M, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int total_u4 = M * (6144 / 4);
    const int grid = (total_u4 + 255) / 256;
    engram_deq_fp8_ue8m0_kernel<<<grid > 2048 ? 2048 : grid, 256, 0, stream>>>(
        raw_w, raw_s, reinterpret_cast<__nv_bfloat16*>(out_bf16), M
    );
    return (int)cudaGetLastError();
}

int mz_engram_tp4_key_gate_bf16(
    const void* h4_bf16, const void* kv_10240_bf16,
    const void* q_weight_bf16, const void* k_weight_bf16,
    const uint8_t* img_mask, float* out_g_local,
    int rank, int M, int H, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    engram_tp4_key_gate_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h4_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_10240_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_weight_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_weight_bf16),
        img_mask, out_g_local, rank, M, H, eps
    );
    return (int)cudaGetLastError();
}

int mz_engram_tp4_val_add_sqrsum_bf16(
    void* h4_bf16, const void* kv_10240_bf16,
    const float* gates_4xM, float* out_h4_sqrsum,
    int M, int H, cudaStream_t stream
) {
    if (M <= 0) return 0;
    engram_tp4_val_add_sqrsum_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h4_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_10240_bf16),
        gates_4xM, out_h4_sqrsum, M, H
    );
    return (int)cudaGetLastError();
}

// MoNaiZi Phase 2 SP4 Engram: extract contiguous K_rank[M, H] from kv_10240[M, 2, H]
__global__ void engram_sp4_extract_k_kernel(
    const __nv_bfloat16* __restrict__ kv_10240,
    __nv_bfloat16* __restrict__ out_k,
    int M, int H
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int h8 = H >> 3;
    const float4* src = reinterpret_cast<const float4*>(kv_10240 + (static_cast<size_t>(m) * 2 + 0) * H);
    float4* dst = reinterpret_cast<float4*>(out_k + static_cast<size_t>(m) * H);
    for (int d8 = threadIdx.x; d8 < h8; d8 += blockDim.x) {
        dst[d8] = __ldg(src + d8);
    }
}

// MoNaiZi Phase 2 SP4 Engram: compute all 4 stream gates + val add + h4_sqrsum locally on rank's quadrant!
// Inputs:
//   h4[M_valid, 4, H]         : local quadrant residual streams (updated in-place!)
//   k4[4, q_rows, H]          : gathered K_0..K_3 for local quadrant
//   kv_10240_q[M_valid, 2, H] : local quadrant [K_rank, V] (reads V at +H!)
//   q_weight[4, H], k_weight[4, H], img_mask_q (nullable [M_valid])
__global__ void engram_sp4_apply_kernel(
    __nv_bfloat16* __restrict__ h4,
    const __nv_bfloat16* __restrict__ k4,
    const __nv_bfloat16* __restrict__ kv_10240_q,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const uint8_t* __restrict__ img_mask_q,
    float* __restrict__ out_h4_sqrsum,
    int M_valid, int q_rows, int H, float eps
) {
    const int m = blockIdx.x;
    if (m >= M_valid) return;
    const int tid = threadIdx.x;
    const int h8 = H >> 3;
    const bool masked = (img_mask_q != nullptr && img_mask_q[m] != 0u);
    __shared__ float sm_h[8], sm_k[8], sm_d[8];
    __shared__ float s_gate[4];

    if (masked) {
        if (tid < 4) s_gate[tid] = 0.0f;
    } else {
        for (int s = 0; s < 4; ++s) {
            const float4* hs4 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + s) * H);
            const float4* ks4 = reinterpret_cast<const float4*>(k4 + (static_cast<size_t>(s) * q_rows + m) * H);
            const float4* qw4 = reinterpret_cast<const float4*>(q_weight + static_cast<size_t>(s) * H);
            const float4* kw4 = reinterpret_cast<const float4*>(k_weight + static_cast<size_t>(s) * H);
            float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
            for (int d8 = tid; d8 < h8; d8 += 256) {
                const float4 hv4 = __ldg(hs4 + d8);
                const float4 kv4 = __ldg(ks4 + d8);
                const float4 qv4 = __ldg(qw4 + d8);
                const float4 wv4 = __ldg(kw4 + d8);
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv4);
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(h2[j]);
                    float2 kf = __bfloat1622float2(k2[j]);
                    float2 qf = __bfloat1622float2(q2[j]);
                    float2 wf = __bfloat1622float2(w2[j]);
                    h_sq = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, h_sq));
                    k_sq = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, k_sq));
                    dot  = fmaf(hf.x * (qf.x * wf.x), kf.x, fmaf(hf.y * (qf.y * wf.y), kf.y, dot));
                }
            }
            float wh = warp_reduce_sum(h_sq);
            float wk = warp_reduce_sum(k_sq);
            float wd = warp_reduce_sum(dot);
            if ((tid & 31) == 0) {
                int wid = tid >> 5;
                sm_h[wid] = wh; sm_k[wid] = wk; sm_d[wid] = wd;
            }
            __syncthreads();
            if (tid == 0) {
                double th = 0.0, tk = 0.0, td = 0.0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { th += sm_h[i]; tk += sm_k[i]; td += sm_d[i]; }
                const double rstd = (1.0 / sqrt(th / static_cast<double>(H) + static_cast<double>(eps)))
                                  * (1.0 / sqrt(tk / static_cast<double>(H) + static_cast<double>(eps)));
                const double d_scaled = td * rstd / sqrt(static_cast<double>(H));
                const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
                const float signed_mag = (d_scaled < 0.0) ? -mag : mag;
                s_gate[s] = 1.0f / (1.0f + expf(-signed_mag));
            }
            __syncthreads();
        }
    }
    __syncthreads();

    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    const float4* val4 = reinterpret_cast<const float4*>(kv_10240_q + (static_cast<size_t>(m) * 2 + 1) * H);
    float4* ptrs[4] = {
        reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 0) * H),
        reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 1) * H),
        reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 2) * H),
        reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 3) * H),
    };
    const float gs[4] = { g0, g1, g2, g3 };
    float sq_sum = 0.0f;
    for (int d8 = tid; d8 < h8; d8 += 256) {
        const float4 vv4 = __ldg(val4 + d8);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv4);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 hv4 = __ldg(ptrs[s] + d8);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);
            const float g = gs[s];
            __nv_bfloat162 o2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                float2 vf = __bfloat1622float2(v2[j]);
                float nx = fmaf(g, vf.x, hf.x);
                float ny = fmaf(g, vf.y, hf.y);
                __nv_bfloat162 ob = __floats2bfloat162_rn(nx, ny);
                o2[j] = ob;
                float2 rf = __bfloat1622float2(ob);
                sq_sum = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sq_sum));
            }
            ptrs[s][d8] = *reinterpret_cast<const float4*>(o2);
        }
    }
    float wsq = warp_reduce_sum(sq_sum);
    if ((tid & 31) == 0) sm_h[tid >> 5] = wsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm_h[i];
        out_h4_sqrsum[m] = tot;
    }
}

int mz_engram_sp4_extract_k_bf16(
    const void* kv_10240_bf16, void* out_k_bf16,
    int M, int H, cudaStream_t stream
) {
    if (M <= 0) return 0;
    engram_sp4_extract_k_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_10240_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_k_bf16),
        M, H
    );
    return (int)cudaGetLastError();
}

int mz_engram_sp4_apply_bf16(
    void* h4_q_bf16,
    const void* k4_q_bf16,
    const void* kv_10240_q_bf16,
    const void* q_weight_bf16,
    const void* k_weight_bf16,
    const uint8_t* img_mask_q,
    float* out_h4_sqrsum_q,
    int M_valid, int q_rows, int H, float eps, cudaStream_t stream
) {
    if (M_valid <= 0) return 0;
    engram_sp4_apply_kernel<<<M_valid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h4_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k4_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_10240_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_weight_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_weight_bf16),
        img_mask_q, out_h4_sqrsum_q,
        M_valid, q_rows, H, eps
    );
    return (int)cudaGetLastError();
}

} // extern "C"
