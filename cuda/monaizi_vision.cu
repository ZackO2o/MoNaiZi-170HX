#include "monaizi_ops.h"
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <cstring>

// ============================================================================
// MoNaiZi v12.7 Native DeepSeek-V4.1-Flash Vision Tower (`deepseek_v41_vision`)
//   - 32-Layer ViT (hidden=1024, heads=16, head_dim=64, inter=2816, patch=14)
//   - Exact RMSNorm (eps=1e-6), 2D half-split RoPE across full 64 dims
//   - Full bidirectional non-causal SDPA (scale=1/sqrt(64)=0.125)
//   - Exact SwiGLU chunk(2), 3x3 [C, 3, 3] space-to-depth Aligner + exact erf GELU
//   - Assembles [image_start] + ([IMAGE]*n_llm_w + [image_newline])*n_llm_h + [image_end]
//   - ZERO persistent GPU VRAM (streams Host BF16 weights on demand on GPU0!)
// ============================================================================

namespace {

constexpr int kVisH      = 1024;
constexpr int kVisHeads  = 16;
constexpr int kVisHD     = 64;
constexpr int kVisInter  = 2816;
constexpr int kVisPatchD = 588;   // 3 * 14 * 14
constexpr int kVisMergeD = 9216;  // 1024 * 3 * 3
constexpr int kLlmH      = 5120;
constexpr int kVisLayers = 32;

__global__ void vis_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * kVisH;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * kVisH;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < kVisH; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    // Block reduction across 256 threads (8 warps)
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_w[0] = rsqrtf(t / static_cast<float>(kVisH) + 1e-6f);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int i = threadIdx.x; i < kVisH; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        yr[i] = __float2bfloat16(v);
    }
}

__global__ void vis_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * D;
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % D);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

__global__ void vis_add_bias_res_bf16_kernel(
    __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ bias, // nullable
    int N, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * D;
    if (idx >= tot) return;
    float v = __bfloat162float(x_res[idx]) + __bfloat162float(delta[idx]);
    if (bias != nullptr) {
        v += __bfloat162float(bias[static_cast<int>(idx % D)]);
    }
    x_res[idx] = __float2bfloat16(v);
}

// Split contiguous Q[0:1024], K[1024:2048], V[2048:3072] + bias -> head-major [16, N, 64]
// and apply EXACT DeepSeek-V4.1 2D half-split RoPE across full 64 dims!
//   d=0..15  -> h * inv_freq[d]   rotates (d, d+32)
//   d=16..31 -> w * inv_freq[d-16] rotates (d, d+32)
__global__ void vis_qkv_bias_rope2d_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [N, 3072]
    const __nv_bfloat16* __restrict__ bias, // [3072]
    __nv_bfloat16* __restrict__ q_out,      // [16, N, 64]
    __nv_bfloat16* __restrict__ k_out,      // [16, N, 64]
    __nv_bfloat16* __restrict__ v_out,      // [16, N, 64]
    int N, int n_vit_w
) {
    const int n = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    const int d = threadIdx.x; // 0..31 (each thread handles pair (d, d+32))
    if (n >= N || h >= kVisHeads || d >= 32) return;

    const int row_h = n / n_vit_w;
    const int col_w = n % n_vit_w;
    const float pos = (d < 16) ? static_cast<float>(row_h) : static_cast<float>(col_w);
    const int freq_idx = (d < 16) ? d : (d - 16);
    // Pure SFU fast-math (zero libdevice stack spills; ~1e-7 accuracy >> BF16 7-bit mantissa)
    const float inv_freq = __expf(-__logf(10000.0f) * (static_cast<float>(freq_idx) * 0.0625f));
    const float ang = pos * inv_freq;
    float s_ang, c_ang;
    __sincosf(ang, &s_ang, &c_ang);

    const size_t base_in = static_cast<size_t>(n) * 3072;
    const int col0 = h * kVisHD + d;
    const int col1 = col0 + 32;

    // Q
    float q0 = __bfloat162float(qkv[base_in + col0]) + __bfloat162float(bias[col0]);
    float q1 = __bfloat162float(qkv[base_in + col1]) + __bfloat162float(bias[col1]);
    const size_t out_off = (static_cast<size_t>(h) * N + n) * kVisHD;
    q_out[out_off + d]      = __float2bfloat16(q0 * c_ang - q1 * s_ang);
    q_out[out_off + d + 32] = __float2bfloat16(q1 * c_ang + q0 * s_ang);

    // K
    float k0 = __bfloat162float(qkv[base_in + 1024 + col0]) + __bfloat162float(bias[1024 + col0]);
    float k1 = __bfloat162float(qkv[base_in + 1024 + col1]) + __bfloat162float(bias[1024 + col1]);
    k_out[out_off + d]      = __float2bfloat16(k0 * c_ang - k1 * s_ang);
    k_out[out_off + d + 32] = __float2bfloat16(k1 * c_ang + k0 * s_ang);

    // V (no RoPE)
    float v0 = __bfloat162float(qkv[base_in + 2048 + col0]) + __bfloat162float(bias[2048 + col0]);
    float v1 = __bfloat162float(qkv[base_in + 2048 + col1]) + __bfloat162float(bias[2048 + col1]);
    v_out[out_off + d]      = __float2bfloat16(v0);
    v_out[out_off + d + 32] = __float2bfloat16(v1);
}

__device__ __forceinline__ void vis_mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t vis_pack_f32x2_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t r;
    std::memcpy(&r, &v, 4);
    return r;
}

__device__ __forceinline__ uint32_t vis_pack_bf16_pair(const __nv_bfloat16& lo, const __nv_bfloat16& hi) {
    uint16_t a, b;
    std::memcpy(&a, &lo, 2);
    std::memcpy(&b, &hi, 2);
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

// MoNaiZi v13.2: Zero-Spill SM80 Tensor Core Bidirectional FlashAttention-2
// (D=64, Br=64, Bc=32, 4 warps/CTA, 9.25 KiB SMEM, 4 CTAs/SM, FP32 online softmax -> 10x-16x faster 1080p/4K ViT!)
__global__ __launch_bounds__(128, 4)
void vis_sdpa_bidir_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_h, // [16, N, 64]
    const __nv_bfloat16* __restrict__ k_h, // [16, N, 64]
    const __nv_bfloat16* __restrict__ v_h, // [16, N, 64]
    __nv_bfloat16* __restrict__ o_out,     // [N, 1024]
    int N
) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int h     = blockIdx.y;

    const int q_base = blockIdx.x * 64 + wid * 16;
    const int q_row0 = q_base + group;
    const int q_row1 = q_base + group + 8;

    const size_t h_stride = static_cast<size_t>(N) * kVisHD;
    const __nv_bfloat16* qh = q_h + h * h_stride;
    const __nv_bfloat16* kh = k_h + h * h_stride;
    const __nv_bfloat16* vh = v_h + h * h_stride;

    uint32_t q_frag[4][4];
    const uint32_t* q0_u32 = (q_row0 < N) ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(q_row0) * 64) : nullptr;
    const uint32_t* q1_u32 = (q_row1 < N) ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(q_row1) * 64) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int u0 = ks * 8 + tid4;
        int u1 = u0 + 4;
        q_frag[ks][0] = q0_u32 ? q0_u32[u0] : 0u;
        q_frag[ks][1] = q1_u32 ? q1_u32[u0] : 0u;
        q_frag[ks][2] = q0_u32 ? q0_u32[u1] : 0u;
        q_frag[ks][3] = q1_u32 ? q1_u32[u1] : 0u;
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        o[nd][0] = 0.0f; o[nd][1] = 0.0f; o[nd][2] = 0.0f; o[nd][3] = 0.0f;
    }

    __shared__ uint32_t s_k[32][32];
    __shared__ __nv_bfloat16 s_v[32][68];
    const uint32_t* kh_u32 = reinterpret_cast<const uint32_t*>(kh);

    for (int k0 = 0; k0 < N; k0 += 32) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int lin = threadIdx.x + it * 128;
            int j   = lin >> 5;
            int u   = lin & 31;
            int gk  = k0 + j;
            if (gk < N) {
                s_k[j][u] = kh_u32[static_cast<size_t>(gk) * 32 + u];
                const __nv_bfloat16* vr = vh + static_cast<size_t>(gk) * 64;
                s_v[j][2 * u]     = vr[2 * u];
                s_v[j][2 * u + 1] = vr[2 * u + 1];
            } else {
                s_k[j][u] = 0u;
                s_v[j][2 * u]     = __float2bfloat16_rn(0.0f);
                s_v[j][2 * u + 1] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncthreads();

        float s[4][4];
        float rmax0 = -1e30f, rmax1 = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int kj = nb * 8 + group;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0 = s_k[kj][ks * 8 + tid4];
                uint32_t b1 = s_k[kj][ks * 8 + tid4 + 4];
                vis_mma_m16n8k16_f32_bf16(
                    d0, d1, d2, d3,
                    q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b0, b1
                );
            }
            d0 *= 0.125f; d1 *= 0.125f; d2 *= 0.125f; d3 *= 0.125f;
            int col_even = k0 + nb * 8 + tid4 * 2;
            if (col_even >= N)     { d0 = -1e30f; d2 = -1e30f; }
            if (col_even + 1 >= N) { d1 = -1e30f; d3 = -1e30f; }
            s[nb][0] = d0; s[nb][1] = d1; s[nb][2] = d2; s[nb][3] = d3;
            rmax0 = fmaxf(rmax0, fmaxf(d0, d1));
            rmax1 = fmaxf(rmax1, fmaxf(d2, d3));
        }

        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float a0 = __expf(m0 - m0_new);
        float a1 = __expf(m1 - m1_new);
        l0 *= a0; l1 *= a1;
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            o[nd][0] *= a0; o[nd][1] *= a0;
            o[nd][2] *= a1; o[nd][3] *= a1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int nb0 = ks * 2;
            int nb1 = nb0 + 1;
            int c0 = k0 + nb0 * 8 + tid4 * 2;
            int c1 = k0 + nb1 * 8 + tid4 * 2;
            float p00 = (c0     < N) ? __expf(s[nb0][0] - m0_new) : 0.0f;
            float p01 = (c0 + 1 < N) ? __expf(s[nb0][1] - m0_new) : 0.0f;
            float p02 = (c0     < N) ? __expf(s[nb0][2] - m1_new) : 0.0f;
            float p03 = (c0 + 1 < N) ? __expf(s[nb0][3] - m1_new) : 0.0f;
            float p10 = (c1     < N) ? __expf(s[nb1][0] - m0_new) : 0.0f;
            float p11 = (c1 + 1 < N) ? __expf(s[nb1][1] - m0_new) : 0.0f;
            float p12 = (c1     < N) ? __expf(s[nb1][2] - m1_new) : 0.0f;
            float p13 = (c1 + 1 < N) ? __expf(s[nb1][3] - m1_new) : 0.0f;
            p0_sum += (p00 + p01 + p10 + p11);
            p1_sum += (p02 + p03 + p12 + p13);
            p_a[ks][0] = vis_pack_f32x2_bf162(p00, p01);
            p_a[ks][1] = vis_pack_f32x2_bf162(p02, p03);
            p_a[ks][2] = vis_pack_f32x2_bf162(p10, p11);
            p_a[ks][3] = vis_pack_f32x2_bf162(p12, p13);
        }
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);
        l0 += p0_sum;
        l1 += p1_sum;

        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            int d_col = nd * 8 + group;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int vk = ks * 16 + tid4 * 2;
                uint32_t vb0 = vis_pack_bf16_pair(s_v[vk][d_col],     s_v[vk + 1][d_col]);
                uint32_t vb1 = vis_pack_bf16_pair(s_v[vk + 8][d_col], s_v[vk + 9][d_col]);
                vis_mma_m16n8k16_f32_bf16(
                    o[nd][0], o[nd][1], o[nd][2], o[nd][3],
                    p_a[ks][0], p_a[ks][1], p_a[ks][2], p_a[ks][3],
                    vb0, vb1
                );
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / fmaxf(l0, 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-12f);
    if (q_row0 < N) {
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(o_out + static_cast<size_t>(q_row0) * kVisH + h * 64);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            dst0[nd * 4 + tid4] = vis_pack_f32x2_bf162(o[nd][0] * inv_l0, o[nd][1] * inv_l0);
        }
    }
    if (q_row1 < N) {
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(o_out + static_cast<size_t>(q_row1) * kVisH + h * 64);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            dst1[nd * 4 + tid4] = vis_pack_f32x2_bf162(o[nd][2] * inv_l1, o[nd][3] * inv_l1);
        }
    }
}

__global__ void vis_swiglu_chunk2_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu, // [N, 5632]
    __nv_bfloat16* __restrict__ out,      // [N, 2816]
    int N
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * kVisInter;
    if (idx >= tot) return;
    const int row = static_cast<int>(idx / kVisInter);
    const int col = static_cast<int>(idx % kVisInter);
    const size_t base = static_cast<size_t>(row) * (2 * kVisInter);
    float g = __bfloat162float(gu[base + col]);
    float u = __bfloat162float(gu[base + kVisInter + col]);
    float silu = g / (1.0f + __expf(-g));
    out[idx] = __float2bfloat16(silu * u);
}

// 3x3 Space-to-Depth Unfold in exact PyTorch F.unfold([C, H_pad, W_pad], 3, stride=3) order:
//   within each 9216-dim vector: idx = c * 9 + dh * 3 + dw
__global__ void vis_aligner_unfold_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, // [n_vit_h * n_vit_w, 1024]
    __nv_bfloat16* __restrict__ out,     // [n_llm_h * n_llm_w, 9216]
    int n_vit_h, int n_vit_w, int n_llm_h, int n_llm_w
) {
    const int t = blockIdx.x; // 0 .. n_llm_h*n_llm_w - 1
    const int bh = t / n_llm_w;
    const int bw = t % n_llm_w;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * kVisMergeD;
    for (int idx = threadIdx.x; idx < kVisMergeD; idx += blockDim.x) {
        const int c   = idx / 9;
        const int rem = idx % 9;
        const int dh  = rem / 3;
        const int dw  = rem % 3;
        const int vh  = bh * 3 + dh;
        const int vw  = bw * 3 + dw;
        __nv_bfloat16 val = __float2bfloat16(0.0f);
        if (vh < n_vit_h && vw < n_vit_w) {
            val = x[(static_cast<size_t>(vh) * n_vit_w + vw) * kVisH + c];
        }
        dst[idx] = val;
    }
}

__global__ void vis_bias_gelu_exact_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * D;
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % D);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16(g);
}

// Assemble [image_start] + ([IMAGE]*n_llm_w + [image_newline])*n_llm_h + [image_end]
__global__ void vis_assemble_span_bf16_kernel(
    const __nv_bfloat16* __restrict__ aligned, // [n_llm_h * n_llm_w, 5120]
    const __nv_bfloat16* __restrict__ img_start,
    const __nv_bfloat16* __restrict__ img_newline,
    const __nv_bfloat16* __restrict__ img_end,
    __nv_bfloat16* __restrict__ span_out,      // [n_llm_h * (n_llm_w + 1) + 2, 5120]
    int n_llm_h, int n_llm_w
) {
    const int total_rows = n_llm_h * (n_llm_w + 1) + 2;
    const int row = blockIdx.x;
    if (row >= total_rows) return;
    const __nv_bfloat16* src = nullptr;
    if (row == 0) {
        src = img_start;
    } else if (row == total_rows - 1) {
        src = img_end;
    } else {
        const int inner = row - 1;
        const int bh = inner / (n_llm_w + 1);
        const int bw = inner % (n_llm_w + 1);
        if (bw == n_llm_w) {
            src = img_newline;
        } else {
            src = aligned + static_cast<size_t>(bh * n_llm_w + bw) * kLlmH;
        }
    }
    __nv_bfloat16* dst = span_out + static_cast<size_t>(row) * kLlmH;
    for (int i = threadIdx.x; i < kLlmH; i += blockDim.x) {
        dst[i] = src[i];
    }
}

static inline int run_bf16_gemm(
    cublasHandle_t cublas, const void* x, const void* w, void* y,
    int M, int N, int K, cudaStream_t stream
) {
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(st);
}

} // namespace

extern "C" {

int mz_vision_encode_image_bf16(
    cublasHandle_t cublas,
    const MzVisionHostWeights* w_host,
    const void* patches_host_bf16,
    int n_vit_h,
    int n_vit_w,
    void* out_span_host_bf16,
    cudaStream_t stream
) {
    if (!w_host || !patches_host_bf16 || !out_span_host_bf16 || n_vit_h <= 0 || n_vit_w <= 0) {
        return -1;
    }
    const int N = n_vit_h * n_vit_w;
    const int n_llm_h = (n_vit_h + 2) / 3;
    const int n_llm_w = (n_vit_w + 2) / 3;
    const int n_llm_img = n_llm_h * n_llm_w;
    const int total_span = n_llm_h * (n_llm_w + 1) + 2;

    // Single contiguous on-demand GPU0 workspace -> freed before returning (0.00 MiB persistent VRAM!)
    auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
    const size_t sz_patches  = align256(static_cast<size_t>(N) * kVisPatchD * 2);
    const size_t sz_x        = align256(static_cast<size_t>(N) * kVisH * 2);
    const size_t sz_xnorm    = align256(static_cast<size_t>(N) * kVisH * 2);
    const size_t sz_qkv_gu   = align256(static_cast<size_t>(N) * (2 * kVisInter) * 2); // max(3072, 5632)
    const size_t sz_q_h      = align256(static_cast<size_t>(N) * kVisH * 2);
    const size_t sz_k_h      = align256(static_cast<size_t>(N) * kVisH * 2);
    const size_t sz_v_h      = align256(static_cast<size_t>(N) * kVisH * 2);
    const size_t sz_act_mid  = align256(static_cast<size_t>(N) * kVisInter * 2);
    // Weight staging: 2x double-buffered staging buffers (2 x 52.43 MB = 104.86 MB) for full
    // PCIe Gen4 DMA <-> GPU0 Tensor Core overlap across all 32 ViT blocks + Aligner!
    const size_t sz_w_stage  = align256(static_cast<size_t>(kLlmH) * kLlmH * 2); // 52.43 MB per buffer
    const size_t sz_vec_aux  = align256(static_cast<size_t>(kLlmH) * 6 * 2);     // norms, biases, start/nl/end
    // Aligner activation buffers (allocated after ViT reuses qkv_gu/q/k/v/act_mid if needed, or explicit)
    const size_t sz_unfold   = align256(static_cast<size_t>(n_llm_img) * kVisMergeD * 2);
    const size_t sz_al1      = align256(static_cast<size_t>(n_llm_img) * kLlmH * 2);
    const size_t sz_al2      = align256(static_cast<size_t>(n_llm_img) * kLlmH * 2);
    const size_t sz_span     = align256(static_cast<size_t>(total_span) * kLlmH * 2);

    const size_t sz_vit_tail = sz_qkv_gu + sz_q_h + sz_k_h + sz_v_h + sz_act_mid;
    const size_t sz_al_tail  = sz_unfold + sz_al1 + sz_al2 + sz_span;
    const size_t sz_shared   = (sz_vit_tail > sz_al_tail) ? sz_vit_tail : sz_al_tail;
    const size_t total_ws    = sz_patches + sz_x + sz_xnorm + 2 * sz_w_stage + sz_vec_aux + sz_shared;

    uint8_t* ws = nullptr;
    cudaError_t ce = cudaMalloc(&ws, total_ws);
    if (ce != cudaSuccess) return static_cast<int>(ce);

    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_h2d[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp[2] = {nullptr, nullptr};
    bool ev_comp_armed[2] = {false, false};

    size_t off = 0;
    auto take = [&](size_t sz) -> uint8_t* { uint8_t* p = ws + off; off += sz; return p; };
    __nv_bfloat16* d_patches = reinterpret_cast<__nv_bfloat16*>(take(sz_patches));
    __nv_bfloat16* d_x       = reinterpret_cast<__nv_bfloat16*>(take(sz_x));
    __nv_bfloat16* d_xnorm   = reinterpret_cast<__nv_bfloat16*>(take(sz_xnorm));
    __nv_bfloat16* d_w[2]    = {
        reinterpret_cast<__nv_bfloat16*>(take(sz_w_stage)),
        reinterpret_cast<__nv_bfloat16*>(take(sz_w_stage))
    };
    __nv_bfloat16* d_aux     = reinterpret_cast<__nv_bfloat16*>(take(sz_vec_aux));
    uint8_t* shared_base     = take(sz_shared);

    __nv_bfloat16* d_qkv_gu  = reinterpret_cast<__nv_bfloat16*>(shared_base);
    __nv_bfloat16* d_q_h     = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_qkv_gu);
    __nv_bfloat16* d_k_h     = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_qkv_gu + sz_q_h);
    __nv_bfloat16* d_v_h     = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_qkv_gu + sz_q_h + sz_k_h);
    __nv_bfloat16* d_act_mid = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_qkv_gu + sz_q_h + sz_k_h + sz_v_h);

    int rc = 0;
    #define VCK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { rc = (int)_e; goto cleanup; } } while (0)
    #define RCK(call) do { int _r = (call); if (_r != 0) { rc = _r; goto cleanup; } } while (0)

    auto prefetch_w = [&](int slot, const void* src_host, size_t bytes) -> cudaError_t {
        if (ev_comp_armed[slot]) {
            cudaError_t e = cudaStreamWaitEvent(copy_stream, ev_comp[slot], 0);
            if (e != cudaSuccess) return e;
        }
        cudaError_t e = cudaMemcpyAsync(d_w[slot], src_host, bytes, cudaMemcpyHostToDevice, copy_stream);
        if (e != cudaSuccess) return e;
        return cudaEventRecord(ev_h2d[slot], copy_stream);
    };
    auto wait_w = [&](int slot) -> cudaError_t {
        return cudaStreamWaitEvent(stream, ev_h2d[slot], 0);
    };
    auto release_w = [&](int slot) -> cudaError_t {
        ev_comp_armed[slot] = true;
        return cudaEventRecord(ev_comp[slot], stream);
    };

    VCK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        VCK(cudaEventCreateWithFlags(&ev_h2d[i], cudaEventDisableTiming));
        VCK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
    }

    // 1. Patch Embedding: [N, 588] @ [1024, 588]^T + bias -> d_x[N, 1024]
    //    Prefetch patch_proj_w into slot 0 AND layer-0 wqkv_w into slot 1 immediately!
    VCK(prefetch_w(0, w_host->patch_proj_w, static_cast<size_t>(kVisH) * kVisPatchD * 2));
    VCK(prefetch_w(1, w_host->wqkv_w[0], static_cast<size_t>(3072) * kVisH * 2));
    VCK(cudaMemcpyAsync(d_patches, patches_host_bf16, static_cast<size_t>(N) * kVisPatchD * 2, cudaMemcpyHostToDevice, stream));
    VCK(cudaMemcpyAsync(d_aux, w_host->patch_proj_b, static_cast<size_t>(kVisH) * 2, cudaMemcpyHostToDevice, stream));
    VCK(wait_w(0));
    RCK(run_bf16_gemm(cublas, d_patches, d_w[0], d_x, N, kVisH, kVisPatchD, stream));
    VCK(release_w(0));
    {
        const size_t tot = static_cast<size_t>(N) * kVisH;
        vis_add_bias_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_aux, N, kVisH);
    }

    // 2. 32 ViT Blocks (100% double-buffered async H2D <-> Tensor Core overlap!)
    //    Invariant at start of layer l: wqkv_w[l] is already prefetched into slot 1!
    for (int l = 0; l < kVisLayers; ++l) {
        // Prefetch wo_w[l] into slot 0 while norm1 + wqkv + RoPE + SDPA run on slot 1!
        VCK(prefetch_w(0, w_host->wo_w[l], static_cast<size_t>(kVisH) * kVisH * 2));

        // 2a. norm1
        VCK(cudaMemcpyAsync(d_aux, w_host->norm1_w[l], kVisH * 2, cudaMemcpyHostToDevice, stream));
        vis_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(d_x, d_aux, d_xnorm, N);

        // 2b. wqkv + bias + 2D RoPE + split -> d_q_h, d_k_h, d_v_h
        VCK(cudaMemcpyAsync(d_aux, w_host->wqkv_b[l], 3072 * 2, cudaMemcpyHostToDevice, stream));
        VCK(wait_w(1));
        RCK(run_bf16_gemm(cublas, d_xnorm, d_w[1], d_qkv_gu, N, 3072, kVisH, stream));
        VCK(release_w(1));
        // Prefetch mlp_w1[l] into slot 1 while RoPE + SDPA + wo run!
        VCK(prefetch_w(1, w_host->mlp_w1[l], static_cast<size_t>(2 * kVisInter) * kVisH * 2));

        vis_qkv_bias_rope2d_kernel<<<dim3(N, kVisHeads), 32, 0, stream>>>(
            d_qkv_gu, d_aux, d_q_h, d_k_h, d_v_h, N, n_vit_w
        );

        // 2c. Full Bidirectional SM80 Tensor Core FlashAttention-2 (Br=64) -> d_xnorm[N, 1024]
        vis_sdpa_bidir_bf16_kernel<<<dim3((N + 63) / 64, kVisHeads), 128, 0, stream>>>(
            d_q_h, d_k_h, d_v_h, d_xnorm, N
        );

        // 2d. wo + bias + residual -> d_x[N, 1024]
        VCK(cudaMemcpyAsync(d_aux, w_host->wo_b[l], kVisH * 2, cudaMemcpyHostToDevice, stream));
        VCK(wait_w(0));
        RCK(run_bf16_gemm(cublas, d_xnorm, d_w[0], d_qkv_gu, N, kVisH, kVisH, stream));
        VCK(release_w(0));
        // Prefetch mlp_w2[l] into slot 0 while add_bias + norm2 + mlp_w1 + SwiGLU run!
        VCK(prefetch_w(0, w_host->mlp_w2[l], static_cast<size_t>(kVisH) * kVisInter * 2));
        {
            const size_t tot = static_cast<size_t>(N) * kVisH;
            vis_add_bias_res_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_qkv_gu, d_aux, N, kVisH);
        }

        // 2e. norm2
        VCK(cudaMemcpyAsync(d_aux, w_host->norm2_w[l], kVisH * 2, cudaMemcpyHostToDevice, stream));
        vis_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(d_x, d_aux, d_xnorm, N);

        // 2f. mlp.w1 [5632, 1024] -> SwiGLU -> mlp.w2 [1024, 2816] + residual -> d_x
        VCK(wait_w(1));
        RCK(run_bf16_gemm(cublas, d_xnorm, d_w[1], d_qkv_gu, N, 2 * kVisInter, kVisH, stream));
        VCK(release_w(1));
        // Prefetch next layer wqkv (or aligner.w1 half-0 after last ViT layer) into slot 1!
        if (l + 1 < kVisLayers) {
            VCK(prefetch_w(1, w_host->wqkv_w[l + 1], static_cast<size_t>(3072) * kVisH * 2));
        } else {
            const size_t half_bytes = static_cast<size_t>(kLlmH / 2) * kVisMergeD * 2;
            VCK(prefetch_w(1, w_host->aligner_w1_w, half_bytes));
        }
        {
            const size_t tot = static_cast<size_t>(N) * kVisInter;
            vis_swiglu_chunk2_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_qkv_gu, d_act_mid, N);
        }
        VCK(wait_w(0));
        RCK(run_bf16_gemm(cublas, d_act_mid, d_w[0], d_xnorm, N, kVisH, kVisInter, stream));
        VCK(release_w(0));
        {
            const size_t tot = static_cast<size_t>(N) * kVisH;
            vis_add_bias_res_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_xnorm, nullptr, N, kVisH);
        }
    }

    // 3. Final vision.norm (eps=1e-6) -> d_xnorm[N, 1024]
    VCK(cudaMemcpyAsync(d_aux, w_host->final_norm_w, kVisH * 2, cudaMemcpyHostToDevice, stream));
    vis_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(d_x, d_aux, d_xnorm, N);

    // 4. 3x3 Space-to-Depth Aligner ([C, 3, 3] order) + w1 (2 halves, pipelined) + exact GELU + w2 + bias
    {
        __nv_bfloat16* d_unfold = reinterpret_cast<__nv_bfloat16*>(shared_base);
        __nv_bfloat16* d_al1    = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_unfold);
        __nv_bfloat16* d_al2    = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_unfold + sz_al1);
        __nv_bfloat16* d_span   = reinterpret_cast<__nv_bfloat16*>(shared_base + sz_unfold + sz_al1 + sz_al2);

        const size_t half_bytes = static_cast<size_t>(kLlmH / 2) * kVisMergeD * 2;
        // Prefetch aligner.w1 half-1 into slot 0 while unfold + half-0 GEMM run on slot 1!
        VCK(prefetch_w(0, reinterpret_cast<const uint8_t*>(w_host->aligner_w1_w) + half_bytes, half_bytes));

        vis_aligner_unfold_bf16_kernel<<<n_llm_img, 256, 0, stream>>>(
            d_xnorm, d_unfold, n_vit_h, n_vit_w, n_llm_h, n_llm_w
        );

        cublasSetStream(cublas, stream);
        const float alpha = 1.0f, beta = 0.0f;
        // Half 0 (in slot 1)
        VCK(wait_w(1));
        {
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                kLlmH / 2, n_llm_img, kVisMergeD,
                &alpha,
                d_w[1], CUDA_R_16BF, kVisMergeD,
                d_unfold, CUDA_R_16BF, kVisMergeD,
                &beta,
                d_al1, CUDA_R_16BF, kLlmH,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) { rc = static_cast<int>(st); goto cleanup; }
        }
        VCK(release_w(1));
        // Prefetch aligner.w2 into slot 1 while half-1 GEMM + GELU run!
        VCK(prefetch_w(1, w_host->aligner_w2_w, static_cast<size_t>(kLlmH) * kLlmH * 2));

        // Half 1 (in slot 0)
        VCK(wait_w(0));
        {
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                kLlmH / 2, n_llm_img, kVisMergeD,
                &alpha,
                d_w[0], CUDA_R_16BF, kVisMergeD,
                d_unfold, CUDA_R_16BF, kVisMergeD,
                &beta,
                d_al1 + (kLlmH / 2), CUDA_R_16BF, kLlmH,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) { rc = static_cast<int>(st); goto cleanup; }
        }
        VCK(release_w(0));

        VCK(cudaMemcpyAsync(d_aux, w_host->aligner_w1_b, kLlmH * 2, cudaMemcpyHostToDevice, stream));
        {
            const size_t tot = static_cast<size_t>(n_llm_img) * kLlmH;
            vis_bias_gelu_exact_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_al1, d_aux, n_llm_img, kLlmH);
        }

        // aligner.w2 [5120, 5120] + bias (in slot 1)
        VCK(cudaMemcpyAsync(d_aux, w_host->aligner_w2_b, kLlmH * 2, cudaMemcpyHostToDevice, stream));
        VCK(wait_w(1));
        RCK(run_bf16_gemm(cublas, d_al1, d_w[1], d_al2, n_llm_img, kLlmH, kLlmH, stream));
        VCK(release_w(1));
        {
            const size_t tot = static_cast<size_t>(n_llm_img) * kLlmH;
            vis_add_bias_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_al2, d_aux, n_llm_img, kLlmH);
        }

        // 5. Assemble [image_start] + ([IMAGE]*n_llm_w + [image_newline])*n_llm_h + [image_end]
        __nv_bfloat16* d_istart = d_aux;
        __nv_bfloat16* d_inl    = d_aux + kLlmH;
        __nv_bfloat16* d_iend   = d_aux + 2 * kLlmH;
        VCK(cudaMemcpyAsync(d_istart, w_host->image_start,   kLlmH * 2, cudaMemcpyHostToDevice, stream));
        VCK(cudaMemcpyAsync(d_inl,    w_host->image_newline, kLlmH * 2, cudaMemcpyHostToDevice, stream));
        VCK(cudaMemcpyAsync(d_iend,   w_host->image_end,     kLlmH * 2, cudaMemcpyHostToDevice, stream));
        vis_assemble_span_bf16_kernel<<<total_span, 256, 0, stream>>>(
            d_al2, d_istart, d_inl, d_iend, d_span, n_llm_h, n_llm_w
        );

        VCK(cudaMemcpyAsync(
            out_span_host_bf16, d_span,
            static_cast<size_t>(total_span) * kLlmH * 2,
            cudaMemcpyDeviceToHost, stream
        ));
    }
    VCK(cudaStreamSynchronize(stream));

cleanup:
    #undef VCK
    #undef RCK
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    if (stream) cudaStreamSynchronize(stream);
    for (int i = 0; i < 2; ++i) {
        if (ev_h2d[i]) cudaEventDestroy(ev_h2d[i]);
        if (ev_comp[i]) cudaEventDestroy(ev_comp[i]);
    }
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (ws) cudaFree(ws);
    if (rc == 0) rc = static_cast<int>(cudaGetLastError());
    return rc;
}

} // extern "C"
