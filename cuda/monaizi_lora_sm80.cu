// Pure SM80 Row-Masked BF16 LoRA Kernels (Zero-Spill, Batch-Invariant Split-K)
// Supports:
//  Standard BF16/FP32 output add: Out[m, :] += (X[m, :] @ A_T^T) @ B  (for lora_rows[m] != 0)
//  Fused wq_a + wkv single-X-read projection: Out_q[m, :] += ..., Out_kv[m, :] += ...
//  0-ULP bit-identical early exit on unmarked rows (lora_rows[m] == 0)
//  100% CUDA Graph safe via static device pointers (d_lora_rows, d_lora_part)

#include "monaizi_ops.h"
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__host__ __forceinline__ int select_lora_split_k(int K) {
    if (K >= 4096 && (K % 64 == 0)) return 8;
    if (K >= 1280 && (K % 32 == 0)) return 4;
    if (K >= 480  && (K % 16 == 0)) return 2;
    return 1;
}

// Down-projection: Part[m, sk, r] = sum_{k in split(sk)} X[m, k] * A_T[r, k]
// X: [M, K] BF16, A_T: [R, K] BF16 (row-major per rank -> 100% coalesced float4 loads!)
// Grid: (M, SK), Block: 256 (8 warps). Each chunk caches 512 BF16s (64 float4s = 1 KiB SMEM).
__global__ void __launch_bounds__(256, 4)
lora_down_splitk_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ A_T,
    const uint8_t* __restrict__ lora_rows,
    float* __restrict__ Part,
    int M, int K, int R, int SK
) {
    const int m = blockIdx.x;
    const int sk = blockIdx.y;
    if (m >= M) return;
    if (__ldg(lora_rows + m) == 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;  // 0..31

    const int k_vec_total = K >> 3; // number of float4 (8 BF16s each)
    const int k_vec_per_sk = k_vec_total / SK;
    const int v_start = sk * k_vec_per_sk;
    const int v_end = (sk + 1 == SK) ? k_vec_total : (v_start + k_vec_per_sk);

    __shared__ float4 sX[64]; // 64 * 16B = 1024 B (512 BF16s per tile)

    const float4* x_row = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);

    // Process up to 64 ranks in passes of 8 warps (max 8 iterations -> fits in registers, 0 spills!)
    float acc[8];
    const int n_passes = (R + 7) >> 3;
    #pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;

    for (int v0 = v_start; v0 < v_end; v0 += 64) {
        const int v_cnt = min(64, v_end - v0);
        if (tid < v_cnt) {
            sX[tid] = __ldg(x_row + v0 + tid);
        }
        __syncthreads();

        for (int p = 0; p < n_passes; ++p) {
            const int r = p * 8 + wid;
            if (r < R) {
                const float4* a_row = reinterpret_cast<const float4*>(A_T + static_cast<size_t>(r) * K) + v0;
                float sum = acc[p];
                for (int j = lane; j < v_cnt; j += 32) {
                    const float4 xv = sX[j];
                    const float4 av = __ldg(a_row + j);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 xf = __bfloat1622float2(xp[k]);
                        float2 af = __bfloat1622float2(ap[k]);
                        sum = fmaf(xf.x, af.x, sum);
                        sum = fmaf(xf.y, af.y, sum);
                    }
                }
                acc[p] = sum;
            }
        }
        __syncthreads();
    }

    float* part_dst = Part + (static_cast<size_t>(m) * SK + sk) * R;
    for (int p = 0; p < n_passes; ++p) {
        const int r = p * 8 + wid;
        if (r < R) {
            float s = warp_reduce_sum_f32(acc[p]);
            if (lane == 0) {
                part_dst[r] = isfinite(s) ? s : 0.0f;
            }
        }
    }
}

// Up-projection & in-place residual add: Out[m, col] += sum_r (sum_sk Part[m, sk, r]) * row_scale * B[r, col]
// Vectorized BF162 LoRA Up-Projection Kernel
//  Dynamic per-row lora_scale encoded in lora_rows[m] (0 = off / 0-ULP exit, 1..=255 = val * 0.01f; 100 = 1.00x!)
//  Vectorized BF162 path (2 cols/thread) when N % 2 == 0 -> 2x wider coalesced B loads & 2x fewer CTAs!
template <bool OUT_F32, bool VEC2>
__global__ void __launch_bounds__(256, 4)
lora_up_add_kernel(
    const float* __restrict__ Part,
    const __nv_bfloat16* __restrict__ B,
    const uint8_t* __restrict__ lora_rows,
    void* __restrict__ Out,
    int M, int R, int N, int SK
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint8_t rcode = __ldg(lora_rows + m);
    if (rcode == 0) return;

    const int tid = threadIdx.x;
    const float row_scale = static_cast<float>(rcode) * 0.01f;

    __shared__ float s_h[64];
    if (tid < R) {
        float h = 0.0f;
        const float* p_base = Part + static_cast<size_t>(m) * SK * R + tid;
        #pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            if (sk < SK) h += p_base[sk * R];
        }
        const float hs = h * row_scale;
        s_h[tid] = isfinite(hs) ? hs : 0.0f;
    }
    __syncthreads();

    if constexpr (VEC2) {
        const int col2 = blockIdx.y * 256 + tid;
        const int n2 = N >> 1;
        if (col2 < n2) {
            float acc0 = 0.0f, acc1 = 0.0f;
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(B) + col2;
            for (int r = 0; r < R; ++r) {
                const float hr = s_h[r];
                const __nv_bfloat162 bv = __ldg(b2 + static_cast<size_t>(r) * n2);
                const float2 bf = __bfloat1622float2(bv);
                acc0 = fmaf(hr, bf.x, acc0);
                acc1 = fmaf(hr, bf.y, acc1);
            }
            const float d0 = isfinite(acc0) ? acc0 : 0.0f;
            const float d1 = isfinite(acc1) ? acc1 : 0.0f;
            if constexpr (OUT_F32) {
                float2* dst2 = reinterpret_cast<float2*>(Out) + static_cast<size_t>(m) * n2 + col2;
                float2 cur = *dst2;
                cur.x += d0;
                cur.y += d1;
                *dst2 = cur;
            } else {
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(Out) + static_cast<size_t>(m) * n2 + col2;
                const float2 cur = __bfloat1622float2(*dst2);
                *dst2 = __floats2bfloat162_rn(cur.x + d0, cur.y + d1);
            }
        }
    } else {
        const int col = blockIdx.y * 256 + tid;
        if (col < N) {
            float acc = 0.0f;
            const __nv_bfloat16* b_col = B + col;
            for (int r = 0; r < R; ++r) {
                acc = fmaf(s_h[r], __bfloat162float(__ldg(b_col + static_cast<size_t>(r) * N)), acc);
            }
            if (isfinite(acc)) {
                const size_t idx = static_cast<size_t>(m) * N + col;
                if constexpr (OUT_F32) {
                    float* dst = reinterpret_cast<float*>(Out);
                    dst[idx] += acc;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Out);
                    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + acc);
                }
            }
        }
    }
}

// Fused Q+KV Up-projection (vectorized BF162 when Nq & Nkv are even + per-row dynamic lora_scale):
template <bool VEC2>
__global__ void __launch_bounds__(256, 4)
lora_up_add_qkv_bf16_kernel(
    const float* __restrict__ Part,
    const __nv_bfloat16* __restrict__ Bq,
    const __nv_bfloat16* __restrict__ Bkv,
    const uint8_t* __restrict__ lora_rows,
    __nv_bfloat16* __restrict__ Out_q,
    __nv_bfloat16* __restrict__ Out_kv,
    int M, int Rq, int Rkv, int Nq, int Nkv, int SK
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint8_t rcode = __ldg(lora_rows + m);
    if (rcode == 0) return;

    const int tid = threadIdx.x;
    const int R_tot = Rq + Rkv;
    const float row_scale = static_cast<float>(rcode) * 0.01f;

    __shared__ float s_h[64];
    if (tid < R_tot) {
        float h = 0.0f;
        const float* p_base = Part + static_cast<size_t>(m) * SK * R_tot + tid;
        #pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            if (sk < SK) h += p_base[sk * R_tot];
        }
        const float hs = h * row_scale;
        s_h[tid] = isfinite(hs) ? hs : 0.0f;
    }
    __syncthreads();

    if constexpr (VEC2) {
        const int col2 = blockIdx.y * 256 + tid;
        const int nq2 = Nq >> 1;
        const int nkv2 = Nkv >> 1;
        if (col2 < nq2) {
            float acc0 = 0.0f, acc1 = 0.0f;
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(Bq) + col2;
            for (int r = 0; r < Rq; ++r) {
                const float hr = s_h[r];
                const float2 bf = __bfloat1622float2(__ldg(b2 + static_cast<size_t>(r) * nq2));
                acc0 = fmaf(hr, bf.x, acc0);
                acc1 = fmaf(hr, bf.y, acc1);
            }
            const float d0 = isfinite(acc0) ? acc0 : 0.0f;
            const float d1 = isfinite(acc1) ? acc1 : 0.0f;
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(Out_q) + static_cast<size_t>(m) * nq2 + col2;
            const float2 cur = __bfloat1622float2(*dst2);
            *dst2 = __floats2bfloat162_rn(cur.x + d0, cur.y + d1);
        } else if (col2 < nq2 + nkv2) {
            const int ckv2 = col2 - nq2;
            float acc0 = 0.0f, acc1 = 0.0f;
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(Bkv) + ckv2;
            for (int r = 0; r < Rkv; ++r) {
                const float hr = s_h[Rq + r];
                const float2 bf = __bfloat1622float2(__ldg(b2 + static_cast<size_t>(r) * nkv2));
                acc0 = fmaf(hr, bf.x, acc0);
                acc1 = fmaf(hr, bf.y, acc1);
            }
            const float d0 = isfinite(acc0) ? acc0 : 0.0f;
            const float d1 = isfinite(acc1) ? acc1 : 0.0f;
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(Out_kv) + static_cast<size_t>(m) * nkv2 + ckv2;
            const float2 cur = __bfloat1622float2(*dst2);
            *dst2 = __floats2bfloat162_rn(cur.x + d0, cur.y + d1);
        }
    } else {
        const int col = blockIdx.y * 256 + tid;
        if (col < Nq) {
            float acc = 0.0f;
            const __nv_bfloat16* b_col = Bq + col;
            for (int r = 0; r < Rq; ++r) {
                acc = fmaf(s_h[r], __bfloat162float(__ldg(b_col + static_cast<size_t>(r) * Nq)), acc);
            }
            if (isfinite(acc)) {
                const size_t idx = static_cast<size_t>(m) * Nq + col;
                Out_q[idx] = __float2bfloat16(__bfloat162float(Out_q[idx]) + acc);
            }
        } else if (col < Nq + Nkv) {
            const int ckv = col - Nq;
            float acc = 0.0f;
            const __nv_bfloat16* b_col = Bkv + ckv;
            for (int r = 0; r < Rkv; ++r) {
                acc = fmaf(s_h[Rq + r], __bfloat162float(__ldg(b_col + static_cast<size_t>(r) * Nkv)), acc);
            }
            if (isfinite(acc)) {
                const size_t idx = static_cast<size_t>(m) * Nkv + ckv;
                Out_kv[idx] = __float2bfloat16(__bfloat162float(Out_kv[idx]) + acc);
            }
        }
    }
}

// Row-masked scale + non-finite clamp on intermediate H[M, R] BF16 for cuBLAS Tensor Core LoRA path (M > 192)
__global__ void lora_scale_mask_h_bf16_kernel(
    __nv_bfloat16* __restrict__ H,
    const uint8_t* __restrict__ lora_rows,
    int M, int R
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(R);
    if (idx >= total) return;
    const int m = static_cast<int>(idx / static_cast<size_t>(R));
    const uint8_t rcode = __ldg(lora_rows + m);
    if (rcode == 0) {
        H[idx] = __float2bfloat16(0.0f);
        return;
    }
    const float v = __bfloat162float(H[idx]);
    if (!isfinite(v)) {
        H[idx] = __float2bfloat16(0.0f);
        return;
    }
    if (rcode != 100) {
        const float s = v * (static_cast<float>(rcode) * 0.01f);
        H[idx] = __float2bfloat16(isfinite(s) ? s : 0.0f);
    }
}

} // namespace

extern "C" {

int mz_lora_add_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* a_t_bf16,
    const void* b_bf16,
    const uint8_t* lora_rows,
    float* part_scratch_f32,
    void* tmp_bf16,
    void* out_ptr,
    int M, int K, int R, int N,
    int out_f32,
    cudaStream_t stream
) {
    if (M <= 0 || R <= 0 || N <= 0 || K <= 0) return 0;
    if (R > 64) return static_cast<int>(cudaErrorInvalidValue);

    // Prefill / TBO Tensor Core fast path (M > 192): uses idle d_deq_scratch (<= 672 KiB), 0 extra VRAM
    if (M > 192 && cublas != nullptr && tmp_bf16 != nullptr) {
        cublasSetStream(cublas, stream);
        const float alpha = 1.0f;
        const float beta0 = 0.0f;
        const float beta1 = 1.0f;
        // Row-major H[M, R] = X[M, K] @ A_T[R, K]^T  <=>  Col-major C[R, M] = A_cm^T[R, K] * X_cm[K, M]
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            R, M, K,
            &alpha,
            a_t_bf16, CUDA_R_16BF, K,
            x_bf16, CUDA_R_16BF, K,
            &beta0,
            tmp_bf16, CUDA_R_16BF, R,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        const size_t total_hr = static_cast<size_t>(M) * static_cast<size_t>(R);
        lora_scale_mask_h_bf16_kernel<<<static_cast<unsigned int>((total_hr + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(tmp_bf16), lora_rows, M, R
        );
        // Row-major Out[M, N] += H[M, R] @ B[R, N]  <=>  Col-major Out_cm[N, M] += B_cm[N, R] * H_cm[R, M]
        st = cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, R,
            &alpha,
            b_bf16, CUDA_R_16BF, N,
            tmp_bf16, CUDA_R_16BF, R,
            &beta1,
            out_ptr, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        return (int)cudaGetLastError();
    }

    if ((K & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);

    // Low-latency fused split-K path (CUDA Graph safe, strip-chunked <= 1024 rows to bound part_scratch_f32!)
    const int SK = select_lora_split_k(K);
    const bool vec2 = ((N & 1) == 0);
    const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* a_p = reinterpret_cast<const __nv_bfloat16*>(a_t_bf16);
    const __nv_bfloat16* b_p = reinterpret_cast<const __nv_bfloat16*>(b_bf16);
    for (int m0 = 0; m0 < M; m0 += 1024) {
        const int mc = min(1024, M - m0);
        const __nv_bfloat16* x_c = x_p + static_cast<size_t>(m0) * K;
        const uint8_t* lr_c = lora_rows + m0;
        void* out_c = out_f32
            ? static_cast<void*>(reinterpret_cast<float*>(out_ptr) + static_cast<size_t>(m0) * N)
            : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(out_ptr) + static_cast<size_t>(m0) * N);
        dim3 g_down(mc, SK);
        lora_down_splitk_bf16_kernel<<<g_down, 256, 0, stream>>>(
            x_c, a_p, lr_c, part_scratch_f32, mc, K, R, SK
        );
        if (vec2) {
            dim3 g_up(mc, ((N >> 1) + 255) / 256);
            if (out_f32) {
                lora_up_add_kernel<true, true><<<g_up, 256, 0, stream>>>(
                    part_scratch_f32, b_p, lr_c, out_c, mc, R, N, SK
                );
            } else {
                lora_up_add_kernel<false, true><<<g_up, 256, 0, stream>>>(
                    part_scratch_f32, b_p, lr_c, out_c, mc, R, N, SK
                );
            }
        } else {
            dim3 g_up(mc, (N + 255) / 256);
            if (out_f32) {
                lora_up_add_kernel<true, false><<<g_up, 256, 0, stream>>>(
                    part_scratch_f32, b_p, lr_c, out_c, mc, R, N, SK
                );
            } else {
                lora_up_add_kernel<false, false><<<g_up, 256, 0, stream>>>(
                    part_scratch_f32, b_p, lr_c, out_c, mc, R, N, SK
                );
            }
        }
    }
    return (int)cudaGetLastError();
}

int mz_lora_add_qkv_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* a_qkv_t_bf16,
    const void* b_q_bf16,
    const void* b_kv_bf16,
    const uint8_t* lora_rows,
    float* part_scratch_f32,
    void* tmp_bf16,
    void* out_q_bf16,
    void* out_kv_bf16,
    int M, int K, int Rq, int Rkv, int Nq, int Nkv,
    cudaStream_t stream
) {
    const int R_tot = Rq + Rkv;
    if (M <= 0 || R_tot <= 0 || K <= 0) return 0;
    if (R_tot > 64) return static_cast<int>(cudaErrorInvalidValue);

    if (M > 192 && cublas != nullptr && tmp_bf16 != nullptr) {
        cublasSetStream(cublas, stream);
        const float alpha = 1.0f;
        const float beta0 = 0.0f;
        const float beta1 = 1.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            R_tot, M, K,
            &alpha,
            a_qkv_t_bf16, CUDA_R_16BF, K,
            x_bf16, CUDA_R_16BF, K,
            &beta0,
            tmp_bf16, CUDA_R_16BF, R_tot,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        const size_t total_hr = static_cast<size_t>(M) * static_cast<size_t>(R_tot);
        lora_scale_mask_h_bf16_kernel<<<static_cast<unsigned int>((total_hr + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(tmp_bf16), lora_rows, M, R_tot
        );
        if (Rq > 0 && Nq > 0) {
            st = cublasGemmEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                Nq, M, Rq,
                &alpha,
                b_q_bf16, CUDA_R_16BF, Nq,
                tmp_bf16, CUDA_R_16BF, R_tot,
                &beta1,
                out_q_bf16, CUDA_R_16BF, Nq,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
        if (Rkv > 0 && Nkv > 0) {
            const __nv_bfloat16* h_kv = reinterpret_cast<const __nv_bfloat16*>(tmp_bf16) + Rq;
            st = cublasGemmEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                Nkv, M, Rkv,
                &alpha,
                b_kv_bf16, CUDA_R_16BF, Nkv,
                h_kv, CUDA_R_16BF, R_tot,
                &beta1,
                out_kv_bf16, CUDA_R_16BF, Nkv,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
        return (int)cudaGetLastError();
    }

    if ((K & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);

    const int SK = select_lora_split_k(K);
    const bool vec2 = (((Nq & 1) == 0) && ((Nkv & 1) == 0));
    const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* a_p = reinterpret_cast<const __nv_bfloat16*>(a_qkv_t_bf16);
    const __nv_bfloat16* bq_p = reinterpret_cast<const __nv_bfloat16*>(b_q_bf16);
    const __nv_bfloat16* bkv_p = reinterpret_cast<const __nv_bfloat16*>(b_kv_bf16);
    __nv_bfloat16* oq_p = reinterpret_cast<__nv_bfloat16*>(out_q_bf16);
    __nv_bfloat16* okv_p = reinterpret_cast<__nv_bfloat16*>(out_kv_bf16);
    for (int m0 = 0; m0 < M; m0 += 1024) {
        const int mc = min(1024, M - m0);
        const __nv_bfloat16* x_c = x_p + static_cast<size_t>(m0) * K;
        const uint8_t* lr_c = lora_rows + m0;
        __nv_bfloat16* oq_c = oq_p + static_cast<size_t>(m0) * Nq;
        __nv_bfloat16* okv_c = okv_p + static_cast<size_t>(m0) * Nkv;
        dim3 g_down(mc, SK);
        lora_down_splitk_bf16_kernel<<<g_down, 256, 0, stream>>>(
            x_c, a_p, lr_c, part_scratch_f32, mc, K, R_tot, SK
        );
        if (vec2) {
            dim3 g_up(mc, (((Nq + Nkv) >> 1) + 255) / 256);
            lora_up_add_qkv_bf16_kernel<true><<<g_up, 256, 0, stream>>>(
                part_scratch_f32, bq_p, bkv_p, lr_c, oq_c, okv_c, mc, Rq, Rkv, Nq, Nkv, SK
            );
        } else {
            dim3 g_up(mc, (Nq + Nkv + 255) / 256);
            lora_up_add_qkv_bf16_kernel<false><<<g_up, 256, 0, stream>>>(
                part_scratch_f32, bq_p, bkv_p, lr_c, oq_c, okv_c, mc, Rq, Rkv, Nq, Nkv, SK
            );
        }
    }
    return (int)cudaGetLastError();
}

} // extern "C"
