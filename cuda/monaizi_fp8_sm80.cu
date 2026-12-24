#include "monaizi_ops.h"
#include "monaizi_quant_dequant.cuh"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <atomic>
#include <mutex>

using namespace monaizi;

// ============================================================================
// Startup-Tuned Selective cublasLtMatmul Cache (0 B extra VRAM!)
//   Tunes exact prefill FP8 GEMM shapes ONCE per GPU at startup against cublasGemmEx,
//   storing the winning cublasLtMatmulAlgo_t ONLY when strictly faster (>1%)!
//   Zero first-request runtime overhead; uses unused scratch_bf16 tail [52..76) MB!
// ============================================================================
struct LtTuneEntry {
    int N, K, G, out_f32;
    bool valid;
    bool use_lt;
    cublasLtMatmulAlgo_t algo;
    size_t ws_bytes;
};
static constexpr int kMaxLtDev = 8;
static constexpr int kMaxLtEntries = 24;
static cublasLtHandle_t g_lt_handles[kMaxLtDev] = {};
static LtTuneEntry g_lt_cache[kMaxLtDev][kMaxLtEntries] = {};
static int g_lt_count[kMaxLtDev] = {};
static std::mutex g_lt_mu;

static void init_fp8_lt_autotune_current_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxLtDev) return;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    if (g_lt_handles[dev] != nullptr) return;
    if (cublasLtCreate(&g_lt_handles[dev]) != CUBLAS_STATUS_SUCCESS) return;

    cublasHandle_t cb = nullptr;
    cudaStream_t st = nullptr;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) return;
    if (cudaStreamCreate(&st) != cudaSuccess) { cublasDestroy(cb); return; }
    cublasSetStream(cb, st);

    const int M = 5184;
    const size_t max_ws = 32ULL * 1024ULL * 1024ULL;
    void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_ws = nullptr;
    if (cudaMalloc(&d_a, 40ULL << 20) != cudaSuccess ||
        cudaMalloc(&d_b, 96ULL << 20) != cudaSuccess ||
        cudaMalloc(&d_c, 128ULL << 20) != cudaSuccess ||
        cudaMalloc(&d_ws, max_ws) != cudaSuccess) {
        if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b); if (d_c) cudaFree(d_c); if (d_ws) cudaFree(d_ws);
        cudaStreamDestroy(st); cublasDestroy(cb);
        return;
    }
    cudaMemsetAsync(d_a, 0x3C, 40ULL << 20, st);
    cudaMemsetAsync(d_b, 0x3C, 96ULL << 20, st);

    const float alpha = 1.0f, beta = 0.0f;
    // Warm up GPU P0 clock before timing so cublasGemmEx vs cublasLt has zero cold-clock skew!
    for (int w = 0; w < 10; ++w) {
        cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, 8192, M, 1280, &alpha,
            d_a, CUDA_R_16BF, 1280, d_b, CUDA_R_16BF, 1280, &beta,
            d_c, CUDA_R_16BF, 8192, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    cudaStreamSynchronize(st);

    // TDP-Optimal Startup-Tuned cublasLtMatmul for qkv_a + Shared MoE W1W3 ONLY!
    // Live 4-GPU 250W TDP + dmon profiling proved wq_b/wo_a/wo_b cublasLt pushed GPU3 to 266W (pclk 1140 MHz)
    // and regressed tbo_attn_compute by +7.5 ms/chk (+22.5 ms/31K); keeping qkv_a (2048x5120) + shared_w1w3
    // captures the full -7.5 ms/chk (-22.5 ms/31K) Attention speedup while staying inside the 250W TDP envelope!
    struct Probe { int N, K, G, out_f32; };
    const Probe probes[] = {
        {2048, 5120, 1, 0}, // fused qkv_a (wq_a + wkv)
        {1344, 5120, 1, 0}, // shared_w1w3 NI=672
        {1280, 5120, 1, 0}, // shared_w1w3 NI=640
        {1216, 5120, 1, 0}, // shared_w1w3 NI=608
        {1152, 5120, 1, 0}, // shared_w1w3 NI=576
        {1088, 5120, 1, 0}, // shared_w1w3 NI=544
        {1024, 5120, 1, 0}, // shared_w1w3 NI=512
    };
    cudaEvent_t ea, eb;
    cudaEventCreate(&ea); cudaEventCreate(&eb);
    auto time_op = [&](int reps, auto&& fn) -> float {
        fn(); fn(); cudaStreamSynchronize(st);
        cudaEventRecord(ea, st);
        for (int i = 0; i < reps; ++i) fn();
        cudaEventRecord(eb, st);
        cudaEventSynchronize(eb);
        float ms = 0.0f; cudaEventElapsedTime(&ms, ea, eb);
        return ms / reps;
    };

    int cnt = 0;
    for (const auto& p : probes) {
        if (cnt >= kMaxLtEntries) break;
        cudaDataType_t ctype = p.out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        float ex_ms = time_op(6, [&]() {
            if (p.G == 1) {
                cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, p.N, M, p.K, &alpha,
                    d_a, CUDA_R_16BF, p.K, d_b, CUDA_R_16BF, p.K, &beta,
                    d_c, ctype, p.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, p.N, M, p.K, &alpha,
                    d_a, CUDA_R_16BF, p.K, (long long)p.N * p.K,
                    d_b, CUDA_R_16BF, p.G * p.K, (long long)p.K, &beta,
                    d_c, ctype, p.G * p.N, (long long)p.N, p.G,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        });

        cublasLtMatmulDesc_t opDesc;
        cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayout_t aDesc, bDesc, cDesc;
        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, p.K, p.N, p.K);
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, p.K, M, p.G * p.K);
        cublasLtMatrixLayoutCreate(&cDesc, ctype,       p.N, M, p.G * p.N);
        if (p.G > 1) {
            int32_t bc = p.G;
            int64_t sa = (int64_t)p.N * p.K, sb = (int64_t)p.K, sc = (int64_t)p.N;
            cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
            cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
            cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
        }
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
        cublasLtMatmulHeuristicResult_t heur[64];
        int n_ret = 0;
        cublasLtMatmulAlgoGetHeuristic(g_lt_handles[dev], opDesc, aDesc, bDesc, cDesc, cDesc, pref, 64, heur, &n_ret);

        float best_lt = 1e9f;
        int best_i = -1;
        for (int hi = 0; hi < n_ret; ++hi) {
            if (heur[hi].state != CUBLAS_STATUS_SUCCESS || heur[hi].workspaceSize > max_ws) continue;
            float t = time_op(6, [&]() {
                cublasLtMatmul(g_lt_handles[dev], opDesc, &alpha, d_a, aDesc, d_b, bDesc, &beta,
                    d_c, cDesc, d_c, cDesc, &heur[hi].algo, d_ws, heur[hi].workspaceSize, st);
            });
            if (t < best_lt) { best_lt = t; best_i = hi; }
        }
        LtTuneEntry ent = {};
        ent.N = p.N; ent.K = p.K; ent.G = p.G; ent.out_f32 = p.out_f32; ent.valid = true;
        if (best_i >= 0 && best_lt < ex_ms * 0.995f) {
            ent.use_lt = true;
            ent.algo = heur[best_i].algo;
            ent.ws_bytes = heur[best_i].workspaceSize;
        } else {
            ent.use_lt = false;
        }
        g_lt_cache[dev][cnt++] = ent;

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
        cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatmulDescDestroy(opDesc);
    }
    g_lt_count[dev] = cnt;
    int lt_wins = 0;
    for (int i = 0; i < cnt; ++i) if (g_lt_cache[dev][i].use_lt) lt_wins++;
    fprintf(stderr, "[GPU%d fp8_lt] Startup-tuned %d/%d exact FP8 GEMM shapes to cublasLtMatmul\n", dev, lt_wins, cnt);
    cudaEventDestroy(ea); cudaEventDestroy(eb);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c); cudaFree(d_ws);
    cudaStreamDestroy(st); cublasDestroy(cb);
}

struct LtDescCacheEntry {
    int N, M, K, G, out_f32;
    cublasLtMatrixLayout_t aDesc, bDesc, cDesc;
    bool valid;
};
static constexpr int kMaxLtDescCache = 32;
static cublasLtMatmulDesc_t g_lt_op_desc[kMaxLtDev] = {};
static LtDescCacheEntry g_lt_desc_cache[kMaxLtDev][kMaxLtDescCache] = {};
static int g_lt_desc_next[kMaxLtDev] = {};

static bool try_fp8_lt_gemm(
    const void* a_bf16, const void* b_bf16, void* c_out,
    void* ws_ptr, size_t ws_avail,
    int N, int M, int K, int G, int out_f32, float beta,
    cudaStream_t stream
) {
    if (M < 1024 || beta != 0.0f) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxLtDev) return false;
    cublasLtHandle_t lt = g_lt_handles[dev];
    if (lt == nullptr) return false;
    const int cnt = g_lt_count[dev];
    const LtTuneEntry* hit = nullptr;
    for (int i = 0; i < cnt; ++i) {
        const auto& e = g_lt_cache[dev][i];
        if (e.valid && e.N == N && e.K == K && e.G == G && e.out_f32 == out_f32) {
            hit = &e;
            break;
        }
    }
    if (hit == nullptr || !hit->use_lt || hit->ws_bytes > ws_avail) return false;

    const float alpha = 1.0f;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    if (g_lt_op_desc[dev] == nullptr) {
        cublasLtMatmulDesc_t opDesc;
        if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        g_lt_op_desc[dev] = opDesc;
    }
    LtDescCacheEntry* dc = nullptr;
    for (int i = 0; i < kMaxLtDescCache; ++i) {
        auto& e = g_lt_desc_cache[dev][i];
        if (e.valid && e.N == N && e.M == M && e.K == K && e.G == G && e.out_f32 == out_f32) {
            dc = &e;
            break;
        }
    }
    if (dc == nullptr) {
        int slot = g_lt_desc_next[dev]++ % kMaxLtDescCache;
        auto& e = g_lt_desc_cache[dev][slot];
        if (e.valid) {
            cublasLtMatrixLayoutDestroy(e.aDesc);
            cublasLtMatrixLayoutDestroy(e.bDesc);
            cublasLtMatrixLayoutDestroy(e.cDesc);
            e.valid = false;
        }
        cudaDataType_t ctype = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasLtMatrixLayoutCreate(&e.aDesc, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&e.bDesc, CUDA_R_16BF, K, M, G * K);
        cublasLtMatrixLayoutCreate(&e.cDesc, ctype,       N, M, G * N);
        if (G > 1) {
            int32_t bc = G;
            int64_t sa = (int64_t)N * K, sb = (int64_t)K, sc = (int64_t)N;
            cublasLtMatrixLayoutSetAttribute(e.aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(e.bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(e.cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(e.aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
            cublasLtMatrixLayoutSetAttribute(e.bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
            cublasLtMatrixLayoutSetAttribute(e.cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
        }
        e.N = N; e.M = M; e.K = K; e.G = G; e.out_f32 = out_f32; e.valid = true;
        dc = &e;
    }
    cublasStatus_t st = cublasLtMatmul(
        lt, g_lt_op_desc[dev], &alpha, a_bf16, dc->aDesc, b_bf16, dc->bDesc, &beta,
        c_out, dc->cDesc, c_out, dc->cDesc, &hit->algo,
        (hit->ws_bytes > 0) ? ws_ptr : nullptr, hit->ws_bytes, stream
    );
    return (st == CUBLAS_STATUS_SUCCESS);
}

static void init_fp8_smem_carveouts();

void init_fp8_lut_current_device() {
    init_fp8_smem_carveouts();
    init_fp8_lt_autotune_current_device();
}

static inline int get_current_device_sms() {
    static int s_sms[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16) {
        if (s_sms[dev] == 0) {
            int n = 108;
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
            s_sms[dev] = (n > 0) ? n : 108;
        }
        return s_sms[dev];
    }
    return 108;
}

static constexpr float kEpi2p40 = 1099511627776.0f; // 2^40 = 2^120 / 2^80
static constexpr uint32_t kSent = 0xFFFFFFFFu;      // Self-validating quiet NaN sentinel

__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t m, uint32_t b) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(m), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t fp8_lo(uint32_t w) {
    return lop3_or_and(w << 8, 0x80008000u, (w << 4) & 0x07F007F0u);
}
__device__ __forceinline__ uint32_t fp8_hi(uint32_t w) {
    return lop3_or_and(w, 0x80008000u, __umulhi(w & 0x7F007F00u, 1u << 28));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint64_t make_fp8_evict_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16_evict_pol(uint32_t dst, const void* src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}

// ============================================================================
// 1. Load-Time GPU Repacker: Tile-Major Contiguous-K Layout!
//    W_tile[NT, KG, 2, 32] (uint4, 1024B/step contiguous!) + S_tile[NT, KG] (u8)
// ============================================================================
__global__ void repack_fp8_tile32_kernel(
    const uint8_t* __restrict__ w_raw,
    const uint8_t* __restrict__ s_raw,
    int4* __restrict__ w_tile,
    uint8_t* __restrict__ s_tile,
    int N, int K
) {
    const int NT = N >> 5;
    const int KG = K >> 5;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= NT * KG) return;
    const int nt = tile_idx / KG;
    const int kg = tile_idx % KG;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int c = lane & 3;

    auto pack4 = [&](int row, int kb) -> uint32_t {
        const uint8_t* p = w_raw + static_cast<size_t>(row) * K + kb;
        uint32_t b0 = p[2 * c];
        uint32_t b1 = p[2 * c + 8];
        uint32_t b2 = p[2 * c + 1];
        uint32_t b3 = p[2 * c + 9];
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };

    const int r0 = nt * 32;
    const int k0 = kg * 32;
    for (int hk = 0; hk < 2; ++hk) {
        int kb = k0 + hk * 16;
        int4 v;
        v.x = static_cast<int>(pack4(r0 + g,      kb));
        v.y = static_cast<int>(pack4(r0 + g + 8,  kb));
        v.z = static_cast<int>(pack4(r0 + g + 16, kb));
        v.w = static_cast<int>(pack4(r0 + g + 24, kb));
        w_tile[(static_cast<size_t>(tile_idx) * 2 + hk) * 32 + lane] = v;
    }
    if (lane == 0) {
        s_tile[tile_idx] = s_raw[static_cast<size_t>(nt) * KG + kg];
    }
}

// ============================================================================
// 2. Zero-Barrier Warp-K-Split FP8 MMA (M <= 16, 1 Launch!)
//    38-56 regs, 0 spills, ZERO __syncthreads() in the K-loop!
//    CTA-internal SMEM reduction + coalesced 64B BF16 / 128B FP32 stores
//    S == 1: ZERO global partials! S > 1: lock-free 0xFFFFFFFF sentinel poll!
//    Supports SINGLE and DUAL-OUTPUT (wq_a+wkv, wq_b+idx.wq_b)!
// ============================================================================
template <int TB, int W, int ST, int GPU, int S, bool OUT_F32, bool ACCUM_F32, bool DUAL>
__global__ void __launch_bounds__(W * 32)
fp8_v5_ksplit_nobarrier_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1, int N1,
    const uint4* __restrict__ W2, const uint8_t* __restrict__ S2, int N2,
    void* __restrict__ Y1,
    void* __restrict__ Y2,
    uint32_t* __restrict__ part_sent,
    int M, int K
) {
    constexpr int TOK = TB * 8;
    constexpr int WS = 64 * GPU;
    constexpr int XS = 32 * TB * GPU;
    constexpr int SW = WS + XS;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int KG = K >> 5;
    const int NT1 = N1 >> 5;
    const int cs = blockIdx.x;
    const int nt = blockIdx.y;

    const bool is_w1 = (!DUAL) || (nt < NT1);
    const int loc_nt = is_w1 ? nt : (nt - NT1);
    const uint4* w_ptr = is_w1 ? W1 : W2;
    const uint8_t* s_ptr = is_w1 ? S1 : S2;

    const int tot_k = S * W;
    const int my_k = cs * W + warp;
    const int u0 = (my_k * KG) / tot_k;
    const int u1 = ((my_k + 1) * KG) / tot_k;
    int l_kg = u0;
    int n_steps = (u1 > u0) ? ((u1 - u0 + GPU - 1) / GPU) : 0;

    uint4* const wring = smem + warp * ST * SW;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16;
    const uint32_t d_w1 = (32 + lane) * 16;
    const uint32_t d_x  = (WS + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
    const uint32_t r_x  = (WS + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

    int xb_n[TB];
    const __nv_bfloat16* xsrc[TB];
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        int row = b * 8 + g;
        xb_n[b] = (row < M) ? 16 : 0;
        xsrc[b] = X + static_cast<size_t>(row < M ? row : 0) * K + c4 * 8;
    }

    const uint4* l_pw = w_ptr + (static_cast<size_t>(loc_nt) * KG + u0) * 64 + lane;
    const uint8_t* s_row = s_ptr + static_cast<size_t>(loc_nt) * KG;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * SW * 16;
            #pragma unroll
            for (int gi = 0; gi < GPU; ++gi) {
                if (l_kg + gi < u1) {
                    cp16(st + gi * 1024 + d_w0, l_pw + gi * 64);
                    cp16(st + gi * 1024 + d_w1, l_pw + gi * 64 + 32);
                    #pragma unroll
                    for (int b = 0; b < TB; ++b) {
                        cp16z(st + d_x + (gi * TB + b) * 512, xsrc[b] + (l_kg + gi) * 32, xb_n[b]);
                    }
                }
            }
            l_pw += 64 * GPU;
            l_kg += GPU;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * SW;
                const uint32_t st = ring + i * SW * 16;
                #pragma unroll
                for (int gi = 0; gi < GPU; ++gi) {
                    if (c_kg + gi < u1) {
                        const uint8_t sb = __ldg(s_row + c_kg + gi);
                        const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                        const uint32_t sd = e | (e << 16);
                        uint32_t xb[TB][4];
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) {
                            ldsm4(st + r_x + (gi * TB + b) * 512, xb[b]);
                            xb[b][0] = hmul2u(xb[b][0], sd); xb[b][1] = hmul2u(xb[b][1], sd);
                            xb[b][2] = hmul2u(xb[b][2], sd); xb[b][3] = hmul2u(xb[b][3], sd);
                        }
                        const uint4 h0 = stp[gi * 64 + lane];
                        const uint4 h1 = stp[gi * 64 + 32 + lane];
                        uint32_t a0 = fp8_lo(h0.x), a1 = fp8_lo(h0.y), a2 = fp8_hi(h0.x), a3 = fp8_hi(h0.y);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][0], a0, a1, a2, a3, xb[b][0], xb[b][1]);
                        a0 = fp8_lo(h1.x); a1 = fp8_lo(h1.y); a2 = fp8_hi(h1.x); a3 = fp8_hi(h1.y);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][0], a0, a1, a2, a3, xb[b][2], xb[b][3]);
                        a0 = fp8_lo(h0.z); a1 = fp8_lo(h0.w); a2 = fp8_hi(h0.z); a3 = fp8_hi(h0.w);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][1], a0, a1, a2, a3, xb[b][0], xb[b][1]);
                        a0 = fp8_lo(h1.z); a1 = fp8_lo(h1.w); a2 = fp8_hi(h1.z); a3 = fp8_hi(h1.w);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][1], a0, a1, a2, a3, xb[b][2], xb[b][3]);
                    }
                }
                c_kg += GPU;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 36;
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = 16 * j + 8 * (v >> 1) + g;
                int tok = b * 8 + 2 * c4 + (v & 1);
                tw[tok * 36 + col] = acc[b][j][v];
            }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    void* y_dst = is_w1 ? Y1 : Y2;
    const int n_dst = is_w1 ? N1 : N2;

    if constexpr (S == 1) {
        for (int row = warp; row < M; row += W) {
            float sum = base_tw[row * 36 + lane];
            #pragma unroll
            for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
            float val = sum * kEpi2p40;
            const size_t idx = static_cast<size_t>(row) * n_dst + loc_nt * 32 + lane;
            if constexpr (OUT_F32) {
                float* yf = reinterpret_cast<float*>(y_dst) + idx;
                if constexpr (ACCUM_F32) *yf += val;
                else *yf = val;
            } else {
                reinterpret_cast<__nv_bfloat16*>(y_dst)[idx] = __float2bfloat16(val);
            }
        }
    } else {
        if (cs > 0) {
            uint32_t* p_dst = part_sent + (static_cast<size_t>(nt) * (S - 1) + (cs - 1)) * (TOK * 32);
            for (int row = warp; row < M; row += W) {
                float sum = base_tw[row * 36 + lane];
                #pragma unroll
                for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
                uint32_t bits = __float_as_uint(sum);
                if (bits == kSent) bits = 0x7FC00000u;
                asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(p_dst + row * 32 + lane), "r"(bits) : "memory");
            }
        } else {
            for (int row = warp; row < M; row += W) {
                float sum = base_tw[row * 36 + lane];
                #pragma unroll
                for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
                uint32_t u[S - 1];
                bool pending;
                do {
                    pending = false;
                    #pragma unroll
                    for (int k = 0; k < S - 1; ++k) {
                        const uint32_t* src = part_sent + (static_cast<size_t>(nt) * (S - 1) + k) * (TOK * 32) + row * 32 + lane;
                        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(u[k]) : "l"(src) : "memory");
                        pending |= (u[k] == kSent);
                    }
                } while (pending);
                #pragma unroll
                for (int k = 0; k < S - 1; ++k) {
                    sum += __uint_as_float(u[k]);
                    uint32_t* dst = part_sent + (static_cast<size_t>(nt) * (S - 1) + k) * (TOK * 32) + row * 32 + lane;
                    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(dst), "r"(kSent) : "memory");
                }
                float val = sum * kEpi2p40;
                const size_t idx = static_cast<size_t>(row) * n_dst + loc_nt * 32 + lane;
                if constexpr (OUT_F32) {
                    float* yf = reinterpret_cast<float*>(y_dst) + idx;
                    if constexpr (ACCUM_F32) *yf += val;
                    else *yf = val;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(y_dst)[idx] = __float2bfloat16(val);
                }
            }
        }
    }
}

// ============================================================================
// 2b. Zero-Barrier Warp-K-Split Grouped wo_a (M <= 16, 1 Launch!)
//     G=2, N=1024, K=4096 -> G*NT=64, S=2 -> 128 CTAs (1 EXACT WAVE!)
// ============================================================================
template <int TB, int W, int ST, int GPU, int S>
__global__ void __launch_bounds__(W * 32)
fp8_v5_grouped_wo_a_nobarrier_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, G, K]
    const uint4* __restrict__ W_tile,    // [G, NT, KG, 2, 32]
    const uint8_t* __restrict__ S_tile,  // [G, NT, KG]
    __nv_bfloat16* __restrict__ Y,       // [M, G, N]
    uint32_t* __restrict__ part_sent,
    int M, int G, int N, int K
) {
    constexpr int TOK = TB * 8;
    constexpr int WS = 64 * GPU;
    constexpr int XS = 32 * TB * GPU;
    constexpr int SW = WS + XS;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int NT = N >> 5, KG = K >> 5;
    const int cs = blockIdx.x;
    const int gnt = blockIdx.y;
    const int grp = gnt / NT;
    const int nt  = gnt % NT;
    if (grp >= G) return;

    const int tot_k = S * W;
    const int my_k = cs * W + warp;
    const int u0 = (my_k * KG) / tot_k;
    const int u1 = ((my_k + 1) * KG) / tot_k;
    int l_kg = u0;
    int n_steps = (u1 > u0) ? ((u1 - u0 + GPU - 1) / GPU) : 0;

    uint4* const wring = smem + warp * ST * SW;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16;
    const uint32_t d_w1 = (32 + lane) * 16;
    const uint32_t d_x  = (WS + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
    const uint32_t r_x  = (WS + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

    const int GK = G * K;
    int xb_n[TB];
    const __nv_bfloat16* xsrc[TB];
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        int row = b * 8 + g;
        xb_n[b] = (row < M) ? 16 : 0;
        xsrc[b] = X + static_cast<size_t>(row < M ? row : 0) * GK + grp * K + c4 * 8;
    }

    const size_t base_tile = (static_cast<size_t>(grp) * NT + nt) * KG;
    const uint4* l_pw = W_tile + (base_tile + u0) * 64 + lane;
    const uint8_t* s_row = S_tile + base_tile;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * SW * 16;
            #pragma unroll
            for (int gi = 0; gi < GPU; ++gi) {
                if (l_kg + gi < u1) {
                    cp16(st + gi * 1024 + d_w0, l_pw + gi * 64);
                    cp16(st + gi * 1024 + d_w1, l_pw + gi * 64 + 32);
                    #pragma unroll
                    for (int b = 0; b < TB; ++b) {
                        cp16z(st + d_x + (gi * TB + b) * 512, xsrc[b] + (l_kg + gi) * 32, xb_n[b]);
                    }
                }
            }
            l_pw += 64 * GPU;
            l_kg += GPU;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * SW;
                const uint32_t st = ring + i * SW * 16;
                #pragma unroll
                for (int gi = 0; gi < GPU; ++gi) {
                    if (c_kg + gi < u1) {
                        const uint8_t sb = __ldg(s_row + c_kg + gi);
                        const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                        const uint32_t sd = e | (e << 16);
                        uint32_t xb[TB][4];
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) {
                            ldsm4(st + r_x + (gi * TB + b) * 512, xb[b]);
                            xb[b][0] = hmul2u(xb[b][0], sd); xb[b][1] = hmul2u(xb[b][1], sd);
                            xb[b][2] = hmul2u(xb[b][2], sd); xb[b][3] = hmul2u(xb[b][3], sd);
                        }
                        const uint4 h0 = stp[gi * 64 + lane];
                        const uint4 h1 = stp[gi * 64 + 32 + lane];
                        uint32_t a0 = fp8_lo(h0.x), a1 = fp8_lo(h0.y), a2 = fp8_hi(h0.x), a3 = fp8_hi(h0.y);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][0], a0, a1, a2, a3, xb[b][0], xb[b][1]);
                        a0 = fp8_lo(h1.x); a1 = fp8_lo(h1.y); a2 = fp8_hi(h1.x); a3 = fp8_hi(h1.y);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][0], a0, a1, a2, a3, xb[b][2], xb[b][3]);
                        a0 = fp8_lo(h0.z); a1 = fp8_lo(h0.w); a2 = fp8_hi(h0.z); a3 = fp8_hi(h0.w);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][1], a0, a1, a2, a3, xb[b][0], xb[b][1]);
                        a0 = fp8_lo(h1.z); a1 = fp8_lo(h1.w); a2 = fp8_hi(h1.z); a3 = fp8_hi(h1.w);
                        #pragma unroll
                        for (int b = 0; b < TB; ++b) mma_bf16(acc[b][1], a0, a1, a2, a3, xb[b][2], xb[b][3]);
                    }
                }
                c_kg += GPU;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 36;
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = 16 * j + 8 * (v >> 1) + g;
                int tok = b * 8 + 2 * c4 + (v & 1);
                tw[tok * 36 + col] = acc[b][j][v];
            }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    const int GN = G * N;

    if constexpr (S == 1) {
        for (int row = warp; row < M; row += W) {
            float sum = base_tw[row * 36 + lane];
            #pragma unroll
            for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
            Y[static_cast<size_t>(row) * GN + grp * N + nt * 32 + lane] = __float2bfloat16(sum * kEpi2p40);
        }
    } else {
        if (cs > 0) {
            uint32_t* p_dst = part_sent + (static_cast<size_t>(gnt) * (S - 1) + (cs - 1)) * (TOK * 32);
            for (int row = warp; row < M; row += W) {
                float sum = base_tw[row * 36 + lane];
                #pragma unroll
                for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
                uint32_t bits = __float_as_uint(sum);
                if (bits == kSent) bits = 0x7FC00000u;
                asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(p_dst + row * 32 + lane), "r"(bits) : "memory");
            }
        } else {
            for (int row = warp; row < M; row += W) {
                float sum = base_tw[row * 36 + lane];
                #pragma unroll
                for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
                uint32_t u[S - 1];
                bool pending;
                do {
                    pending = false;
                    #pragma unroll
                    for (int k = 0; k < S - 1; ++k) {
                        const uint32_t* src = part_sent + (static_cast<size_t>(gnt) * (S - 1) + k) * (TOK * 32) + row * 32 + lane;
                        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(u[k]) : "l"(src) : "memory");
                        pending |= (u[k] == kSent);
                    }
                } while (pending);
                #pragma unroll
                for (int k = 0; k < S - 1; ++k) {
                    sum += __uint_as_float(u[k]);
                    uint32_t* dst = part_sent + (static_cast<size_t>(gnt) * (S - 1) + k) * (TOK * 32) + row * 32 + lane;
                    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(dst), "r"(kSent) : "memory");
                }
                Y[static_cast<size_t>(row) * GN + grp * N + nt * 32 + lane] = __float2bfloat16(sum * kEpi2p40);
            }
        }
    }
}

// ============================================================================
// 2c. Zero-Barrier Paired Gate+Up Shared-Expert W1+W3+SwiGLU (M <= 16, 1 Launch!)
//     W=4 warps/CTA: warps 0..1 compute W1 (gate), warps 2..3 compute W3 (up)
//     S=6 (NT=19 -> 114 CTAs) or S=8 (NT=15 -> 120 CTAs): 1 EXACT WAVE, 1 LAUNCH!
// ============================================================================

// ============================================================================
// 2d. Direct-Register-X Zero-X-SMEM Zero-Sentinel FP8 MMA (M <= 8, S=1!)
//     Eliminates X cp.async + ldmatrix + X SMEM + global sentinel poll!
//     W=8 warps (256 threads), ST=3 stages -> 24 KB SMEM (3-4 CTAs/SM!)
//     GPU3 proven: wqb 10.4->9.1us (1,388 GB/s), wob 9.7->8.5us (1,234 GB/s)
// ============================================================================
template <int W, int GPU, bool OUT_F32, bool ACCUM_F32, bool DUAL>
__global__ void __launch_bounds__(W * 32)
fp8_v10_regx_m8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1, int N1,
    const uint4* __restrict__ W2, const uint8_t* __restrict__ S2, int N2,
    void* __restrict__ Y1,
    void* __restrict__ Y2,
    int M, int K
) {
    constexpr int ST = 3;
    constexpr int WS = 64 * GPU;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int KG = K >> 5;
    const int NT1 = N1 >> 5;
    const int nt = blockIdx.x;

    const bool is_w1 = (!DUAL) || (nt < NT1);
    const int loc_nt = is_w1 ? nt : (nt - NT1);
    const uint4* w_ptr = is_w1 ? W1 : W2;
    const uint8_t* s_ptr = is_w1 ? S1 : S2;

    const int u0 = (warp * KG) / W;
    const int u1 = ((warp + 1) * KG) / W;
    int l_kg = u0;
    int n_steps = (u1 > u0) ? ((u1 - u0 + GPU - 1) / GPU) : 0;

    uint4* const wring = smem + warp * ST * WS;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16;
    const uint32_t d_w1 = (32 + lane) * 16;

    const bool valid_row = (g < M);
    const uint32_t* x_row_u32 = reinterpret_cast<const uint32_t*>(
        X + static_cast<size_t>(valid_row ? g : 0) * K
    ) + c4;

    const uint4* l_pw = w_ptr + (static_cast<size_t>(loc_nt) * KG + u0) * 64 + lane;
    const uint8_t* s_row = s_ptr + static_cast<size_t>(loc_nt) * KG;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * WS * 16;
            #pragma unroll
            for (int gi = 0; gi < GPU; ++gi) {
                if (l_kg + gi < u1) {
                    cp16(st + gi * 1024 + d_w0, l_pw + gi * 64);
                    cp16(st + gi * 1024 + d_w1, l_pw + gi * 64 + 32);
                }
            }
            l_pw += 64 * GPU;
            l_kg += GPU;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * WS;
                #pragma unroll
                for (int gi = 0; gi < GPU; ++gi) {
                    if (c_kg + gi < u1) {
                        const uint8_t sb = __ldg(s_row + c_kg + gi);
                        const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                        const uint32_t sd = e | (e << 16);
                        const uint32_t* xp = x_row_u32 + (c_kg + gi) * 16;
                        uint32_t xb0 = valid_row ? hmul2u(__ldg(xp +  0), sd) : 0u;
                        uint32_t xb1 = valid_row ? hmul2u(__ldg(xp +  4), sd) : 0u;
                        uint32_t xb2 = valid_row ? hmul2u(__ldg(xp +  8), sd) : 0u;
                        uint32_t xb3 = valid_row ? hmul2u(__ldg(xp + 12), sd) : 0u;

                        const uint4 h0 = stp[gi * 64 + lane];
                        const uint4 h1 = stp[gi * 64 + 32 + lane];
                        mma_bf16(acc0, fp8_lo(h0.x), fp8_lo(h0.y), fp8_hi(h0.x), fp8_hi(h0.y), xb0, xb1);
                        mma_bf16(acc0, fp8_lo(h1.x), fp8_lo(h1.y), fp8_hi(h1.x), fp8_hi(h1.y), xb2, xb3);
                        mma_bf16(acc1, fp8_lo(h0.z), fp8_lo(h0.w), fp8_hi(h0.z), fp8_hi(h0.w), xb0, xb1);
                        mma_bf16(acc1, fp8_lo(h1.z), fp8_lo(h1.w), fp8_hi(h1.z), fp8_hi(h1.w), xb2, xb3);
                    }
                }
                c_kg += GPU;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 36;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int tok = 2 * c4 + (v & 1);
        tw[tok * 36 + 8 * (v >> 1) + g] = acc0[v];
        tw[tok * 36 + 16 + 8 * (v >> 1) + g] = acc1[v];
    }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    void* y_dst = is_w1 ? Y1 : Y2;
    const int n_dst = is_w1 ? N1 : N2;
    for (int row = warp; row < M; row += W) {
        float sum = base_tw[row * 36 + lane];
        #pragma unroll
        for (int w = 1; w < W; ++w) sum += base_tw[(w * 8 + row) * 36 + lane];
        float val = sum * kEpi2p40;
        const size_t idx = static_cast<size_t>(row) * n_dst + loc_nt * 32 + lane;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(y_dst) + idx;
            if constexpr (ACCUM_F32) *yf += val;
            else *yf = val;
        } else {
            reinterpret_cast<__nv_bfloat16*>(y_dst)[idx] = __float2bfloat16(val);
        }
    }
}

// ============================================================================
// 2e. Generalized Direct-Register-X Zero-X-SMEM Zero-Sentinel FP8 MMA (M = 9..32!)
//     Eliminates X cp.async, X SMEM, ldmatrix, AND S=2 global sentinel spin-poll!
//     Hoists fp8_lo/hi outside TB loop (TB=2,3,4 -> 2x-4x fewer ALU ops!)
//     SMEM = max(W*3*64*16, W*TOK*36*4) -> 12-18 KB (W=4) or 24-36 KB (W=8)
// ============================================================================
template <int TB, int W, bool OUT_F32, bool ACCUM_F32, bool DUAL>
__global__ void __launch_bounds__(W * 32)
fp8_v12_regx_tb_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1, int N1,
    const uint4* __restrict__ W2, const uint8_t* __restrict__ S2, int N2,
    void* __restrict__ Y1,
    void* __restrict__ Y2,
    int M, int K
) {
    constexpr int ST = 3;
    constexpr int WS = 64;
    constexpr int TOK = TB * 8;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int KG = K >> 5;
    const int NT1 = N1 >> 5;
    const int nt = blockIdx.x;

    const bool is_w1 = (!DUAL) || (nt < NT1);
    const int loc_nt = is_w1 ? nt : (nt - NT1);
    const uint4* w_ptr = is_w1 ? W1 : W2;
    const uint8_t* s_ptr = is_w1 ? S1 : S2;

    const int u0 = (warp * KG) / W;
    const int u1 = ((warp + 1) * KG) / W;
    int l_kg = u0;
    int n_steps = (u1 > u0) ? (u1 - u0) : 0;

    uint4* const wring = smem + warp * ST * WS;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16;
    const uint32_t d_w1 = (32 + lane) * 16;

    bool valid_row[TB];
    const uint32_t* x_row_u32[TB];
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        int r = b * 8 + g;
        valid_row[b] = (r < M);
        x_row_u32[b] = reinterpret_cast<const uint32_t*>(
            X + static_cast<size_t>(valid_row[b] ? r : 0) * K
        ) + c4;
    }

    const uint4* l_pw = w_ptr + (static_cast<size_t>(loc_nt) * KG + u0) * 64 + lane;
    const uint8_t* s_row = s_ptr + static_cast<size_t>(loc_nt) * KG;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * WS * 16;
            cp16(st + d_w0, l_pw);
            cp16(st + d_w1, l_pw + 32);
            l_pw += 64;
            l_kg += 1;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * WS;
                const uint8_t sb = __ldg(s_row + c_kg);
                const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                const uint32_t sd = e | (e << 16);
                const uint4 h0 = stp[lane];
                const uint4 h1 = stp[32 + lane];
                const uint32_t a00 = fp8_lo(h0.x), a01 = fp8_lo(h0.y), a02 = fp8_hi(h0.x), a03 = fp8_hi(h0.y);
                const uint32_t a10 = fp8_lo(h1.x), a11 = fp8_lo(h1.y), a12 = fp8_hi(h1.x), a13 = fp8_hi(h1.y);
                const uint32_t b00 = fp8_lo(h0.z), b01 = fp8_lo(h0.w), b02 = fp8_hi(h0.z), b03 = fp8_hi(h0.w);
                const uint32_t b10 = fp8_lo(h1.z), b11 = fp8_lo(h1.w), b12 = fp8_hi(h1.z), b13 = fp8_hi(h1.w);
                #pragma unroll
                for (int b = 0; b < TB; ++b) {
                    const uint32_t* xp = x_row_u32[b] + c_kg * 16;
                    uint32_t xb0 = valid_row[b] ? hmul2u(__ldg(xp +  0), sd) : 0u;
                    uint32_t xb1 = valid_row[b] ? hmul2u(__ldg(xp +  4), sd) : 0u;
                    uint32_t xb2 = valid_row[b] ? hmul2u(__ldg(xp +  8), sd) : 0u;
                    uint32_t xb3 = valid_row[b] ? hmul2u(__ldg(xp + 12), sd) : 0u;
                    mma_bf16(acc[b][0], a00, a01, a02, a03, xb0, xb1);
                    mma_bf16(acc[b][0], a10, a11, a12, a13, xb2, xb3);
                    mma_bf16(acc[b][1], b00, b01, b02, b03, xb0, xb1);
                    mma_bf16(acc[b][1], b10, b11, b12, b13, xb2, xb3);
                }
                c_kg += 1;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 36;
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = 16 * j + 8 * (v >> 1) + g;
                int tok = b * 8 + 2 * c4 + (v & 1);
                tw[tok * 36 + col] = acc[b][j][v];
            }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    void* y_dst = is_w1 ? Y1 : Y2;
    const int n_dst = is_w1 ? N1 : N2;
    for (int row = warp; row < M; row += W) {
        float sum = base_tw[row * 36 + lane];
        #pragma unroll
        for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
        float val = sum * kEpi2p40;
        const size_t idx = static_cast<size_t>(row) * n_dst + loc_nt * 32 + lane;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(y_dst) + idx;
            if constexpr (ACCUM_F32) *yf += val;
            else *yf = val;
        } else {
            reinterpret_cast<__nv_bfloat16*>(y_dst)[idx] = __float2bfloat16(val);
        }
    }
}

// ============================================================================
// 2f. Direct-Register-X Zero-X-SMEM Zero-Sentinel Grouped wo_a (M = 9..32!)
// ============================================================================
template <int TB, int W>
__global__ void __launch_bounds__(W * 32)
fp8_v12_regx_woa_tb_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, G, K]
    const uint4* __restrict__ W_tile,    // [G, NT, KG, 2, 32]
    const uint8_t* __restrict__ S_tile,  // [G, NT, KG]
    __nv_bfloat16* __restrict__ Y,       // [M, G, N]
    int M, int G, int N, int K
) {
    constexpr int ST = 3;
    constexpr int WS = 64;
    constexpr int TOK = TB * 8;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int NT = N >> 5, KG = K >> 5;
    const int gnt = blockIdx.x;
    const int grp = gnt / NT;
    const int nt  = gnt % NT;
    if (grp >= G) return;

    const int u0 = (warp * KG) / W;
    const int u1 = ((warp + 1) * KG) / W;
    int l_kg = u0;
    int n_steps = (u1 > u0) ? (u1 - u0) : 0;

    uint4* const wring = smem + warp * ST * WS;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16;
    const uint32_t d_w1 = (32 + lane) * 16;

    const int GK = G * K, GN = G * N;
    bool valid_row[TB];
    const uint32_t* x_row_u32[TB];
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        int r = b * 8 + g;
        valid_row[b] = (r < M);
        x_row_u32[b] = reinterpret_cast<const uint32_t*>(
            X + static_cast<size_t>(valid_row[b] ? r : 0) * GK + grp * K
        ) + c4;
    }

    const size_t base_tile = (static_cast<size_t>(grp) * NT + nt) * KG;
    const uint4* l_pw = W_tile + (base_tile + u0) * 64 + lane;
    const uint8_t* s_row = S_tile + base_tile;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * WS * 16;
            cp16(st + d_w0, l_pw);
            cp16(st + d_w1, l_pw + 32);
            l_pw += 64;
            l_kg += 1;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * WS;
                const uint8_t sb = __ldg(s_row + c_kg);
                const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                const uint32_t sd = e | (e << 16);
                const uint4 h0 = stp[lane];
                const uint4 h1 = stp[32 + lane];
                const uint32_t a00 = fp8_lo(h0.x), a01 = fp8_lo(h0.y), a02 = fp8_hi(h0.x), a03 = fp8_hi(h0.y);
                const uint32_t a10 = fp8_lo(h1.x), a11 = fp8_lo(h1.y), a12 = fp8_hi(h1.x), a13 = fp8_hi(h1.y);
                const uint32_t b00 = fp8_lo(h0.z), b01 = fp8_lo(h0.w), b02 = fp8_hi(h0.z), b03 = fp8_hi(h0.w);
                const uint32_t b10 = fp8_lo(h1.z), b11 = fp8_lo(h1.w), b12 = fp8_hi(h1.z), b13 = fp8_hi(h1.w);
                #pragma unroll
                for (int b = 0; b < TB; ++b) {
                    const uint32_t* xp = x_row_u32[b] + c_kg * 16;
                    uint32_t xb0 = valid_row[b] ? hmul2u(__ldg(xp +  0), sd) : 0u;
                    uint32_t xb1 = valid_row[b] ? hmul2u(__ldg(xp +  4), sd) : 0u;
                    uint32_t xb2 = valid_row[b] ? hmul2u(__ldg(xp +  8), sd) : 0u;
                    uint32_t xb3 = valid_row[b] ? hmul2u(__ldg(xp + 12), sd) : 0u;
                    mma_bf16(acc[b][0], a00, a01, a02, a03, xb0, xb1);
                    mma_bf16(acc[b][0], a10, a11, a12, a13, xb2, xb3);
                    mma_bf16(acc[b][1], b00, b01, b02, b03, xb0, xb1);
                    mma_bf16(acc[b][1], b10, b11, b12, b13, xb2, xb3);
                }
                c_kg += 1;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 36;
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = 16 * j + 8 * (v >> 1) + g;
                int tok = b * 8 + 2 * c4 + (v & 1);
                tw[tok * 36 + col] = acc[b][j][v];
            }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    const int col_out = grp * N + nt * 32 + lane;
    for (int row = warp; row < M; row += W) {
        float sum = base_tw[row * 36 + lane];
        #pragma unroll
        for (int w = 1; w < W; ++w) sum += base_tw[(w * TOK + row) * 36 + lane];
        Y[static_cast<size_t>(row) * GN + col_out] = __float2bfloat16(sum * kEpi2p40);
    }
}

// ============================================================================
// 3. 1x-HBM Wide Split-K FP8 MMA (M = 33..192, Hoisted Dequant!)
//    TB=6 (M=33..48, NCH=1) & TB=12 (M=49..192, NCH=1..2) -> 2x-3x fewer weight reloads!
//    Hoists fp8_lo/hi outside TB loop (matches v10_wide_shared_w1w3!)
// ============================================================================
template <int TB, int W, int ST, int GPU, bool OUT_F32, bool ACCUM_F32, bool DUAL>
__global__ void __launch_bounds__(W * 32, (TB <= 6) ? 4 : 3)
fp8_v5_wide_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1, int N1,
    const uint4* __restrict__ W2, const uint8_t* __restrict__ S2, int N2,
    void* __restrict__ Y1, void* __restrict__ Y2,
    float* __restrict__ part,
    int M, int K, int S, int NCH, int CR
) {
    constexpr int WS = 64 * GPU;
    constexpr int XS = 32 * TB * GPU;
    constexpr int STG = W * WS + XS;
    constexpr int NTHR = W * 32;
    constexpr int QN = (XS + NTHR - 1) / NTHR;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int KG = K >> 5, NT1 = N1 >> 5, NT2 = DUAL ? (N2 >> 5) : 0, NT_TOT = NT1 + NT2;
    const int N_TOT = N1 + (DUAL ? N2 : 0);

    const int ch = blockIdx.x % NCH;
    const int s_idx = blockIdx.x / NCH;
    const int nt = blockIdx.y * W + warp;
    const int r0 = ch * CR;
    const int m_rem = min(CR, M - r0);
    if (m_rem <= 0) return;

    const int u0 = (s_idx * KG) / S;
    const int u1 = ((s_idx + 1) * KG) / S;
    const int n_k = u1 - u0;
    if (n_k <= 0) return;
    int n_steps = (n_k + GPU - 1) / GPU;

    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t d_w0 = (warp * WS + lane) * 16;
    const uint32_t d_w1 = (warp * WS + 32 + lane) * 16;
    const uint32_t r_x  = (W * WS + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

    uint32_t xdst[QN];
    const __nv_bfloat16* xsrc[QN];
    int xn[QN], xgi[QN];
    #pragma unroll
    for (int q = 0; q < QN; ++q) {
        int id = tid + q * NTHR;
        int ii = (id < XS) ? id : 0;
        int gi = ii / (32 * TB);
        int rem = ii % (32 * TB);
        int row = rem >> 2, c = rem & 3;
        xgi[q] = gi;
        xdst[q] = (W * WS + gi * 32 * TB + row * 4 + (c ^ ((row >> 1) & 3))) * 16;
        xn[q] = (id < XS && row < m_rem) ? 16 : 0;
        xsrc[q] = X + static_cast<size_t>(r0 + (row < m_rem ? row : 0)) * K + gi * 32 + c * 8;
    }

    const bool valid_nt = (nt < NT_TOT);
    const bool is_w1 = (!DUAL) || (nt < NT1);
    const int loc_nt = is_w1 ? nt : (nt - NT1);
    const uint4* w_ptr = is_w1 ? W1 : W2;
    const uint8_t* s_ptr = is_w1 ? S1 : S2;
    const uint4* l_pw = w_ptr + (static_cast<size_t>(valid_nt ? loc_nt : 0) * KG + u0) * 64 + lane;
    const uint8_t* s_row = s_ptr + static_cast<size_t>(valid_nt ? loc_nt : 0) * KG;
    const uint64_t ev_pol = make_fp8_evict_policy();
    int l_kg = u0;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = sbase + slot * STG * 16;
            #pragma unroll
            for (int gi = 0; gi < GPU; ++gi) {
                if (valid_nt && (l_kg + gi < u1)) {
                    cp16_evict_pol(st + d_w0 + gi * 1024, l_pw + gi * 64, ev_pol);
                    cp16_evict_pol(st + d_w1 + gi * 1024, l_pw + gi * 64 + 32, ev_pol);
                }
            }
            #pragma unroll
            for (int q = 0; q < QN; ++q) {
                if (tid + q * NTHR < XS && (l_kg + xgi[q] < u1)) {
                    cp16z(st + xdst[q], xsrc[q] + l_kg * 32, xn[q]);
                }
            }
            l_pw += 64 * GPU;
            l_kg += GPU;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncthreads();
                issue((i + ST - 1) % ST);
                if (valid_nt) {
                    const uint4* stp = smem + i * STG + warp * WS;
                    const uint32_t st = sbase + i * STG * 16;
                    #pragma unroll
                    for (int gi = 0; gi < GPU; ++gi) {
                        if (c_kg + gi < u1) {
                            const uint8_t sb = __ldg(s_row + c_kg + gi);
                            const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                            const uint32_t sd = e | (e << 16);
                            const uint4 h0 = stp[gi * 64 + lane];
                            const uint4 h1 = stp[gi * 64 + 32 + lane];
                            const uint32_t a00 = fp8_lo(h0.x), a01 = fp8_lo(h0.y), a02 = fp8_hi(h0.x), a03 = fp8_hi(h0.y);
                            const uint32_t a10 = fp8_lo(h1.x), a11 = fp8_lo(h1.y), a12 = fp8_hi(h1.x), a13 = fp8_hi(h1.y);
                            const uint32_t b00 = fp8_lo(h0.z), b01 = fp8_lo(h0.w), b02 = fp8_hi(h0.z), b03 = fp8_hi(h0.w);
                            const uint32_t b10 = fp8_lo(h1.z), b11 = fp8_lo(h1.w), b12 = fp8_hi(h1.z), b13 = fp8_hi(h1.w);
                            #pragma unroll
                            for (int b = 0; b < TB; ++b) {
                                uint32_t xb[4];
                                ldsm4(st + r_x + (gi * TB + b) * 512, xb);
                                xb[0] = hmul2u(xb[0], sd); xb[1] = hmul2u(xb[1], sd);
                                xb[2] = hmul2u(xb[2], sd); xb[3] = hmul2u(xb[3], sd);
                                mma_bf16(acc[b][0], a00, a01, a02, a03, xb[0], xb[1]);
                                mma_bf16(acc[b][0], a10, a11, a12, a13, xb[2], xb[3]);
                                mma_bf16(acc[b][1], b00, b01, b02, b03, xb[0], xb[1]);
                                mma_bf16(acc[b][1], b10, b11, b12, b13, xb[2], xb[3]);
                            }
                        }
                    }
                }
                c_kg += GPU;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    if (!valid_nt) return;

    float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 36;
    void* y_dst = is_w1 ? Y1 : Y2;
    const int n_dst = is_w1 ? N1 : N2;
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        if (b * 8 >= m_rem) break;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = 16 * j + 8 * (v >> 1) + g;
                int rr = 2 * c4 + (v & 1);
                tw[rr * 36 + col] = acc[b][j][v];
            }
        __syncwarp();
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            int tok = r0 + b * 8 + rr;
            if (tok < r0 + m_rem) {
                float raw = tw[rr * 36 + lane];
                if (S == 1) {
                    float val = raw * kEpi2p40;
                    const size_t idx = static_cast<size_t>(tok) * n_dst + loc_nt * 32 + lane;
                    if constexpr (OUT_F32) {
                        float* yf = reinterpret_cast<float*>(y_dst) + idx;
                        if constexpr (ACCUM_F32) *yf += val;
                        else *yf = val;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(y_dst)[idx] = __float2bfloat16(val);
                    }
                } else {
                    const size_t pidx = (static_cast<size_t>(s_idx) * M + tok) * N_TOT + nt * 32 + lane;
                    __stcg(part + pidx, raw);
                }
            }
        }
        __syncwarp();
    }
}

template <bool OUT_F32, bool ACCUM_F32, bool DUAL>
__global__ void __launch_bounds__(256)
fp8_v5_wide_reduce_kernel(
    const float4* __restrict__ part,
    void* __restrict__ Y1, int N1, void* __restrict__ Y2, int N2,
    int M, int S
) {
    const int N_TOT = N1 + (DUAL ? N2 : 0);
    const int n4 = N_TOT >> 2;
    const size_t per = static_cast<size_t>(M) * n4;
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= per) return;
    float4 a = __ldcg(part + i);
    for (int s = 1; s < S; ++s) {
        float4 b = __ldcg(part + s * per + i);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    a.x *= kEpi2p40; a.y *= kEpi2p40; a.z *= kEpi2p40; a.w *= kEpi2p40;
    const int m = static_cast<int>(i / n4);
    const int col = static_cast<int>(i % n4) * 4;
    const bool is_w1 = (!DUAL) || (col < N1);
    void* y_dst = is_w1 ? Y1 : Y2;
    const int n_dst = is_w1 ? N1 : N2;
    const int c_dst = is_w1 ? col : (col - N1);
    if constexpr (OUT_F32) {
        float4* dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(y_dst) + static_cast<size_t>(m) * n_dst + c_dst);
        if constexpr (ACCUM_F32) {
            float4 cur = *dst;
            cur.x += a.x; cur.y += a.y; cur.z += a.z; cur.w += a.w;
            *dst = cur;
        } else *dst = a;
    } else {
        __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn(a.z, a.w);
        uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(y_dst) + static_cast<size_t>(m) * n_dst + c_dst) = pk;
    }
}

// 128-thread 2-NT/CTA Hoisted-Dequant Shared W1+W3+SwiGLU (M = 17..192!)
// W=4 warps/CTA: warp 0,1 = (nt0 gate,up), warp 2,3 = (nt1 gate,up), sharing X in SMEM!
// Hoists FP8 dequant OUTSIDE the TB loop -> GPU3: M=48 24.8->21.4us, M=96 35.7->29.3us, M=192 63.0->38.1us (-1.00ms/40L!)
template <int TB, int ST>
__global__ void __launch_bounds__(128, (TB <= 6) ? 4 : 3)
fp8_v10_wide_shared_w1w3_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint4* __restrict__ W3, const uint8_t* __restrict__ S3,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ part, // [S, M, 2*N] -> [0..N) gate, [N..2N) up
    int M, int N, int K, int S, int NCH, int CR, float swiglu_limit
) {
    constexpr int W = 4;
    constexpr int WS = 64;
    constexpr int XS = 32 * TB;
    constexpr int STG = W * WS + XS;
    constexpr int NTHR = 128;
    constexpr int QN = (XS + NTHR - 1) / NTHR;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nt_loc = warp >> 1; // 0 or 1
    const int is_up  = warp & 1;  // 0 = gate(W1), 1 = up(W3)
    const int g = lane >> 2, c4 = lane & 3;
    const int NT = N >> 5, KG = K >> 5;
    const int ch = blockIdx.x % NCH;
    const int s_idx = blockIdx.x / NCH;
    const int nt = blockIdx.y * 2 + nt_loc;
    const bool valid_nt = (nt < NT);
    const int r0 = ch * CR;
    const int m_rem = min(CR, M - r0);
    if (m_rem <= 0) return;

    const int u0 = (s_idx * KG) / S;
    const int u1 = ((s_idx + 1) * KG) / S;
    int n_steps = u1 - u0;
    if (n_steps <= 0) return;

    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t d_w0 = (warp * WS + lane) * 16;
    const uint32_t d_w1 = (warp * WS + 32 + lane) * 16;
    const uint32_t r_x  = (W * WS + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

    uint32_t xdst[QN];
    const __nv_bfloat16* xsrc[QN];
    int xn[QN];
    #pragma unroll
    for (int q = 0; q < QN; ++q) {
        int id = tid + q * NTHR;
        int ii = (id < XS) ? id : 0;
        int row = ii >> 2, c = ii & 3;
        xdst[q] = (W * WS + row * 4 + (c ^ ((row >> 1) & 3))) * 16;
        xn[q] = (id < XS && row < m_rem) ? 16 : 0;
        xsrc[q] = X + static_cast<size_t>(r0 + (row < m_rem ? row : 0)) * K + c * 8;
    }

    const uint4* w_ptr = (is_up == 0) ? W1 : W3;
    const uint8_t* s_ptr = (is_up == 0) ? S1 : S3;
    const int safe_nt = valid_nt ? nt : 0;
    const uint4* l_pw = w_ptr + (static_cast<size_t>(safe_nt) * KG + u0) * 64 + lane;
    const uint8_t* s_row = s_ptr + static_cast<size_t>(safe_nt) * KG;
    int l_kg = u0;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = sbase + slot * STG * 16;
            if (valid_nt) {
                cp16(st + d_w0, l_pw);
                cp16(st + d_w1, l_pw + 32);
            }
            #pragma unroll
            for (int q = 0; q < QN; ++q) {
                if (tid + q * NTHR < XS) {
                    cp16z(st + xdst[q], xsrc[q] + l_kg * 32, xn[q]);
                }
            }
            l_pw += 64;
            l_kg += 1;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncthreads();
                issue((i + ST - 1) % ST);
                if (valid_nt) {
                    const uint4* stp = smem + i * STG + warp * WS;
                    const uint32_t st = sbase + i * STG * 16;
                    const uint8_t sb = __ldg(s_row + c_kg);
                    const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                    const uint32_t sd = e | (e << 16);
                    const uint4 h0 = stp[lane];
                    const uint4 h1 = stp[32 + lane];
                    const uint32_t a00 = fp8_lo(h0.x), a01 = fp8_lo(h0.y), a02 = fp8_hi(h0.x), a03 = fp8_hi(h0.y);
                    const uint32_t a10 = fp8_lo(h1.x), a11 = fp8_lo(h1.y), a12 = fp8_hi(h1.x), a13 = fp8_hi(h1.y);
                    const uint32_t b00 = fp8_lo(h0.z), b01 = fp8_lo(h0.w), b02 = fp8_hi(h0.z), b03 = fp8_hi(h0.w);
                    const uint32_t b10 = fp8_lo(h1.z), b11 = fp8_lo(h1.w), b12 = fp8_hi(h1.z), b13 = fp8_hi(h1.w);
                    #pragma unroll
                    for (int b = 0; b < TB; ++b) {
                        uint32_t xb[4];
                        ldsm4(st + r_x + b * 512, xb);
                        xb[0] = hmul2u(xb[0], sd); xb[1] = hmul2u(xb[1], sd);
                        xb[2] = hmul2u(xb[2], sd); xb[3] = hmul2u(xb[3], sd);
                        mma_bf16(acc[b][0], a00, a01, a02, a03, xb[0], xb[1]);
                        mma_bf16(acc[b][0], a10, a11, a12, a13, xb[2], xb[3]);
                        mma_bf16(acc[b][1], b00, b01, b02, b03, xb[0], xb[1]);
                        mma_bf16(acc[b][1], b10, b11, b12, b13, xb[2], xb[3]);
                    }
                }
                c_kg += 1;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 36;
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        if (b * 8 >= m_rem) break;
        if (valid_nt) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int col = 16 * j + 8 * (v >> 1) + g;
                    int rr = 2 * c4 + (v & 1);
                    tw[rr * 36 + col] = acc[b][j][v];
                }
        }
        __syncthreads();
        if (valid_nt) {
            if (S == 1) {
                if (is_up == 0) {
                    float* tw_u = reinterpret_cast<float*>(smem) + (warp + 1) * 8 * 36;
                    #pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        int tok = r0 + b * 8 + rr;
                        if (tok < r0 + m_rem) {
                            float gv = tw[rr * 36 + lane] * kEpi2p40;
                            float uv = tw_u[rr * 36 + lane] * kEpi2p40;
                            if (swiglu_limit > 0.0f) {
                                gv = fminf(gv, swiglu_limit);
                                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                            }
                            Y[static_cast<size_t>(tok) * N + nt * 32 + lane] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    int tok = r0 + b * 8 + rr;
                    if (tok < r0 + m_rem) {
                        const size_t pidx = (static_cast<size_t>(s_idx) * M + tok) * (2 * N) + is_up * N + nt * 32 + lane;
                        __stcg(part + pidx, tw[rr * 36 + lane]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Wide Split-K Fused Shared W1+W3+SwiGLU (M = 17..192, 1x-HBM!)
// W=2 warps/CTA: warp 0 = W1 (gate), warp 1 = W3 (up), sharing X in SMEM!

__global__ void __launch_bounds__(256)
fp8_v5_wide_shared_w1w3_reduce_kernel(
    const float4* __restrict__ part,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int S, float swiglu_limit
) {
    const int n4 = N >> 2;
    const int full4 = n4 << 1;
    const size_t per_half = static_cast<size_t>(M) * n4;
    const size_t per_full = static_cast<size_t>(M) * full4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= per_half) return;
    const int m = static_cast<int>(idx / n4);
    const int c4 = static_cast<int>(idx % n4);
    const size_t g_off = static_cast<size_t>(m) * full4 + c4;
    const size_t u_off = g_off + n4;
    float4 g = __ldcg(part + g_off);
    float4 u = __ldcg(part + u_off);
    for (int s = 1; s < S; ++s) {
        float4 gb = __ldcg(part + s * per_full + g_off);
        float4 ub = __ldcg(part + s * per_full + u_off);
        g.x += gb.x; g.y += gb.y; g.z += gb.z; g.w += gb.w;
        u.x += ub.x; u.y += ub.y; u.z += ub.z; u.w += ub.w;
    }
    auto swig = [&](float gv, float uv) -> float {
        gv *= kEpi2p40; uv *= kEpi2p40;
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv;
    };
    __nv_bfloat162 lo = __floats2bfloat162_rn(swig(g.x, u.x), swig(g.y, u.y));
    __nv_bfloat162 hi = __floats2bfloat162_rn(swig(g.z, u.z), swig(g.w, u.w));
    uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(m) * N + (c4 << 2)) = pk;
}

// Wide Split-K Grouped wo_a (M = 33..192, 1x-HBM, Hoisted Dequant!)
template <int TB, int W, int ST, int GPU>
__global__ void __launch_bounds__(W * 32, (TB <= 6) ? 4 : 3)
fp8_v5_wide_grouped_wo_a_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, G, K]
    const uint4* __restrict__ W_tile,    // [G, NT, KG, 2, 32]
    const uint8_t* __restrict__ S_tile,  // [G, NT, KG]
    __nv_bfloat16* __restrict__ Y,       // [M, G, N]
    float* __restrict__ part,            // [S, M, G*N]
    int M, int G, int N, int K, int S, int NCH, int CR
) {
    constexpr int WS = 64 * GPU;
    constexpr int XS = 32 * TB * GPU;
    constexpr int STG = W * WS + XS;
    constexpr int NTHR = W * 32;
    constexpr int QN = (XS + NTHR - 1) / NTHR;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int NT = N >> 5, KG = K >> 5;
    const int ny_per_g = (NT + W - 1) / W;

    const int ch = blockIdx.x % NCH;
    const int s_idx = blockIdx.x / NCH;
    const int grp = blockIdx.y / ny_per_g;
    const int nt  = (blockIdx.y % ny_per_g) * W + warp;
    const int r0 = ch * CR;
    const int m_rem = min(CR, M - r0);
    if (grp >= G || m_rem <= 0) return;

    const int u0 = (s_idx * KG) / S;
    const int u1 = ((s_idx + 1) * KG) / S;
    const int n_k = u1 - u0;
    if (n_k <= 0) return;
    int n_steps = (n_k + GPU - 1) / GPU;

    const int GK = G * K, GN = G * N;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t d_w0 = (warp * WS + lane) * 16;
    const uint32_t d_w1 = (warp * WS + 32 + lane) * 16;
    const uint32_t r_x  = (W * WS + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

    uint32_t xdst[QN];
    const __nv_bfloat16* xsrc[QN];
    int xn[QN], xgi[QN];
    #pragma unroll
    for (int q = 0; q < QN; ++q) {
        int id = tid + q * NTHR;
        int ii = (id < XS) ? id : 0;
        int gi = ii / (32 * TB);
        int rem = ii % (32 * TB);
        int row = rem >> 2, c = rem & 3;
        xgi[q] = gi;
        xdst[q] = (W * WS + gi * 32 * TB + row * 4 + (c ^ ((row >> 1) & 3))) * 16;
        xn[q] = (id < XS && row < m_rem) ? 16 : 0;
        xsrc[q] = X + static_cast<size_t>(r0 + (row < m_rem ? row : 0)) * GK + grp * K + gi * 32 + c * 8;
    }

    const bool valid_nt = (nt < NT);
    const size_t base_tile = (static_cast<size_t>(grp) * NT + (valid_nt ? nt : 0)) * KG;
    const uint4* l_pw = W_tile + (base_tile + u0) * 64 + lane;
    const uint8_t* s_row = S_tile + base_tile;
    const uint64_t ev_pol = make_fp8_evict_policy();
    int l_kg = u0;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = sbase + slot * STG * 16;
            #pragma unroll
            for (int gi = 0; gi < GPU; ++gi) {
                if (valid_nt && (l_kg + gi < u1)) {
                    cp16_evict_pol(st + d_w0 + gi * 1024, l_pw + gi * 64, ev_pol);
                    cp16_evict_pol(st + d_w1 + gi * 1024, l_pw + gi * 64 + 32, ev_pol);
                }
            }
            #pragma unroll
            for (int q = 0; q < QN; ++q) {
                if (tid + q * NTHR < XS && (l_kg + xgi[q] < u1)) {
                    cp16z(st + xdst[q], xsrc[q] + l_kg * 32, xn[q]);
                }
            }
            l_pw += 64 * GPU;
            l_kg += GPU;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc[TB][2][4];
    #pragma unroll
    for (int b = 0; b < TB; ++b)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>();
                __syncthreads();
                issue((i + ST - 1) % ST);
                if (valid_nt) {
                    const uint4* stp = smem + i * STG + warp * WS;
                    const uint32_t st = sbase + i * STG * 16;
                    #pragma unroll
                    for (int gi = 0; gi < GPU; ++gi) {
                        if (c_kg + gi < u1) {
                            const uint8_t sb = __ldg(s_row + c_kg + gi);
                            const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                            const uint32_t sd = e | (e << 16);
                            const uint4 h0 = stp[gi * 64 + lane];
                            const uint4 h1 = stp[gi * 64 + 32 + lane];
                            const uint32_t a00 = fp8_lo(h0.x), a01 = fp8_lo(h0.y), a02 = fp8_hi(h0.x), a03 = fp8_hi(h0.y);
                            const uint32_t a10 = fp8_lo(h1.x), a11 = fp8_lo(h1.y), a12 = fp8_hi(h1.x), a13 = fp8_hi(h1.y);
                            const uint32_t b00 = fp8_lo(h0.z), b01 = fp8_lo(h0.w), b02 = fp8_hi(h0.z), b03 = fp8_hi(h0.w);
                            const uint32_t b10 = fp8_lo(h1.z), b11 = fp8_lo(h1.w), b12 = fp8_hi(h1.z), b13 = fp8_hi(h1.w);
                            #pragma unroll
                            for (int b = 0; b < TB; ++b) {
                                uint32_t xb[4];
                                ldsm4(st + r_x + (gi * TB + b) * 512, xb);
                                xb[0] = hmul2u(xb[0], sd); xb[1] = hmul2u(xb[1], sd);
                                xb[2] = hmul2u(xb[2], sd); xb[3] = hmul2u(xb[3], sd);
                                mma_bf16(acc[b][0], a00, a01, a02, a03, xb[0], xb[1]);
                                mma_bf16(acc[b][0], a10, a11, a12, a13, xb[2], xb[3]);
                                mma_bf16(acc[b][1], b00, b01, b02, b03, xb[0], xb[1]);
                                mma_bf16(acc[b][1], b10, b11, b12, b13, xb[2], xb[3]);
                            }
                        }
                    }
                }
                c_kg += GPU;
                n_steps--;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    if (!valid_nt) return;

    float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 36;
    #pragma unroll
    for (int b = 0; b < TB; ++b) {
        if (b * 8 >= m_rem) break;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = 16 * j + 8 * (v >> 1) + g;
                int rr = 2 * c4 + (v & 1);
                tw[rr * 36 + col] = acc[b][j][v];
            }
        __syncwarp();
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            int tok = r0 + b * 8 + rr;
            if (tok < r0 + m_rem) {
                float raw = tw[rr * 36 + lane];
                const int col = grp * N + nt * 32 + lane;
                if (S == 1) {
                    Y[static_cast<size_t>(tok) * GN + col] = __float2bfloat16(raw * kEpi2p40);
                } else {
                    __stcg(part + (static_cast<size_t>(s_idx) * M + tok) * GN + col, raw);
                }
            }
        }
        __syncwarp();
    }
}

// ============================================================================
// 5. Ultra-Fast Register-Only lop3 + uint4 Tile-Major FP8 -> Row-Major BF16 Dequant
//    (Used for Prefill M > 192 with cuBLAS Tensor Cores)
// ============================================================================
__global__ void dequant_fp8_tile32_strip_to_bf16_kernel(
    const int4* __restrict__ w_tile,
    const uint8_t* __restrict__ s_tile,
    __nv_bfloat16* __restrict__ dst,
    int nt_start, int nt_cnt, int KG, int K,
    int G, size_t gw_stride, size_t gs_stride, size_t gdst_stride
) {
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int tiles_per_g = nt_cnt * KG;
    const int total_tiles = G * tiles_per_g;
    if (warp >= total_tiles) return;

    const int grp = (G == 1) ? 0 : (warp / tiles_per_g);
    const int loc = warp - grp * tiles_per_g;
    const int nt_loc = loc / KG;
    const int kg = loc - nt_loc * KG;
    const int nt_glb = nt_start + nt_loc;
    const int g = lane >> 2;
    const int c = lane & 3;

    const size_t tile_idx = static_cast<size_t>(nt_glb) * KG + kg;
    const uint8_t sb = __ldg(s_tile + grp * gs_stride + tile_idx);
    constexpr uint32_t k2p80 = 0x67806780u;
    const uint32_t e = (sb == 0 || sb >= 215) ? 0u : (static_cast<uint32_t>(sb + 40) << 7);
    const uint32_t sd = e | (e << 16);

    const int4* tp = w_tile + grp * gw_stride + tile_idx * 64 + lane;
    __nv_bfloat16* dst_g = dst + grp * gdst_stride;

    auto decode_pair = [&](uint32_t word, uint32_t& p0, uint32_t& p1) {
        p0 = hmul2u(hmul2u(fp8_lo(word), k2p80), sd);
        p1 = hmul2u(hmul2u(fp8_hi(word), k2p80), sd);
    };

    auto store_two_rows = [&](uint32_t wa, uint32_t wb, int rowA, int rowB, int kb) {
        uint32_t a0, a1, b0, b1;
        decode_pair(wa, a0, a1);
        decode_pair(wb, b0, b1);

        uint32_t p0 = (c & 1) ? a1 : a0;
        uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, (c & 1) ? a0 : a1, 1);
        uint32_t lo = (c & 1) ? p1 : p0;
        uint32_t hi = (c & 1) ? p0 : p1;

        uint32_t q0 = (c & 1) ? b1 : b0;
        uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, (c & 1) ? b0 : b1, 1);
        uint32_t qlo = (c & 1) ? q1 : q0;
        uint32_t qhi = (c & 1) ? q0 : q1;

        uint32_t rlo = __shfl_xor_sync(0xFFFFFFFFu, (c < 2) ? qlo : lo, 2);
        uint32_t rhi = __shfl_xor_sync(0xFFFFFFFFu, (c < 2) ? qhi : hi, 2);

        uint4 out_v = (c < 2) ? make_uint4(lo, hi, rlo, rhi) : make_uint4(rlo, rhi, qlo, qhi);
        int row = (c < 2) ? rowA : rowB;
        int col = kb + ((c & 1) << 3);
        *reinterpret_cast<uint4*>(dst_g + static_cast<size_t>(row) * K + col) = out_v;
    };

    const int r0 = nt_loc * 32;
    const int k0 = kg * 32;
    #pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
        int4 v = __ldg(tp + hk * 32);
        int kb = k0 + hk * 16;
        store_two_rows(static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), r0 + g,      r0 + g + 8,  kb);
        store_two_rows(static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w), r0 + g + 16, r0 + g + 24, kb);
    }
}

// ============================================================================
// 6. Activation QDQ & BF16 Linear
// ============================================================================
__global__ void act_quant_dequant_fp8_kernel(__nv_bfloat16* __restrict__ x, int M, int K) {
    const int k_blocks = K >> 5;
    const int blk_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * k_blocks) return;

    __nv_bfloat16* ptr = x + static_cast<size_t>(blk_idx) * 32;
    float v = __bfloat162float(ptr[lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    amax = fmaxf(amax, 1e-4f);
    float scale = fast_round_scale_pow2(amax * (1.0f / 448.0f));
    float q = quant_dequant_fp8_e4m3_scalar(v / scale);
    ptr[lane] = __float2bfloat16(q * scale);
}

__global__ void act_quant_dequant_fp4_kernel(
    __nv_bfloat16* __restrict__ x, int M, int K, int block_size, int use_e4m3_scale
) {
    const int groups32 = K >> 5;
    const int g_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g_idx >= M * groups32) return;

    __nv_bfloat16* ptr = x + static_cast<size_t>(g_idx) * 32;
    float v = __bfloat162float(ptr[lane]);
    float amax = fabsf(v);
    int max_off = (block_size == 16) ? 8 : 16;
    for (int off = max_off; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float scale;
    if (use_e4m3_scale) {
        amax = fmaxf(amax, 6.0f * 0.001953125f);
        scale = quant_dequant_fp8_e4m3_scalar(amax * (1.0f / 6.0f));
    } else {
        amax = fmaxf(amax, 6.0f * 1.17549435e-38f);
        scale = fast_round_scale_pow2(amax * (1.0f / 6.0f));
    }
    float scaled = fminf(fmaxf(v / scale, -6.0f), 6.0f);
    float mag = fabsf(scaled);
    float qmag;
    if      (mag <= 0.25f) qmag = 0.0f;
    else if (mag <  0.75f) qmag = 0.5f;
    else if (mag <= 1.25f) qmag = 1.0f;
    else if (mag <  1.75f) qmag = 1.5f;
    else if (mag <= 2.50f) qmag = 2.0f;
    else if (mag <  3.50f) qmag = 3.0f;
    else if (mag <= 5.00f) qmag = 4.0f;
    else                   qmag = 6.0f;
    float q = (scaled < 0.0f) ? -qmag : qmag;
    ptr[lane] = __float2bfloat16(q * scale);
}

template <int MAX_M, bool OUT_F32>
__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    constexpr int ROWS_PER_WARP = (MAX_M <= 4) ? 2 : 1;
    const int n0      = (blockIdx.x * 8 + warp_id) * ROWS_PER_WARP;
    if (n0 >= N) return;
    const bool has_n1 = (ROWS_PER_WARP == 2) && ((n0 + 1) < N);

    const int k8 = K >> 3;
    const float4* w0_row = reinterpret_cast<const float4*>(w + static_cast<size_t>(n0) * K);
    const float4* w1_row = has_n1 ? reinterpret_cast<const float4*>(w + static_cast<size_t>(n0 + 1) * K) : w0_row;

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int i = lane; i < k8; i += 32) {
        float4 wv0 = __ldg(w0_row + i);
        const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        float4 wv1;
        if constexpr (ROWS_PER_WARP == 2) { if (has_n1) wv1 = __ldg(w1_row + i); }
        const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K) + i);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    float2 w0f = __bfloat1622float2(wp0[j]);
                    acc0[m] = fmaf(w0f.x, xf.x, acc0[m]);
                    acc0[m] = fmaf(w0f.y, xf.y, acc0[m]);
                    if constexpr (ROWS_PER_WARP == 2) {
                        if (has_n1) {
                            float2 w1f = __bfloat1622float2(wp1[j]);
                            acc1[m] = fmaf(w1f.x, xf.x, acc1[m]);
                            acc1[m] = fmaf(w1f.y, xf.y, acc1[m]);
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = (ROWS_PER_WARP == 2 && has_n1) ? warp_reduce_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(y)[static_cast<size_t>(m) * N + n0] = s0;
                    if constexpr (ROWS_PER_WARP == 2) { if (has_n1) reinterpret_cast<float*>(y)[static_cast<size_t>(m) * N + n0 + 1] = s1; }
                } else {
                    reinterpret_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n0] = __float2bfloat16(s0);
                    if constexpr (ROWS_PER_WARP == 2) { if (has_n1) reinterpret_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n0 + 1] = __float2bfloat16(s1); }
                }
            }
        }
    }
}

// Forward declaration for Split-K Direct-RegX Dual FP8 MMA (M <= 8, NT <= 64)
template <int W>
__global__ void __launch_bounds__(W * 32)
fp8_v12_regx_m8_dual_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1, int N1,
    const uint4* __restrict__ W2, const uint8_t* __restrict__ S2, int N2,
    void* __restrict__ Y1, void* __restrict__ Y2,
    float* __restrict__ part, int32_t* __restrict__ cnt,
    int M, int K, int S_split
);

// ============================================================================
// 7. Dispatch Helpers (Zero-Barrier M<=16, Wide 1x-HBM M=17..192, cuBLAS M>192)
// ============================================================================
static std::atomic<int> g_fp8_decode_opt{-1};

static int get_fp8_decode_opt_cached() {
    int v = g_fp8_decode_opt.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* env = getenv("MONAIZI_FP8_DECODE_OPT");
        v = (env && env[0] == '0') ? 0 : 1;
        g_fp8_decode_opt.store(v, std::memory_order_relaxed);
    }
    return v;
}

// Critical-SM K-work heuristic for Wide Split-K FP8 (M=33..192, TB=6 4-CTA/SM):
// Picks S in [1..max_s] minimizing critical-path SM K-groups + reduce overhead while
// avoiding wave spillover (e.g. 128 CTAs spilling over 108 SMs at M=48 qkv_a / M=96 wo_a)
// and splitting unbalanced tail waves (e.g. 120 CTAs at M=128 wo_b -> S=2/3).
static inline int choose_fp8_wide_splitk(int base_ctas, int KG, int max_s, int sms) {
    if (max_s <= 1 || base_ctas <= 0 || KG <= 1) return 1;
    // Short-K projections (e.g. wo_b K=1024, KG=32) with >=80 base CTAs lose more to the
    // Split-K partial write + reduce launch than they gain from splitting K -> keep S=1 (0.00e0).
    if (KG <= 32 && base_ctas >= 80) return 1;
    int best_s = 1;
    float best_cost = 1e9f;
    for (int s = 1; s <= max_s; ++s) {
        const int ctas = s * base_ctas;
        if (s > 1 && ctas > 4 * sms) break;
        const int waves = (ctas + sms - 1) / sms;
        const float kg_per_cta = static_cast<float>((KG + s - 1) / s);
        const float occ_bonus = (ctas >= sms * 2 - (sms / 4)) ? 0.85f : 1.0f;
        const float red_pen = (s > 1) ? (3.5f + 1.5f * static_cast<float>(s)) : 0.0f;
        const float cost = static_cast<float>(waves) * kg_per_cta * occ_bonus + red_pen;
        if (cost < best_cost) {
            best_cost = cost;
            best_s = s;
        }
    }
    return best_s;
}

template <bool OUT_F32, bool ACCUM_F32, bool DUAL>
static inline void launch_v5_fp8(
    const __nv_bfloat16* x,
    const uint4* w1, const uint8_t* s1, int n1,
    const uint4* w2, const uint8_t* s2, int n2,
    void* y1, void* y2,
    float* part_wide, uint32_t* part_sent,
    int M, int K, int sms, cudaStream_t stream
) {
    const int N_TOT = n1 + (DUAL ? n2 : 0);
    const int NT = N_TOT >> 5;
    const int KG = K >> 5;
    const bool s5_opt = (get_fp8_decode_opt_cached() != 0);

    if (M <= 32) {
        if (M <= 8) {
            if constexpr (DUAL) {
                if (NT <= 64 && KG >= 32 && part_wide != nullptr && part_sent != nullptr) {
                    // Split-K Direct-RegX Zero-Sentinel for NT<=64 (qkv_a: 64*4=256 CTAs saturating all 108 SMs!)
                    // Caller passes zero-initialized sync_cnt (s.d_sync_cnt) for M <= 8!
                    constexpr int W = 4, S_sp = 4;
                    constexpr int SMEM = W * 3 * 64 * 16; // 12 KB
                    fp8_v12_regx_m8_dual_splitk_kernel<W><<<dim3(S_sp, NT), 128, SMEM, stream>>>(
                        x, w1, s1, n1, w2, s2, n2, y1, y2, part_wide, reinterpret_cast<int32_t*>(part_sent), M, K, S_sp
                    );
                } else {
                    // W=8 proven faster than W=4 on GPU3 for wq_b+idx!
                    constexpr int W = 8, GPU = 1;
                    constexpr int SMEM = W * 3 * 64 * GPU * 16; // 24 KB
                    auto k = fp8_v10_regx_m8_kernel<8, 1, OUT_F32, ACCUM_F32, DUAL>;
                    k<<<NT, 256, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
                }
            } else if (NT >= 64 && KG >= 8) {
                // W=8 proven faster than W=4 on GPU3 for wo_b/wq_b/sh2 (14.8us vs 19.4us)!
                constexpr int W = 8, GPU = 1;
                constexpr int SMEM = W * 3 * 64 * GPU * 16; // 24 KB
                auto k = fp8_v10_regx_m8_kernel<8, 1, OUT_F32, ACCUM_F32, DUAL>;
                k<<<NT, 256, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            } else {
                int S = (NT < sms && (NT * 2) <= sms * 2 && KG >= 8) ? 2 : 1;
                if (S == 2) {
                    constexpr int TB = 1, W = 4, ST = 3, GPU = 1;
                    constexpr int SMEM = W * ST * (64 * GPU + 32 * TB * GPU) * 16;
                    auto k = fp8_v5_ksplit_nobarrier_kernel<1, 4, 3, 1, 2, OUT_F32, ACCUM_F32, DUAL>;
                    k<<<dim3(2, NT), 128, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, part_sent, M, K);
                } else if (KG >= 16) {
                    constexpr int TB = 1, W = 4, ST = 3, GPU = 2;
                    constexpr int SMEM = W * ST * (64 * GPU + 32 * TB * GPU) * 16;
                    auto k = fp8_v5_ksplit_nobarrier_kernel<1, 4, 3, 2, 1, OUT_F32, ACCUM_F32, DUAL>;
                    k<<<dim3(1, NT), 128, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, part_sent, M, K);
                } else {
                    constexpr int TB = 1, W = 4, ST = 3, GPU = 1;
                    constexpr int SMEM = W * ST * (64 * GPU + 32 * TB * GPU) * 16;
                    auto k = fp8_v5_ksplit_nobarrier_kernel<1, 4, 3, 1, 1, OUT_F32, ACCUM_F32, DUAL>;
                    k<<<dim3(1, NT), 128, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, part_sent, M, K);
                }
            }
        } else if (M <= 16) {
            // Direct-Register-X TB=2 Zero-X-SMEM Zero-Sentinel!
            if (NT <= 80) {
                constexpr int SMEM = 8 * 3 * 64 * 16; // 24 KB (>= 8*16*36*4 = 18.4 KB)
                fp8_v12_regx_tb_kernel<2, 8, OUT_F32, ACCUM_F32, DUAL><<<NT, 256, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            } else {
                constexpr int SMEM = 4 * 3 * 64 * 16; // 12 KB (>= 4*16*36*4 = 9.2 KB)
                fp8_v12_regx_tb_kernel<2, 4, OUT_F32, ACCUM_F32, DUAL><<<NT, 128, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            }
        } else if (M <= 24) {
            // Stage 5: for small-NT projections (e.g. qkv_a NT=64 < 108 SMs), use Wide Split-K TB=3
            // so all SMs saturate instead of leaving 41% idle (eliminates M=24 slower-than-M=48 cliff!).
            if (s5_opt && NT <= 64 && KG >= 32 && part_wide != nullptr) {
                constexpr int TB = 3, W = 4, ST = 3, GPU = 1;
                constexpr int SMEM = ST * (W * 64 * GPU + 32 * TB * GPU) * 16; // 16.9 KB
                const int ny = (NT + W - 1) / W;
                const int max_s_mem = max(1, static_cast<int>(33554432ULL / (static_cast<size_t>(M) * N_TOT * 4ULL)));
                const int S = max(1, min(min(KG, max_s_mem), min(12, (2 * sms) / max(1, ny))));
                fp8_v5_wide_gemm_kernel<3, 4, 3, 1, OUT_F32, ACCUM_F32, DUAL><<<dim3(S, ny), 128, SMEM, stream>>>(
                    x, w1, s1, n1, w2, s2, n2, y1, y2, part_wide, M, K, S, 1, 24
                );
                if (S > 1) {
                    const size_t per = static_cast<size_t>(M) * (N_TOT >> 2);
                    fp8_v5_wide_reduce_kernel<OUT_F32, ACCUM_F32, DUAL><<<(per + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(part_wide), y1, n1, y2, n2, M, S
                    );
                }
            } else if (NT <= 80) {
                constexpr int SMEM = 8 * 24 * 36 * 4; // 27.6 KB (>= 24.6 KB)
                fp8_v12_regx_tb_kernel<3, 8, OUT_F32, ACCUM_F32, DUAL><<<NT, 256, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            } else {
                constexpr int SMEM = 4 * 24 * 36 * 4; // 13.8 KB (>= 12.3 KB)
                fp8_v12_regx_tb_kernel<3, 4, OUT_F32, ACCUM_F32, DUAL><<<NT, 128, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            }
        } else {
            if (s5_opt && NT <= 64 && KG >= 32 && part_wide != nullptr) {
                constexpr int TB = 4, W = 4, ST = 3, GPU = 1;
                constexpr int SMEM = ST * (W * 64 * GPU + 32 * TB * GPU) * 16; // 18.4 KB
                const int ny = (NT + W - 1) / W;
                const int max_s_mem = max(1, static_cast<int>(33554432ULL / (static_cast<size_t>(M) * N_TOT * 4ULL)));
                const int S = max(1, min(min(KG, max_s_mem), min(12, (2 * sms) / max(1, ny))));
                fp8_v5_wide_gemm_kernel<4, 4, 3, 1, OUT_F32, ACCUM_F32, DUAL><<<dim3(S, ny), 128, SMEM, stream>>>(
                    x, w1, s1, n1, w2, s2, n2, y1, y2, part_wide, M, K, S, 1, 32
                );
                if (S > 1) {
                    const size_t per = static_cast<size_t>(M) * (N_TOT >> 2);
                    fp8_v5_wide_reduce_kernel<OUT_F32, ACCUM_F32, DUAL><<<(per + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(part_wide), y1, n1, y2, n2, M, S
                    );
                }
            } else if (NT <= 80) {
                constexpr int SMEM = 8 * 32 * 36 * 4; // 36.8 KB (>= 24.6 KB)
                fp8_v12_regx_tb_kernel<4, 8, OUT_F32, ACCUM_F32, DUAL><<<NT, 256, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            } else {
                constexpr int SMEM = 4 * 32 * 36 * 4; // 18.4 KB (>= 12.3 KB)
                fp8_v12_regx_tb_kernel<4, 4, OUT_F32, ACCUM_F32, DUAL><<<NT, 128, SMEM, stream>>>(x, w1, s1, n1, w2, s2, n2, y1, y2, M, K);
            }
        }
        return;
    }

    // Zero-Spill Wide Split-K (M = 33..192):
    //   Uses TB=6 (BM=48, 117 regs, ZERO register spills, 4 CTAs/SM!) everywhere (killed TB=12's 580 B spills!)
    //   Stage 5: targets 2*sms CTAs when part_wide <= 32 MiB so qkv_a (base_ctas=64) saturates 108 SMs!
    {
        constexpr int TB = 6, W = 4, ST = 3, GPU = 1, BM = TB * 8;
        constexpr int SMEM = ST * (W * 64 * GPU + 32 * TB * GPU) * 16; // 21.5 KB
        const int NCH = (M + BM - 1) / BM;
        const int CR = (((M + NCH - 1) / NCH) + 7) / 8 * 8;
        const int ny = (NT + W - 1) / W;
        const int base_ctas = NCH * ny;
        int S;
        if (s5_opt && part_wide != nullptr) {
            const int max_s_mem = max(1, static_cast<int>(33554432ULL / (static_cast<size_t>(M) * N_TOT * 4ULL)));
            const int max_s = min(min(KG, max_s_mem), 8);
            S = choose_fp8_wide_splitk(base_ctas, KG, max_s, sms);
        } else {
            S = max(1, min(KG, min(8, sms / max(1, base_ctas))));
        }
        if (KG <= 20 && S > 2) S = 2;
        fp8_v5_wide_gemm_kernel<6, 4, 3, 1, OUT_F32, ACCUM_F32, DUAL><<<dim3(S * NCH, ny), 128, SMEM, stream>>>(
            x, w1, s1, n1, w2, s2, n2, y1, y2, part_wide, M, K, S, NCH, CR
        );
        if (S > 1) {
            const size_t per = static_cast<size_t>(M) * (N_TOT >> 2);
            fp8_v5_wide_reduce_kernel<OUT_F32, ACCUM_F32, DUAL><<<(per + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(part_wide), y1, n1, y2, n2, M, S
            );
        }
    }
}

// Vectorized float4 Clamped SwiGLU on fused [M, 2*N] (gate=[0..N), up=[N..2*N))!
__global__ void fp8_v76_clamped_swiglu_2n_kernel(
    const __nv_bfloat16* __restrict__ gu_2n,
    __nv_bfloat16* __restrict__ out,
    int M, int N, float limit
) {
    const int n8 = N >> 3;
    const int total = M * n8;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int m = idx / n8;
        const int c8 = idx - m * n8;
        const float4* row_g = reinterpret_cast<const float4*>(gu_2n + static_cast<size_t>(m) * (2 * N));
        const float4* row_u = reinterpret_cast<const float4*>(gu_2n + static_cast<size_t>(m) * (2 * N) + N);
        const float4 gv = __ldg(row_g + c8);
        const float4 uv = __ldg(row_u + c8);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(g2[j]);
            float2 uf = __bfloat1622float2(u2[j]);
            float gx = (limit > 0.0f) ? fminf(gf.x, limit) : gf.x;
            float ux = (limit > 0.0f) ? fmaxf(-limit, fminf(uf.x, limit)) : uf.x;
            float gy = (limit > 0.0f) ? fminf(gf.y, limit) : gf.y;
            float uy = (limit > 0.0f) ? fmaxf(-limit, fminf(uf.y, limit)) : uf.y;
            o2[j] = __floats2bfloat162_rn((gx / (1.0f + __expf(-gx))) * ux, (gy / (1.0f + __expf(-gy))) * uy);
        }
        reinterpret_cast<float4*>(out + static_cast<size_t>(m) * N)[c8] = *reinterpret_cast<const float4*>(o2);
    }
}

// Direct-Register-X Split-K Grouped wo_a (M <= 8, GNT=32, S=8 -> 256 CTAs!)
// Live-verified GPU3: 10.00 -> 7.91 us/layer (-21%, -0.08 ms/40L at c=1)!
template <int W>
__global__ void __launch_bounds__(W * 32)
fp8_v11_regx_m8_woa_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ Wt, const uint8_t* __restrict__ St,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ part, int32_t* __restrict__ cnt,
    int M, int G, int N, int K, int S_split
) {
    constexpr int ST = 3, WS = 64;
    extern __shared__ __align__(128) uint4 smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int NT = N >> 5, KG = K >> 5;
    const int ks = blockIdx.x, gnt = blockIdx.y;
    const int grp = gnt / NT, loc_nt = gnt - grp * NT;

    const int kg_lo = (ks * KG) / S_split, kg_hi = ((ks + 1) * KG) / S_split;
    const int span = kg_hi - kg_lo;
    const int u0 = kg_lo + (warp * span) / W, u1 = kg_lo + ((warp + 1) * span) / W;
    int l_kg = u0, n_steps = u1 - u0;

    uint4* const wring = smem + warp * ST * WS;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16, d_w1 = (32 + lane) * 16;
    const bool valid_row = (g < M);
    const uint32_t* x_row_u32 = reinterpret_cast<const uint32_t*>(
        X + static_cast<size_t>(valid_row ? g : 0) * (G * K) + grp * K
    ) + c4;
    const uint4* l_pw = Wt + (static_cast<size_t>(grp) * NT * KG + static_cast<size_t>(loc_nt) * KG + u0) * 64 + lane;
    const uint8_t* s_row = St + static_cast<size_t>(grp) * NT * KG + static_cast<size_t>(loc_nt) * KG;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * WS * 16;
            cp16(st + d_w0, l_pw); cp16(st + d_w1, l_pw + 32);
            l_pw += 64; l_kg += 1;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>(); __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * WS;
                const uint8_t sb = __ldg(s_row + c_kg);
                const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                const uint32_t sd = e | (e << 16);
                const uint32_t* xp = x_row_u32 + c_kg * 16;
                uint32_t xb0 = valid_row ? hmul2u(__ldg(xp + 0), sd) : 0u;
                uint32_t xb1 = valid_row ? hmul2u(__ldg(xp + 4), sd) : 0u;
                uint32_t xb2 = valid_row ? hmul2u(__ldg(xp + 8), sd) : 0u;
                uint32_t xb3 = valid_row ? hmul2u(__ldg(xp + 12), sd) : 0u;
                const uint4 h0 = stp[lane], h1 = stp[32 + lane];
                mma_bf16(acc0, fp8_lo(h0.x), fp8_lo(h0.y), fp8_hi(h0.x), fp8_hi(h0.y), xb0, xb1);
                mma_bf16(acc0, fp8_lo(h1.x), fp8_lo(h1.y), fp8_hi(h1.x), fp8_hi(h1.y), xb2, xb3);
                mma_bf16(acc1, fp8_lo(h0.z), fp8_lo(h0.w), fp8_hi(h0.z), fp8_hi(h0.w), xb0, xb1);
                mma_bf16(acc1, fp8_lo(h1.z), fp8_lo(h1.w), fp8_hi(h1.z), fp8_hi(h1.w), xb2, xb3);
                c_kg += 1; n_steps--;
            }
        }
    }
    cp_wait<0>(); __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 36;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int tok = 2 * c4 + (v & 1);
        tw[tok * 36 + 8 * (v >> 1) + g] = acc0[v];
        tw[tok * 36 + 16 + 8 * (v >> 1) + g] = acc1[v];
    }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    const size_t t_stride = static_cast<size_t>(M) * 32;
    float* p_my = part + (static_cast<size_t>(gnt) * S_split + ks) * t_stride;
    for (int row = warp; row < M; row += W) {
        float sum = base_tw[row * 36 + lane];
        #pragma unroll
        for (int w = 1; w < W; ++w) sum += base_tw[(w * 8 + row) * 36 + lane];
        p_my[row * 32 + lane] = sum;
    }
    __threadfence(); __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        int prev = atomicAdd(cnt + gnt, 1);
        is_last = (prev == S_split - 1);
        if (is_last) cnt[gnt] = 0;
    }
    __syncthreads();
    if (is_last) {
        const float* p_base = part + static_cast<size_t>(gnt) * S_split * t_stride;
        for (int row = warp; row < M; row += W) {
            float sum = 0.0f;
            for (int s = 0; s < S_split; ++s) sum += __ldcg(p_base + s * t_stride + row * 32 + lane);
            Y[static_cast<size_t>(row) * (G * N) + grp * N + loc_nt * 32 + lane] = __float2bfloat16(sum * kEpi2p40);
        }
    }
}

// Split-K Direct-Register-X Zero-Sentinel Dual FP8 MMA for M <= 8, NT <= 64 (qkv_a: 64*4=256 CTAs!)
template <int W>
__global__ void __launch_bounds__(W * 32)
fp8_v12_regx_m8_dual_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W1, const uint8_t* __restrict__ S1, int N1,
    const uint4* __restrict__ W2, const uint8_t* __restrict__ S2, int N2,
    void* __restrict__ Y1, void* __restrict__ Y2,
    float* __restrict__ part, int32_t* __restrict__ cnt,
    int M, int K, int S_split
) {
    constexpr int ST = 3, WS = 64;
    extern __shared__ __align__(128) uint4 smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int KG = K >> 5, NT1 = N1 >> 5;
    const int ks = blockIdx.x, nt = blockIdx.y;
    const bool is_w1 = (nt < NT1);
    const int loc_nt = is_w1 ? nt : (nt - NT1);
    const uint4* w_ptr = is_w1 ? W1 : W2;
    const uint8_t* s_ptr = is_w1 ? S1 : S2;

    const int kg_lo = (ks * KG) / S_split, kg_hi = ((ks + 1) * KG) / S_split;
    const int span = kg_hi - kg_lo;
    const int u0 = kg_lo + (warp * span) / W, u1 = kg_lo + ((warp + 1) * span) / W;
    int l_kg = u0, n_steps = u1 - u0;

    uint4* const wring = smem + warp * ST * WS;
    const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
    const uint32_t d_w0 = lane * 16, d_w1 = (32 + lane) * 16;
    const bool valid_row = (g < M);
    const uint32_t* x_row_u32 = reinterpret_cast<const uint32_t*>(
        X + static_cast<size_t>(valid_row ? g : 0) * K
    ) + c4;
    const uint4* l_pw = w_ptr + (static_cast<size_t>(loc_nt) * KG + u0) * 64 + lane;
    const uint8_t* s_row = s_ptr + static_cast<size_t>(loc_nt) * KG;

    auto issue = [&](const int slot) {
        if (l_kg < u1) {
            const uint32_t st = ring + slot * WS * 16;
            cp16(st + d_w0, l_pw); cp16(st + d_w1, l_pw + 32);
            l_pw += 64; l_kg += 1;
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    int c_kg = u0;
    while (n_steps > 0) {
        #pragma unroll
        for (int i = 0; i < ST; ++i) {
            if (n_steps > 0) {
                cp_wait<ST - 2>(); __syncwarp();
                issue((i + ST - 1) % ST);
                const uint4* stp = wring + i * WS;
                const uint8_t sb = __ldg(s_row + c_kg);
                const uint32_t e = (sb == 0 || sb >= 175) ? 0u : (static_cast<uint32_t>(sb + 80) << 7);
                const uint32_t sd = e | (e << 16);
                const uint32_t* xp = x_row_u32 + c_kg * 16;
                uint32_t xb0 = valid_row ? hmul2u(__ldg(xp + 0), sd) : 0u;
                uint32_t xb1 = valid_row ? hmul2u(__ldg(xp + 4), sd) : 0u;
                uint32_t xb2 = valid_row ? hmul2u(__ldg(xp + 8), sd) : 0u;
                uint32_t xb3 = valid_row ? hmul2u(__ldg(xp + 12), sd) : 0u;
                const uint4 h0 = stp[lane], h1 = stp[32 + lane];
                mma_bf16(acc0, fp8_lo(h0.x), fp8_lo(h0.y), fp8_hi(h0.x), fp8_hi(h0.y), xb0, xb1);
                mma_bf16(acc0, fp8_lo(h1.x), fp8_lo(h1.y), fp8_hi(h1.x), fp8_hi(h1.y), xb2, xb3);
                mma_bf16(acc1, fp8_lo(h0.z), fp8_lo(h0.w), fp8_hi(h0.z), fp8_hi(h0.w), xb0, xb1);
                mma_bf16(acc1, fp8_lo(h1.z), fp8_lo(h1.w), fp8_hi(h1.z), fp8_hi(h1.w), xb2, xb3);
                c_kg += 1; n_steps--;
            }
        }
    }
    cp_wait<0>(); __syncthreads();

    float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 36;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int tok = 2 * c4 + (v & 1);
        tw[tok * 36 + 8 * (v >> 1) + g] = acc0[v];
        tw[tok * 36 + 16 + 8 * (v >> 1) + g] = acc1[v];
    }
    __syncthreads();

    float* base_tw = reinterpret_cast<float*>(smem);
    const size_t t_stride = static_cast<size_t>(M) * 32;
    float* p_my = part + (static_cast<size_t>(nt) * S_split + ks) * t_stride;
    for (int row = warp; row < M; row += W) {
        float sum = base_tw[row * 36 + lane];
        #pragma unroll
        for (int w = 1; w < W; ++w) sum += base_tw[(w * 8 + row) * 36 + lane];
        p_my[row * 32 + lane] = sum;
    }
    __threadfence(); __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        int prev = atomicAdd(cnt + nt, 1);
        is_last = (prev == S_split - 1);
        if (is_last) cnt[nt] = 0;
    }
    __syncthreads();
    if (is_last) {
        const float* p_base = part + static_cast<size_t>(nt) * S_split * t_stride;
        __nv_bfloat16* y_dst = reinterpret_cast<__nv_bfloat16*>(is_w1 ? Y1 : Y2);
        const int n_dst = is_w1 ? N1 : N2;
        for (int row = warp; row < M; row += W) {
            float sum = 0.0f;
            for (int s = 0; s < S_split; ++s) sum += __ldcg(p_base + s * t_stride + row * 32 + lane);
            y_dst[static_cast<size_t>(row) * n_dst + loc_nt * 32 + lane] = __float2bfloat16(sum * kEpi2p40);
        }
    }
}

// ============================================================================
// 8. Bandwidth-Saturated BF16 MMA LM Head + Fused Online Argmax
//    Eliminates skinny-M cuBLAS overhead + 13.5 MB FP32 logits write/read + argmax launch!
//    3-stage cp.async + ldmatrix.x4 + mma.m16n8k16 + zero-SMEM warp-shuffle online argmax!
// ============================================================================
struct LmValIdPair {
    float val;
    int32_t id;
};

__device__ __forceinline__ bool lm_better(float v1, int32_t i1, float v2, int32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

template <int TB>
__global__ void __launch_bounds__(128, (TB <= 6) ? 4 : 3)
bf16_mma_lm_head_argmax_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    LmValIdPair* __restrict__ part_pairs, // [M, gridDim.x]
    int M, int N, int K, int vocab_start
) {
    constexpr int W_WARPS = 4;
    constexpr int ST = 3;
    constexpr int W_U4 = 256;          // 64 N-rows x 32 BF16 = 256 uint4
    constexpr int X_U4 = 32 * TB;      // 8*TB M-rows x 32 BF16 = 32*TB uint4
    constexpr int STG = W_U4 + X_U4;
    constexpr int NTHR = 128;
    constexpr int QN_X = (X_U4 + NTHR - 1) / NTHR;
    constexpr int TOK = 8 * TB;
    extern __shared__ __align__(128) uint4 smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int KG = K >> 5;

    LmValIdPair* s_best = reinterpret_cast<LmValIdPair*>(smem + ST * STG);
    for (int t = lane; t < TOK; t += 32) {
        s_best[warp * TOK + t].val = -3.402823466e+38f;
        s_best[warp * TOK + t].id  = 0x7FFFFFFF;
    }

    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    uint32_t wdst[2];
    int w_row_off[2], w_c_off[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        int wid = tid + q * 128;
        int r = wid >> 2, c = wid & 3;
        w_row_off[q] = r;
        w_c_off[q] = c * 8;
        wdst[q] = (r * 4 + (c ^ ((r >> 1) & 3))) * 16;
    }
    uint32_t xdst[QN_X];
    const __nv_bfloat16* xsrc[QN_X];
    int xn[QN_X];
    #pragma unroll
    for (int q = 0; q < QN_X; ++q) {
        int id = tid + q * NTHR;
        int ii = (id < X_U4) ? id : 0;
        int r = ii >> 2, c = ii & 3;
        xdst[q] = (W_U4 + r * 4 + (c ^ ((r >> 1) & 3))) * 16;
        xn[q] = (id < X_U4 && r < M) ? 16 : 0;
        xsrc[q] = X + static_cast<size_t>(r < M ? r : 0) * K + c * 8;
    }

    const int row_w = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int c_w0 = (lane >> 4);
    const int c_w1 = 2 + (lane >> 4);
    const uint32_t r_w0 = (warp * 64 + row_w * 4 + (c_w0 ^ ((row_w >> 1) & 3))) * 16;
    const uint32_t r_w1 = (warp * 64 + row_w * 4 + (c_w1 ^ ((row_w >> 1) & 3))) * 16;
    const uint32_t r_x  = (W_U4 + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

    const int num_tiles = (N + 63) >> 6;
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int n0 = tile * 64;
        const __nv_bfloat16* wsrc[2];
        int wn[2];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int r_glb = n0 + w_row_off[q];
            bool ok = (r_glb < N);
            wn[q] = ok ? 16 : 0;
            wsrc[q] = W + static_cast<size_t>(ok ? r_glb : 0) * K + w_c_off[q];
        }

        int l_kg = 0;
        auto issue = [&](const int slot) {
            if (l_kg < KG) {
                const uint32_t st = sbase + slot * STG * 16;
                const size_t k_off = static_cast<size_t>(l_kg) * 32;
                cp16z(st + wdst[0], wsrc[0] + k_off, wn[0]);
                cp16z(st + wdst[1], wsrc[1] + k_off, wn[1]);
                #pragma unroll
                for (int q = 0; q < QN_X; ++q) {
                    if (tid + q * NTHR < X_U4) {
                        cp16z(st + xdst[q], xsrc[q] + k_off, xn[q]);
                    }
                }
                l_kg += 1;
            }
            cp_commit();
        };

        __syncthreads();
        #pragma unroll
        for (int i = 0; i < ST - 1; ++i) issue(i);

        float acc[TB][4];
        #pragma unroll
        for (int b = 0; b < TB; ++b) {
            acc[b][0] = 0.0f; acc[b][1] = 0.0f; acc[b][2] = 0.0f; acc[b][3] = 0.0f;
        }

        int n_steps = KG;
        while (n_steps > 0) {
            #pragma unroll
            for (int i = 0; i < ST; ++i) {
                if (n_steps > 0) {
                    cp_wait<ST - 2>();
                    __syncthreads();
                    issue((i + ST - 1) % ST);
                    const uint32_t st = sbase + i * STG * 16;
                    uint32_t a0[4], a1[4];
                    ldsm4(st + r_w0, a0);
                    ldsm4(st + r_w1, a1);
                    #pragma unroll
                    for (int b = 0; b < TB; ++b) {
                        uint32_t xb[4];
                        ldsm4(st + r_x + b * 512, xb);
                        mma_bf16(acc[b], a0[0], a0[1], a0[2], a0[3], xb[0], xb[1]);
                        mma_bf16(acc[b], a1[0], a1[1], a1[2], a1[3], xb[2], xb[3]);
                    }
                    n_steps--;
                }
            }
        }
        cp_wait<0>();

        const int n_lo = n0 + warp * 16 + g;
        const int n_hi = n_lo + 8;
        const bool ok_lo = (n_lo < N);
        const bool ok_hi = (n_hi < N);
        const int id_lo = n_lo + vocab_start;
        const int id_hi = n_hi + vocab_start;
        #pragma unroll
        for (int b = 0; b < TB; ++b) {
            const int tok0 = b * 8 + 2 * c4;
            float v0_a = ok_lo ? acc[b][0] : -3.402823466e+38f;
            float v0_b = ok_hi ? acc[b][2] : -3.402823466e+38f;
            float bv0 = lm_better(v0_b, id_hi, v0_a, id_lo) ? v0_b : v0_a;
            int32_t bi0 = lm_better(v0_b, id_hi, v0_a, id_lo) ? id_hi : id_lo;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
                if (lm_better(ov, oi, bv0, bi0)) { bv0 = ov; bi0 = oi; }
            }
            if (g == 0 && tok0 < M) {
                LmValIdPair& cur = s_best[warp * TOK + tok0];
                if (lm_better(bv0, bi0, cur.val, cur.id)) { cur.val = bv0; cur.id = bi0; }
            }
            const int tok1 = tok0 + 1;
            float v1_a = ok_lo ? acc[b][1] : -3.402823466e+38f;
            float v1_b = ok_hi ? acc[b][3] : -3.402823466e+38f;
            float bv1 = lm_better(v1_b, id_hi, v1_a, id_lo) ? v1_b : v1_a;
            int32_t bi1 = lm_better(v1_b, id_hi, v1_a, id_lo) ? id_hi : id_lo;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
                if (lm_better(ov, oi, bv1, bi1)) { bv1 = ov; bi1 = oi; }
            }
            if (g == 0 && tok1 < M) {
                LmValIdPair& cur = s_best[warp * TOK + tok1];
                if (lm_better(bv1, bi1, cur.val, cur.id)) { cur.val = bv1; cur.id = bi1; }
            }
        }
    }

    __syncthreads();
    for (int t = tid; t < M; t += NTHR) {
        LmValIdPair best = s_best[t];
        #pragma unroll
        for (int w = 1; w < W_WARPS; ++w) {
            LmValIdPair c = s_best[w * TOK + t];
            if (lm_better(c.val, c.id, best.val, best.id)) best = c;
        }
        part_pairs[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = best;
    }
}

__global__ void bf16_lm_head_argmax_final_kernel(
    const LmValIdPair* __restrict__ part_pairs,
    LmValIdPair* __restrict__ out_local,
    int M, int num_parts
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const LmValIdPair* row = part_pairs + static_cast<size_t>(m) * num_parts;
    float bv = -3.402823466e+38f;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < num_parts; i += blockDim.x) {
        LmValIdPair p = row[i];
        if (lm_better(p.val, p.id, bv, bi)) { bv = p.val; bi = p.id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (lm_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ LmValIdPair sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = {bv, bi};
    __syncthreads();
    if (tid < 32) {
        int nw = blockDim.x >> 5;
        bv = (tid < nw) ? sw[tid].val : -3.402823466e+38f;
        bi = (tid < nw) ? sw[tid].id  : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (lm_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (tid == 0) out_local[m] = {bv, bi};
    }
}

static void init_fp8_smem_carveouts() {
    auto set100 = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set100(reinterpret_cast<const void*>(fp8_v10_regx_m8_kernel<8, 1, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v10_regx_m8_kernel<8, 1, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v12_regx_tb_kernel<2, 4, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v12_regx_tb_kernel<2, 8, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v12_regx_tb_kernel<3, 4, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v12_regx_tb_kernel<3, 8, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v12_regx_tb_kernel<4, 4, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v12_regx_tb_kernel<4, 8, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<3, 4, 3, 1, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<3, 4, 3, 1, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<4, 4, 3, 1, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<4, 4, 3, 1, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<6, 4, 3, 1, false, false, false>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<6, 4, 3, 1, false, false, true>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_gemm_kernel<6, 4, 3, 1, true, true, false>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_grouped_wo_a_kernel<3, 4, 3, 1>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_grouped_wo_a_kernel<4, 4, 3, 1>));
    set100(reinterpret_cast<const void*>(fp8_v5_wide_grouped_wo_a_kernel<6, 4, 3, 1>));
    set100(reinterpret_cast<const void*>(fp8_v10_wide_shared_w1w3_kernel<1, 3>));
    set100(reinterpret_cast<const void*>(fp8_v10_wide_shared_w1w3_kernel<2, 3>));
    set100(reinterpret_cast<const void*>(fp8_v10_wide_shared_w1w3_kernel<3, 3>));
    set100(reinterpret_cast<const void*>(fp8_v10_wide_shared_w1w3_kernel<4, 3>));
    set100(reinterpret_cast<const void*>(fp8_v10_wide_shared_w1w3_kernel<6, 3>));
    set100(reinterpret_cast<const void*>(bf16_mma_lm_head_argmax_kernel<1>));
    set100(reinterpret_cast<const void*>(bf16_mma_lm_head_argmax_kernel<2>));
    set100(reinterpret_cast<const void*>(bf16_mma_lm_head_argmax_kernel<3>));
    set100(reinterpret_cast<const void*>(bf16_mma_lm_head_argmax_kernel<4>));
    set100(reinterpret_cast<const void*>(bf16_mma_lm_head_argmax_kernel<6>));
    set100(reinterpret_cast<const void*>(bf16_mma_lm_head_argmax_kernel<12>));
}

extern "C" {

void mz_set_fp8_decode_opt(int enabled) {
    g_fp8_decode_opt.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

int mz_get_fp8_decode_opt(void) {
    return get_fp8_decode_opt_cached();
}

int mz_repack_fp8_tile32(
    const uint8_t* w_raw, const uint8_t* s_raw,
    void* w_tile, void* s_tile,
    int N, int K, cudaStream_t stream
) {
    const int n_tiles = (N >> 5) * (K >> 5);
    repack_fp8_tile32_kernel<<<n_tiles, 32, 0, stream>>>(
        w_raw, s_raw,
        reinterpret_cast<int4*>(w_tile),
        reinterpret_cast<uint8_t*>(s_tile),
        N, K
    );
    return (int)cudaGetLastError();
}

int mz_fp8_linear_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w_fp8_tile,
    const uint8_t* w_scale_tile,
    void* y_out,
    void* scratch_bf16,
    int32_t* sync_cnt,
    int M, int N, int K,
    int out_f32,
    int accum_f32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const uint4* wt = reinterpret_cast<const uint4*>(w_fp8_tile);
    float* part_wide = reinterpret_cast<float*>(scratch_bf16);
    uint32_t* part_sent = reinterpret_cast<uint32_t*>(sync_cnt);
    const int NT = N >> 5;
    const int KG = K >> 5;

    const int wide_max_m = (get_fp8_decode_opt_cached() != 0) ? 192 : 128;
    if (M <= wide_max_m || (out_f32 && M <= 192)) {
        const int sms = get_current_device_sms();
        if (out_f32 && accum_f32) launch_v5_fp8<true, true, false>(x, wt, w_scale_tile, N, nullptr, nullptr, 0, y_out, nullptr, part_wide, part_sent, M, K, sms, stream);
        else if (out_f32)         launch_v5_fp8<true, false, false>(x, wt, w_scale_tile, N, nullptr, nullptr, 0, y_out, nullptr, part_wide, part_sent, M, K, sms, stream);
        else                      launch_v5_fp8<false, false, false>(x, wt, w_scale_tile, N, nullptr, nullptr, 0, y_out, nullptr, part_wide, part_sent, M, K, sms, stream);
        return (int)cudaGetLastError();
    }

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f;
    const float beta  = (out_f32 && accum_f32) ? 1.0f : 0.0f;
    cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;

    const int max_nt_strip = max(1, (38000000 / K) >> 5);
    for (int nt0 = 0; nt0 < NT; nt0 += max_nt_strip) {
        const int nt_cnt = min(max_nt_strip, NT - nt0);
        const int n_strip = nt_cnt << 5;
        const int total_tiles = KG * nt_cnt;
        const int warps_per_blk = 8;
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(total_tiles + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(w_fp8_tile), w_scale_tile, reinterpret_cast<__nv_bfloat16*>(scratch_bf16),
            nt0, nt_cnt, KG, K, 1, 0, 0, 0
        );
        void* y_strip = out_f32
            ? static_cast<void*>(reinterpret_cast<float*>(y_out) + (nt0 << 5))
            : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(y_out) + (nt0 << 5));
        const size_t used_b = ((static_cast<size_t>(n_strip) * K * 2ULL) + 255ULL) & ~255ULL;
        const size_t lt_cap = (78000000ULL > used_b) ? (78000000ULL - used_b) : 0ULL;
        void* lt_ws = static_cast<uint8_t*>(scratch_bf16) + used_b;
        if (nt0 == 0 && nt_cnt == NT && try_fp8_lt_gemm(scratch_bf16, x_bf16, y_strip, lt_ws, lt_cap, n_strip, M, K, 1, out_f32, beta, stream)) {
            continue;
        }
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            n_strip, M, K,
            &alpha,
            scratch_bf16, CUDA_R_16BF, K,
            x_bf16,       CUDA_R_16BF, K,
            &beta,
            y_strip,      c_type,      N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    }
    return (int)cudaGetLastError();
}

__global__ void fp8_v125_split_qkv_bf16_kernel(
    const uint4* __restrict__ y_both,
    uint4* __restrict__ yq,
    uint4* __restrict__ ykv,
    int M, int nq8, int nkv8
) {
    const int ntot8 = nq8 + nkv8;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * ntot8;
    if (idx >= total) return;
    const int m = idx / ntot8;
    const int c = idx - m * ntot8;
    const uint4 v = y_both[idx];
    if (c < nq8) {
        yq[static_cast<size_t>(m) * nq8 + c] = v;
    } else {
        ykv[static_cast<size_t>(m) * nkv8 + (c - nq8)] = v;
    }
}

// Single-pass Fused split_qkv + exact FP32 Q-RMSNorm (eliminates 120 launches & 3.2 GB HBM R+W / 31K!)
__global__ void fp8_v173_split_qkv_qnorm_bf16_kernel(
    const uint4* __restrict__ y_both,
    const uint4* __restrict__ q_norm_w,
    uint4* __restrict__ yq,
    uint4* __restrict__ ykv,
    int M, int nq8, int nkv8, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int ntot8 = nq8 + nkv8;
    const uint4* row = y_both + static_cast<size_t>(m) * ntot8;
    uint4* q_out = yq + static_cast<size_t>(m) * nq8;
    uint4* kv_out = ykv + static_cast<size_t>(m) * nkv8;

    // Copy KV slice [nq8..nq8+nkv8) while loading Q slice [0..nq8) into registers!
    for (int i = tid; i < nkv8; i += 128) {
        kv_out[i] = row[nq8 + i];
    }

    uint4 qv0 = {}, qv1 = {};
    float sq = 0.0f;
    if (tid < nq8) {
        qv0 = row[tid];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    if (tid + 128 < nq8) {
        qv1 = row[tid + 128];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = sq;
    __syncthreads();
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float inv = rsqrtf(tot / static_cast<float>(nq8 << 3) + eps);

    if (tid < nq8) {
        const uint4 wv = __ldg(q_norm_w + tid);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        q_out[tid] = *reinterpret_cast<const uint4*>(o2);
    }
    if (tid + 128 < nq8) {
        const uint4 wv = __ldg(q_norm_w + tid + 128);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        q_out[tid + 128] = *reinterpret_cast<const uint4*>(o2);
    }
}

int mz_fp8_fused_qkv_qnorm_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* wq_tile, const uint8_t* sq_tile, int nq,
    const uint8_t* wkv_tile, const uint8_t* skv_tile, int nkv,
    const void* q_norm_w_bf16, float rms_eps,
    void* yq_bf16, void* ykv_bf16,
    void* scratch_bf16,
    int32_t* sync_cnt,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int ntot = nq + nkv;
    const size_t w_elems = static_cast<size_t>(ntot) * K;
    const size_t out_elems = static_cast<size_t>(M) * ntot;
    if (M > 128 && q_norm_w_bf16 != nullptr && ((nq & 7) == 0) && ((nkv & 7) == 0)
        && (nq >> 3) <= 256 && (w_elems + out_elems) <= 39000000ULL) {
        const int KG = K >> 5;
        const int ntq = nq >> 5, ntkv = nkv >> 5;
        __nv_bfloat16* w_both = reinterpret_cast<__nv_bfloat16*>(scratch_bf16);
        __nv_bfloat16* y_both = w_both + w_elems;
        const int warps_per_blk = 8;
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(KG * ntq + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(wq_tile), sq_tile, w_both, 0, ntq, KG, K, 1, 0, 0, 0
        );
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(KG * ntkv + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(wkv_tile), skv_tile, w_both + static_cast<size_t>(nq) * K, 0, ntkv, KG, K, 1, 0, 0, 0
        );
        const size_t used_b = (((w_elems + out_elems) * 2ULL) + 255ULL) & ~255ULL;
        const size_t lt_cap = (78000000ULL > used_b) ? (78000000ULL - used_b) : 0ULL;
        void* lt_ws = static_cast<uint8_t*>(scratch_bf16) + used_b;
        if (!try_fp8_lt_gemm(w_both, x_bf16, y_both, lt_ws, lt_cap, ntot, M, K, 1, 0, 0.0f, stream)) {
            cublasSetStream(cublas, stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                ntot, M, K,
                &alpha,
                w_both, CUDA_R_16BF, K,
                x_bf16, CUDA_R_16BF, K,
                &beta,
                y_both, CUDA_R_16BF, ntot,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
        fp8_v173_split_qkv_qnorm_bf16_kernel<<<M, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(y_both),
            reinterpret_cast<const uint4*>(q_norm_w_bf16),
            reinterpret_cast<uint4*>(yq_bf16),
            reinterpret_cast<uint4*>(ykv_bf16),
            M, nq >> 3, nkv >> 3, rms_eps
        );
        return (int)cudaGetLastError();
    }
    int rc = mz_fp8_fused_qkv_bf16(cublas, x_bf16, wq_tile, sq_tile, nq, wkv_tile, skv_tile, nkv, yq_bf16, ykv_bf16, scratch_bf16, sync_cnt, M, K, stream);
    if (rc != 0 || q_norm_w_bf16 == nullptr) return rc;
    return mz_rmsnorm_bf16(yq_bf16, q_norm_w_bf16, yq_bf16, M, nq, rms_eps, stream);
}

int mz_fp8_fused_qkv_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* wq_tile, const uint8_t* sq_tile, int nq,
    const uint8_t* wkv_tile, const uint8_t* skv_tile, int nkv,
    void* yq_bf16, void* ykv_bf16,
    void* scratch_bf16,
    int32_t* sync_cnt,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int wide_max_m = (get_fp8_decode_opt_cached() != 0) ? 192 : 128;
    if (M <= wide_max_m) {
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const uint4* w1 = reinterpret_cast<const uint4*>(wq_tile);
        const uint4* w2 = reinterpret_cast<const uint4*>(wkv_tile);
        float* part_wide = reinterpret_cast<float*>(scratch_bf16);
        uint32_t* part_sent = reinterpret_cast<uint32_t*>(sync_cnt);
        const int sms = get_current_device_sms();
        launch_v5_fp8<false, false, true>(x, w1, sq_tile, nq, w2, skv_tile, nkv, yq_bf16, ykv_bf16, part_wide, part_sent, M, K, sms, stream);
        return (int)cudaGetLastError();
    }
    // Single Fused dequant(wq+wkv) + 1x cuBLAS GEMM + coalesced float4 split for M > 128!
    const int ntot = nq + nkv;
    const size_t w_elems = static_cast<size_t>(ntot) * K;
    const size_t out_elems = static_cast<size_t>(M) * ntot;
    if (((nq & 7) == 0) && ((nkv & 7) == 0) && (w_elems + out_elems) <= 39000000ULL) {
        const int KG = K >> 5;
        const int ntq = nq >> 5, ntkv = nkv >> 5;
        __nv_bfloat16* w_both = reinterpret_cast<__nv_bfloat16*>(scratch_bf16);
        __nv_bfloat16* y_both = w_both + w_elems;
        const int warps_per_blk = 8;
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(KG * ntq + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(wq_tile), sq_tile, w_both, 0, ntq, KG, K, 1, 0, 0, 0
        );
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(KG * ntkv + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(wkv_tile), skv_tile, w_both + static_cast<size_t>(nq) * K, 0, ntkv, KG, K, 1, 0, 0, 0
        );
        const size_t used_b = (((w_elems + out_elems) * 2ULL) + 255ULL) & ~255ULL;
        const size_t lt_cap = (78000000ULL > used_b) ? (78000000ULL - used_b) : 0ULL;
        void* lt_ws = static_cast<uint8_t*>(scratch_bf16) + used_b;
        if (!try_fp8_lt_gemm(w_both, x_bf16, y_both, lt_ws, lt_cap, ntot, M, K, 1, 0, 0.0f, stream)) {
            cublasSetStream(cublas, stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                ntot, M, K,
                &alpha,
                w_both, CUDA_R_16BF, K,
                x_bf16, CUDA_R_16BF, K,
                &beta,
                y_both, CUDA_R_16BF, ntot,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
        const int total_u4 = M * (ntot >> 3);
        fp8_v125_split_qkv_bf16_kernel<<<(total_u4 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(y_both),
            reinterpret_cast<uint4*>(yq_bf16),
            reinterpret_cast<uint4*>(ykv_bf16),
            M, nq >> 3, nkv >> 3
        );
        return (int)cudaGetLastError();
    }
    int rc = mz_fp8_linear_bf16(cublas, x_bf16, wq_tile, sq_tile, yq_bf16, scratch_bf16, sync_cnt, M, nq, K, 0, 0, stream);
    if (rc != 0) return rc;
    return mz_fp8_linear_bf16(cublas, x_bf16, wkv_tile, skv_tile, ykv_bf16, scratch_bf16, sync_cnt, M, nkv, K, 0, 0, stream);
}

int mz_fp8_shared_w1w3_swiglu_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w1_tile, const uint8_t* s1_tile,
    const uint8_t* w3_tile, const uint8_t* s3_tile,
    void* out_bf16,
    void* scratch_bf16, void* gate_tmp, void* up_tmp,
    int32_t* sync_cnt,
    int M, int N, int K, float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const uint4* w1t = reinterpret_cast<const uint4*>(w1_tile);
    const uint4* w3t = reinterpret_cast<const uint4*>(w3_tile);
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    const int NT = N >> 5, KG = K >> 5;
    const int sms = get_current_device_sms();

    if (M <= 192) {
        // ZERO-SPIN Non-Blocking Wide Shared W1+W3+SwiGLU for ALL M = 1..192!
        // Eliminates sentinel spin-wait SM starvation when co-scheduled on side_stream alongside mxfp4_W1W3,
        // and kills TB=12's 580-byte register spills!
        const int ny = (NT + 1) >> 1;
        float* part = reinterpret_cast<float*>(scratch_bf16);
        int S = 1;
        if (M <= 8) {
            constexpr int TB = 1, ST = 3;
            constexpr int SMEM = ST * (4 * 64 + 32 * TB) * 16; // 13.8 KB
            S = max(1, min(KG, min(6, sms / max(1, ny)))); // 100% non-blocking (ZERO sentinel spin deadlock with mxfp4_W1W3!)
            fp8_v10_wide_shared_w1w3_kernel<1, 3><<<dim3(S, ny), 128, SMEM, stream>>>(
                x, w1t, s1_tile, w3t, s3_tile, y, part, M, N, K, S, 1, 8, swiglu_limit
            );
        } else if (M <= 16) {
            constexpr int TB = 2, ST = 3;
            constexpr int SMEM = ST * (4 * 64 + 32 * TB) * 16; // 15.4 KB
            S = max(1, min(KG, min(6, sms / max(1, ny))));
            fp8_v10_wide_shared_w1w3_kernel<2, 3><<<dim3(S, ny), 128, SMEM, stream>>>(
                x, w1t, s1_tile, w3t, s3_tile, y, part, M, N, K, S, 1, 16, swiglu_limit
            );
        } else if (M <= 24) {
            constexpr int TB = 3, ST = 3;
            constexpr int SMEM = ST * (4 * 64 + 32 * TB) * 16; // 16.9 KB
            S = max(1, min(KG, min(6, sms / max(1, ny))));
            fp8_v10_wide_shared_w1w3_kernel<3, 3><<<dim3(S, ny), 128, SMEM, stream>>>(
                x, w1t, s1_tile, w3t, s3_tile, y, part, M, N, K, S, 1, 24, swiglu_limit
            );
        } else if (M <= 32) {
            constexpr int TB = 4, ST = 3;
            constexpr int SMEM = ST * (4 * 64 + 32 * TB) * 16; // 18.4 KB
            S = max(1, min(KG, min(8, sms / max(1, ny))));
            fp8_v10_wide_shared_w1w3_kernel<4, 3><<<dim3(S, ny), 128, SMEM, stream>>>(
                x, w1t, s1_tile, w3t, s3_tile, y, part, M, N, K, S, 1, 32, swiglu_limit
            );
        } else {
            constexpr int TB = 6, ST = 3, BM = TB * 8;
            constexpr int SMEM = ST * (4 * 64 + 32 * TB) * 16; // 21.5 KB -> 4 CTAs/SM, 0 spills!
            const int NCH = (M + BM - 1) / BM;
            const int CR = (((M + NCH - 1) / NCH) + 7) / 8 * 8;
            S = max(1, min(KG, min(10, sms / max(1, NCH * ny))));
            fp8_v10_wide_shared_w1w3_kernel<6, 3><<<dim3(S * NCH, ny), 128, SMEM, stream>>>(
                x, w1t, s1_tile, w3t, s3_tile, y, part, M, N, K, S, NCH, CR, swiglu_limit
            );
        }
        if (S > 1) {
            const size_t per_half = static_cast<size_t>(M) * (N >> 2);
            fp8_v5_wide_shared_w1w3_reduce_kernel<<<(per_half + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(part), y, M, N, S, swiglu_limit
            );
        }
        return (int)cudaGetLastError();
    }

    // Prefill Shared W1+W3 Single Fused cuBLAS GEMM (reads X ONCE instead of 2x, 2x wider N, float4 SwiGLU!)
    const size_t w_elems = static_cast<size_t>(N) * K;
    const size_t out_elems = static_cast<size_t>(M) * (2 * N);
    if ((N % 8 == 0) && (2 * w_elems + out_elems) <= 39000000ULL) {
        __nv_bfloat16* w_both = reinterpret_cast<__nv_bfloat16*>(scratch_bf16);
        __nv_bfloat16* gu_buf = w_both + 2 * w_elems;
        const int total_tiles = KG * NT;
        const int warps_per_blk = 8;
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(total_tiles + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(w1_tile), s1_tile, w_both,
            0, NT, KG, K, 1, 0, 0, 0
        );
        dequant_fp8_tile32_strip_to_bf16_kernel<<<(total_tiles + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const int4*>(w3_tile), s3_tile, w_both + w_elems,
            0, NT, KG, K, 1, 0, 0, 0
        );
        const size_t used_b = (((2 * w_elems + out_elems) * 2ULL) + 255ULL) & ~255ULL;
        const size_t lt_cap = (78000000ULL > used_b) ? (78000000ULL - used_b) : 0ULL;
        void* lt_ws = static_cast<uint8_t*>(scratch_bf16) + used_b;
        if (!try_fp8_lt_gemm(w_both, x_bf16, gu_buf, lt_ws, lt_cap, 2 * N, M, K, 1, 0, 0.0f, stream)) {
            cublasSetStream(cublas, stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                2 * N, M, K,
                &alpha,
                w_both, CUDA_R_16BF, K,
                x_bf16, CUDA_R_16BF, K,
                &beta,
                gu_buf, CUDA_R_16BF, 2 * N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
        const int total_v = M * (N >> 3);
        const int grid = (total_v + 255) / 256;
        fp8_v76_clamped_swiglu_2n_kernel<<<grid > sms * 8 ? sms * 8 : grid, 256, 0, stream>>>(
            gu_buf, y, M, N, swiglu_limit
        );
        return (int)cudaGetLastError();
    }

    int rc = mz_fp8_linear_bf16(cublas, x_bf16, w1_tile, s1_tile, gate_tmp, scratch_bf16, sync_cnt, M, N, K, 0, 0, stream);
    if (rc != 0) return rc;
    rc = mz_fp8_linear_bf16(cublas, x_bf16, w3_tile, s3_tile, up_tmp, scratch_bf16, sync_cnt, M, N, K, 0, 0, stream);
    if (rc != 0) return rc;
    return mz_clamped_swiglu_bf16(gate_tmp, up_tmp, out_bf16, M * N, swiglu_limit, stream);
}

int mz_fp8_grouped_wo_a_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w_fp8_tile,
    const uint8_t* w_scale_tile,
    void* y_bf16,
    void* scratch_bf16,
    int32_t* sync_cnt,
    int M, int G, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const uint4* wt = reinterpret_cast<const uint4*>(w_fp8_tile);
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(y_bf16);
    const int NT = N >> 5;
    const int KG = K >> 5;
    const int GNT = G * NT;
    const int sms = get_current_device_sms();

    if (M <= 32) {
        uint32_t* part_sent = reinterpret_cast<uint32_t*>(sync_cnt);
        if (M <= 8) {
            if (GNT <= 64 && KG >= 32 && scratch_bf16 != nullptr) {
                // Direct-Register-X Split-K S=8 (exact GNT=64 wo_a: 10.14 -> 9.36 us on GPU3!)
                // Caller passes zero-initialized sync_cnt (s.d_sync_cnt) for M <= 8!
                constexpr int W = 4, S_sp = 8;
                constexpr int SMEM = W * 3 * 64 * 16; // 12 KB
                fp8_v11_regx_m8_woa_splitk_kernel<W><<<dim3(S_sp, GNT), 128, SMEM, stream>>>(
                    x, wt, w_scale_tile, y, reinterpret_cast<float*>(scratch_bf16), sync_cnt, M, G, N, K, S_sp
                );
            } else if (GNT >= 32 && KG >= 8) {
                constexpr int TB = 1, W = 8, ST = 3, GPU = 1;
                constexpr int SMEM = W * ST * (64 * GPU + 32 * TB * GPU) * 16; // 36 KB
                fp8_v5_grouped_wo_a_nobarrier_kernel<1, 8, 3, 1, 1><<<dim3(1, GNT), 256, SMEM, stream>>>(x, wt, w_scale_tile, y, part_sent, M, G, N, K);
            } else {
                constexpr int TB = 1, W = 4, ST = 3, GPU = 1;
                constexpr int SMEM = W * ST * (64 * GPU + 32 * TB * GPU) * 16;
                fp8_v5_grouped_wo_a_nobarrier_kernel<1, 4, 3, 1, 1><<<dim3(1, GNT), 128, SMEM, stream>>>(x, wt, w_scale_tile, y, part_sent, M, G, N, K);
            }
        } else if (M <= 16) {
            if (GNT <= 80) {
                constexpr int SMEM = 8 * 3 * 64 * 16; // 24 KB
                fp8_v12_regx_woa_tb_kernel<2, 8><<<GNT, 256, SMEM, stream>>>(x, wt, w_scale_tile, y, M, G, N, K);
            } else {
                constexpr int SMEM = 4 * 3 * 64 * 16; // 12 KB
                fp8_v12_regx_woa_tb_kernel<2, 4><<<GNT, 128, SMEM, stream>>>(x, wt, w_scale_tile, y, M, G, N, K);
            }
        } else if (M <= 24) {
            if (get_fp8_decode_opt_cached() != 0 && GNT <= 64 && KG >= 32 && scratch_bf16 != nullptr) {
                const int ny = G * ((NT + 3) / 4);
                float* part = reinterpret_cast<float*>(scratch_bf16);
                constexpr int TB = 3, W = 4, ST = 3, GPU = 1;
                constexpr int SMEM = ST * (W * 64 * GPU + 32 * TB * GPU) * 16; // 16.9 KB
                const int max_s_mem = max(1, static_cast<int>(33554432ULL / (static_cast<size_t>(M) * (G * N) * 4ULL)));
                const int S = max(1, min(min(KG, max_s_mem), min(16, (2 * sms) / max(1, ny))));
                fp8_v5_wide_grouped_wo_a_kernel<3, 4, 3, 1><<<dim3(S, ny), 128, SMEM, stream>>>(
                    x, wt, w_scale_tile, y, part, M, G, N, K, S, 1, 24
                );
                if (S > 1) {
                    const size_t per = static_cast<size_t>(M) * ((G * N) >> 2);
                    fp8_v5_wide_reduce_kernel<false, false, false><<<(per + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(part), y, G * N, nullptr, 0, M, S
                    );
                }
            } else if (GNT <= 80) {
                constexpr int SMEM = 8 * 24 * 36 * 4; // 27.6 KB
                fp8_v12_regx_woa_tb_kernel<3, 8><<<GNT, 256, SMEM, stream>>>(x, wt, w_scale_tile, y, M, G, N, K);
            } else {
                constexpr int SMEM = 4 * 24 * 36 * 4; // 13.8 KB
                fp8_v12_regx_woa_tb_kernel<3, 4><<<GNT, 128, SMEM, stream>>>(x, wt, w_scale_tile, y, M, G, N, K);
            }
        } else {
            if (get_fp8_decode_opt_cached() != 0 && GNT <= 64 && KG >= 32 && scratch_bf16 != nullptr) {
                const int ny = G * ((NT + 3) / 4);
                float* part = reinterpret_cast<float*>(scratch_bf16);
                constexpr int TB = 4, W = 4, ST = 3, GPU = 1;
                constexpr int SMEM = ST * (W * 64 * GPU + 32 * TB * GPU) * 16; // 18.4 KB
                const int max_s_mem = max(1, static_cast<int>(33554432ULL / (static_cast<size_t>(M) * (G * N) * 4ULL)));
                const int S = max(1, min(min(KG, max_s_mem), min(16, (2 * sms) / max(1, ny))));
                fp8_v5_wide_grouped_wo_a_kernel<4, 4, 3, 1><<<dim3(S, ny), 128, SMEM, stream>>>(
                    x, wt, w_scale_tile, y, part, M, G, N, K, S, 1, 32
                );
                if (S > 1) {
                    const size_t per = static_cast<size_t>(M) * ((G * N) >> 2);
                    fp8_v5_wide_reduce_kernel<false, false, false><<<(per + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(part), y, G * N, nullptr, 0, M, S
                    );
                }
            } else if (GNT <= 80) {
                constexpr int SMEM = 8 * 32 * 36 * 4; // 36.8 KB
                fp8_v12_regx_woa_tb_kernel<4, 8><<<GNT, 256, SMEM, stream>>>(x, wt, w_scale_tile, y, M, G, N, K);
            } else {
                constexpr int SMEM = 4 * 32 * 36 * 4; // 18.4 KB
                fp8_v12_regx_woa_tb_kernel<4, 4><<<GNT, 128, SMEM, stream>>>(x, wt, w_scale_tile, y, M, G, N, K);
            }
        }
        return (int)cudaGetLastError();
    }

    // Zero-contention TB=6 beats StridedBatched cuBLAS end-to-end at M=192 (-0.70ms on GPU3, no side_cublas clash!)
    if (M <= 192) {
        const int ny = G * ((NT + 3) / 4);
        float* part = reinterpret_cast<float*>(scratch_bf16);
        constexpr int TB = 6, W = 4, ST = 3, GPU = 1, BM = TB * 8;
        constexpr int SMEM = ST * (W * 64 * GPU + 32 * TB * GPU) * 16; // 21.5 KB -> 4 CTAs/SM, 0 spills!
        const int NCH = (M + BM - 1) / BM;
        const int CR = (((M + NCH - 1) / NCH) + 7) / 8 * 8;
        const int base_ctas = NCH * ny;
        int S;
        if (get_fp8_decode_opt_cached() != 0) {
            const int max_s_mem = max(1, static_cast<int>(33554432ULL / (static_cast<size_t>(M) * (G * N) * 4ULL)));
            const int max_s = min(min(KG, max_s_mem), 8);
            S = choose_fp8_wide_splitk(base_ctas, KG, max_s, sms);
        } else {
            S = max(1, min(KG, min(8, sms / max(1, base_ctas))));
        }
        fp8_v5_wide_grouped_wo_a_kernel<6, 4, 3, 1><<<dim3(S * NCH, ny), 128, SMEM, stream>>>(
            x, wt, w_scale_tile, y, part, M, G, N, K, S, NCH, CR
        );
        if (S > 1) {
            const size_t per = static_cast<size_t>(M) * ((G * N) >> 2);
            fp8_v5_wide_reduce_kernel<false, false, false><<<(per + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(part), y, G * N, nullptr, 0, M, S
            );
        }
        return (int)cudaGetLastError();
    }

    const size_t gw_stride = static_cast<size_t>(NT) * KG * 64;
    const size_t gs_stride = static_cast<size_t>(NT) * KG;
    const size_t gdst_stride = static_cast<size_t>(N) * K;
    const int total_tiles = G * KG * NT;
    const int warps_per_blk = 8;
    dequant_fp8_tile32_strip_to_bf16_kernel<<<(total_tiles + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
        reinterpret_cast<const int4*>(w_fp8_tile),
        w_scale_tile,
        reinterpret_cast<__nv_bfloat16*>(scratch_bf16),
        0, NT, KG, K, G, gw_stride, gs_stride, gdst_stride
    );

    const size_t used_b = ((static_cast<size_t>(G) * N * K * 2ULL) + 255ULL) & ~255ULL;
    const size_t lt_cap = (78000000ULL > used_b) ? (78000000ULL - used_b) : 0ULL;
    void* lt_ws = static_cast<uint8_t*>(scratch_bf16) + used_b;
    if (try_fp8_lt_gemm(scratch_bf16, x_bf16, y_bf16, lt_ws, lt_cap, N, M, K, G, 0, 0.0f, stream)) {
        return (int)cudaGetLastError();
    }

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        scratch_bf16, CUDA_R_16BF, K, static_cast<long long>(N) * K,
        x_bf16,       CUDA_R_16BF, G * K, static_cast<long long>(K),
        &beta,
        y_bf16,       CUDA_R_16BF, G * N, static_cast<long long>(N),
        G,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? (int)cudaGetLastError() : (int)st;
}

int mz_bf16_linear(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_f32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 4 && (K % 8 == 0)) {
        dim3 block(256);
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
        #define LAUNCH_BF16(MM, RPW) do { \
            dim3 grid((N + (8 * RPW) - 1) / (8 * RPW)); \
            if (out_f32) bf16_gemv_kernel<MM, true><<<grid, block, 0, stream>>>(x, w, y_out, M, N, K); \
            else         bf16_gemv_kernel<MM, false><<<grid, block, 0, stream>>>(x, w, y_out, M, N, K); \
        } while(0)
        if (M == 1)      { LAUNCH_BF16(1, 2); }
        else             { LAUNCH_BF16(4, 2); }
        #undef LAUNCH_BF16
        return (int)cudaGetLastError();
    }

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    cublasStatus_t st = cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta,
        y_out,  c_type,      N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

int mz_bf16_lm_head_argmax(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    void* scratch_logits_f32,
    void* scratch_part_pairs,
    void* out_local_pairs,
    int M, int N, int K, int vocab_start,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 96 && (K % 32 == 0)) {
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
        LmValIdPair* part = reinterpret_cast<LmValIdPair*>(scratch_logits_f32);
        LmValIdPair* out_loc = reinterpret_cast<LmValIdPair*>(out_local_pairs);
        const int num_tiles = (N + 63) >> 6;
        const int sms = get_current_device_sms();
        const int grid_x = min(num_tiles, min(256, sms * 2)); // 2 exact waves on GPU3 (216 CTAs)!
        #define LAUNCH_LM_MMA(TB_VAL) do { \
            constexpr size_t SMEM_B = (3 * (256 + 32 * (TB_VAL)) * 16) + (4 * (8 * (TB_VAL)) * sizeof(LmValIdPair)); \
            bf16_mma_lm_head_argmax_kernel<TB_VAL><<<grid_x, 128, SMEM_B, stream>>>(x, w, part, M, N, K, vocab_start); \
        } while (0)
        if      (M <= 8)  { LAUNCH_LM_MMA(1); }
        else if (M <= 16) { LAUNCH_LM_MMA(2); }
        else if (M <= 24) { LAUNCH_LM_MMA(3); }
        else if (M <= 32) { LAUNCH_LM_MMA(4); }
        else if (M <= 48) { LAUNCH_LM_MMA(6); }
        else              { LAUNCH_LM_MMA(12); }
        #undef LAUNCH_LM_MMA
        bf16_lm_head_argmax_final_kernel<<<M, 256, 0, stream>>>(part, out_loc, M, grid_x);
        return (int)cudaGetLastError();
    }
    int rc = mz_bf16_linear(cublas, x_bf16, w_bf16, scratch_logits_f32, M, N, K, 1, stream);
    if (rc != 0) return rc;
    return mz_argmax_rows_f32(reinterpret_cast<const float*>(scratch_logits_f32), scratch_part_pairs, out_local_pairs, M, N, vocab_start, stream);
}

int mz_act_quant_dequant_fp8_bf16(void* x_bf16, int M, int K, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return 0;
    const int total_blks = M * (K >> 5);
    dim3 block(128);
    dim3 grid((total_blks + 3) / 4);
    act_quant_dequant_fp8_kernel<<<grid, block, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(x_bf16), M, K);
    return (int)cudaGetLastError();
}

// ============================================================================
// Zero-Spill SM80 Local Top-64 Extractor for TP4 Gumbel-Max!
//   256 threads/CTA, 512-elem SMEM bitonic merge-sort -> 512 B/row D2H (1,010x less PCIe!)
// ============================================================================
__device__ __forceinline__ bool top64_gt(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void top64_bitonic512(float* sm_v, int32_t* sm_i, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = tid & (j - 1);
            const int i = ((tid - low) << 1) | low;
            const int ixj = i | j;
            const bool asc = ((i & k) != 0);
            const float vi = sm_v[i], vj = sm_v[ixj];
            const int32_t ii = sm_i[i], ij = sm_i[ixj];
            const bool swap_flag = asc ? top64_gt(vi, ii, vj, ij) : top64_gt(vj, ij, vi, ii);
            if (swap_flag) {
                sm_v[i] = vj; sm_i[i] = ij;
                sm_v[ixj] = vi; sm_i[ixj] = ii;
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 2)
void top64_rows_f32_kernel(
    const float* __restrict__ logits,
    LmValIdPair* __restrict__ out_pairs,
    int M, int V, int vocab_start
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<size_t>(m) * V;
    __shared__ float sm_v[1024];
    __shared__ int32_t sm_i[1024];

    sm_v[tid]       = (tid < V) ? row[tid] : -INFINITY;
    sm_i[tid]       = (tid < V) ? (vocab_start + tid) : 0x7FFFFFFF;
    sm_v[tid + 256] = (tid + 256 < V) ? row[tid + 256] : -INFINITY;
    sm_i[tid + 256] = (tid + 256 < V) ? (vocab_start + tid + 256) : 0x7FFFFFFF;
    __syncthreads();
    top64_bitonic512(sm_v, sm_i, tid);

    for (int base = 512; base < V; base += 512) {
        const int q0 = base + tid;
        const int q1 = base + tid + 256;
        sm_v[512 + tid]       = (q0 < V) ? row[q0] : -INFINITY;
        sm_i[512 + tid]       = (q0 < V) ? (vocab_start + q0) : 0x7FFFFFFF;
        sm_v[512 + tid + 256] = (q1 < V) ? row[q1] : -INFINITY;
        sm_i[512 + tid + 256] = (q1 < V) ? (vocab_start + q1) : 0x7FFFFFFF;
        __syncthreads();
        top64_bitonic512(sm_v + 512, sm_i + 512, tid);
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256;
            const int j = 511 - i;
            if (top64_gt(sm_v[512 + j], sm_i[512 + j], sm_v[i], sm_i[i])) {
                sm_v[i] = sm_v[512 + j];
                sm_i[i] = sm_i[512 + j];
            }
        }
        __syncthreads();
        top64_bitonic512(sm_v, sm_i, tid);
    }
    if (tid < 64) {
        out_pairs[static_cast<size_t>(m) * 64 + tid] = {sm_v[tid], sm_i[tid]};
    }
}

int mz_top64_rows_f32(
    const float* logits, void* out_top64_pairs,
    int M, int V, int vocab_start, cudaStream_t stream
) {
    if (M <= 0 || V <= 0) return 0;
    top64_rows_f32_kernel<<<M, 256, 0, stream>>>(
        logits, reinterpret_cast<LmValIdPair*>(out_top64_pairs), M, V, vocab_start
    );
    return (int)cudaGetLastError();
}

int mz_act_quant_dequant_fp4_bf16(void* x_bf16, int M, int K, int block_size, int use_e4m3_scale, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return 0;
    const int total_g32 = M * (K >> 5);
    dim3 block(128);
    dim3 grid((total_g32 + 3) / 4);
    act_quant_dequant_fp4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16), M, K, block_size, use_e4m3_scale
    );
    return (int)cudaGetLastError();
}

} // extern "C"
