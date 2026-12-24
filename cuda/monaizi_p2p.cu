#include "monaizi_ops.h"
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// ============================================================================
// MoNaiZi 1.0.0 4-GPU PCIe Gen4 / NVLink P2P Collective Library
//   0. M = 1..192 (NV8-First TwoShot, auto-enabled ONLY on NVLink-paired topologies
//      where nativeAtomic(0,1)&(2,3)>0 and perfRank(0,1)<(0,2) & (2,3)<(1,3); override MONAIZI_P2P_NV8_TWOSHOT=0|1):
//      0-ULP Exact-BF16 Hierarchical TwoShot (NV8 RS 0.5N -> Cross-RC NODE 0.5N -> NV8 AG 0.5N)
//      + Single-Launch Fused mHC Post-Combine & Next Pre-RMSNorm for ALL M=1..192!
//      Cuts Cross-RC PCIe bytes 3x vs Ring (0.5N vs 1.5N) and 2x vs Butterfly (0.5N vs 1.0N),
//      0 B extra VRAM on 11.25 MiB 3-stage s3_bufs_0 (3 * 61,440 = 184,320 <= 245,760 uint4).
//   1. M = 1..12 (default on pure PCIe 4x CMP 170HX; MONAIZI_P2P_RING_MIN_M=13):
//      0-ULP Exact-BF16 Burst-Pipelined 2-Hop Butterfly + Fused mHC
//   2. M = 13..192 (default on pure PCIe 4x CMP 170HX):
//      0-ULP Exact-BF16 6-Hop Unidirectional Fast-Ring (0->3->2->1->0)
//   3. M > 192:      Unidirectional 4-GPU Fast-Ring (0->3->2->1->0) Copy-Engine DMA
//   4. Fused FP32-in -> BF16 across all regimes
//   5. On-device 4-GPU Butterfly Argmax + Col-Shard Embedding & F32/u16 AllGather
// ============================================================================

static constexpr uint32_t kP2pSentinel      = 0xFFFFFFFFu;
static constexpr uint32_t kP2pCanonicalPair = 0x7FFF7FFFu;

struct __align__(16) P2pPtrs4 { void* p[4]; };
struct __align__(16) P2pEpoch { uint32_t w[16]; };
union P2pPack { uint4 u; __nv_bfloat16 h[8]; };

#define AFD __device__ __forceinline__

AFD void st_release_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}
AFD uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}
AFD uint4 ld_volatile16(const void* ptr) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
AFD uint4 ld_cg16(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
AFD uint2 ld_cg8(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
    return v;
}
AFD uint16_t ld_cg_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return v;
}
AFD float ld_cg_f32(const void* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}
AFD void st_relaxed_sys16(void* ptr, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
AFD uint32_t san_word(uint32_t w) { return (w == kP2pSentinel) ? kP2pCanonicalPair : w; }
AFD uint4 san_pack(uint4 v) { return make_uint4(san_word(v.x), san_word(v.y), san_word(v.z), san_word(v.w)); }
AFD bool dirty_pack(const uint4& v) {
    return (v.x == kP2pSentinel) | (v.y == kP2pSentinel) | (v.z == kP2pSentinel) | (v.w == kP2pSentinel);
}

template <bool F32_IN>
AFD uint4 load_pack_in(const void* local_in, int pack_idx) {
    if constexpr (F32_IN) {
        const float4* f4 = reinterpret_cast<const float4*>(local_in);
        const float4 a = __ldg(f4 + (pack_idx << 1));
        const float4 b = __ldg(f4 + (pack_idx << 1) + 1);
        __nv_bfloat162 r[4];
        r[0] = __floats2bfloat162_rn(a.x, a.y);
        r[1] = __floats2bfloat162_rn(a.z, a.w);
        r[2] = __floats2bfloat162_rn(b.x, b.y);
        r[3] = __floats2bfloat162_rn(b.z, b.w);
        return san_pack(*reinterpret_cast<const uint4*>(r));
    } else {
        return san_pack(__ldg(reinterpret_cast<const uint4*>(local_in) + pack_idx));
    }
}

template <bool F32_IN>
AFD uint4 add_local_and_rx(const void* local_in, int pack_idx, uint4 rx) {
    P2pPack pb, pr; pb.u = rx;
    if constexpr (F32_IN) {
        const float4* f4 = reinterpret_cast<const float4*>(local_in);
        const float4 a = __ldg(f4 + (pack_idx << 1));
        const float4 b = __ldg(f4 + (pack_idx << 1) + 1);
        pr.h[0] = __float2bfloat16(a.x + __bfloat162float(pb.h[0]));
        pr.h[1] = __float2bfloat16(a.y + __bfloat162float(pb.h[1]));
        pr.h[2] = __float2bfloat16(a.z + __bfloat162float(pb.h[2]));
        pr.h[3] = __float2bfloat16(a.w + __bfloat162float(pb.h[3]));
        pr.h[4] = __float2bfloat16(b.x + __bfloat162float(pb.h[4]));
        pr.h[5] = __float2bfloat16(b.y + __bfloat162float(pb.h[5]));
        pr.h[6] = __float2bfloat16(b.z + __bfloat162float(pb.h[6]));
        pr.h[7] = __float2bfloat16(b.w + __bfloat162float(pb.h[7]));
    } else {
        P2pPack pa; pa.u = __ldg(reinterpret_cast<const uint4*>(local_in) + pack_idx);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            pr.h[e] = __float2bfloat16(__bfloat162float(pa.h[e]) + __bfloat162float(pb.h[e]));
        }
    }
    return san_pack(pr.u);
}


// ============================================================================
// 2e. Lossless Exact-BF16 Collectives (M = 1..192, 0 B extra VRAM)
//     Shared 3-stage 11.25 MiB s3_bufs_0 (3 * 245,760 uint4, 0xFF sentinel):
//       Mode 0 (M = 1..12):  Burst-Pipelined 2-Hop Butterfly (+ Fused mHC!)
//         Slots: hop0=[0..packs), hop1=[kBf2MaxPacks..kBf2MaxPacks+packs)
//       Mode 1 (M = 13..192): 6-Hop Unidirectional Ring (0->3->2->1->0)
//         Slots: hop h in 0..5 = [h*kRingMaxQ .. h*kRingMaxQ + q_packs)
//         Total 6 * 30,720 = 184,320 uint4 <= 245,760 uint4 stage capacity!
//     100% CUDA Graph safe, 0-ULP bit-identical across all 4 TP4 ranks.
// ============================================================================
static constexpr int kBf2MaxPacks    = 122880; // M <= 192 @ H=5120 -> 983,040 bf16 -> 122,880 uint4
static constexpr int kBf2StagePacks  = 2 * kBf2MaxPacks; // 245,760 uint4 per stage (3 stages = 11.25 MiB)
static constexpr int kRingMaxQ       = 30720;  // kBf2MaxPacks / 4 (6 * 30,720 = 184,320 <= 245,760)
static constexpr int kTwoShotMaxHalf = kBf2MaxPacks / 2; // 61,440 uint4 (3 * 61,440 = 184,320 <= 245,760)

AFD float p2p_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

AFD void p2p_clean_dirty_stage(
    uint4* my_base, int dirty_stage, int dirty_packs, int dirty_mode, int tid, int stride
) {
    if (dirty_packs <= 0) return;
    uint4* db = my_base + dirty_stage * kBf2StagePacks;
    const uint4 sent = make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel);
    if (dirty_mode == 0) {
        for (int i = tid; i < dirty_packs; i += stride) {
            db[i] = sent;
            db[kBf2MaxPacks + i] = sent;
        }
    } else if (dirty_mode == 1) {
        for (int i = tid; i < dirty_packs; i += stride) {
            db[0 * kRingMaxQ + i] = sent;
            db[1 * kRingMaxQ + i] = sent;
            db[2 * kRingMaxQ + i] = sent;
            db[3 * kRingMaxQ + i] = sent;
            db[4 * kRingMaxQ + i] = sent;
            db[5 * kRingMaxQ + i] = sent;
        }
    } else {
        for (int i = tid; i < dirty_packs; i += stride) {
            db[0 * kTwoShotMaxHalf + i] = sent;
            db[1 * kTwoShotMaxHalf + i] = sent;
            db[2 * kTwoShotMaxHalf + i] = sent;
        }
    }
}

AFD uint4 add_bf16_u4_exact(uint4 a_u, uint4 b_u) {
    P2pPack pa, pb, pr;
    pa.u = a_u;
    pb.u = b_u;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        pr.h[e] = __float2bfloat16(__bfloat162float(pa.h[e]) + __bfloat162float(pb.h[e]));
    }
    return san_pack(pr.u);
}

// Mode 0A: Burst-Pipelined 2-Hop Exact-BF16 Butterfly (unfused, M = 1..12)
//   Single-load register-resident local_in (no 2nd HBM load!)
//   Full-tensor contiguous warp PCIe write burst per hop + __nanosleep(64) L2-friendly poll
template <bool F32_IN>
__global__ void p2p_bf2_burst_u4_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    uint4* __restrict__ out,
    P2pEpoch* ep, int rank, int packs
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    volatile uint32_t* ew = ep->w;
    const int stage       = static_cast<int>(ew[0]);
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_packs = static_cast<int>(ew[2 + dirty_stage]);
    const int dirty_mode  = static_cast<int>(ew[5 + dirty_stage]);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&ep->w[1], 1u);

    const int p_local = rank ^ 3; // Direct cross-socket full-duplex pairs (0<->3, 1<->2)
    const int p_cross = rank ^ 1; // Intra-socket pairs (0<->1 on NUMA0, 2<->3 on NUMA1)
    uint4* my_base = reinterpret_cast<uint4*>(bufs.p[rank]);
    uint4* my_s  = my_base + stage * kBf2StagePacks;
    uint4* loc_s = reinterpret_cast<uint4*>(bufs.p[p_local]) + stage * kBf2StagePacks;
    uint4* crs_s = reinterpret_cast<uint4*>(bufs.p[p_cross]) + stage * kBf2StagePacks;

    p2p_clean_dirty_stage(my_base, dirty_stage, dirty_packs, dirty_mode, tid, stride);

    for (int i = tid; i < packs; i += stride) {
        float lf[8];
        uint4 lv;
        if constexpr (F32_IN) {
            const float4* f4 = reinterpret_cast<const float4*>(local_in);
            const float4 a = __ldg(f4 + (i << 1));
            const float4 b = __ldg(f4 + (i << 1) + 1);
            lf[0] = a.x; lf[1] = a.y; lf[2] = a.z; lf[3] = a.w;
            lf[4] = b.x; lf[5] = b.y; lf[6] = b.z; lf[7] = b.w;
            __nv_bfloat162 r[4];
            r[0] = __floats2bfloat162_rn(a.x, a.y);
            r[1] = __floats2bfloat162_rn(a.z, a.w);
            r[2] = __floats2bfloat162_rn(b.x, b.y);
            r[3] = __floats2bfloat162_rn(b.z, b.w);
            lv = san_pack(*reinterpret_cast<const uint4*>(r));
        } else {
            lv = san_pack(__ldg(reinterpret_cast<const uint4*>(local_in) + i));
        }
        st_relaxed_sys16(loc_s + i, lv);

        uint4 got0 = ld_volatile16(my_s + i);
        while (dirty_pack(got0)) { __nanosleep(64); got0 = ld_volatile16(my_s + i); }

        uint4 s01;
        if constexpr (F32_IN) {
            P2pPack pb, pr; pb.u = got0;
            #pragma unroll
            for (int e = 0; e < 8; ++e) pr.h[e] = __float2bfloat16(lf[e] + __bfloat162float(pb.h[e]));
            s01 = san_pack(pr.u);
        } else {
            s01 = add_bf16_u4_exact(lv, got0);
        }
        st_relaxed_sys16(crs_s + kBf2MaxPacks + i, s01);

        uint4 got1 = ld_volatile16(my_s + kBf2MaxPacks + i);
        while (dirty_pack(got1)) { __nanosleep(64); got1 = ld_volatile16(my_s + kBf2MaxPacks + i); }

        P2pPack pa, pb, pr; pa.u = s01; pb.u = got1;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            pr.h[e] = __float2bfloat16(__bfloat162float(pa.h[e]) + __bfloat162float(pb.h[e]));
        }
        out[i] = pr.u;
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) { __nanosleep(32); }
        ew[2 + stage] = static_cast<uint32_t>(packs);
        ew[5 + stage] = 0u;
        ew[1] = 0u;
        ew[0] = static_cast<uint32_t>((stage + 1) % 3);
    }
}

// Mode 0B: Single-Launch Burst-Pipelined 2-Hop Butterfly + Fused mHC Post-Combine + Next Pre-RMSNorm!
//   grid = M (M <= 64, 1 CTA/row), blockDim = 640 (exact H/8 = 640 threads @ H=5120)
//   Eliminates 77 kernel launches + 77 HBM sub_out roundtrips on C=1..2 decode!
//   0-ULP bit-identical to unfused Exact-BF16 P2P + mhc_post_combine_pre_rmsnorm_kernel!
template <bool F32_IN>
__global__ void __launch_bounds__(640, 1)
p2p_bf2_burst_mhc_fused_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    P2pEpoch* ep, int rank,
    const __nv_bfloat16* __restrict__ res_h4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    float* __restrict__ out_h4_sqrsum,
    int M, float eps
) {
    constexpr int H = 5120;
    constexpr int h8 = 640;
    const int m = blockIdx.x;
    const int d8 = threadIdx.x; // 0..639
    const int tid = m * h8 + d8;
    const int packs = M * h8;

    volatile uint32_t* ew = ep->w;
    const int stage       = static_cast<int>(ew[0]);
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_packs = static_cast<int>(ew[2 + dirty_stage]);
    const int dirty_mode  = static_cast<int>(ew[5 + dirty_stage]);
    __syncthreads();
    if (d8 == 0) atomicAdd(&ep->w[1], 1u);

    const int p_local = rank ^ 3;
    const int p_cross = rank ^ 1;
    uint4* my_base = reinterpret_cast<uint4*>(bufs.p[rank]);
    uint4* my_s  = my_base + stage * kBf2StagePacks;
    uint4* loc_s = reinterpret_cast<uint4*>(bufs.p[p_local]) + stage * kBf2StagePacks;
    uint4* crs_s = reinterpret_cast<uint4*>(bufs.p[p_cross]) + stage * kBf2StagePacks;

    p2p_clean_dirty_stage(my_base, dirty_stage, dirty_packs, dirty_mode, tid, packs);

    // 1. Burst-Pipelined 2-Hop Exact-BF16 Butterfly (10 KiB contiguous burst per row!)
    float lf[8];
    uint4 lv;
    if constexpr (F32_IN) {
        const float4* f4 = reinterpret_cast<const float4*>(local_in);
        const float4 a = __ldg(f4 + (tid << 1));
        const float4 b = __ldg(f4 + (tid << 1) + 1);
        lf[0] = a.x; lf[1] = a.y; lf[2] = a.z; lf[3] = a.w;
        lf[4] = b.x; lf[5] = b.y; lf[6] = b.z; lf[7] = b.w;
        __nv_bfloat162 r[4];
        r[0] = __floats2bfloat162_rn(a.x, a.y);
        r[1] = __floats2bfloat162_rn(a.z, a.w);
        r[2] = __floats2bfloat162_rn(b.x, b.y);
        r[3] = __floats2bfloat162_rn(b.z, b.w);
        lv = san_pack(*reinterpret_cast<const uint4*>(r));
    } else {
        lv = san_pack(__ldg(reinterpret_cast<const uint4*>(local_in) + tid));
    }
    st_relaxed_sys16(loc_s + tid, lv);

    uint4 got0 = ld_volatile16(my_s + tid);
    while (dirty_pack(got0)) { __nanosleep(64); got0 = ld_volatile16(my_s + tid); }

    uint4 s01;
    if constexpr (F32_IN) {
        P2pPack pb, pr; pb.u = got0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) pr.h[e] = __float2bfloat16(lf[e] + __bfloat162float(pb.h[e]));
        s01 = san_pack(pr.u);
    } else {
        s01 = add_bf16_u4_exact(lv, got0);
    }
    st_relaxed_sys16(crs_s + kBf2MaxPacks + tid, s01);

    uint4 got1 = ld_volatile16(my_s + kBf2MaxPacks + tid);
    while (dirty_pack(got1)) { __nanosleep(64); got1 = ld_volatile16(my_s + kBf2MaxPacks + tid); }

    // Exact BF16 sub_out in registers (0-ULP identical to unfused path)
    float sf[8];
    {
        P2pPack pa, pb; pa.u = s01; pb.u = got1;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            __nv_bfloat16 sb = __float2bfloat16(__bfloat162float(pa.h[e]) + __bfloat162float(pb.h[e]));
            sf[e] = __bfloat162float(sb);
        }
    }

    // 2. Register-Resident Exact FP32 mHC Post-Combine + Next Pre-RMSNorm
    __shared__ float s_wsq[20];
    __shared__ float s_h4sq[20];

    const float* cm = comb_mix + m * 16;
    const float* pm = post_mix + m * 4;
    const float np[4] = {
        next_pre_mix[m * 4 + 0], next_pre_mix[m * 4 + 1],
        next_pre_mix[m * 4 + 2], next_pre_mix[m * 4 + 3]
    };

    const float4 r0v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H) + d8);
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H) + d8);
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H) + d8);
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H) + d8);

    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    float rf0[8], rf1[8], rf2[8], rf3[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(r02[j]); rf0[2*j] = f0.x; rf0[2*j+1] = f0.y;
        float2 f1 = __bfloat1622float2(r12[j]); rf1[2*j] = f1.x; rf1[2*j+1] = f1.y;
        float2 f2 = __bfloat1622float2(r22[j]); rf2[2*j] = f2.x; rf2[2*j+1] = f2.y;
        float2 f3 = __bfloat1622float2(r32[j]); rf3[2*j] = f3.x; rf3[2*j+1] = f3.y;
    }

    float colx[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float h4_sq = 0.0f;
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

    __nv_bfloat162 res[4];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 rb = __floats2bfloat162_rn(colx[2*j], colx[2*j+1]);
        res[j] = rb;
        float2 rf = __bfloat1622float2(rb);
        sq = fmaf(rf.x, rf.x, sq);
        sq = fmaf(rf.y, rf.y, sq);
    }

    float wsum = p2p_warp_reduce_sum(sq);
    float wh4  = p2p_warp_reduce_sum(h4_sq);
    if ((d8 & 31) == 0) {
        int wid = d8 >> 5;
        s_wsq[wid] = wsum;
        s_h4sq[wid] = wh4;
    }
    __syncthreads();
    if (d8 == 0) {
        float tot = 0.0f, tot_h4 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 20; ++i) {
            tot += s_wsq[i];
            tot_h4 += s_h4sq[i];
        }
        s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        if (out_h4_sqrsum != nullptr) out_h4_sqrsum[m] = tot_h4;
    }
    __syncthreads();
    const float inv_rms = s_wsq[0];

    const float4 wv = __ldg(reinterpret_cast<const float4*>(next_norm_w) + d8);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(res[j]);
        float2 wf = __bfloat1622float2(w2[j]);
        o2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
    }
    reinterpret_cast<float4*>(out_x_norm + static_cast<size_t>(m) * H)[d8] = *reinterpret_cast<const float4*>(o2);

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) { __nanosleep(32); }
        ew[2 + stage] = static_cast<uint32_t>(packs);
        ew[5 + stage] = 0u;
        ew[1] = 0u;
        ew[0] = static_cast<uint32_t>((stage + 1) % 3);
    }
}

// Mode 1: 0-ULP Exact-BF16 6-Hop Unidirectional Fast-Ring (0->3->2->1->0, M = 13..192!)
//   Strictly 1-to-1 unidirectional traffic (1.5N bytes) -> eliminates dual-socket NBIO stall!
//   4 KiB contiguous tile bursts across up to 64 resident CTAs (<= 70 SMs -> zero deadlock!)
//   Owning rank computes final exact FP32->BF16 and broadcasts verbatim across AG hops -> 0-ULP rank parity!
template <bool F32_IN>
__global__ void __launch_bounds__(256, 2)
p2p_unidir_ring_bf16_exact_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    uint4* __restrict__ out,
    P2pEpoch* ep, int rank, int q_packs
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    volatile uint32_t* ew = ep->w;
    const int stage       = static_cast<int>(ew[0]);
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_packs = static_cast<int>(ew[2 + dirty_stage]);
    const int dirty_mode  = static_cast<int>(ew[5 + dirty_stage]);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&ep->w[1], 1u);

    const int rp  = (4 - rank) & 3; // Ring position: rank 0->0, 3->1, 2->2, 1->3
    const int nxt = (rank + 3) & 3; // Strictly unidirectional ring: 0->3->2->1->0
    const int q_s0  = rp;
    const int q_r0  = (rp - 1) & 3;
    const int q_r1  = (rp - 2) & 3;
    const int q_own = (rp + 1) & 3;

    uint4* my_base = reinterpret_cast<uint4*>(bufs.p[rank]);
    uint4* my_s  = my_base + stage * kBf2StagePacks;
    uint4* nxt_s = reinterpret_cast<uint4*>(bufs.p[nxt]) + stage * kBf2StagePacks;

    p2p_clean_dirty_stage(my_base, dirty_stage, dirty_packs, dirty_mode, tid, stride);

    const int num_tiles = (q_packs + 255) >> 8;
    for (int t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const int p = (t << 8) + threadIdx.x;
        if (p < q_packs) {
            // RS Hop 0 (slot 0): send local[rp], recv from prev -> q_r0
            uint4 lv0 = load_pack_in<F32_IN>(local_in, q_s0 * q_packs + p);
            st_relaxed_sys16(nxt_s + 0 * kRingMaxQ + p, lv0);
            uint4 rx0 = ld_volatile16(my_s + 0 * kRingMaxQ + p);
            while (dirty_pack(rx0)) { __nanosleep(64); rx0 = ld_volatile16(my_s + 0 * kRingMaxQ + p); }

            // RS Hop 1 (slot 1): add local[q_r0] + rx0 -> send, recv q_r1
            uint4 s1 = add_local_and_rx<F32_IN>(local_in, q_r0 * q_packs + p, rx0);
            st_relaxed_sys16(nxt_s + 1 * kRingMaxQ + p, s1);
            uint4 rx1 = ld_volatile16(my_s + 1 * kRingMaxQ + p);
            while (dirty_pack(rx1)) { __nanosleep(64); rx1 = ld_volatile16(my_s + 1 * kRingMaxQ + p); }

            // RS Hop 2 (slot 2): add local[q_r1] + rx1 -> send, recv q_own
            uint4 s2 = add_local_and_rx<F32_IN>(local_in, q_r1 * q_packs + p, rx1);
            st_relaxed_sys16(nxt_s + 2 * kRingMaxQ + p, s2);
            uint4 rx2 = ld_volatile16(my_s + 2 * kRingMaxQ + p);
            while (dirty_pack(rx2)) { __nanosleep(64); rx2 = ld_volatile16(my_s + 2 * kRingMaxQ + p); }

            // Final exact reduction for owning quarter q_own + AG Hop 0 (slot 3)
            uint4 final_own = add_local_and_rx<F32_IN>(local_in, q_own * q_packs + p, rx2);
            out[q_own * q_packs + p] = final_own;
            st_relaxed_sys16(nxt_s + 3 * kRingMaxQ + p, final_own);
            uint4 ag0 = ld_volatile16(my_s + 3 * kRingMaxQ + p);
            while (dirty_pack(ag0)) { __nanosleep(64); ag0 = ld_volatile16(my_s + 3 * kRingMaxQ + p); }

            // AG Hop 1 (slot 4): store q_s0 (= rp) & forward verbatim
            out[q_s0 * q_packs + p] = ag0;
            st_relaxed_sys16(nxt_s + 4 * kRingMaxQ + p, ag0);
            uint4 ag1 = ld_volatile16(my_s + 4 * kRingMaxQ + p);
            while (dirty_pack(ag1)) { __nanosleep(64); ag1 = ld_volatile16(my_s + 4 * kRingMaxQ + p); }

            // AG Hop 2 (slot 5): store q_r0 & forward verbatim, recv & store q_r1
            out[q_r0 * q_packs + p] = ag1;
            st_relaxed_sys16(nxt_s + 5 * kRingMaxQ + p, ag1);
            uint4 ag2 = ld_volatile16(my_s + 5 * kRingMaxQ + p);
            while (dirty_pack(ag2)) { __nanosleep(64); ag2 = ld_volatile16(my_s + 5 * kRingMaxQ + p); }
            out[q_r1 * q_packs + p] = ag2;
        }
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) { __nanosleep(32); }
        ew[2 + stage] = static_cast<uint32_t>(q_packs);
        ew[5 + stage] = 1u;
        ew[1] = 0u;
        ew[0] = static_cast<uint32_t>((stage + 1) % 3);
    }
}

// ============================================================================
// Mode 2A: Hierarchical NV8-First TwoShot Exact-BF16 AllReduce (unfused, M = 1..192)
//   NV8 pairs (0<->1, 2<->3, rank^1) @ 168 GB/s; Cross-RC NODE pairs (0<->2, 1<->3, rank^2) @ 23.5 GB/s
//   Hop 0 (NV8 RS, 0.5N):        rank sends peer's half to rank^1 [slot 0], computes pair_sum on own half
//   Hop 1 (Cross-RC NODE, 0.5N): 0<->2 (lower half) & 1<->3 (upper half) exchange pair_sum [slot 1] in parallel
//   Hop 2 (NV8 AG, 0.5N):        rank broadcasts exact BF16 total verbatim to rank^1 [slot 2]
//   0-ULP bit-identical across all 4 TP4 ranks! 3x less PCIe bytes vs Ring, 2x less vs Butterfly!
// ============================================================================
template <bool F32_IN>
__global__ void __launch_bounds__(256, 2)
p2p_nv8_twoshot_u4_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    uint4* __restrict__ out,
    P2pEpoch* ep, int rank, int half_packs
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    volatile uint32_t* ew = ep->w;
    const int stage       = static_cast<int>(ew[0]);
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_packs = static_cast<int>(ew[2 + dirty_stage]);
    const int dirty_mode  = static_cast<int>(ew[5 + dirty_stage]);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&ep->w[1], 1u);

    const int own_half = rank & 1;   // even ranks (0,2) own lower half; odd ranks (1,3) own upper half
    const int nv_peer  = rank ^ 1;   // NV8 NVLink pair (0<->1, 2<->3)
    const int rc_peer  = rank ^ 2;   // Cross-RC NODE pair (0<->2, 1<->3)
    const int own_off  = own_half ? half_packs : 0;
    const int peer_off = own_half ? 0 : half_packs;

    uint4* my_base = reinterpret_cast<uint4*>(bufs.p[rank]);
    uint4* my_s = my_base + stage * kBf2StagePacks;
    uint4* nv_s = reinterpret_cast<uint4*>(bufs.p[nv_peer]) + stage * kBf2StagePacks;
    uint4* rc_s = reinterpret_cast<uint4*>(bufs.p[rc_peer]) + stage * kBf2StagePacks;

    p2p_clean_dirty_stage(my_base, dirty_stage, dirty_packs, dirty_mode, tid, stride);

    const int num_tiles = (half_packs + 255) >> 8;
    for (int t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const int p = (t << 8) + threadIdx.x;
        if (p < half_packs) {
            // Hop 0 (NV8 RS, 0.5N @ 168 GB/s): push peer half -> rank^1 slot 0
            uint4 lv_peer = load_pack_in<F32_IN>(local_in, peer_off + p);
            st_relaxed_sys16(nv_s + 0 * kTwoShotMaxHalf + p, lv_peer);
            uint4 got_nv = ld_volatile16(my_s + 0 * kTwoShotMaxHalf + p);
            while (dirty_pack(got_nv)) { __nanosleep(64); got_nv = ld_volatile16(my_s + 0 * kTwoShotMaxHalf + p); }

            uint4 pair_sum = add_local_and_rx<F32_IN>(local_in, own_off + p, got_nv);

            // Hop 1 (Cross-RC NODE, ONLY 0.5N @ 23.5 GB/s): exchange pair_sum with rank^2 slot 1
            st_relaxed_sys16(rc_s + 1 * kTwoShotMaxHalf + p, pair_sum);
            uint4 got_rc = ld_volatile16(my_s + 1 * kTwoShotMaxHalf + p);
            while (dirty_pack(got_rc)) { __nanosleep(64); got_rc = ld_volatile16(my_s + 1 * kTwoShotMaxHalf + p); }

            // IEEE-754 float add is strictly commutative -> pair01 + pair23 == pair23 + pair01 bit-for-bit!
            uint4 total_own = add_bf16_u4_exact(pair_sum, got_rc);
            out[own_off + p] = total_own;

            // Hop 2 (NV8 AG, 0.5N @ 168 GB/s): broadcast exact total verbatim -> rank^1 slot 2
            st_relaxed_sys16(nv_s + 2 * kTwoShotMaxHalf + p, total_own);
            uint4 got_ag = ld_volatile16(my_s + 2 * kTwoShotMaxHalf + p);
            while (dirty_pack(got_ag)) { __nanosleep(64); got_ag = ld_volatile16(my_s + 2 * kTwoShotMaxHalf + p); }
            out[peer_off + p] = got_ag;
        }
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) { __nanosleep(32); }
        ew[2 + stage] = static_cast<uint32_t>(half_packs);
        ew[5 + stage] = 2u;
        ew[1] = 0u;
        ew[0] = static_cast<uint32_t>((stage + 1) % 3);
    }
}

// ============================================================================
// Mode 2B: Single-Launch Hierarchical NV8-First TwoShot + Fused mHC + Pre-RMSNorm!
//   Covers ALL M = 1..192 @ H=5120 (entire C=1..32 decode & speculative verify range!)
//   grid = min(M, max_ctas) with max_ctas <= min_sm - 12 (96 on 108-SM A800 -> 100% resident, zero deadlock!)
//   blockDim = 640 (20 warps: 10 warps own_half + 10 warps peer_half -> ZERO warp divergence!)
//   Eliminates 77 kernel launches + 77 d_sub_out HBM roundtrips/step across ALL C=1..32!
// ============================================================================
template <bool F32_IN>
__global__ void __launch_bounds__(640, 1)
p2p_nv8_twoshot_mhc_fused_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    P2pEpoch* ep, int rank,
    const __nv_bfloat16* __restrict__ res_h4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    float* __restrict__ out_h4_sqrsum,
    int M, float eps
) {
    constexpr int H = 5120;
    constexpr int h8 = 640;
    constexpr int h8_half = 320;
    const int d8 = threadIdx.x; // 0..639
    const int tid = blockIdx.x * h8 + d8;
    const int stride = gridDim.x * h8;
    const int half_packs = M * h8_half;

    volatile uint32_t* ew = ep->w;
    const int stage       = static_cast<int>(ew[0]);
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_packs = static_cast<int>(ew[2 + dirty_stage]);
    const int dirty_mode  = static_cast<int>(ew[5 + dirty_stage]);
    __syncthreads();
    if (d8 == 0) atomicAdd(&ep->w[1], 1u);

    const int own_half = rank & 1;
    const int nv_peer  = rank ^ 1;
    const int rc_peer  = rank ^ 2;
    const bool is_own  = ((d8 >= h8_half) ? 1 : 0) == own_half;
    const int local_d8 = (d8 >= h8_half) ? (d8 - h8_half) : d8;

    uint4* my_base = reinterpret_cast<uint4*>(bufs.p[rank]);
    uint4* my_s = my_base + stage * kBf2StagePacks;
    uint4* nv_s = reinterpret_cast<uint4*>(bufs.p[nv_peer]) + stage * kBf2StagePacks;
    uint4* rc_s = reinterpret_cast<uint4*>(bufs.p[rc_peer]) + stage * kBf2StagePacks;

    p2p_clean_dirty_stage(my_base, dirty_stage, dirty_packs, dirty_mode, tid, stride);

    __shared__ float s_wsq[20];
    __shared__ float s_h4sq[20];

    for (int m = blockIdx.x; m < M; m += gridDim.x) {
        const int pack_idx = m * h8 + d8;
        const int slot_idx = m * h8_half + local_d8;

        // 1. Hierarchical NV8-First TwoShot Exact-BF16 AllReduce (register-resident result!)
        uint4 final_u4;
        if (!is_own) {
            uint4 lv = load_pack_in<F32_IN>(local_in, pack_idx);
            st_relaxed_sys16(nv_s + 0 * kTwoShotMaxHalf + slot_idx, lv);
            uint4 got_ag = ld_volatile16(my_s + 2 * kTwoShotMaxHalf + slot_idx);
            while (dirty_pack(got_ag)) { __nanosleep(64); got_ag = ld_volatile16(my_s + 2 * kTwoShotMaxHalf + slot_idx); }
            final_u4 = got_ag;
        } else {
            float lf[8];
            uint4 lv;
            if constexpr (F32_IN) {
                const float4* f4 = reinterpret_cast<const float4*>(local_in);
                const float4 a = __ldg(f4 + (pack_idx << 1));
                const float4 b = __ldg(f4 + (pack_idx << 1) + 1);
                lf[0] = a.x; lf[1] = a.y; lf[2] = a.z; lf[3] = a.w;
                lf[4] = b.x; lf[5] = b.y; lf[6] = b.z; lf[7] = b.w;
            } else {
                lv = __ldg(reinterpret_cast<const uint4*>(local_in) + pack_idx);
            }
            uint4 got_nv = ld_volatile16(my_s + 0 * kTwoShotMaxHalf + slot_idx);
            while (dirty_pack(got_nv)) { __nanosleep(64); got_nv = ld_volatile16(my_s + 0 * kTwoShotMaxHalf + slot_idx); }
            uint4 pair_sum;
            if constexpr (F32_IN) {
                P2pPack pb, pr; pb.u = got_nv;
                #pragma unroll
                for (int e = 0; e < 8; ++e) pr.h[e] = __float2bfloat16(lf[e] + __bfloat162float(pb.h[e]));
                pair_sum = san_pack(pr.u);
            } else {
                pair_sum = add_bf16_u4_exact(lv, got_nv);
            }
            st_relaxed_sys16(rc_s + 1 * kTwoShotMaxHalf + slot_idx, pair_sum);
            uint4 got_rc = ld_volatile16(my_s + 1 * kTwoShotMaxHalf + slot_idx);
            while (dirty_pack(got_rc)) { __nanosleep(64); got_rc = ld_volatile16(my_s + 1 * kTwoShotMaxHalf + slot_idx); }
            uint4 total_own = add_bf16_u4_exact(pair_sum, got_rc);
            st_relaxed_sys16(nv_s + 2 * kTwoShotMaxHalf + slot_idx, total_own);
            final_u4 = total_own;
        }

        float sf[8];
        {
            P2pPack pf; pf.u = final_u4;
            #pragma unroll
            for (int e = 0; e < 8; ++e) sf[e] = __bfloat162float(pf.h[e]);
        }

        // 2. Register-Resident Exact FP32 mHC Post-Combine + Next Pre-RMSNorm
        const float* cm = comb_mix + m * 16;
        const float* pm = post_mix + m * 4;
        const float np[4] = {
            next_pre_mix[m * 4 + 0], next_pre_mix[m * 4 + 1],
            next_pre_mix[m * 4 + 2], next_pre_mix[m * 4 + 3]
        };

        const float4 r0v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H) + d8);
        const float4 r1v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H) + d8);
        const float4 r2v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H) + d8);
        const float4 r3v = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H) + d8);

        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

        float rf0[8], rf1[8], rf2[8], rf3[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(r02[j]); rf0[2*j] = f0.x; rf0[2*j+1] = f0.y;
            float2 f1 = __bfloat1622float2(r12[j]); rf1[2*j] = f1.x; rf1[2*j+1] = f1.y;
            float2 f2 = __bfloat1622float2(r22[j]); rf2[2*j] = f2.x; rf2[2*j+1] = f2.y;
            float2 f3 = __bfloat1622float2(r32[j]); rf3[2*j] = f3.x; rf3[2*j+1] = f3.y;
        }

        float colx[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float h4_sq = 0.0f;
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

        __nv_bfloat162 res[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 rb = __floats2bfloat162_rn(colx[2*j], colx[2*j+1]);
            res[j] = rb;
            float2 rf = __bfloat1622float2(rb);
            sq = fmaf(rf.x, rf.x, sq);
            sq = fmaf(rf.y, rf.y, sq);
        }

        float wsum = p2p_warp_reduce_sum(sq);
        float wh4  = p2p_warp_reduce_sum(h4_sq);
        if ((d8 & 31) == 0) {
            int wid = d8 >> 5;
            s_wsq[wid] = wsum;
            s_h4sq[wid] = wh4;
        }
        __syncthreads();
        if (d8 == 0) {
            float tot = 0.0f, tot_h4 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 20; ++i) {
                tot += s_wsq[i];
                tot_h4 += s_h4sq[i];
            }
            s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
            if (out_h4_sqrsum != nullptr) out_h4_sqrsum[m] = tot_h4;
        }
        __syncthreads();
        const float inv_rms = s_wsq[0];

        const float4 wv = __ldg(reinterpret_cast<const float4*>(next_norm_w) + d8);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(res[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        reinterpret_cast<float4*>(out_x_norm + static_cast<size_t>(m) * H)[d8] = *reinterpret_cast<const float4*>(o2);

        if (m + gridDim.x < M) __syncthreads();
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) { __nanosleep(32); }
        ew[2 + stage] = static_cast<uint32_t>(half_packs);
        ew[5 + stage] = 2u;
        ew[1] = 0u;
        ew[0] = static_cast<uint32_t>((stage + 1) % 3);
    }
}

static int p2p_twoshot_max_ctas() {
    static const int max_ctas = []() -> int {
        int min_sm = 108;
        bool ok = true;
        for (int d = 0; d < 4; ++d) {
            int sm = 0;
            if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, d) != cudaSuccess || sm <= 0) {
                ok = false;
                break;
            }
            if (sm < min_sm) min_sm = sm;
        }
        if (!ok) {
            (void)cudaGetLastError();
            return 64;
        }
        int cap = min_sm - 12;
        if (cap < 32) cap = 32;
        if (cap > 96) cap = 96;
        return cap;
    }();
    return max_ctas;
}

static int p2p_nv8_twoshot_enabled() {
    static const int enabled = []() -> int {
        const char* env = getenv("MONAIZI_P2P_NV8_TWOSHOT");
        int nat01 = 0, nat23 = 0;
        bool has_nat =
            (cudaDeviceGetP2PAttribute(&nat01, cudaDevP2PAttrNativeAtomicSupported, 0, 1) == cudaSuccess) &&
            (cudaDeviceGetP2PAttribute(&nat23, cudaDevP2PAttrNativeAtomicSupported, 2, 3) == cudaSuccess);
        int p01 = -1, p23 = -1, p02 = -1, p13 = -1;
        bool has_ranks =
            (cudaDeviceGetP2PAttribute(&p01, cudaDevP2PAttrPerformanceRank, 0, 1) == cudaSuccess) &&
            (cudaDeviceGetP2PAttribute(&p23, cudaDevP2PAttrPerformanceRank, 2, 3) == cudaSuccess) &&
            (cudaDeviceGetP2PAttribute(&p02, cudaDevP2PAttrPerformanceRank, 0, 2) == cudaSuccess) &&
            (cudaDeviceGetP2PAttribute(&p13, cudaDevP2PAttrPerformanceRank, 1, 3) == cudaSuccess);
        if (!has_nat || !has_ranks) {
            (void)cudaGetLastError();
        }
        // Auto-enable ONLY on true NVLink-paired topologies (0<->1, 2<->3 faster than 0<->2, 1<->3
        // with native NVLink atomics). Pure PCIe systems (e.g. 4x CMP 170HX) auto-default to OFF (0).
        int en = (has_nat && has_ranks && nat01 > 0 && nat23 > 0 && p01 < p02 && p23 < p13) ? 1 : 0;
        if (env && env[0]) {
            en = (atoi(env) != 0) ? 1 : 0;
        }
        fprintf(stderr,
            "[MoNaiZi P2P] NV8-First TwoShot AllReduce: %s (env=%s, nativeAtomic 0-1=%d 2-3=%d, perfRank 0-1=%d 2-3=%d vs 0-2=%d 1-3=%d, max_ctas=%d)\n",
            en ? "ON" : "OFF",
            (env && env[0]) ? env : "auto",
            nat01, nat23, p01, p23, p02, p13,
            p2p_twoshot_max_ctas());
        return en;
    }();
    return enabled;
}

static int p2p_ring_min_m() {
    static const int cached = []() -> int {
        const char* env = getenv("MONAIZI_P2P_RING_MIN_M");
        int v = (env && env[0]) ? atoi(env) : 13;
        return (v < 1) ? 1 : v;
    }();
    return cached;
}


// ============================================================================
// 3d. Zero-SMEM Vectorized Block-32 INT8 Copy-Engine DMA Kernels
//     0 B SMEM, 0 __ballot_sync, 100% coalesced uint2/uint4 vector ops!
//     Silicon-proven 2.4x faster SM time (-33 ms/31K contention off FlashAttn/W1W3)
//     4x higher numerical precision ([-127, 127] vs [-31, 31]) & 2.31ms 4-GPU Ring!
// ============================================================================
__device__ __forceinline__ uint2 v25_pack8_f32_to_i8(const float v[8], float inv_sc) {
    const uint32_t q0 = (static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[0] * inv_sc))))) & 0xFFu)
                      | ((static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[1] * inv_sc))))) & 0xFFu) << 8)
                      | ((static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[2] * inv_sc))))) & 0xFFu) << 16)
                      | ((static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[3] * inv_sc))))) & 0xFFu) << 24);
    const uint32_t q1 = (static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[4] * inv_sc))))) & 0xFFu)
                      | ((static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[5] * inv_sc))))) & 0xFFu) << 8)
                      | ((static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[6] * inv_sc))))) & 0xFFu) << 16)
                      | ((static_cast<uint32_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[7] * inv_sc))))) & 0xFFu) << 24);
    return make_uint2(q0, q1);
}

template <bool F32_IN>
__global__ void __launch_bounds__(256)
p2p_pack_i8_blk32_v25_kernel(const void* __restrict__ src, uint8_t* __restrict__ dst, int num_elems) {
    const int n8 = num_elems >> 3;
    const int n_blk32 = num_elems >> 5;
    uint2* dst_q = reinterpret_cast<uint2*>(dst);
    __nv_bfloat16* dst_sc = reinterpret_cast<__nv_bfloat16*>(dst + static_cast<size_t>(n_blk32) * 32);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;

    for (int i = tid; i < n8; i += stride) {
        float v[8];
        if constexpr (F32_IN) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(i) * 2);
            const float4 b = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(i) * 2 + 1);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(b2[j]);
                v[2 * j] = f.x; v[2 * j + 1] = f.y;
            }
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
        dst_q[i] = v25_pack8_f32_to_i8(v, __frcp_rn(sc));
        if ((lane & 3) == 0) dst_sc[i >> 2] = __float2bfloat16(sc);
    }
}

template <bool F32_IN>
__global__ void __launch_bounds__(256)
p2p_add_pack_i8_blk32_v25_kernel(
    const void* __restrict__ loc,
    const uint8_t* __restrict__ peer,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ nxt,
    int num_elems
) {
    const int n8 = num_elems >> 3;
    const int n_blk32 = num_elems >> 5;
    const uint2* pq_p = reinterpret_cast<const uint2*>(peer);
    const uint16_t* psc_p = reinterpret_cast<const uint16_t*>(peer + static_cast<size_t>(n_blk32) * 32);
    uint2* nq_p = reinterpret_cast<uint2*>(nxt);
    __nv_bfloat16* nsc_p = reinterpret_cast<__nv_bfloat16*>(nxt + static_cast<size_t>(n_blk32) * 32);
    uint4* out_u4 = reinterpret_cast<uint4*>(out);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;

    for (int i = tid; i < n8; i += stride) {
        const uint2 pq = ld_cg8(pq_p + i);
        float psc = 0.0f;
        if ((lane & 3) == 0) {
            const uint16_t sb = ld_cg_u16(psc_p + (i >> 2));
            psc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
        }
        psc = __shfl_sync(0xFFFFFFFFu, psc, lane & ~3);

        float v[8];
        if constexpr (F32_IN) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(loc) + static_cast<size_t>(i) * 2);
            const float4 b = __ldg(reinterpret_cast<const float4*>(loc) + static_cast<size_t>(i) * 2 + 1);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(loc) + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(b2[j]);
                v[2 * j] = f.x; v[2 * j + 1] = f.y;
            }
        }
        v[0] = fmaf(static_cast<float>(static_cast<int8_t>(pq.x)),         psc, v[0]);
        v[1] = fmaf(static_cast<float>(static_cast<int8_t>(pq.x >> 8)),    psc, v[1]);
        v[2] = fmaf(static_cast<float>(static_cast<int8_t>(pq.x >> 16)),   psc, v[2]);
        v[3] = fmaf(static_cast<float>(static_cast<int8_t>(pq.x >> 24)),   psc, v[3]);
        v[4] = fmaf(static_cast<float>(static_cast<int8_t>(pq.y)),         psc, v[4]);
        v[5] = fmaf(static_cast<float>(static_cast<int8_t>(pq.y >> 8)),    psc, v[5]);
        v[6] = fmaf(static_cast<float>(static_cast<int8_t>(pq.y >> 16)),   psc, v[6]);
        v[7] = fmaf(static_cast<float>(static_cast<int8_t>(pq.y >> 24)),   psc, v[7]);

        if (nxt != nullptr) {
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
            const uint2 packed = v25_pack8_f32_to_i8(v, __frcp_rn(sc));
            nq_p[i] = packed;
            const __nv_bfloat16 sc_bf = __float2bfloat16(sc);
            if ((lane & 3) == 0) nsc_p[i >> 2] = sc_bf;
            // Write bit-identical dequantized representation on owning rank so ALL 4 TP4 GPUs stay 0-ULP identical!
            const float sc_q = __bfloat162float(sc_bf);
            __nv_bfloat162 o2[4];
            o2[0] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(packed.x)) * sc_q,       static_cast<float>(static_cast<int8_t>(packed.x >> 8)) * sc_q);
            o2[1] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(packed.x >> 16)) * sc_q, static_cast<float>(static_cast<int8_t>(packed.x >> 24)) * sc_q);
            o2[2] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(packed.y)) * sc_q,       static_cast<float>(static_cast<int8_t>(packed.y >> 8)) * sc_q);
            o2[3] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(packed.y >> 16)) * sc_q, static_cast<float>(static_cast<int8_t>(packed.y >> 24)) * sc_q);
            out_u4[i] = *reinterpret_cast<const uint4*>(o2);
        } else {
            __nv_bfloat162 o2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            out_u4[i] = *reinterpret_cast<const uint4*>(o2);
        }
    }
}

__global__ void __launch_bounds__(256)
p2p_unpack1_i8_blk32_v25_kernel(const uint8_t* __restrict__ pk, __nv_bfloat16* __restrict__ dst, int num_elems) {
    const int n8 = num_elems >> 3;
    const int n_blk32 = num_elems >> 5;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;
    const uint2* pq_p = reinterpret_cast<const uint2*>(pk);
    const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(pk + static_cast<size_t>(n_blk32) * 32);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < n8; i += stride) {
        const uint2 pq = ld_cg8(pq_p + i);
        float sc = 0.0f;
        if ((lane & 3) == 0) {
            const uint16_t sb = ld_cg_u16(sc_p + (i >> 2));
            sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
        }
        sc = __shfl_sync(0xFFFFFFFFu, sc, lane & ~3);
        __nv_bfloat162 o2[4];
        o2[0] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.x)) * sc,       static_cast<float>(static_cast<int8_t>(pq.x >> 8)) * sc);
        o2[1] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.x >> 16)) * sc, static_cast<float>(static_cast<int8_t>(pq.x >> 24)) * sc);
        o2[2] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.y)) * sc,       static_cast<float>(static_cast<int8_t>(pq.y >> 8)) * sc);
        o2[3] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.y >> 16)) * sc, static_cast<float>(static_cast<int8_t>(pq.y >> 24)) * sc);
        dst_u4[i] = *reinterpret_cast<const uint4*>(o2);
    }
}

__global__ void __launch_bounds__(256)
p2p_unpack3_i8_blk32_v25_kernel(
    const uint8_t* __restrict__ p0, __nv_bfloat16* __restrict__ o0,
    const uint8_t* __restrict__ p1, __nv_bfloat16* __restrict__ o1,
    const uint8_t* __restrict__ p2, __nv_bfloat16* __restrict__ o2,
    int num_elems
) {
    const int n8 = num_elems >> 3;
    const int n_blk32 = num_elems >> 5;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;
    auto dec_one = [&](const uint8_t* pk, __nv_bfloat16* dst, int i) {
        const uint2 pq = ld_cg8(reinterpret_cast<const uint2*>(pk) + i);
        float sc = 0.0f;
        if ((lane & 3) == 0) {
            const uint16_t sb = ld_cg_u16(reinterpret_cast<const uint16_t*>(pk + static_cast<size_t>(n_blk32) * 32) + (i >> 2));
            sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
        }
        sc = __shfl_sync(0xFFFFFFFFu, sc, lane & ~3);
        __nv_bfloat162 ov[4];
        ov[0] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.x)) * sc,       static_cast<float>(static_cast<int8_t>(pq.x >> 8)) * sc);
        ov[1] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.x >> 16)) * sc, static_cast<float>(static_cast<int8_t>(pq.x >> 24)) * sc);
        ov[2] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.y)) * sc,       static_cast<float>(static_cast<int8_t>(pq.y >> 8)) * sc);
        ov[3] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(pq.y >> 16)) * sc, static_cast<float>(static_cast<int8_t>(pq.y >> 24)) * sc);
        reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(ov);
    };
    for (int i = tid; i < n8; i += stride) {
        dec_one(p0, o0, i);
        dec_one(p1, o1, i);
        dec_one(p2, o2, i);
    }
}

__global__ void p2p_sig_3bufs_free_kernel(
    uint32_t* ack0, uint32_t* ack1, uint32_t* ack2, const uint32_t* d_seq
) {
    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq;
        const uint32_t val = (seq - 1u) * 3u + 3u;
        __threadfence_system();
        st_release_sys_u32(ack0, val);
        st_release_sys_u32(ack1, val);
        st_release_sys_u32(ack2, val);
    }
}

// ============================================================================
// 3. Regime 3 (M > 192 Prefill): Block-32 INT8 Copy-Engine DMA Unidir 4-GPU Ring
// ============================================================================
__global__ void p2p_flag_signal_wait_kernel(
    uint32_t* my_f, uint32_t* peer_f, uint32_t* d_seq, int inc_seq,
    uint32_t* prev_ack = nullptr, uint32_t ack_off = 0
) {
    if (threadIdx.x == 0) {
        uint32_t seq = *d_seq;
        if (inc_seq) { seq += 1u; *d_seq = seq; }
        __threadfence_system();
        st_release_sys_u32(peer_f, seq);
        if (prev_ack != nullptr) {
            st_release_sys_u32(prev_ack, (seq - 1u) * 3u + ack_off);
        }
        while (ld_acquire_sys_u32(my_f) < seq) { __nanosleep(64); }
    }
}

__global__ void p2p_wait_buf_free_kernel(const uint32_t* my_ack, uint32_t* d_seq, int inc_seq, uint32_t req_off) {
    if (threadIdx.x == 0) {
        uint32_t seq = *d_seq;
        if (inc_seq) { seq += 1u; *d_seq = seq; }
        const uint32_t req = (seq - 1u) * 3u + req_off;
        if (req > 0u) {
            while (ld_acquire_sys_u32(my_ack) < req) { __nanosleep(64); }
        }
    }
}

__global__ void p2p_sig_buf_free_kernel(uint32_t* prev_ack, const uint32_t* d_seq, uint32_t ack_off) {
    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq;
        __threadfence_system();
        st_release_sys_u32(prev_ack, (seq - 1u) * 3u + ack_off);
    }
}


// ============================================================================
// 4. On-Device 4-GPU Butterfly Argmax Reduction
// ============================================================================
struct alignas(8) ValIdPairDev { float val; int32_t id; };

AFD ValIdPairDev best_pair(ValIdPairDev a, ValIdPairDev b) {
    return (b.val > a.val || (b.val == a.val && b.id < a.id)) ? b : a;
}

__global__ void p2p_argmax_4rank_kernel(
    const ValIdPairDev* __restrict__ local_pairs,
    void* my_s1_0, void* my_s1_1, void* p1_s1_0, void* p1_s1_1,
    void* my_s2_0, void* my_s2_1, void* p2_s2_0, void* p2_s2_1,
    uint32_t* my_f1, uint32_t* p1_f1,
    uint32_t* my_f2, uint32_t* p2_f2,
    uint32_t* d_seq,
    int32_t* __restrict__ out_ids,
    int M
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t sq = *d_seq + 1u;
        *d_seq = sq;
        s_seq = sq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int b = seq & 1u;

    ValIdPairDev* p1_dst = reinterpret_cast<ValIdPairDev*>(b ? p1_s1_1 : p1_s1_0);
    const ValIdPairDev* m1 = reinterpret_cast<const ValIdPairDev*>(b ? my_s1_1 : my_s1_0);
    ValIdPairDev* p2_dst = reinterpret_cast<ValIdPairDev*>(b ? p2_s2_1 : p2_s2_0);
    const ValIdPairDev* m2 = reinterpret_cast<const ValIdPairDev*>(b ? my_s2_1 : my_s2_0);

    ValIdPairDev mine;
    if (tid < M) { mine = local_pairs[tid]; p1_dst[tid] = mine; }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(p1_f1, seq);
        while (ld_acquire_sys_u32(my_f1) < seq) {}
    }
    __syncthreads();

    if (tid < M) {
        uint2 raw1 = ld_cg8(m1 + tid);
        ValIdPairDev p1v; memcpy(&p1v, &raw1, sizeof(ValIdPairDev));
        mine = best_pair(mine, p1v); p2_dst[tid] = mine;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(p2_f2, seq);
        while (ld_acquire_sys_u32(my_f2) < seq) {}
    }
    __syncthreads();

    if (tid < M) {
        uint2 raw2 = ld_cg8(m2 + tid);
        ValIdPairDev p2v; memcpy(&p2v, &raw2, sizeof(ValIdPairDev));
        mine = best_pair(mine, p2v); out_ids[tid] = mine.id;
    }
}

template <bool F32_IN>
static int p2p_allreduce_v5_dispatch(
    int rank,
    const void* local_in,
    void** s1_bufs_0, void** s1_bufs_1,   // DMA Ring rx buffers (M > 192)
    void** s3_bufs_0,                     // Flags-in-Data 3-stage buffer (M = 1..192)
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,              // [32..39]: DMA seq; [80..95]: ep_rz
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
) {
    if (num_elems <= 0) return 0;

    // Regime 0 (M = 1..192 @ H=5120, <= 983,040 elems): 0-ULP Exact-BF16 on 11.25 MiB s3_bufs_0!
    //   NV8-TwoShot (default ON): 0.5N NV8 RS -> 0.5N Cross-RC NODE -> 0.5N NV8 AG (3x less PCIe vs Ring!)
    //   Fallback (MONAIZI_P2P_NV8_TWOSHOT=0): M < ring_min_m Butterfly; M >= ring_min_m 6-hop Ring.
    if (num_elems <= 983040 && (num_elems % 32 == 0)) {
        const int packs = num_elems >> 3;
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        if (p2p_nv8_twoshot_enabled()) {
            const int half_packs = packs >> 1;
            const int num_tiles = (half_packs + 255) >> 8;
            const int blks = max(1, min(64, num_tiles));
            p2p_nv8_twoshot_u4_kernel<F32_IN><<<blks, 256, 0, stream>>>(
                p4, local_in, reinterpret_cast<uint4*>(out_bf16), ep, rank, half_packs
            );
            return (int)cudaGetLastError();
        }
        const int ring_min_elems = p2p_ring_min_m() * 5120;
        if (num_elems >= ring_min_elems) {
            const int q_packs = packs >> 2;
            const int num_tiles = (q_packs + 255) >> 8;
            const int blks = max(1, min(64, num_tiles));
            p2p_unidir_ring_bf16_exact_kernel<F32_IN><<<blks, 256, 0, stream>>>(
                p4, local_in, reinterpret_cast<uint4*>(out_bf16), ep, rank, q_packs
            );
        } else {
            const int blks = max(1, min(64, (packs + 255) / 256));
            p2p_bf2_burst_u4_kernel<F32_IN><<<blks, 256, 0, stream>>>(
                p4, local_in, reinterpret_cast<uint4*>(out_bf16), ep, rank, packs
            );
        }
        return (int)cudaGetLastError();
    }

    // Regime 1 (M > 192 Prefill): Fast-Ring 0->3->2->1->0 Zero-SMEM Vectorized Block-32 INT8 Copy-Engine DMA
    // With per-buffer release-ack flags f1[prev][38 + b] -> 100% race-free under arbitrary TBO SM skew.
    const int rp   = (4 - rank) & 3;
    const int nxt  = (rank + 3) & 3;
    const int prev = (rank + 1) & 3;
    const int q_elems = num_elems >> 2;
    if ((q_elems & 31) != 0 || local_in == out_bf16) return (int)cudaErrorInvalidValue;
    const int n_blks = q_elems >> 5;
    const size_t q_packed_bytes = static_cast<size_t>(n_blks) * 34ULL;
    if (q_packed_bytes > 36ULL * 1024ULL * 1024ULL) return (int)cudaErrorInvalidValue;
    const size_t elem_bytes = F32_IN ? 4 : 2;

    const uint8_t* in_bytes = reinterpret_cast<const uint8_t*>(local_in);
    __nv_bfloat16* out_p = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    uint8_t* local_pack = reinterpret_cast<uint8_t*>(out_p + static_cast<size_t>(rp) * q_elems);

    // Cap high-priority P2P stream grid to 64 CTAs (~1.8+ TB/s HBM2e saturation on 6.7 MiB)
    // so p2p_stream does NOT preempt all 108-128 SMs of Tensor Core compute on main stream!
    const int grid = min(((q_elems >> 3) + 255) / 256, 64);
    uint32_t* d_dma_seq = d_seq_counter + 32;

    for (int hop = 0; hop < 3; ++hop) {
        const int b = hop & 1u;
        const int send_q = (rp - hop) & 3;
        const int recv_q = (rp - hop - 1) & 3;
        void* d_rx = b ? s1_bufs_1[nxt]  : s1_bufs_0[nxt];
        void* m_rx = b ? s1_bufs_1[rank] : s1_bufs_0[rank];
        if (hop == 0) {
            p2p_pack_i8_blk32_v25_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                in_bytes + static_cast<size_t>(send_q) * q_elems * elem_bytes, local_pack, q_elems
            );
        }
        // Wait until `nxt` finished reading s1_bufs[b][nxt] before overwriting it via DMA.
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 38 + b, d_dma_seq, (hop == 0) ? 1 : 0, static_cast<uint32_t>(hop >> 1)
        );
        cudaError_t err = cudaMemcpyPeerAsync(d_rx, nxt, local_pack, rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 32 + hop, f1_ptrs[nxt] + 32 + hop, d_dma_seq, 0
        );
        p2p_add_pack_i8_blk32_v25_kernel<F32_IN><<<grid, 256, 0, stream>>>(
            in_bytes + static_cast<size_t>(recv_q) * q_elems * elem_bytes,
            reinterpret_cast<const uint8_t*>(m_rx),
            out_p + static_cast<size_t>(recv_q) * q_elems,
            local_pack, q_elems
        );
        // Signal `prev` that s1_bufs[b][rank] is now completely read and free for reuse.
        p2p_sig_buf_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[prev] + 38 + b, d_dma_seq, static_cast<uint32_t>((hop >> 1) + 1)
        );
    }

    // Back-to-back 3-hop AG when 2 * q_packed_bytes fits inside the lower 15 MiB region of 36 MiB s1_bufs_1
    const size_t ag2_off = (q_packed_bytes + 255ULL) & ~255ULL;
    if (ag2_off + q_packed_bytes <= 15ULL * 1024ULL * 1024ULL) {
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 39, d_dma_seq, 0, 1u);
        cudaError_t err = cudaMemcpyPeerAsync(s1_bufs_1[nxt], nxt, local_pack, rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 35, f1_ptrs[nxt] + 35, d_dma_seq, 0);

        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 38, d_dma_seq, 0, 2u);
        err = cudaMemcpyPeerAsync(s1_bufs_0[nxt], nxt, s1_bufs_1[rank], rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 36, f1_ptrs[nxt] + 36, d_dma_seq, 0);

        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 45, d_dma_seq, 0, 0u);
        uint8_t* d_ag2 = static_cast<uint8_t*>(s1_bufs_1[nxt]) + ag2_off;
        uint8_t* m_ag2 = static_cast<uint8_t*>(s1_bufs_1[rank]) + ag2_off;
        err = cudaMemcpyPeerAsync(d_ag2, nxt, s1_bufs_0[rank], rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 37, f1_ptrs[nxt] + 37, d_dma_seq, 0);

        p2p_unpack3_i8_blk32_v25_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(s1_bufs_1[rank]), out_p + static_cast<size_t>((rp - 0) & 3) * q_elems,
            reinterpret_cast<const uint8_t*>(s1_bufs_0[rank]), out_p + static_cast<size_t>((rp - 1) & 3) * q_elems,
            m_ag2,                                             out_p + static_cast<size_t>((rp - 2) & 3) * q_elems,
            q_elems
        );
        p2p_sig_3bufs_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[prev] + 38, f1_ptrs[prev] + 39, f1_ptrs[prev] + 45, d_dma_seq
        );
        return (int)cudaGetLastError();
    }

    for (int hop = 0; hop < 3; ++hop) {
        const int h = 3 + hop;
        const int b = h & 1u;
        const int recv_q = (rp - hop) & 3;
        void* d_rx = b ? s1_bufs_1[nxt]  : s1_bufs_0[nxt];
        void* m_rx = b ? s1_bufs_1[rank] : s1_bufs_0[rank];
        const void* src_p = (hop == 0)
            ? static_cast<const void*>(local_pack)
            : static_cast<const void*>((b ^ 1) ? s1_bufs_1[rank] : s1_bufs_0[rank]);
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 38 + b, d_dma_seq, 0, static_cast<uint32_t>(h >> 1)
        );
        cudaError_t err = cudaMemcpyPeerAsync(d_rx, nxt, src_p, rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        uint32_t* fused_ack = (hop > 0) ? (f1_ptrs[prev] + 38 + (b ^ 1)) : nullptr;
        uint32_t fused_off = (hop == 1) ? 2u : 3u;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 35 + hop, f1_ptrs[nxt] + 35 + hop, d_dma_seq, 0, fused_ack, fused_off
        );
        p2p_unpack1_i8_blk32_v25_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(m_rx), out_p + static_cast<size_t>(recv_q) * q_elems, q_elems
        );
        if (hop == 2) {
            p2p_sig_3bufs_free_kernel<<<1, 1, 0, stream>>>(
                f1_ptrs[prev] + 38, f1_ptrs[prev] + 39, f1_ptrs[prev] + 45, d_dma_seq
            );
        }
    }
    return (int)cudaGetLastError();
}

#undef AFD

extern "C" {


int mz_init_p2p(int num_gpus) {
    for (int i = 0; i < num_gpus; ++i) {
        cudaError_t err = cudaSetDevice(i);
        if (err != cudaSuccess) return (int)err;
        for (int j = 0; j < num_gpus; ++j) {
            if (i == j) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, i, j);
            if (!can) return -1;
            err = cudaDeviceEnablePeerAccess(j, 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) return (int)err;
            cudaGetLastError();
        }
    }
    return 0;
}


int mz_p2p_allreduce_v3_bf16(
    int rank,
    const void* local_in_bf16,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    void** s3_bufs_0, void** s3_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs, uint32_t** f3_ptrs,
    uint32_t* d_seq_counter,
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
) {
    (void)s2_bufs_0; (void)s2_bufs_1; (void)s3_bufs_1; (void)f2_ptrs; (void)f3_ptrs;
    return p2p_allreduce_v5_dispatch<false>(
        rank, local_in_bf16, s1_bufs_0, s1_bufs_1, s3_bufs_0,
        f1_ptrs, d_seq_counter, out_bf16, num_elems, stream
    );
}

int mz_p2p_allreduce_v3_f32in_bf16(
    int rank,
    const float* local_in_f32,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    void** s3_bufs_0, void** s3_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs, uint32_t** f3_ptrs,
    uint32_t* d_seq_counter,
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
) {
    (void)s2_bufs_0; (void)s2_bufs_1; (void)s3_bufs_1; (void)f2_ptrs; (void)f3_ptrs;
    return p2p_allreduce_v5_dispatch<true>(
        rank, local_in_f32, s1_bufs_0, s1_bufs_1, s3_bufs_0,
        f1_ptrs, d_seq_counter, out_bf16, num_elems, stream
    );
}

int mz_p2p_allreduce_mhc_post_pre_bf16(
    int rank,
    const void* local_in_bf16,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    void** s3_bufs_0, void** s3_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs, uint32_t** f3_ptrs,
    uint32_t* d_seq_counter,
    void* scratch_sub_out_bf16,
    const void* residual_h4,
    const float* post_mix, const float* comb_mix,
    const float* next_pre_mix, const void* next_norm_w_bf16,
    void* out_h4, void* out_x_norm, float* out_h4_sqrsum_opt,
    int M, int H, float eps, int f32_in, cudaStream_t stream
) {
    if (M <= 0) return 0;
    // Hierarchical NV8-First TwoShot + Fused mHC Post-Combine + Next Pre-RMSNorm for ALL M=1..192 @ H=5120!
    // (0.5N Cross-RC NODE PCIe, -77 launches & -77 d_sub_out HBM roundtrips across entire C=1..32 range!)
    if (M <= 192 && H == 5120 && p2p_nv8_twoshot_enabled()) {
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        const int grid = min(M, p2p_twoshot_max_ctas());
        if (f32_in) {
            p2p_nv8_twoshot_mhc_fused_kernel<true><<<grid, 640, 0, stream>>>(
                p4, local_in_bf16, ep, rank,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, M, eps
            );
        } else {
            p2p_nv8_twoshot_mhc_fused_kernel<false><<<grid, 640, 0, stream>>>(
                p4, local_in_bf16, ep, rank,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, M, eps
            );
        }
        return (int)cudaGetLastError();
    }
    // Fallback (MONAIZI_P2P_NV8_TWOSHOT=0): Small-M (M < ring_min_m && M <= 64) 2-Hop Butterfly + Fused mHC
    if (M < p2p_ring_min_m() && M <= 64 && H == 5120) {
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        if (f32_in) {
            p2p_bf2_burst_mhc_fused_kernel<true><<<M, 640, 0, stream>>>(
                p4, local_in_bf16, ep, rank,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, M, eps
            );
        } else {
            p2p_bf2_burst_mhc_fused_kernel<false><<<M, 640, 0, stream>>>(
                p4, local_in_bf16, ep, rank,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, M, eps
            );
        }
        return (int)cudaGetLastError();
    }
    // M >= ring_min_m (M=13..192 -> 0-ULP Exact-BF16 Unidirectional Fast-Ring; M>192 -> DMA Ring)
    // followed by exact FP32 mHC post-combine + pre-RMSNorm!
    (void)s2_bufs_0; (void)s2_bufs_1; (void)s3_bufs_1; (void)f2_ptrs; (void)f3_ptrs;
    int rc = f32_in
        ? p2p_allreduce_v5_dispatch<true>(
            rank, local_in_bf16, s1_bufs_0, s1_bufs_1, s3_bufs_0,
            f1_ptrs, d_seq_counter, scratch_sub_out_bf16, M * H, stream)
        : p2p_allreduce_v5_dispatch<false>(
            rank, local_in_bf16, s1_bufs_0, s1_bufs_1, s3_bufs_0,
            f1_ptrs, d_seq_counter, scratch_sub_out_bf16, M * H, stream);
    if (rc != 0) return rc;
    return mz_mhc_post_combine_pre_rmsnorm_bf16(
        residual_h4, scratch_sub_out_bf16, post_mix, comb_mix,
        next_pre_mix, next_norm_w_bf16, out_h4, out_x_norm, out_h4_sqrsum_opt,
        M, H, eps, stream
    );
}

int mz_p2p_argmax_4rank(
    int rank,
    const void* local_pairs_8b,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs,
    uint32_t* d_seq_counter,
    int32_t* out_ids,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M > 256) return static_cast<int>(cudaErrorInvalidValue);
    // Stage 1 uses the 23.83 GB/s full-duplex direct pairs (0<->3, 1<->2 = rank ^ 3)!
    // Stage 2 uses separate-socket pairs (0<->1 on Socket 0, 2<->3 on Socket 1 = rank ^ 1)!
    const int p1 = rank ^ 3;
    const int p2 = rank ^ 1;
    p2p_argmax_4rank_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const ValIdPairDev*>(local_pairs_8b),
        s1_bufs_0[rank], s1_bufs_1[rank], s1_bufs_0[p1], s1_bufs_1[p1],
        s2_bufs_0[rank], s2_bufs_1[rank], s2_bufs_0[p2], s2_bufs_1[p2],
        f1_ptrs[rank] + 48, f1_ptrs[p1] + 48,
        f2_ptrs[rank] + 48, f2_ptrs[p2] + 48,
        d_seq_counter + 48,
        out_ids, M
    );
    return (int)cudaGetLastError();
}

// 3-Hop Unidirectional Fast-Ring AllGather (0->3->2->1->0) for TP4 Indexer Query-Row Sharding!
// Reuses s1_bufs_0 / s1_bufs_1 (disjoint 3-slot offsets: hop0=s1_0+0, hop1=s1_1+0, hop2=s1_0+chunk_bytes -> 0 races!)
// ZERO extra VRAM! At 6.3K/64K/128K cuts csa2_indexer_topk compute by 4x!
int mz_p2p_allgather_u32(
    int rank,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    uint32_t* buf_u32,
    int chunk_u32,
    cudaStream_t stream
) {
    if (chunk_u32 <= 0) return 0;
    const int nxt = (rank + 3) & 3; // 0->3->2->1->0 fastest links
    const size_t bytes = static_cast<size_t>(chunk_u32) * sizeof(uint32_t);
    if (bytes > 18ULL * 1024ULL * 1024ULL) return static_cast<int>(cudaErrorInvalidValue);
    uint32_t* d_ag_seq = d_seq_counter + 40;

    // Use upper region of s1_bufs (+15 MiB) when bytes <= 10.5 MiB (15 + 2*10.5 = 36 MiB)
    // so Indexer AllGather is 100% disjoint from INT8 TBO p2p_stream [0..15 MiB).
    const size_t base_off = (bytes <= 10752ULL * 1024ULL) ? (15ULL * 1024ULL * 1024ULL) : 0ULL;
    auto hop_ptr = [&](int dev, int hop) -> void* {
        if (hop == 0) return static_cast<uint8_t*>(s1_bufs_0[dev]) + base_off;
        if (hop == 1) return static_cast<uint8_t*>(s1_bufs_1[dev]) + base_off;
        return static_cast<uint8_t*>(s1_bufs_0[dev]) + base_off + bytes;
    };

    for (int hop = 0; hop < 3; ++hop) {
        const void* src_p = (hop == 0)
            ? static_cast<const void*>(buf_u32 + static_cast<size_t>(rank) * chunk_u32)
            : hop_ptr(rank, hop - 1);
        void* d_rx = hop_ptr(nxt, hop);
        void* m_rx = hop_ptr(rank, hop);
        cudaError_t err = cudaMemcpyPeerAsync(d_rx, nxt, src_p, rank, bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 40 + hop, f1_ptrs[nxt] + 40 + hop, d_ag_seq, (hop == 0) ? 1 : 0
        );
        const int recv_r = (rank + 1 + hop) & 3;
        err = cudaMemcpyAsync(
            buf_u32 + static_cast<size_t>(recv_r) * chunk_u32,
            m_rx, bytes, cudaMemcpyDeviceToDevice, stream
        );
        if (err != cudaSuccess) return (int)err;
    }
    // Trailing ring barrier guarantees all 4 peers finished reading hop_ptr before returning!
    p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
        f1_ptrs[rank] + 43, f1_ptrs[nxt] + 43, d_ag_seq, 0
    );
    return (int)cudaGetLastError();
}

// 2x-Smaller Lossless U16-Packed Fast-Ring Indexer AllGather (contexts <= 128K, c_pos < 65535)!
// Packs i32 (-1 -> 0xFFFF, [0..65534] -> u16) -> 3 back-to-back PCIe DMAs (5.125 MiB vs 10.25 MiB @ M=5248!)
// > 1 fused unpack3 kernel directly into buf_u32 (0 intermediate D2D copies, 100% bit-exact, 0 extra VRAM!).
__global__ void p2p_pack_i32_to_u16_kernel(const int32_t* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int n4 = n >> 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    int4 v = __ldg(reinterpret_cast<const int4*>(src) + i);
    uint16_t a = (v.x < 0) ? 0xFFFFu : static_cast<uint16_t>(v.x);
    uint16_t b = (v.y < 0) ? 0xFFFFu : static_cast<uint16_t>(v.y);
    uint16_t c = (v.z < 0) ? 0xFFFFu : static_cast<uint16_t>(v.z);
    uint16_t d = (v.w < 0) ? 0xFFFFu : static_cast<uint16_t>(v.w);
    uint2 out = make_uint2(static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16),
                           static_cast<uint32_t>(c) | (static_cast<uint32_t>(d) << 16));
    reinterpret_cast<uint2*>(dst)[i] = out;
}

__global__ void p2p_unpack3_u16_to_i32_kernel(
    const uint16_t* __restrict__ s0, int32_t* __restrict__ d0,
    const uint16_t* __restrict__ s1, int32_t* __restrict__ d1,
    const uint16_t* __restrict__ s2, int32_t* __restrict__ d2,
    int n
) {
    const int n4 = n >> 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    auto dec = [](uint2 p) -> int4 {
        uint32_t a = p.x & 0xFFFFu, b = p.x >> 16, c = p.y & 0xFFFFu, d = p.y >> 16;
        return make_int4(a == 0xFFFFu ? -1 : (int32_t)a,
                         b == 0xFFFFu ? -1 : (int32_t)b,
                         c == 0xFFFFu ? -1 : (int32_t)c,
                         d == 0xFFFFu ? -1 : (int32_t)d);
    };
    reinterpret_cast<int4*>(d0)[i] = dec(ld_cg8(reinterpret_cast<const uint2*>(s0) + i));
    reinterpret_cast<int4*>(d1)[i] = dec(ld_cg8(reinterpret_cast<const uint2*>(s1) + i));
    reinterpret_cast<int4*>(d2)[i] = dec(ld_cg8(reinterpret_cast<const uint2*>(s2) + i));
}

int mz_p2p_allgather_u16_idx(
    int rank,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    uint32_t* buf_u32,
    int chunk_u32,
    cudaStream_t stream
) {
    if (chunk_u32 <= 0) return 0;
    const size_t bytes16 = static_cast<size_t>(chunk_u32) * sizeof(uint16_t);
    const size_t bytes16_al = (bytes16 + 255ULL) & ~255ULL;
    // All 4 disjoint slots (local_u16 + hop0 + hop1 + hop2) fit cleanly inside [15..36) MiB of 36 MiB s1_bufs!
    if ((chunk_u32 & 3) != 0 || bytes16_al > 10752ULL * 1024ULL) {
        return mz_p2p_allgather_u32(rank, s1_bufs_0, s1_bufs_1, f1_ptrs, d_seq_counter, buf_u32, chunk_u32, stream);
    }
    const int nxt = (rank + 3) & 3;
    uint32_t* d_ag_seq = d_seq_counter + 40;
    constexpr size_t kBaseOff = 15ULL * 1024ULL * 1024ULL;
    auto hop_ptr = [&](int dev, int hop) -> void* {
        if (hop == 0) return static_cast<uint8_t*>(s1_bufs_0[dev]) + kBaseOff;
        if (hop == 1) return static_cast<uint8_t*>(s1_bufs_1[dev]) + kBaseOff;
        return static_cast<uint8_t*>(s1_bufs_0[dev]) + kBaseOff + bytes16_al;
    };
    void* local_u16 = static_cast<uint8_t*>(s1_bufs_1[rank]) + kBaseOff + bytes16_al;
    const int grid = ((chunk_u32 >> 2) + 255) / 256;
    p2p_pack_i32_to_u16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(buf_u32 + static_cast<size_t>(rank) * chunk_u32),
        reinterpret_cast<uint16_t*>(local_u16), chunk_u32
    );
    // Back-to-back 3-hop PCIe DMA ring (0 intermediate D2D stalls!)
    for (int hop = 0; hop < 3; ++hop) {
        const void* src_p = (hop == 0) ? local_u16 : hop_ptr(rank, hop - 1);
        cudaError_t err = cudaMemcpyPeerAsync(hop_ptr(nxt, hop), nxt, src_p, rank, bytes16, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 40 + hop, f1_ptrs[nxt] + 40 + hop, d_ag_seq, (hop == 0) ? 1 : 0
        );
    }
    const int r0 = (rank + 1) & 3, r1 = (rank + 2) & 3, r2 = (rank + 3) & 3;
    p2p_unpack3_u16_to_i32_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(hop_ptr(rank, 0)), reinterpret_cast<int32_t*>(buf_u32 + static_cast<size_t>(r0) * chunk_u32),
        reinterpret_cast<const uint16_t*>(hop_ptr(rank, 1)), reinterpret_cast<int32_t*>(buf_u32 + static_cast<size_t>(r1) * chunk_u32),
        reinterpret_cast<const uint16_t*>(hop_ptr(rank, 2)), reinterpret_cast<int32_t*>(buf_u32 + static_cast<size_t>(r2) * chunk_u32),
        chunk_u32
    );
    p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
        f1_ptrs[rank] + 43, f1_ptrs[nxt] + 43, d_ag_seq, 0
    );
    return (int)cudaGetLastError();
}

// Ultra-fast 1-CTA CUDA-Graph-safe 4-GPU FP32 AllGather for Engram TP4 scalar gates!
// Double-buffered inside s2_bufs_1 (256 KiB = 2 stages x 32,768 f32 -> supports M up to 8192!)
__global__ void p2p_allgather_f32_4rank_kernel(
    int rank,
    const float* __restrict__ g_local, // [M]
    P2pPtrs4 s2_1,
    uint32_t* f0, uint32_t* f1, uint32_t* f2, uint32_t* f3,
    uint32_t* d_seq,
    float* __restrict__ out_4xM,       // [4, M]
    int M
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = (*d_seq) + 1u;
        *d_seq = s_seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    // Wait until all peers finished consuming stage (seq & 1) from (seq - 2) -> zero 2-stage wrap-around race!
    uint32_t* my_f = (rank == 0) ? f0 : ((rank == 1) ? f1 : ((rank == 2) ? f2 : f3));
    if (seq >= 3u && tid == 0) {
        const uint32_t need_ack = seq - 2u;
        for (int r = 0; r < 4; ++r) {
            while (ld_acquire_sys_u32(my_f + 44 + r) < need_ack) {}
        }
    }
    __syncthreads();
    const size_t stage_off = static_cast<size_t>(seq & 1u) * 32768ULL;
    float* dst0 = reinterpret_cast<float*>(s2_1.p[0]) + stage_off + static_cast<size_t>(rank) * M;
    float* dst1 = reinterpret_cast<float*>(s2_1.p[1]) + stage_off + static_cast<size_t>(rank) * M;
    float* dst2 = reinterpret_cast<float*>(s2_1.p[2]) + stage_off + static_cast<size_t>(rank) * M;
    float* dst3 = reinterpret_cast<float*>(s2_1.p[3]) + stage_off + static_cast<size_t>(rank) * M;
    for (int i = tid; i < M; i += blockDim.x) {
        const float v = g_local[i];
        dst0[i] = v; dst1[i] = v; dst2[i] = v; dst3[i] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(f0 + 52 + rank, seq);
        st_release_sys_u32(f1 + 52 + rank, seq);
        st_release_sys_u32(f2 + 52 + rank, seq);
        st_release_sys_u32(f3 + 52 + rank, seq);
        for (int r = 0; r < 4; ++r) {
            while (ld_acquire_sys_u32(my_f + 52 + r) < seq) {}
        }
    }
    __syncthreads();
    const float* my_stage = reinterpret_cast<const float*>(s2_1.p[rank]) + stage_off;
    const int tot = 4 * M;
    for (int i = tid; i < tot; i += blockDim.x) {
        out_4xM[i] = ld_cg_f32(my_stage + i);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(f0 + 44 + rank, seq);
        st_release_sys_u32(f1 + 44 + rank, seq);
        st_release_sys_u32(f2 + 44 + rank, seq);
        st_release_sys_u32(f3 + 44 + rank, seq);
    }
}

int mz_p2p_allgather_f32_4rank(
    int rank,
    const float* g_local,
    void** s2_bufs_1,
    uint32_t** f2_ptrs,
    uint32_t* d_seq_counter,
    float* out_4xM,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M > 8192) return static_cast<int>(cudaErrorInvalidValue);
    P2pPtrs4 p4{{s2_bufs_1[0], s2_bufs_1[1], s2_bufs_1[2], s2_bufs_1[3]}};
    p2p_allgather_f32_4rank_kernel<<<1, 256, 0, stream>>>(
        rank, g_local, p4,
        f2_ptrs[0], f2_ptrs[1], f2_ptrs[2], f2_ptrs[3],
        d_seq_counter + 52, out_4xM, M
    );
    return (int)cudaGetLastError();
}

// ============================================================================
// GPU Column-Sharded Exact-BF16 Embeddings + 3-Hop P2P Fast-Ring
//   H_shards = [1664, 384, 1664, 1408] (sum=5120, 0.000000 bit-exact!)
//   Eliminates 430 MB PCIe H2D + 5.8 ms CPU gather -> 3.9 ms/chk (-46 ms / 31K!)
//   Reuses s1_bufs_0/1 (36 MiB >= 33.31 MiB max shard @ M=10496) & disjoint f1_ptrs[56..61]!
// ============================================================================
__global__ void p2p_embed_gather_colshard_bf16_kernel(
    const uint4* __restrict__ embed_shard, // [vocab_size, col_len/8]
    const int32_t* __restrict__ tok_ids,   // [M]
    uint4* __restrict__ out_full,          // [M, H/8]
    uint4* __restrict__ out_tx,            // [M, col_len/8]
    int M, int vocab_max, int h8, int col_off8, int col_len8
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    int t = tok_ids[m];
    if (t < 0) t = 0;
    else if (t > vocab_max) t = vocab_max;
    const uint4* src = embed_shard + static_cast<size_t>(t) * col_len8;
    uint4* dst_f = out_full + static_cast<size_t>(m) * h8 + col_off8;
    uint4* dst_t = out_tx   + static_cast<size_t>(m) * col_len8;
    for (int i = threadIdx.x; i < col_len8; i += blockDim.x) {
        const uint4 v = __ldg(src + i);
        dst_f[i] = v;
        dst_t[i] = v;
    }
}

__global__ void p2p_embed_scatter_colshard_bf16_kernel(
    const uint4* __restrict__ src_rx, // [M, col_len/8]
    uint4* __restrict__ out_full,     // [M, H/8]
    int M, int h8, int col_off8, int col_len8
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint4* src = src_rx + static_cast<size_t>(m) * col_len8;
    uint4* dst = out_full + static_cast<size_t>(m) * h8 + col_off8;
    for (int i = threadIdx.x; i < col_len8; i += blockDim.x) {
        dst[i] = ld_cg16(src + i);
    }
}

int mz_p2p_embed_colshard_allgather_bf16(
    int rank,
    const void* embed_shard_bf16,
    const int32_t* d_tok_ids,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* out_full_bf16,
    int M, int vocab_size, int H,
    const int32_t* col_offs,
    const int32_t* col_lens,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (vocab_size <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const int nxt  = (rank + 3) & 3; // 0->3->2->1->0 fastest links
    const int prev = (rank + 1) & 3;
    uint32_t* d_es = d_seq_counter + 56;
    const int h8 = H >> 3;
    const int v_max = vocab_size - 1;

    // 1. Local GPU gather directly into out_full[:, col_off[rank]] + contiguous s1_bufs_0[rank]
    p2p_embed_gather_colshard_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(embed_shard_bf16),
        d_tok_ids,
        reinterpret_cast<uint4*>(out_full_bf16),
        reinterpret_cast<uint4*>(s1_bufs_0[rank]),
        M, v_max, h8, col_offs[rank] >> 3, col_lens[rank] >> 3
    );

    // Entry barrier before hop=0 DMA so `nxt` has 100% finished any prior use of s1_bufs_1[nxt]!
    p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
        f1_ptrs[rank] + 62, f1_ptrs[prev] + 62, d_es, 1
    );

    // 2. 3-Hop Race-Free Exact-BF16 P2P Ring AllGather (flags f1[56..62])
    for (int hop = 0; hop < 3; ++hop) {
        const int send_r = (rank + hop) & 3;
        const int recv_r = (rank + hop + 1) & 3;
        const void* src_p = (hop & 1) ? s1_bufs_1[rank] : s1_bufs_0[rank];
        void* d_rx        = (hop & 1) ? s1_bufs_0[nxt]  : s1_bufs_1[nxt];
        const void* m_rx  = (hop & 1) ? s1_bufs_0[rank] : s1_bufs_1[rank];
        const size_t send_bytes = static_cast<size_t>(M) * static_cast<size_t>(col_lens[send_r]) * 2ULL;

        cudaError_t err = cudaMemcpyPeerAsync(d_rx, nxt, src_p, rank, send_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 56 + hop, f1_ptrs[nxt] + 56 + hop, d_es, 0
        );
        p2p_embed_scatter_colshard_bf16_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(m_rx),
            reinterpret_cast<uint4*>(out_full_bf16),
            M, h8, col_offs[recv_r] >> 3, col_lens[recv_r] >> 3
        );
        // Ack `prev` (and wait `nxt`) so nxt's source buffer is 100% consumed before next hop/TBO overwrites it!
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 59 + hop, f1_ptrs[prev] + 59 + hop, d_es, 0
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// ============================================================================
// 6. SP4 Split Collectives & L2 Cache-Line Discard:
//    mz_p2p_reducescatter_v5_{bf16,f32in_bf16}: 3-Hop INT8-blk32 Fast-Ring RS
//      into rank's owned quadrant my_q = (5 - rank) & 3 (skips hop-2 INT8 repack!)
//    mz_p2p_allgather_v5_bf16: 0-ULP Exact-BF16 3-Hop Ping-Pong Ring AG
//      in lower 15 MiB of s1_bufs_0/1 (auto-stripped <= 14 MiB per strip!)
//    mz_p2p_alltoall_4rank_bf16: 1-step full-mesh All-to-All for SP4 Engram K_rank
//    mz_l2_discard_range: SM80 PTX discard.global.L2 [%0], 128 on dead scratch
//    Uses completely disjoint f1_ptrs[0..15] and d_seq_counter[0..15]!
// ============================================================================
__global__ void p2p_sp4_wait_free_kernel(const uint32_t* my_ack, uint32_t* d_seq, int inc_seq, uint32_t mul, uint32_t add) {
    if (threadIdx.x == 0) {
        uint32_t seq = *d_seq;
        if (inc_seq) { seq += 1u; *d_seq = seq; }
        const uint32_t req = (seq - 1u) * mul + add;
        if (req > 0u) {
            while (ld_acquire_sys_u32(my_ack) < req) { __nanosleep(64); }
        }
    }
}

__global__ void p2p_sp4_sig_free_kernel(uint32_t* prev_ack, const uint32_t* d_seq, uint32_t mul, uint32_t add) {
    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq;
        __threadfence_system();
        st_release_sys_u32(prev_ack, (seq - 1u) * mul + add);
    }
}

template <bool F32_IN>
static int p2p_reducescatter_v5_dispatch(
    int rank,
    const void* local_in,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* tmp_pack,
    void* out_q_bf16,
    int q_elems,
    cudaStream_t stream
) {
    if (q_elems <= 0) return 0;
    if ((q_elems & 31) != 0) return (int)cudaErrorInvalidValue;
    const int rp   = (4 - rank) & 3;
    const int nxt  = (rank + 3) & 3;
    const int prev = (rank + 1) & 3;
    const int n_blks = q_elems >> 5;
    const size_t q_packed_bytes = static_cast<size_t>(n_blks) * 34ULL;
    if (q_packed_bytes > 15ULL * 1024ULL * 1024ULL) return (int)cudaErrorInvalidValue;
    const size_t elem_bytes = F32_IN ? 4 : 2;

    const uint8_t* in_bytes = reinterpret_cast<const uint8_t*>(local_in);
    uint8_t* local_pack = reinterpret_cast<uint8_t*>(tmp_pack);
    __nv_bfloat16* out_q = reinterpret_cast<__nv_bfloat16*>(out_q_bf16);

    const int grid = min(((q_elems >> 3) + 255) / 256, 64);
    uint32_t* d_sp4_seq = d_seq_counter + 0;

    for (int hop = 0; hop < 3; ++hop) {
        const int b = hop & 1;
        const int send_q = (rp - hop) & 3;
        const int recv_q = (rp - hop - 1) & 3;
        void* d_rx = b ? s1_bufs_1[nxt]  : s1_bufs_0[nxt];
        void* m_rx = b ? s1_bufs_1[rank] : s1_bufs_0[rank];
        if (hop == 0) {
            p2p_pack_i8_blk32_v25_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                in_bytes + static_cast<size_t>(send_q) * q_elems * elem_bytes, local_pack, q_elems
            );
        }
        // s1_0 (b=0) used twice per call: req = 2*(seq-1) on hop 0, 2*(seq-1)+1 on hop 2
        // s1_1 (b=1) used once per call:  req = (seq-1) on hop 1
        const uint32_t mul = (b == 0) ? 2u : 1u;
        const uint32_t req_add = (hop == 2) ? 1u : 0u;
        const uint32_t ack_add = (hop == 2) ? 2u : 1u;
        p2p_sp4_wait_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 3 + b, d_sp4_seq, (hop == 0) ? 1 : 0, mul, req_add
        );
        cudaError_t err = cudaMemcpyPeerAsync(d_rx, nxt, local_pack, rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + hop, f1_ptrs[nxt] + hop, d_sp4_seq, 0
        );
        // Hop 2 writes exact FP32->BF16 directly into out_q (nxt = nullptr skips redundant INT8 repack!)
        p2p_add_pack_i8_blk32_v25_kernel<F32_IN><<<grid, 256, 0, stream>>>(
            in_bytes + static_cast<size_t>(recv_q) * q_elems * elem_bytes,
            reinterpret_cast<const uint8_t*>(m_rx),
            out_q,
            (hop < 2) ? local_pack : nullptr,
            q_elems
        );
        p2p_sp4_sig_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[prev] + 3 + b, d_sp4_seq, mul, ack_add
        );
    }
    return (int)cudaGetLastError();
}

extern "C" {

int mz_p2p_reducescatter_v5_bf16(
    int rank,
    const void* local_in_bf16,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* tmp_pack,
    void* out_q_bf16,
    int q_elems,
    cudaStream_t stream
) {
    return p2p_reducescatter_v5_dispatch<false>(
        rank, local_in_bf16, s1_bufs_0, s1_bufs_1, f1_ptrs, d_seq_counter, tmp_pack, out_q_bf16, q_elems, stream
    );
}

int mz_p2p_reducescatter_v5_f32in_bf16(
    int rank,
    const float* local_in_f32,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* tmp_pack,
    void* out_q_bf16,
    int q_elems,
    cudaStream_t stream
) {
    return p2p_reducescatter_v5_dispatch<true>(
        rank, local_in_f32, s1_bufs_0, s1_bufs_1, f1_ptrs, d_seq_counter, tmp_pack, out_q_bf16, q_elems, stream
    );
}

__global__ void p2p_sp4_sig_only_kernel(uint32_t* peer_f, const uint32_t* d_seq) {
    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq;
        __threadfence_system();
        st_release_sys_u32(peer_f, seq);
    }
}

__global__ void p2p_sp4_wait_only_kernel(const uint32_t* my_f, const uint32_t* d_seq) {
    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq;
        while (ld_acquire_sys_u32(my_f) < seq) { __nanosleep(64); }
    }
}

// 0-ULP Exact-BF16 3-Hop Ping-Pong Ring AllGather on lower 15 MiB of s1_bufs_0/1!
// Rank `rank` holds its owned quadrant `my_q = (5 - rank) & 3` in `buf_bf16[my_q * q_elems .. (my_q + 1) * q_elems)`.
// Signals `nxt` BEFORE local D2D copy so `nxt` begins next PCIe hop while `rank` drains D2D in parallel!
int mz_p2p_allgather_v5_bf16(
    int rank,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* buf_bf16,
    int q_elems,
    cudaStream_t stream
) {
    if (q_elems <= 0) return 0;
    const int my_q = (5 - rank) & 3;
    const int nxt  = (rank + 3) & 3;
    const int prev = (rank + 1) & 3;
    uint32_t* d_sp4_seq = d_seq_counter + 0;
    __nv_bfloat16* buf = reinterpret_cast<__nv_bfloat16*>(buf_bf16);
    constexpr int kMaxStripElems = 7 * 1024 * 1024; // 14.0 MiB <= 15.0 MiB lower DMA region!

    for (int off = 0; off < q_elems; off += kMaxStripElems) {
        const int cur_elems = min(kMaxStripElems, q_elems - off);
        const size_t strip_bytes = static_cast<size_t>(cur_elems) * sizeof(__nv_bfloat16);

        // Hop 0: send my_q -> s1_0[nxt], receive q0 = (my_q - 1) & 3 into s1_0[rank]
        p2p_sp4_wait_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 3, d_sp4_seq, 1, 2u, 0u);
        cudaError_t err = cudaMemcpyPeerAsync(
            s1_bufs_0[nxt], nxt, buf + static_cast<size_t>(my_q) * q_elems + off, rank, strip_bytes, stream
        );
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 0, f1_ptrs[nxt] + 0, d_sp4_seq, 0);

        // Hop 1: forward s1_0[rank] -> s1_1[nxt], signal nxt IMMEDIATELY, overlap local D2D + release s1_0, then wait f1[1]!
        p2p_sp4_wait_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 4, d_sp4_seq, 0, 1u, 0u);
        err = cudaMemcpyPeerAsync(s1_bufs_1[nxt], nxt, s1_bufs_0[rank], rank, strip_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_sp4_sig_only_kernel<<<1, 1, 0, stream>>>(f1_ptrs[nxt] + 1, d_sp4_seq);
        const int q0 = (my_q - 1) & 3;
        err = cudaMemcpyAsync(buf + static_cast<size_t>(q0) * q_elems + off, s1_bufs_0[rank], strip_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_sp4_sig_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[prev] + 3, d_sp4_seq, 2u, 1u);
        p2p_sp4_wait_only_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 1, d_sp4_seq);

        // Hop 2: forward s1_1[rank] -> s1_0[nxt], signal nxt IMMEDIATELY, overlap local D2D + release s1_1, then wait f1[2]!
        p2p_sp4_wait_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 3, d_sp4_seq, 0, 2u, 1u);
        err = cudaMemcpyPeerAsync(s1_bufs_0[nxt], nxt, s1_bufs_1[rank], rank, strip_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_sp4_sig_only_kernel<<<1, 1, 0, stream>>>(f1_ptrs[nxt] + 2, d_sp4_seq);
        const int q1 = (my_q - 2) & 3;
        err = cudaMemcpyAsync(buf + static_cast<size_t>(q1) * q_elems + off, s1_bufs_1[rank], strip_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_sp4_sig_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[prev] + 4, d_sp4_seq, 1u, 1u);
        p2p_sp4_wait_only_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 2, d_sp4_seq);

        // Epilogue: copy s1_0[rank] -> buf[q2], release s1_0[rank]
        const int q2 = (my_q - 3) & 3;
        err = cudaMemcpyAsync(buf + static_cast<size_t>(q2) * q_elems + off, s1_bufs_0[rank], strip_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_sp4_sig_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[prev] + 3, d_sp4_seq, 2u, 2u);
    }
    return (int)cudaGetLastError();
}

__global__ void p2p_alltoall_sig_wait_kernel(
    uint32_t* f_p0, uint32_t* f_p1, uint32_t* f_p2,
    const uint32_t* my_f0, const uint32_t* my_f1, const uint32_t* my_f2,
    uint32_t* d_seq, int inc_seq
) {
    if (threadIdx.x == 0) {
        uint32_t seq = *d_seq;
        if (inc_seq) { seq += 1u; *d_seq = seq; }
        __threadfence_system();
        st_release_sys_u32(f_p0, seq);
        st_release_sys_u32(f_p1, seq);
        st_release_sys_u32(f_p2, seq);
        while (ld_acquire_sys_u32(my_f0) < seq) { __nanosleep(64); }
        while (ld_acquire_sys_u32(my_f1) < seq) { __nanosleep(64); }
        while (ld_acquire_sys_u32(my_f2) < seq) { __nanosleep(64); }
    }
}

// Direct 1-Step Full-Mesh All-to-All for SP4 Engram K_rank (called on `stream` after p2p_stream is drained!).
// Input:  in_k_bf16[4, q_elems]  (quadrants q = 0..3 of this rank's K_rank stream)
// Output: out_k4_bf16[4, q_elems] (streams s = 0..3 for this rank's owned quadrant my_q = (5 - rank) & 3!)
// Uses s1_bufs_0[0..28 MiB) + s1_bufs_1[0..14 MiB) and disjoint flags f1_ptrs[5..12], d_seq_counter[5]!
int mz_p2p_alltoall_4rank_bf16(
    int rank,
    const void* in_k_bf16,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* out_k4_bf16,
    int q_elems,
    cudaStream_t stream
) {
    if (q_elems <= 0) return 0;
    const size_t q_bytes = static_cast<size_t>(q_elems) * sizeof(__nv_bfloat16);
    if (q_bytes > 14ULL * 1024ULL * 1024ULL) return (int)cudaErrorInvalidValue;
    const int my_q = (5 - rank) & 3;
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(in_k_bf16);
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out_k4_bf16);
    uint32_t* d_a2a_seq = d_seq_counter + 5;

    // Peer inbox slot on destination peer `p` for sender `s` (s != p): idx in {0, 1, 2}
    auto peer_slot_ptr = [&](int dst_dev, int sender_r) -> void* {
        const int idx = (sender_r < dst_dev) ? sender_r : (sender_r - 1);
        if (idx == 0) return s1_bufs_0[dst_dev];
        if (idx == 1) return static_cast<uint8_t*>(s1_bufs_0[dst_dev]) + 14ULL * 1024ULL * 1024ULL;
        return s1_bufs_1[dst_dev];
    };

    // Entry barrier (f1[5..7]) ensures all peers finished prior s1_bufs use before writing!
    int peers[3];
    int pi = 0;
    for (int p = 0; p < 4; ++p) if (p != rank) peers[pi++] = p;
    p2p_alltoall_sig_wait_kernel<<<1, 1, 0, stream>>>(
        f1_ptrs[peers[0]] + 5 + ((rank < peers[0]) ? rank : (rank - 1)),
        f1_ptrs[peers[1]] + 5 + ((rank < peers[1]) ? rank : (rank - 1)),
        f1_ptrs[peers[2]] + 5 + ((rank < peers[2]) ? rank : (rank - 1)),
        f1_ptrs[rank] + 5, f1_ptrs[rank] + 6, f1_ptrs[rank] + 7,
        d_a2a_seq, 1
    );

    // Local copy for own stream `rank` (my_q -> dst[rank])
    cudaError_t err = cudaMemcpyAsync(
        dst + static_cast<size_t>(rank) * q_elems,
        src + static_cast<size_t>(my_q) * q_elems,
        q_bytes, cudaMemcpyDeviceToDevice, stream
    );
    if (err != cudaSuccess) return (int)err;

    // Direct P2P sends for the 3 remote quadrants q != my_q to owner(q) = (5 - q) & 3
    for (int q = 0; q < 4; ++q) {
        const int owner = (5 - q) & 3;
        if (owner == rank) continue;
        err = cudaMemcpyPeerAsync(
            peer_slot_ptr(owner, rank), owner,
            src + static_cast<size_t>(q) * q_elems, rank,
            q_bytes, stream
        );
        if (err != cudaSuccess) return (int)err;
    }

    // Data-ready barrier (f1[8..10])
    p2p_alltoall_sig_wait_kernel<<<1, 1, 0, stream>>>(
        f1_ptrs[peers[0]] + 8 + ((rank < peers[0]) ? rank : (rank - 1)),
        f1_ptrs[peers[1]] + 8 + ((rank < peers[1]) ? rank : (rank - 1)),
        f1_ptrs[peers[2]] + 8 + ((rank < peers[2]) ? rank : (rank - 1)),
        f1_ptrs[rank] + 8, f1_ptrs[rank] + 9, f1_ptrs[rank] + 10,
        d_a2a_seq, 0
    );

    // Copy 3 received remote streams into dst[s]
    for (int s = 0; s < 4; ++s) {
        if (s == rank) continue;
        err = cudaMemcpyAsync(
            dst + static_cast<size_t>(s) * q_elems,
            peer_slot_ptr(rank, s),
            q_bytes, cudaMemcpyDeviceToDevice, stream
        );
        if (err != cudaSuccess) return (int)err;
    }

    // Trailing release barrier (f1[11..13]) so s1_bufs_0/1 are 100% consumed before returning!
    p2p_alltoall_sig_wait_kernel<<<1, 1, 0, stream>>>(
        f1_ptrs[peers[0]] + 11 + ((rank < peers[0]) ? rank : (rank - 1)),
        f1_ptrs[peers[1]] + 11 + ((rank < peers[1]) ? rank : (rank - 1)),
        f1_ptrs[peers[2]] + 11 + ((rank < peers[2]) ? rank : (rank - 1)),
        f1_ptrs[rank] + 11, f1_ptrs[rank] + 12, f1_ptrs[rank] + 13,
        d_a2a_seq, 0
    );
    return (int)cudaGetLastError();
}

// SM80 PTX L2 Cache-Line Invalidation (discard.global.L2 [%0], 128) for dead scratch buffers!
// Evicts dirty write-back lines of dead intermediate buffers (tbo_moe_mid, tbo_q, tbo_attn_out, slab_scores)
// WITHOUT writing them back to HBM2e, preserving 100% mathematical equivalence while saving HBM2e write BW!
static inline int get_l2_discard_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("MONAIZI_L2_DISCARD");
        cached = (env != nullptr && env[0] == '0') ? 0 : 1;
    }
    return cached;
}

__global__ void l2_discard_128b_kernel(uintptr_t base_addr, size_t n_lines) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_lines; i += stride) {
        const void* p = reinterpret_cast<const void*>(base_addr + (i << 7));
        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p));
    }
}

int mz_l2_discard_range(void* ptr, size_t bytes, cudaStream_t stream) {
    if (!get_l2_discard_enabled() || ptr == nullptr || bytes < (8ULL << 20)) return 0;
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(ptr) + 127ULL) & ~uintptr_t(127ULL);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~uintptr_t(127ULL);
    if (p1 <= p0) return 0;
    const size_t n_lines = (p1 - p0) >> 7;
    const size_t blocks_raw = (n_lines + 255ULL) >> 8;
    const int grid = static_cast<int>(blocks_raw > 256ULL ? 256ULL : blocks_raw);
    l2_discard_128b_kernel<<<grid, 256, 0, stream>>>(p0, n_lines);
    return (int)cudaGetLastError();
}

int mz_p2p_nv8_twoshot_active(void) {
    return p2p_nv8_twoshot_enabled();
}

} // extern "C"
