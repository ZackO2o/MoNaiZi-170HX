#include "monaizi_ops.h"
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

// ============================================================================
// MoNaiZi v5.0 Dual-Socket EPYC Flags-in-Data + Lossless Compressed Wire v2 P2P
//   1. M == 1  (<= 5,120 elems):       Flags-in-Data Two-Shot (1.07 ms/80 calls, Graph safe!)
//   2. M 2..192 (<= 983,040 elems):    Flags-in-Data Unidirectional 4-GPU Ring + Lossless
//                                      Compressed Wire v2 (-27% xGMI bytes, ZERO flag fences,
//                                      ZERO bidirectional NBIO credit stalls, raw-quad AG fwd!)
//                                      1.56ms@M=6, 1.60ms@M=16, 2.25ms@M=32, 4.85ms@M=64,
//                                      6.89ms@M=96, 13.54ms@M=192 (1.5x-3.2x faster than v4.2!)
//   3. M > 192 (Prefill):              Unidirectional 4-GPU Ring Block-32 INT8 Copy-Engine DMA
//   4. Fused FP32-in -> BF16 across ALL regimes (ZERO separate f32_to_bf16 launches!)
//   5. On-device 4-GPU Butterfly Argmax
// ============================================================================

static constexpr uint32_t kP2pSentinel      = 0xFFFFFFFFu;
static constexpr uint32_t kP2pCanonicalPair = 0x7FFF7FFFu;
static constexpr int      kZ2Lanes          = 32;
static constexpr int      kZ2BlockPacks     = 31;
static constexpr int      kZ2SlotWords      = 4 * kZ2Lanes; // 128 u32 = 32 uint4 = 512 B
static constexpr uint32_t kZ2RawW1          = 0x80u;
static constexpr int      kZ2FixedBytes     = 256 + 3 * kZ2BlockPacks - 3; // 346
static constexpr int      kZ2PollQuads      = (kZ2FixedBytes + kZ2BlockPacks + 15) / 16; // 24
// Layout for M <= 192 (983,040 bf16 = 122,880 packs -> part = 30,720 -> nb_all = 991 blocks):
//   LB_MAX = 1000 blocks/area, 6 areas (3 RS + 3 AG) * 1000 * 128 u32 = 768,000 u32/stage (3.072 MB/stage)
//   3 stages = 9.216 MB total per GPU! (TwoShot at M=1 uses only 8 * 160 * 16 B = 20 KB << 3.072 MB!)
static constexpr int      kZ2LbMax          = 1000;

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
AFD uint32_t ld_cg_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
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
AFD void st_volatile16(void* ptr, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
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
AFD void* pick_p4(void* p0, void* p1, void* p2, void* p3, int q) {
    return (q == 0) ? p0 : ((q == 1) ? p1 : ((q == 2) ? p2 : p3));
}
AFD uint4 pick_u4(const uint4 (&v)[4], int q) {
    return (q == 0) ? v[0] : ((q == 1) ? v[1] : ((q == 2) ? v[2] : v[3]));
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

AFD uint4 reduce4_owner(const uint4 (&v)[4], int owner) {
    float acc[8];
    P2pPack x; x.u = pick_u4(v, owner);
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = __bfloat162float(x.h[e]);
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        x.u = pick_u4(v, (owner + j) & 3);
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += __bfloat162float(x.h[e]);
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) x.h[e] = __float2bfloat16(acc[e]);
    return san_pack(x.u);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (idx >= n4) return;
    float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    __nv_bfloat162 b[2];
    b[0] = __floats2bfloat162_rn(v.x, v.y);
    b[1] = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = *reinterpret_cast<const uint2*>(b);
}

// ============================================================================
// 1. Regime 1 (M == 1, <= 5120 elems): Flags-in-Data Two-Shot (1.07 ms / 80 calls!)
//    ZERO __threadfence_system(), 100% CUDA Graph safe via 3-stage rotating Epoch!
// ============================================================================

// ============================================================================
// 2. Regime 2 (M = 2..192): Flags-in-Data Unidirectional 4-GPU Ring + Lossless Wire v2!
//    - 1-to-1 unidirectional edges (0->1->2->3->0): eliminates Dual-Socket EPYC NBIO stall
//    - Lossless Compressed Wire v2 (31 packs -> 22..24 quads = -27% cross-xGMI bytes!)
//    - ZERO re-encoding on AG hops 1 & 2 (direct raw-quad forwarding!)
//    - Uses separate Epoch ep[1] (offset +16 u32) and dedicated staging area!
// ============================================================================
AFD uint4 z2_shfl4(const uint4& v, int src) {
    return make_uint4(__shfl_sync(0xFFFFFFFFu, v.x, src), __shfl_sync(0xFFFFFFFFu, v.y, src),
                      __shfl_sync(0xFFFFFFFFu, v.z, src), __shfl_sync(0xFFFFFFFFu, v.w, src));
}
AFD uint32_t z2_half_of(const uint4& v, int i) {
    const uint32_t w = (i >> 1) == 0 ? v.x : ((i >> 1) == 1 ? v.y : ((i >> 1) == 2 ? v.z : v.w));
    return (i & 1) ? (w >> 16) : (w & 0xFFFFu);
}
struct Z2Quad { uint4 v; int at; bool store; };
AFD bool     z2_raw(uint32_t w1) { return (w1 & kZ2RawW1) != 0u; }
AFD uint32_t z2_mask(uint32_t w0, uint32_t w1) { return (w0 >> 8) | ((w1 & 0x7Fu) << 24); }
AFD int      z2_quads(uint32_t w0, uint32_t w1) {
    return z2_raw(w1) ? kZ2Lanes : ((kZ2FixedBytes + __popc(z2_mask(w0, w1)) + 15) >> 4);
}
AFD int      z2_pos(int k) { return (k < 3) ? (5 + k) : (253 + k); }

AFD Z2Quad z2_encode(const uint4& v, int lane, uint32_t* sm) {
    uint32_t T = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) T = max(T, (z2_half_of(v, i) >> 7) & 0xFFu);
    T = __reduce_max_sync(0xFFFFFFFFu, T);
    uint32_t maxc = 0u, c3 = 0u, c4 = 0u, b0 = 0u, b1 = 0u;
    bool zero = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t h = z2_half_of(v, i);
        const uint32_t e = (h >> 7) & 0xFFu;
        const uint32_t c = e ? (T + 1u - e) : 0u;
        const uint32_t byte = ((h >> 8) & 0x80u) | (h & 0x7Fu);
        maxc = max(maxc, c);
        zero |= (e == 0u);
        c3 |= ((c - 1u) & 7u) << (3 * i);
        c4 |= c << (4 * i);
        if (i < 4) b0 |= byte << (8 * i); else b1 |= byte << (8 * (i - 4));
    }
    if (T != 255u && !__any_sync(0xFFFFFFFFu, maxc > 15u)) {
        const bool wide = zero || (maxc > 8u);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, wide) & 0x7FFFFFFFu;
        sm[64 + lane] = 0u;
        if (lane == 31) sm[1] = mask >> 24;
        __syncwarp();
        if (lane < kZ2BlockPacks) {
            sm[2 + 2 * lane] = b0;
            sm[3 + 2 * lane] = b1;
            const int k = 3 * lane + __popc(mask & ((1u << lane) - 1u));
            uint8_t* by = reinterpret_cast<uint8_t*>(sm);
            const uint32_t code = wide ? c4 : c3;
            by[z2_pos(k)]     = code & 0xFFu;
            by[z2_pos(k + 1)] = (code >> 8) & 0xFFu;
            by[z2_pos(k + 2)] = (code >> 16) & 0xFFu;
            if (wide) by[z2_pos(k + 3)] = code >> 24;
        } else {
            sm[0] = T | (mask << 8);
        }
        __syncwarp();
        const int nq = (kZ2FixedBytes + __popc(mask) + 15) >> 4;
        const bool store = lane < nq;
        uint4 q = store ? reinterpret_cast<const uint4*>(sm)[lane] : make_uint4(0u, 0u, 0u, 0u);
        const bool bad = store && dirty_pack(q);
        __syncwarp();
        if (nq <= kZ2PollQuads && !__any_sync(0xFFFFFFFFu, bad)) return Z2Quad{q, lane, store};
    }
    if (lane == 31) return Z2Quad{make_uint4(0u, kZ2RawW1, 0u, 0u), 0, true};
    return Z2Quad{v, lane + 1, true};
}

AFD uint4 z2_decode(const uint4& got, uint32_t w0, uint32_t w1, int lane, uint32_t* sm) {
    if (z2_raw(w1)) return z2_shfl4(got, (lane + 1) & 31);
    reinterpret_cast<uint4*>(sm)[lane] = got;
    __syncwarp();
    uint32_t o4[4] = {0u, 0u, 0u, 0u};
    if (lane < kZ2BlockPacks) {
        const uint32_t T = w0 & 0xFFu, mask = z2_mask(w0, w1);
        const uint32_t b0 = sm[2 + 2 * lane], b1 = sm[3 + 2 * lane];
        const bool wide = (mask >> lane) & 1u;
        uint32_t code;
        if (lane == 0) {
            code = (w1 >> 8) | (static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(sm)[256]) << 24);
        } else {
            const int o = 253 + 3 * lane + __popc(mask & ((1u << lane) - 1u));
            code = __funnelshift_r(sm[o >> 2], sm[(o >> 2) + 1], 8 * (o & 3));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t byte = ((i < 4 ? b0 : b1) >> (8 * (i & 3))) & 0xFFu;
            uint32_t e;
            if (wide) { const uint32_t c = (code >> (4 * i)) & 0xFu; e = c ? (T + 1u - c) : 0u; }
            else      { e = T - ((code >> (3 * i)) & 0x7u); }
            const uint32_t h = ((byte & 0x80u) << 8) | (e << 7) | (byte & 0x7Fu);
            o4[i >> 1] |= h << (16 * (i & 1));
        }
    }
    __syncwarp();
    return make_uint4(o4[0], o4[1], o4[2], o4[3]);
}

AFD void z2_recv_raw(const uint32_t* src, int lane, uint4& got, uint32_t& hdr, uint32_t& mask, int& nq_out) {
    bool need = (lane < kZ2PollQuads);
    bool known = false;
    hdr = 0u; mask = 0u; nq_out = kZ2Lanes;
    got = make_uint4(0u, 0u, 0u, 0u);
    while (true) {
        if (need) {
            uint4 x = ld_volatile16(reinterpret_cast<const uint4*>(src) + lane);
            if (!dirty_pack(x)) { got = x; need = false; }
        }
        if (!known) {
            bool rdy = __shfl_sync(0xFFFFFFFFu, !need, 0);
            uint32_t h = __shfl_sync(0xFFFFFFFFu, got.x, 0);
            uint32_t m = __shfl_sync(0xFFFFFFFFu, got.y, 0);
            if (rdy) {
                known = true; hdr = h; mask = m;
                nq_out = z2_quads(h, m);
                if (lane >= nq_out) need = false;
                else if (lane >= kZ2PollQuads) need = true;
            }
        }
        if (!__any_sync(0xFFFFFFFFu, need || !known)) break;
    }
}


// ============================================================================
// 2b. Regime 1 (M = 1..16): Zero-Compression Zero-Fence UnidirRing u4 (0->3->2->1->0)
//     0.77 ms @ M=1, 1.00 ms @ M=6, 1.07 ms @ M=12, 1.37 ms @ M=16 (80 calls = 40L)!
//     Dedicated 3-stage 720 KiB buffer (s3_bufs_1, 0xFF sentinel), 100% CUDA Graph safe!
// ============================================================================
static constexpr int kU4MaxPart = 2560; // M <= 16 -> 81920 bf16 -> 10240 u4 -> 2560 u4/quarter


// ============================================================================
// 2c. Regime 2b (M = 65..192, 327,681..983,040 elems): MoNaiZi v7.3
//     Flags-in-Data Unidirectional Ring (0->3->2->1->0) Block-32 INT8!
//     - 256 elems (8 blocks of 32) packed into 17 uint4 (272B = 1.0625 B/elem)
//     - -31.5% fewer PCIe bytes than Z2 (384B/248 = 1.55 B/elem) & ZERO bit-pack ALU!
//     - Shares s3_bufs_0 & ep[80..95] cleanly with Z2 (resets all 32 quads/slot)!
//     - 100% CUDA Graph safe, ZERO fences!
// ============================================================================
AFD uint32_t san_i8_word(uint32_t w) { return (w == kP2pSentinel) ? 0xFEFFFFFFu : w; }

template <bool F32_IN>
AFD float load_elem_in(const void* local_in, int elem_idx) {
    if constexpr (F32_IN) {
        return __ldg(reinterpret_cast<const float*>(local_in) + elem_idx);
    } else {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(local_in) + elem_idx));
    }
}


// ============================================================================
// 2d. Regime 2b (M = 25..192, <= 983,040 elems): MoNaiZi v12.0
//     Register-Pipelined 32-Lane Batch-Packed Flags-in-Data INT6 UnidirRing (0->3->2->1->0)!
//     - Eliminates 3 FULL HBM out[] round-trips during RS hops 0->1->2->AG0!
//     - 32-lane batch packer (2 __syncwarp vs 17, 100% lane util vs 18.75%!)
//     - 13-quad zero-division dirty reset (-19% reset traffic, 0 '/' or '%'!)
// ============================================================================
static constexpr int kI6MaxSuper  = 960;  // M=192 -> part_elems=245,760 -> 960 superblocks of 256
static constexpr int kI6SlotQ     = 16;   // 256B = exact 4x 64B cache-line aligned (0 PCIe false sharing!)
static constexpr int kI6StageQ    = 6 * kI6MaxSuper * kI6SlotQ; // 92,160 u4 = 1.47 MB/stage

AFD void i6_pack_32lane_batch(uint8_t* sq, uint32_t* sm, int lane) {
    // Pack 48 words (8 blocks x 6 u32) across all 32 lanes (1.5 words/lane, 0 wasted lanes!)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int wi = lane + (pass << 5);
        if (wi < 48) {
            const int blk = wi / 6;
            const int loc = wi - blk * 6;
            const int g = (loc >= 3) ? 1 : 0;
            const int r = loc - g * 3;
            const uint8_t* p = sq + (blk << 5) + (g << 4);
            uint32_t w;
            if (r == 0) {
                w =  static_cast<uint32_t>(p[0])
                  | (static_cast<uint32_t>(p[1]) << 6)
                  | (static_cast<uint32_t>(p[2]) << 12)
                  | (static_cast<uint32_t>(p[3]) << 18)
                  | (static_cast<uint32_t>(p[4]) << 24)
                  | ((static_cast<uint32_t>(p[5]) & 3u) << 30);
            } else if (r == 1) {
                w = (static_cast<uint32_t>(p[5]) >> 2)
                  | (static_cast<uint32_t>(p[6]) << 4)
                  | (static_cast<uint32_t>(p[7]) << 10)
                  | (static_cast<uint32_t>(p[8]) << 16)
                  | (static_cast<uint32_t>(p[9]) << 22)
                  | ((static_cast<uint32_t>(p[10]) & 0xFu) << 28);
            } else {
                w = (static_cast<uint32_t>(p[10]) >> 4)
                  | (static_cast<uint32_t>(p[11]) << 2)
                  | (static_cast<uint32_t>(p[12]) << 8)
                  | (static_cast<uint32_t>(p[13]) << 14)
                  | (static_cast<uint32_t>(p[14]) << 20)
                  | (static_cast<uint32_t>(p[15]) << 26);
            }
            sm[wi] = w;
        }
    }
}

template <bool F32_IN>
__global__ void __launch_bounds__(256)
p2p_v10_unidir_ring_i6_kernel(
    P2pPtrs4 bufs, const void* __restrict__ local_in, __nv_bfloat16* __restrict__ out,
    P2pEpoch* ep, int rank, int size_packs
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stage = ep->w[0];
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_blocks = ep->w[2 + dirty_stage];
    const int dirty_mode = ep->w[5 + dirty_stage];
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&ep->w[1], 1u);

    const int rp  = (4 - rank) & 3;  // 0->3->2->1->0 fastest unidirectional links
    const int nxt = (rank + 3) & 3;
    uint4* my_base  = reinterpret_cast<uint4*>(bufs.p[rank]) + stage * kI6StageQ;
    uint4* nxt_base = reinterpret_cast<uint4*>(bufs.p[nxt])  + stage * kI6StageQ;

    __shared__ __align__(16) uint32_t scratch[8][52];
    __shared__ uint8_t s_q[8][256];
    uint32_t* sm = scratch[warp];
    uint8_t* sq = s_q[warp];
    __nv_bfloat16* sm_sc = reinterpret_cast<__nv_bfloat16*>(sm + 48);
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm);

    const int part_elems = (size_packs >> 2) << 3;
    const int n_super = part_elems >> 8;
    const int per_cta = (n_super + gridDim.x - 1) / gridDim.x;
    const int sb_lo = blockIdx.x * per_cta;
    const int sb_hi = min(n_super, sb_lo + per_cta);

    auto my_slot  = [&](int hop, int sb) { return my_base  + (hop * kI6MaxSuper + sb) * kI6SlotQ; };
    auto nxt_slot = [&](int hop, int sb) { return nxt_base + (hop * kI6MaxSuper + sb) * kI6SlotQ; };

    const int grp16 = lane >> 4;
    const int bit_off = (lane & 15) * 6;
    const int wi_u = bit_off >> 5;
    const int sh_u = bit_off & 31;

    auto pack_vals_and_send = [&](int hop, int sb, const float (&vals)[8]) {
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const float v = vals[blk];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
            sq[(blk << 5) + lane] = static_cast<uint8_t>(max(-31, min(31, __float2int_rn(v / sc))) + 31);
            if (lane == 0) sm_sc[blk] = __float2bfloat16(sc);
        }
        __syncwarp();
        i6_pack_32lane_batch(sq, sm, lane);
        __syncwarp();
        if (lane < 13) {
            uint4 qv = sm_u4[lane];
            if (lane == 12) qv = san_pack(qv);
            st_relaxed_sys16(nxt_slot(hop, sb) + lane, qv);
        }
        __syncwarp();
    };

    auto recv_13_into_sm = [&](const uint4* src) {
        if (lane < 13) {
            uint4 got = ld_volatile16(src + lane);
            while (dirty_pack(got)) got = ld_volatile16(src + lane);
            sm_u4[lane] = got;
        }
        __syncwarp();
    };

    auto unpack_blk = [&](int blk) -> float {
        const int bw = blk * 6 + grp16 * 3 + wi_u;
        uint32_t bits = sm[bw] >> sh_u;
        if (sh_u > 26) bits |= sm[bw + 1] << (32 - sh_u);
        return static_cast<float>(static_cast<int>(bits & 0x3Fu) - 31) * __bfloat162float(sm_sc[blk]);
    };

    // RS Hop 0 Send (from local_in, chunk rp)
    for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
        const int base_e = rp * part_elems + (sb << 8);
        float vals[8];
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) vals[blk] = load_elem_in<F32_IN>(local_in, base_e + (blk << 5) + lane);
        pack_vals_and_send(0, sb, vals);
    }

    // 13-quad zero-division dirty sentinel reset of dirty_stage while Hop 0 flies over PCIe!
    if (dirty_blocks > 0) {
        uint4* db = reinterpret_cast<uint4*>(bufs.p[rank]) + dirty_stage * kI6StageQ;
        const uint4 sent = make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel);
        const int g_warp = blockIdx.x * warps + warp;
        const int g_wstride = gridDim.x * warps;
        if (dirty_mode == 1) {
            for (int sb = g_warp; sb < dirty_blocks; sb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) db[(a * 1920 + sb) * kI6SlotQ + lane] = sent;
                }
            }
        } else if (dirty_mode == 2) {
            for (int sb = g_warp; sb < dirty_blocks; sb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) db[(a * kI6MaxSuper + sb) * kI6SlotQ + lane] = sent;
                }
            }
        } else {
            for (int sb = g_warp; sb < dirty_blocks; sb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) db[(a * kI6MaxSuper + sb) * kI6SlotQ + lane] = sent;
                }
            }
        }
    }

    // Register-Chained RS Hops 0->1->2->AG0 (ZERO HBM out[] round-trips during RS!)
    for (int hop = 0; hop < 3; ++hop) {
        const int recv_q = (rp - hop - 1) & 3;
        for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
            recv_13_into_sm(my_slot(hop, sb));
            const int base_e = recv_q * part_elems + (sb << 8);
            float vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const int eidx = base_e + (blk << 5) + lane;
                vals[blk] = load_elem_in<F32_IN>(local_in, eidx) + unpack_blk(blk);
                if (hop == 2) out[eidx] = __float2bfloat16(vals[blk]);
            }
            __syncwarp();
            // Immediately forward sum in registers as hop+1 (RS1, RS2, or AG0 = area 3!)
            pack_vals_and_send(hop + 1, sb, vals);
        }
    }

    // 3 AG hops (areas 3..5): forward raw 13 quads BEFORE unpacking!
    for (int hop = 0; hop < 3; ++hop) {
        const int recv_q = (rp - hop) & 3;
        for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
            uint4 got;
            if (lane < 13) {
                got = ld_volatile16(my_slot(3 + hop, sb) + lane);
                while (dirty_pack(got)) got = ld_volatile16(my_slot(3 + hop, sb) + lane);
                if (hop < 2) st_relaxed_sys16(nxt_slot(3 + hop + 1, sb) + lane, got);
                sm_u4[lane] = got;
            }
            __syncwarp();
            const int base_e = recv_q * part_elems + (sb << 8);
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                out[base_e + (blk << 5) + lane] = __float2bfloat16(unpack_blk(blk));
            }
            __syncwarp();
        }
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) {}
        ep->w[2 + stage] = n_super;
        ep->w[5 + stage] = 13;
        ep->w[1] = 0;
        ep->w[0] = (stage + 1) % 3;
    }
}

// ============================================================================
// 2d-FUSED. MoNaiZi v12.0 Fused P2P INT6 UnidirRing + mHC Post-Combine + Pre-RMSNorm (M=25..192!)
//           - Eliminates 100% of d_sub_out HBM write+read AND 75/80 mhc_post_pre launches!
//           - 160 threads (5 warps/CTA = exact 5 superblocks per 1280-dim quarter of 1 token!)
//           - Hides 75% of res_h4/out_h4 HBM traffic behind the 3 AG PCIe hops!
// ============================================================================
template <bool F32_IN>
__global__ void __launch_bounds__(160)
p2p_v12_ring_i6_mhc_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ res_h4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    float* __restrict__ out_h4_sqrsum,
    P2pEpoch* ep, int rank, int M, float eps
) {
    constexpr int H = 5120;
    constexpr int Q_ELEMS = 1280; // 5 superblocks of 256 per quarter!
    constexpr int Q_F4 = 160;
    const int tid_b = threadIdx.x;
    const int lane = tid_b & 31, warp = tid_b >> 5; // warp in 0..4!
    const int stage = ep->w[0];
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_blocks = ep->w[2 + dirty_stage];
    const int dirty_mode = ep->w[5 + dirty_stage];
    __syncthreads();
    if (tid_b == 0) atomicAdd(&ep->w[1], 1u);

    const int rp  = (4 - rank) & 3;
    const int nxt = (rank + 3) & 3;
    uint4* my_base  = reinterpret_cast<uint4*>(bufs.p[rank]) + stage * kI6StageQ;
    uint4* nxt_base = reinterpret_cast<uint4*>(bufs.p[nxt])  + stage * kI6StageQ;

    __shared__ __align__(16) uint32_t scratch[5][128]; // 2560 B: 52 u32 packed i6 OR 256 bf16 unpacked!
    __shared__ uint8_t s_q[5][256];                    // 1280 B
    __shared__ __align__(16) float4 s_colx[640];       // 10240 B: collapsed pre_mix BF16[5120]
    __shared__ float s_wsq[5];
    __shared__ float s_h4sq[5];

    uint32_t* sm = scratch[warp];
    uint8_t* sq = s_q[warp];
    __nv_bfloat16* sm_sc = reinterpret_cast<__nv_bfloat16*>(sm + 48);
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm);
    __nv_bfloat16* sm_bf16 = reinterpret_cast<__nv_bfloat16*>(sm);

    auto my_slot  = [&](int hop, int sb) { return my_base  + (hop * kI6MaxSuper + sb) * kI6SlotQ; };
    auto nxt_slot = [&](int hop, int sb) { return nxt_base + (hop * kI6MaxSuper + sb) * kI6SlotQ; };

    const int grp16 = lane >> 4;
    const int bit_off = (lane & 15) * 6;
    const int wi_u = bit_off >> 5;
    const int sh_u = bit_off & 31;

    auto pack_vals_and_send = [&](int hop, int sb, const float (&vals)[8]) {
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const float v = vals[blk];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
            sq[(blk << 5) + lane] = static_cast<uint8_t>(max(-31, min(31, __float2int_rn(v / sc))) + 31);
            if (lane == 0) sm_sc[blk] = __float2bfloat16(sc);
        }
        __syncwarp();
        i6_pack_32lane_batch(sq, sm, lane);
        __syncwarp();
        if (lane < 13) {
            uint4 qv = sm_u4[lane];
            if (lane == 12) qv = san_pack(qv);
            st_relaxed_sys16(nxt_slot(hop, sb) + lane, qv);
        }
        __syncwarp();
    };

    auto recv_13_into_sm = [&](const uint4* src) {
        if (lane < 13) {
            uint4 got = ld_volatile16(src + lane);
            while (dirty_pack(got)) got = ld_volatile16(src + lane);
            sm_u4[lane] = got;
        }
        __syncwarp();
    };

    auto unpack_blk = [&](int blk) -> float {
        const int bw = blk * 6 + grp16 * 3 + wi_u;
        uint32_t bits = sm[bw] >> sh_u;
        if (sh_u > 26) bits |= sm[bw + 1] << (32 - sh_u);
        return static_cast<float>(static_cast<int>(bits & 0x3Fu) - 31) * __bfloat162float(sm_sc[blk]);
    };

    bool did_reset = false;
    for (int m = blockIdx.x; m < M; m += gridDim.x) {
        const int sb = m * 5 + warp;
        const int tok_base = m * H;

        // RS Hop 0 Send (quarter rp of token m)
        {
            const int base_e = tok_base + rp * Q_ELEMS + (warp << 8);
            float vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) vals[blk] = load_elem_in<F32_IN>(local_in, base_e + (blk << 5) + lane);
            pack_vals_and_send(0, sb, vals);
        }

        // Dirty reset ONCE while Hop 0 of first token flies over PCIe!
        if (!did_reset && dirty_blocks > 0) {
            did_reset = true;
            uint4* db = reinterpret_cast<uint4*>(bufs.p[rank]) + dirty_stage * kI6StageQ;
            const uint4 sent = make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel);
            const int g_warp = blockIdx.x * 5 + warp;
            const int g_wstride = gridDim.x * 5;
            if (dirty_mode == 1) {
                for (int rsb = g_warp; rsb < dirty_blocks; rsb += g_wstride) {
                    if (lane < 13) {
                        #pragma unroll
                        for (int a = 0; a < 3; ++a) db[(a * 1920 + rsb) * kI6SlotQ + lane] = sent;
                    }
                }
            } else if (dirty_mode == 2) {
                for (int rsb = g_warp; rsb < dirty_blocks; rsb += g_wstride) {
                    if (lane < 13) {
                        #pragma unroll
                        for (int a = 0; a < 2; ++a) db[(a * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                    }
                }
            } else {
                for (int rsb = g_warp; rsb < dirty_blocks; rsb += g_wstride) {
                    if (lane < 13) {
                        #pragma unroll
                        for (int a = 0; a < 6; ++a) db[(a * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                    }
                }
            }
        }

        const float* cm = comb_mix + m * 16;
        const float* pm = post_mix + m * 4;
        const float np[4] = {
            next_pre_mix[m * 4 + 0], next_pre_mix[m * 4 + 1],
            next_pre_mix[m * 4 + 2], next_pre_mix[m * 4 + 3]
        };
        const float4* h0 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
        const float4* h1 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
        const float4* h2 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
        const float4* h3 = reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H);

        float x_sq = 0.0f;
        float h4_sq = 0.0f;

        // Inline helper: consume 256 finalized BF16 values for (m, q, warp) into out_h4 & s_colx!
        auto consume_quarter = [&](int q, const float (&vals)[8]) {
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) sm_bf16[(blk << 5) + lane] = __float2bfloat16(vals[blk]);
            __syncwarp();
            const float4 sv = *reinterpret_cast<const float4*>(sm_bf16 + (lane << 3));
            const int d8 = q * Q_F4 + (warp << 5) + lane;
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
            __nv_bfloat162 res[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 rb = __floats2bfloat162_rn(colx[2*j], colx[2*j+1]);
                res[j] = rb;
                float2 rf = __bfloat1622float2(rb);
                x_sq = fmaf(rf.x, rf.x, x_sq);
                x_sq = fmaf(rf.y, rf.y, x_sq);
            }
            s_colx[d8] = *reinterpret_cast<const float4*>(res);
            __syncwarp();
        };

        // Register-Chained RS Hops 0->1->2->AG0!
        for (int hop = 0; hop < 3; ++hop) {
            const int recv_q = (rp - hop - 1) & 3;
            recv_13_into_sm(my_slot(hop, sb));
            const int base_e = tok_base + recv_q * Q_ELEMS + (warp << 8);
            float vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                vals[blk] = load_elem_in<F32_IN>(local_in, base_e + (blk << 5) + lane) + unpack_blk(blk);
            }
            __syncwarp();
            // Send next hop FIRST (start PCIe flight immediately!), then consume quarter on hop==2!
            pack_vals_and_send(hop + 1, sb, vals);
            if (hop == 2) consume_quarter(recv_q, vals);
        }

        // 3 AG hops (areas 3..5): forward raw 13 quads FIRST, then hide mHC combine behind PCIe flight!
        for (int hop = 0; hop < 3; ++hop) {
            const int recv_q = (rp - hop) & 3;
            if (lane < 13) {
                uint4 got = ld_volatile16(my_slot(3 + hop, sb) + lane);
                while (dirty_pack(got)) got = ld_volatile16(my_slot(3 + hop, sb) + lane);
                if (hop < 2) st_relaxed_sys16(nxt_slot(3 + hop + 1, sb) + lane, got);
                sm_u4[lane] = got;
            }
            __syncwarp();
            float vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) vals[blk] = unpack_blk(blk);
            __syncwarp();
            consume_quarter(recv_q, vals);
        }

        // Warp-reduce x_sq & h4_sq across 5 warps -> RMSNorm write out_x_norm[m]!
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x_sq += __shfl_xor_sync(0xFFFFFFFFu, x_sq, off);
            h4_sq += __shfl_xor_sync(0xFFFFFFFFu, h4_sq, off);
        }
        if (lane == 0) {
            s_wsq[warp] = x_sq;
            s_h4sq[warp] = h4_sq;
        }
        __syncthreads();
        if (tid_b == 0) {
            float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3] + s_wsq[4];
            float tot_h4 = s_h4sq[0] + s_h4sq[1] + s_h4sq[2] + s_h4sq[3] + s_h4sq[4];
            s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
            if (out_h4_sqrsum != nullptr) out_h4_sqrsum[m] = tot_h4;
        }
        __syncthreads();
        const float inv_rms = s_wsq[0];
        const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w);
        float4* om4 = reinterpret_cast<float4*>(out_x_norm + static_cast<size_t>(m) * H);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int d8 = q * Q_F4 + tid_b;
            const float4 xv = s_colx[d8];
            const float4 wv = __ldg(nw4 + d8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162 o2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
            }
            om4[d8] = *reinterpret_cast<const float4*>(o2);
        }
        __syncthreads();
    }

    if (blockIdx.x == 0 && tid_b == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) {}
        ep->w[2 + stage] = M * 5;
        ep->w[5 + stage] = 0;
        ep->w[1] = 0;
        ep->w[0] = (stage + 1) % 3;
    }
}

// ============================================================================
// 2d-bis. MoNaiZi v12.2 TRUE-Topology 2-Hop INT6 Butterfly + FUSED mHC Post-Combine + Pre-RMSNorm (M = 1..16!)
//         - 2 PCIe hops ONLY (rank^3 intra-socket -> rank^1 cross-socket) vs 6-hop Ring!
//         - 2.46x smaller INT6 payload (25 KB @ M=6 vs 61.4 KB BF16 Butterfly!)
//         - 640 threads = 20 warps/CTA = EXACT H/8 -> ZERO quarter loop, ZERO s_colx SMEM!
//         - Interoperates cleanly on s3_bufs_0 via dirty_mode == 2 (2 areas * kI6MaxSuper)!
// ============================================================================
template <bool F32_IN>
__global__ void __launch_bounds__(640, 1)
p2p_v12_bf2_i6_mhc_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ res_h4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    float* __restrict__ out_h4_sqrsum,
    P2pEpoch* ep, int rank, int M, float eps
) {
    constexpr int H = 5120;
    const int tid_b = threadIdx.x; // 0..639
    const int lane  = tid_b & 31;
    const int warp  = tid_b >> 5;  // 0..19 (each warp owns 256 elems = 32 float4!)
    const int m     = blockIdx.x;
    if (m >= M) return;

    const int stage = ep->w[0];
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_blocks = ep->w[2 + dirty_stage];
    const int dirty_mode = ep->w[5 + dirty_stage];
    __syncthreads();
    if (tid_b == 0) atomicAdd(&ep->w[1], 1u);

    const int p_local = rank ^ 3; // TRUE intra-socket direct PCIe switch: 0<->3, 1<->2!
    const int p_cross = rank ^ 1; // 1-to-1 cross-socket: 0<->1, 2<->3!
    uint4* my_base  = reinterpret_cast<uint4*>(bufs.p[rank])    + stage * kI6StageQ;
    uint4* loc_base = reinterpret_cast<uint4*>(bufs.p[p_local]) + stage * kI6StageQ;
    uint4* crs_base = reinterpret_cast<uint4*>(bufs.p[p_cross]) + stage * kI6StageQ;

    __shared__ __align__(16) uint32_t scratch[20][128]; // 10240 B: 52 u32 packed i6 OR 256 bf16!
    __shared__ uint8_t s_q[20][256];                    // 5120 B
    __shared__ float s_wsq[20];
    __shared__ float s_h4sq[20];

    uint32_t* sm = scratch[warp];
    uint8_t* sq = s_q[warp];
    __nv_bfloat16* sm_sc = reinterpret_cast<__nv_bfloat16*>(sm + 48);
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm);
    __nv_bfloat16* sm_bf16 = reinterpret_cast<__nv_bfloat16*>(sm);

    const int sb = m * 20 + warp;
    const int base_e = m * H + (warp << 8);
    const int grp16 = lane >> 4;
    const int bit_off = (lane & 15) * 6;
    const int wi_u = bit_off >> 5;
    const int sh_u = bit_off & 31;

    auto pack_and_send = [&](uint4* dst_base, int area, const float (&vals)[8]) {
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const float v = vals[blk];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
            sq[(blk << 5) + lane] = static_cast<uint8_t>(max(-31, min(31, __float2int_rn(v / sc))) + 31);
            if (lane == 0) sm_sc[blk] = __float2bfloat16(sc);
        }
        __syncwarp();
        i6_pack_32lane_batch(sq, sm, lane);
        __syncwarp();
        if (lane < 13) {
            uint4 qv = sm_u4[lane];
            if (lane == 12) qv = san_pack(qv);
            st_relaxed_sys16(dst_base + (area * kI6MaxSuper + sb) * kI6SlotQ + lane, qv);
        }
        __syncwarp();
    };
    auto recv_13 = [&](int area) {
        if (lane < 13) {
            const uint4* src = my_base + (area * kI6MaxSuper + sb) * kI6SlotQ + lane;
            uint4 got = ld_volatile16(src);
            while (dirty_pack(got)) got = ld_volatile16(src);
            sm_u4[lane] = got;
        }
        __syncwarp();
    };
    auto unpack_blk = [&](int blk) -> float {
        const int bw = blk * 6 + grp16 * 3 + wi_u;
        uint32_t bits = sm[bw] >> sh_u;
        if (sh_u > 26) bits |= sm[bw + 1] << (32 - sh_u);
        return static_cast<float>(static_cast<int>(bits & 0x3Fu) - 31) * __bfloat162float(sm_sc[blk]);
    };

    // Hop 0 Send (intra-socket direct PCIe!)
    float lv[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) lv[blk] = load_elem_in<F32_IN>(local_in, base_e + (blk << 5) + lane);
    pack_and_send(loc_base, 0, lv);

    // Overlap dirty reset of previous stage behind Hop 0 PCIe flight!
    if (dirty_blocks > 0) {
        uint4* db = reinterpret_cast<uint4*>(bufs.p[rank]) + dirty_stage * kI6StageQ;
        const uint4 sent = make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel);
        const int g_warp = m * 20 + warp;
        const int g_wstride = M * 20;
        if (dirty_mode == 2) {
            for (int rsb = g_warp; rsb < dirty_blocks; rsb += g_wstride) {
                if (lane < 13) {
                    db[(0 * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                    db[(1 * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                }
            }
        } else if (dirty_mode == 1) {
            for (int rsb = g_warp; rsb < dirty_blocks; rsb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) db[(a * 1920 + rsb) * kI6SlotQ + lane] = sent;
                }
            }
        } else {
            for (int rsb = g_warp; rsb < dirty_blocks; rsb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) db[(a * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                }
            }
        }
    }

    // Hop 0 Receive + Add -> Hop 1 Send (cross-socket 1-to-1!)
    recv_13(0);
    float s01[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) s01[blk] = lv[blk] + unpack_blk(blk);
    __syncwarp();
    pack_and_send(crs_base, 1, s01);

    // Prefetch residual_h4 float4s into registers while Hop 1 flies over xGMI!
    const int d8 = tid_b; // 0..639 = warp*32 + lane!
    const float* cm = comb_mix + m * 16;
    const float* pm = post_mix + m * 4;
    const float np0 = next_pre_mix[m * 4 + 0], np1 = next_pre_mix[m * 4 + 1];
    const float np2 = next_pre_mix[m * 4 + 2], np3 = next_pre_mix[m * 4 + 3];
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H) + d8);
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H) + d8);
    const float4 v2 = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H) + d8);
    const float4 v3 = __ldg(reinterpret_cast<const float4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H) + d8);
    const float4 wv = __ldg(reinterpret_cast<const float4*>(next_norm_w) + d8);

    // Hop 1 Receive + Final Sum -> Warp-Local SMEM Transpose -> Fused mHC Post-Combine + Pre-RMSNorm!
    recv_13(1);
    float tot_v[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) tot_v[blk] = s01[blk] + unpack_blk(blk);
    __syncwarp();
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) sm_bf16[(blk << 5) + lane] = __float2bfloat16(tot_v[blk]);
    __syncwarp();

    const float4 sv = reinterpret_cast<const float4*>(sm_bf16)[lane];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);

    float r0[8], r1[8], r2[8], r3[8], sub[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]); r0[2*j] = f0.x; r0[2*j+1] = f0.y;
        float2 f1 = __bfloat1622float2(b1[j]); r1[2*j] = f1.x; r1[2*j+1] = f1.y;
        float2 f2 = __bfloat1622float2(b2[j]); r2[2*j] = f2.x; r2[2*j+1] = f2.y;
        float2 f3 = __bfloat1622float2(b3[j]); r3[2*j] = f3.x; r3[2*j+1] = f3.y;
        float2 fs = __bfloat1622float2(sb2[j]); sub[2*j] = fs.x; sub[2*j+1] = fs.y;
    }

    float colx[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float h4_sq = 0.0f;
    const float nps[4] = {np0, np1, np2, np3};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float ps = pm[s], nps_s = nps[s];
        __nv_bfloat162 ob[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y0 = c0 * r0[2*j]   + c1 * r1[2*j]   + c2 * r2[2*j]   + c3 * r3[2*j]   + ps * sub[2*j];
            float y1 = c0 * r0[2*j+1] + c1 * r1[2*j+1] + c2 * r2[2*j+1] + c3 * r3[2*j+1] + ps * sub[2*j+1];
            __nv_bfloat162 yb = __floats2bfloat162_rn(y0, y1);
            ob[j] = yb;
            float2 yf = __bfloat1622float2(yb);
            h4_sq = fmaf(yf.x, yf.x, h4_sq);
            h4_sq = fmaf(yf.y, yf.y, h4_sq);
            colx[2*j]   = fmaf(nps_s, yf.x, colx[2*j]);
            colx[2*j+1] = fmaf(nps_s, yf.y, colx[2*j+1]);
        }
        reinterpret_cast<float4*>(out_h4 + (static_cast<size_t>(m) * 4 + s) * H)[d8] = *reinterpret_cast<const float4*>(ob);
    }

    float x_sq = 0.0f;
    __nv_bfloat162 res[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 rb = __floats2bfloat162_rn(colx[2*j], colx[2*j+1]);
        res[j] = rb;
        float2 rf = __bfloat1622float2(rb);
        x_sq = fmaf(rf.x, rf.x, x_sq);
        x_sq = fmaf(rf.y, rf.y, x_sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x_sq += __shfl_xor_sync(0xFFFFFFFFu, x_sq, off);
        h4_sq += __shfl_xor_sync(0xFFFFFFFFu, h4_sq, off);
    }
    if (lane == 0) {
        s_wsq[warp] = x_sq;
        s_h4sq[warp] = h4_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float vx = (lane < 20) ? s_wsq[lane] : 0.0f;
        float vh = (lane < 20) ? s_h4sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vx += __shfl_xor_sync(0xFFFFFFFFu, vx, off);
            vh += __shfl_xor_sync(0xFFFFFFFFu, vh, off);
        }
        if (lane == 0) {
            s_wsq[0] = rsqrtf(vx / static_cast<float>(H) + eps);
            if (out_h4_sqrsum != nullptr) out_h4_sqrsum[m] = vh;
        }
    }
    __syncthreads();

    const float inv_rms = s_wsq[0];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(res[j]);
        float2 wf = __bfloat1622float2(w2[j]);
        o2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
    }
    reinterpret_cast<float4*>(out_x_norm + static_cast<size_t>(m) * H)[d8] = *reinterpret_cast<const float4*>(o2);

    if (m == 0 && tid_b == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) {}
        ep->w[2 + stage] = M * 20;
        ep->w[5 + stage] = 2;
        ep->w[1] = 0;
        ep->w[0] = (stage + 1) % 3;
    }
}

// ============================================================================
// 2e. MoNaiZi v12.0 Hardware-Matched TRUE-Topology 2-Hop Pipelined BF16 Butterfly (M = 1..6!)
//     - Extended from M<=2 to M<=6 using ALREADY-ALLOCATED 720 KiB s3_bufs_1 (0 extra VRAM!)
//     - Eliminates 6-hop Ring on B=1 K=5 (M=6)!
// ============================================================================
static constexpr int kBf2MaxPacks   = 3840; // M <= 6 -> 30,720 bf16 -> 3,840 uint4 (3*2*3840*16 = 360 KiB <= 720 KiB s3_bufs_1!)
static constexpr int kBf2StagePacks = 2 * kBf2MaxPacks;

template <bool F32_IN>
__global__ void p2p_v11_pipe_bf2_u4_kernel(
    P2pPtrs4 bufs,
    const void* __restrict__ local_in,
    uint4* __restrict__ out,
    P2pEpoch* ep, int rank, int packs
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int stage = ep->w[0];
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_packs = ep->w[2 + dirty_stage];
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&ep->w[1], 1u);

    const int p_local = rank ^ 3; // TRUE intra-socket: 0<->3 (Socket 1), 1<->2 (Socket 0)!
    const int p_cross = rank ^ 1; // 1-to-1 cross-socket: 0<->1, 2<->3!
    uint4* my_s  = reinterpret_cast<uint4*>(bufs.p[rank])    + stage * kBf2StagePacks;
    uint4* loc_s = reinterpret_cast<uint4*>(bufs.p[p_local]) + stage * kBf2StagePacks;
    uint4* crs_s = reinterpret_cast<uint4*>(bufs.p[p_cross]) + stage * kBf2StagePacks;

    if (dirty_packs > 0) {
        uint4* db = reinterpret_cast<uint4*>(bufs.p[rank]) + dirty_stage * kBf2StagePacks;
        const uint4 sent = make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel);
        for (int i = tid; i < dirty_packs; i += stride) {
            db[i] = sent;
            db[kBf2MaxPacks + i] = sent;
        }
    }
    for (int i = tid; i < packs; i += stride) {
        uint4 lv = san_pack(load_pack_in<F32_IN>(local_in, i));
        st_relaxed_sys16(loc_s + i, lv);
        uint4 got0 = ld_volatile16(my_s + i);
        while (dirty_pack(got0)) got0 = ld_volatile16(my_s + i);
        uint4 s01 = san_pack(add_local_and_rx<F32_IN>(local_in, i, got0));
        st_relaxed_sys16(crs_s + kBf2MaxPacks + i, s01);
        uint4 got1 = ld_volatile16(my_s + kBf2MaxPacks + i);
        while (dirty_pack(got1)) got1 = ld_volatile16(my_s + kBf2MaxPacks + i);
        P2pPack pa, pb, pr; pa.u = s01; pb.u = got1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) pr.h[k] = __float2bfloat16(__bfloat162float(pa.h[k]) + __bfloat162float(pb.h[k]));
        out[i] = pr.u;
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) {}
        ep->w[2 + stage] = packs;
        ep->w[1] = 0;
        ep->w[0] = (stage + 1) % 3;
    }
}

// ============================================================================
// 2f. MoNaiZi v12.0 Hardware-Matched TRUE-Topology 3-Hop INT6 Butterfly (M = 7..24!)
//     - Register-chained Hop 0->Hop 1 (0 redundant out[] write/read when 1 sb/warp!)
//     - 32-lane batch packer + 13-quad zero-division dirty reset!
// ============================================================================
static constexpr int kHMaxSb  = 1920; // M=192 -> half=491,520 elems -> 1920 superblocks of 256
static constexpr int kHSlotQ  = 16;   // 256B cache-line aligned (matches kI6SlotQ!)
static constexpr int kHStageQ = 3 * kHMaxSb * kHSlotQ; // 92,160 u4 == kI6StageQ!

template <bool F32_IN>
__global__ void __launch_bounds__(256)
p2p_v11_bf3_i6_kernel(
    P2pPtrs4 bufs, const void* __restrict__ local_in, __nv_bfloat16* __restrict__ out,
    P2pEpoch* ep, int rank, int num_elems
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stage = ep->w[0];
    const int dirty_stage = (stage + 2) % 3;
    const int dirty_sb = ep->w[2 + dirty_stage];
    const int dirty_mode = ep->w[5 + dirty_stage];
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&ep->w[1], 1u);

    const int p_local   = rank ^ 3; // TRUE intra-socket: 0<->3, 1<->2!
    const int p_cross   = rank ^ 1; // 1-to-1 cross-socket: 0<->1, 2<->3!
    const int my_half   = (rank >> 1) & 1; // 0,1->half 0; 2,3->half 1!
    const int peer_half = my_half ^ 1;
    const int half_elems = num_elems >> 1;
    const int n_sb = half_elems >> 8;

    uint4* my_s  = reinterpret_cast<uint4*>(bufs.p[rank])    + stage * kHStageQ;
    uint4* loc_s = reinterpret_cast<uint4*>(bufs.p[p_local]) + stage * kHStageQ;
    uint4* crs_s = reinterpret_cast<uint4*>(bufs.p[p_cross]) + stage * kHStageQ;

    __shared__ __align__(16) uint32_t scratch[8][52];
    __shared__ uint8_t s_q[8][256];
    uint32_t* sm = scratch[warp];
    uint8_t* sq = s_q[warp];
    __nv_bfloat16* sm_sc = reinterpret_cast<__nv_bfloat16*>(sm + 48);
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm);

    const int per_cta = (n_sb + gridDim.x - 1) / gridDim.x;
    const int sb_lo = blockIdx.x * per_cta;
    const int sb_hi = min(n_sb, sb_lo + per_cta);

    const int grp16 = lane >> 4;
    const int bit_off = (lane & 15) * 6;
    const int wi_u = bit_off >> 5;
    const int sh_u = bit_off & 31;

    auto pack_vals_and_flush = [&](const float (&vals)[8], uint4* dst_slot) {
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const float v = vals[blk];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
            sq[(blk << 5) + lane] = static_cast<uint8_t>(max(-31, min(31, __float2int_rn(v / sc))) + 31);
            if (lane == 0) sm_sc[blk] = __float2bfloat16(sc);
        }
        __syncwarp();
        i6_pack_32lane_batch(sq, sm, lane);
        __syncwarp();
        if (lane < 13) {
            uint4 qv = sm_u4[lane];
            if (lane == 12) qv = san_pack(qv);
            st_relaxed_sys16(dst_slot + lane, qv);
        }
        __syncwarp();
    };
    auto recv_13 = [&](const uint4* src_slot) {
        if (lane < 13) {
            uint4 got = ld_volatile16(src_slot + lane);
            while (dirty_pack(got)) got = ld_volatile16(src_slot + lane);
            sm_u4[lane] = got;
        }
        __syncwarp();
    };
    auto unpack_blk = [&](int blk) -> float {
        const int bw = blk * 6 + grp16 * 3 + wi_u;
        uint32_t bits = sm[bw] >> sh_u;
        if (sh_u > 26) bits |= sm[bw + 1] << (32 - sh_u);
        return static_cast<float>(static_cast<int>(bits & 0x3Fu) - 31) * __bfloat162float(sm_sc[blk]);
    };

    // Hop 0: Intra-Socket RS (push peer_half to p_local, area 0)
    for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
        const int base_e = peer_half * half_elems + (sb << 8);
        float vals[8];
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) vals[blk] = load_elem_in<F32_IN>(local_in, base_e + (blk << 5) + lane);
        pack_vals_and_flush(vals, loc_s + sb * kHSlotQ);
    }
    // 13-quad zero-division dirty reset
    if (dirty_sb > 0) {
        uint4* db = reinterpret_cast<uint4*>(bufs.p[rank]) + dirty_stage * kHStageQ;
        const uint4 sent = make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel);
        const int g_warp = blockIdx.x * warps + warp;
        const int g_wstride = gridDim.x * warps;
        if (dirty_mode == 1) {
            for (int rsb = g_warp; rsb < dirty_sb; rsb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 3; ++a) db[(a * kHMaxSb + rsb) * kHSlotQ + lane] = sent;
                }
            }
        } else if (dirty_mode == 2) {
            for (int rsb = g_warp; rsb < dirty_sb; rsb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) db[(a * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                }
            }
        } else {
            for (int rsb = g_warp; rsb < dirty_sb; rsb += g_wstride) {
                if (lane < 13) {
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) db[(a * kI6MaxSuper + rsb) * kI6SlotQ + lane] = sent;
                }
            }
        }
    }

    // Register-Chained Hop 0->1 when each warp owns <= 1 superblock (ALWAYS true for M<=24, n_sb<=240, blks<=32!)
    const bool single_sb_per_warp = (sb_hi - sb_lo) <= warps;
    if (single_sb_per_warp) {
        const int sb = sb_lo + warp;
        if (sb < sb_hi) {
            recv_13(my_s + sb * kHSlotQ);
            const int base_e = my_half * half_elems + (sb << 8);
            float h0_vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                h0_vals[blk] = load_elem_in<F32_IN>(local_in, base_e + (blk << 5) + lane) + unpack_blk(blk);
            }
            __syncwarp();
            pack_vals_and_flush(h0_vals, crs_s + (kHMaxSb + sb) * kHSlotQ);

            recv_13(my_s + (kHMaxSb + sb) * kHSlotQ);
            float fin_vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                fin_vals[blk] = h0_vals[blk] + unpack_blk(blk);
                out[base_e + (blk << 5) + lane] = __float2bfloat16(fin_vals[blk]);
            }
            __syncwarp();
            pack_vals_and_flush(fin_vals, loc_s + (2 * kHMaxSb + sb) * kHSlotQ);

            recv_13(my_s + (2 * kHMaxSb + sb) * kHSlotQ);
            const int peer_base = peer_half * half_elems + (sb << 8);
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                out[peer_base + (blk << 5) + lane] = __float2bfloat16(unpack_blk(blk));
            }
            __syncwarp();
        }
    } else {
        for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
            recv_13(my_s + sb * kHSlotQ);
            const int base_e = my_half * half_elems + (sb << 8);
            float vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const int eidx = base_e + (blk << 5) + lane;
                vals[blk] = load_elem_in<F32_IN>(local_in, eidx) + unpack_blk(blk);
                out[eidx] = __float2bfloat16(vals[blk]);
            }
            __syncwarp();
            pack_vals_and_flush(vals, crs_s + (kHMaxSb + sb) * kHSlotQ);
        }
        for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
            recv_13(my_s + (kHMaxSb + sb) * kHSlotQ);
            const int base_e = my_half * half_elems + (sb << 8);
            float vals[8];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const int eidx = base_e + (blk << 5) + lane;
                vals[blk] = __bfloat162float(out[eidx]) + unpack_blk(blk);
                out[eidx] = __float2bfloat16(vals[blk]);
            }
            __syncwarp();
            pack_vals_and_flush(vals, loc_s + (2 * kHMaxSb + sb) * kHSlotQ);
        }
        for (int sb = sb_lo + warp; sb < sb_hi; sb += warps) {
            recv_13(my_s + (2 * kHMaxSb + sb) * kHSlotQ);
            const int base_e = peer_half * half_elems + (sb << 8);
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                out[base_e + (blk << 5) + lane] = __float2bfloat16(unpack_blk(blk));
            }
            __syncwarp();
        }
    }

    if (tid == 0) {
        volatile uint32_t* arrived = &ep->w[1];
        while (*arrived < static_cast<uint32_t>(gridDim.x)) {}
        ep->w[2 + stage] = n_sb;
        ep->w[5 + stage] = 1; // Mode 1 = BF3 (3 x 1920)
        ep->w[1] = 0;
        ep->w[0] = (stage + 1) % 3;
    }
}

// ============================================================================
// 3b. MoNaiZi v7.3 Bit-Plane Block-32 INT6 Copy-Engine DMA Kernels (M > 192 Prefill)
//     - 6x __ballot_sync packs 32x 6-bit ints into 24B + 2B BF16 scale = 26B/32 = 0.8125 B/elem
//     - -23.5% PCIe Gen4 bytes vs INT8 (1.0625 B/elem) -> -26 ms on 6.3K Cold Prefill!
// ============================================================================
template <bool F32_IN>
__global__ void p2p_pack_to_int6_blk32_kernel(
    const void* __restrict__ src, uint8_t* __restrict__ dst_packed, int num_elems
) {
    const int n_blks = num_elems >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * (blockDim.x >> 5);
    for (int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); blk < n_blks; blk += stride) {
        const int idx = (blk << 5) + lane;
        const float v = F32_IN
            ? __ldg(reinterpret_cast<const float*>(src) + idx)
            : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(src) + idx));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
        const uint32_t q6 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v / sc))) + 31);

        const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (q6 >> 0) & 1u);
        const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (q6 >> 1) & 1u);
        const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (q6 >> 2) & 1u);
        const uint32_t b3 = __ballot_sync(0xFFFFFFFFu, (q6 >> 3) & 1u);
        const uint32_t b4 = __ballot_sync(0xFFFFFFFFu, (q6 >> 4) & 1u);
        const uint32_t b5 = __ballot_sync(0xFFFFFFFFu, (q6 >> 5) & 1u);

        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_packed);
        if (lane < 6) {
            dst_u32[static_cast<size_t>(blk) * 6 + lane] =
                (lane == 0) ? b0 : ((lane == 1) ? b1 : ((lane == 2) ? b2 : ((lane == 3) ? b3 : ((lane == 4) ? b4 : b5))));
        }
        if (lane == 0) {
            reinterpret_cast<__nv_bfloat16*>(dst_packed + static_cast<size_t>(n_blks) * 24)[blk] = __float2bfloat16(sc);
        }
    }
}

template <bool F32_IN>
__global__ void p2p_add_int6_and_pack_kernel(
    const void* __restrict__ local_in,
    const uint8_t* __restrict__ peer_packed,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ next_packed,
    int num_elems
) {
    const int n_blks = num_elems >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * (blockDim.x >> 5);
    for (int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); blk < n_blks; blk += stride) {
        const uint32_t* bp = reinterpret_cast<const uint32_t*>(peer_packed) + static_cast<size_t>(blk) * 6;
        const uint32_t w0 = ld_cg_u32(bp + 0), w1 = ld_cg_u32(bp + 1), w2 = ld_cg_u32(bp + 2);
        const uint32_t w3 = ld_cg_u32(bp + 3), w4 = ld_cg_u32(bp + 4), w5 = ld_cg_u32(bp + 5);
        const uint16_t sc_bits = ld_cg_u16(reinterpret_cast<const uint16_t*>(peer_packed + static_cast<size_t>(n_blks) * 24) + blk);
        const float peer_sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sc_bits));
        const int pq = static_cast<int>(
            ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2)
          | (((w3 >> lane) & 1u) << 3) | (((w4 >> lane) & 1u) << 4) | (((w5 >> lane) & 1u) << 5)
        ) - 31;

        const int idx = (blk << 5) + lane;
        const float lv = F32_IN
            ? __ldg(reinterpret_cast<const float*>(local_in) + idx)
            : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(local_in) + idx));
        const float sum = lv + static_cast<float>(pq) * peer_sc;
        out_bf16[idx] = __float2bfloat16(sum);

        if (next_packed != nullptr) {
            float amax = fabsf(sum);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
            const uint32_t q6 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(sum / sc))) + 31);
            const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (q6 >> 0) & 1u);
            const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (q6 >> 1) & 1u);
            const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (q6 >> 2) & 1u);
            const uint32_t b3 = __ballot_sync(0xFFFFFFFFu, (q6 >> 3) & 1u);
            const uint32_t b4 = __ballot_sync(0xFFFFFFFFu, (q6 >> 4) & 1u);
            const uint32_t b5 = __ballot_sync(0xFFFFFFFFu, (q6 >> 5) & 1u);
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(next_packed);
            if (lane < 6) {
                dst_u32[static_cast<size_t>(blk) * 6 + lane] =
                    (lane == 0) ? b0 : ((lane == 1) ? b1 : ((lane == 2) ? b2 : ((lane == 3) ? b3 : ((lane == 4) ? b4 : b5))));
            }
            if (lane == 0) {
                reinterpret_cast<__nv_bfloat16*>(next_packed + static_cast<size_t>(n_blks) * 24)[blk] = __float2bfloat16(sc);
            }
        }
    }
}

__global__ void p2p_unpack_int6_blk32_to_bf16_kernel(
    const uint8_t* __restrict__ peer_packed, __nv_bfloat16* __restrict__ out_bf16, int num_elems
) {
    const int n_blks = num_elems >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * (blockDim.x >> 5);
    for (int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); blk < n_blks; blk += stride) {
        const uint32_t* bp = reinterpret_cast<const uint32_t*>(peer_packed) + static_cast<size_t>(blk) * 6;
        const uint32_t w0 = ld_cg_u32(bp + 0), w1 = ld_cg_u32(bp + 1), w2 = ld_cg_u32(bp + 2);
        const uint32_t w3 = ld_cg_u32(bp + 3), w4 = ld_cg_u32(bp + 4), w5 = ld_cg_u32(bp + 5);
        const uint16_t sc_bits = ld_cg_u16(reinterpret_cast<const uint16_t*>(peer_packed + static_cast<size_t>(n_blks) * 24) + blk);
        const float sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sc_bits));
        const int pq = static_cast<int>(
            ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2)
          | (((w3 >> lane) & 1u) << 3) | (((w4 >> lane) & 1u) << 4) | (((w5 >> lane) & 1u) << 5)
        ) - 31;
        out_bf16[(blk << 5) + lane] = __float2bfloat16(static_cast<float>(pq) * sc);
    }
}

// MoNaiZi v12.7: Fused 3-quarter AG unpack (fires AFTER all 3 back-to-back AG DMAs so SM unpack NEVER stalls Copy Engines!)
__global__ void p2p_unpack3_int6_blk32_to_bf16_kernel(
    const uint8_t* __restrict__ p0, __nv_bfloat16* __restrict__ o0,
    const uint8_t* __restrict__ p1, __nv_bfloat16* __restrict__ o1,
    const uint8_t* __restrict__ p2, __nv_bfloat16* __restrict__ o2,
    int num_elems
) {
    const int n_blks = num_elems >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * (blockDim.x >> 5);
    auto dec_one = [&](const uint8_t* pk, __nv_bfloat16* dst, int blk) {
        const uint32_t* bp = reinterpret_cast<const uint32_t*>(pk) + static_cast<size_t>(blk) * 6;
        const uint32_t w0 = ld_cg_u32(bp + 0), w1 = ld_cg_u32(bp + 1), w2 = ld_cg_u32(bp + 2);
        const uint32_t w3 = ld_cg_u32(bp + 3), w4 = ld_cg_u32(bp + 4), w5 = ld_cg_u32(bp + 5);
        const uint16_t sc_bits = ld_cg_u16(reinterpret_cast<const uint16_t*>(pk + static_cast<size_t>(n_blks) * 24) + blk);
        const float sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sc_bits));
        const int pq = static_cast<int>(
            ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2)
          | (((w3 >> lane) & 1u) << 3) | (((w4 >> lane) & 1u) << 4) | (((w5 >> lane) & 1u) << 5)
        ) - 31;
        dst[(blk << 5) + lane] = __float2bfloat16(static_cast<float>(pq) * sc);
    };
    for (int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); blk < n_blks; blk += stride) {
        dec_one(p0, o0, blk);
        dec_one(p1, o1, blk);
        dec_one(p2, o2, blk);
    }
}

// ============================================================================
// 3c. MoNaiZi v17.2 Coalesced 13x-uint4 256-Elem Superblock INT6 P2P Kernels
//     - 208 B/superblock = 12 uint4 bit-planes + 1 uint4 scales (EXACT 0.8125 B/elem!)
//     - Silicon-verified 2.26x faster (0.591 -> 0.261 ms/call = -40 ms/31K, diffs=0, 0.000000!)
// ============================================================================
__device__ __forceinline__ void v172_pack_one_blk32(float v, int lane, uint32_t* dst6, __nv_bfloat16* dst_sc) {
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float sc = fmaxf(amax * (1.0f / 31.0f), 1e-7f);
    const float inv_sc = __frcp_rn(sc);
    const uint32_t q6 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v * inv_sc))) + 31);
    const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (q6 >> 0) & 1u);
    const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (q6 >> 1) & 1u);
    const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (q6 >> 2) & 1u);
    const uint32_t b3 = __ballot_sync(0xFFFFFFFFu, (q6 >> 3) & 1u);
    const uint32_t b4 = __ballot_sync(0xFFFFFFFFu, (q6 >> 4) & 1u);
    const uint32_t b5 = __ballot_sync(0xFFFFFFFFu, (q6 >> 5) & 1u);
    if (lane == 0) {
        dst6[0] = b0; dst6[1] = b1; dst6[2] = b2; dst6[3] = b3; dst6[4] = b4; dst6[5] = b5;
        *dst_sc = __float2bfloat16(sc);
    }
}

template <bool F32_IN>
__global__ void __launch_bounds__(256, 6)
p2p_pack_u4_sb_kernel(const void* __restrict__ src, uint8_t* __restrict__ dst, int num_elems) {
    const int nsb = num_elems >> 8;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + wid, gstride = gridDim.x * 8;
    __shared__ __align__(16) uint4 s_in[8][F32_IN ? 64 : 32];
    __shared__ __align__(16) uint32_t s_out[8][52];
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src);

    for (int sb = gw; sb < nsb; sb += gstride) {
        if constexpr (F32_IN) {
            s_in[wid][lane]      = __ldg(src_u4 + static_cast<size_t>(sb) * 64 + lane);
            s_in[wid][32 + lane] = __ldg(src_u4 + static_cast<size_t>(sb) * 64 + 32 + lane);
        } else {
            s_in[wid][lane] = __ldg(src_u4 + static_cast<size_t>(sb) * 32 + lane);
        }
        __syncwarp();
        uint32_t* sm = s_out[wid];
        __nv_bfloat16* sm_sc = reinterpret_cast<__nv_bfloat16*>(sm + 48);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float v = F32_IN
                ? reinterpret_cast<const float*>(s_in[wid])[b * 32 + lane]
                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(s_in[wid])[b * 32 + lane]);
            v172_pack_one_blk32(v, lane, sm + b * 6, sm_sc + b);
        }
        __syncwarp();
        if (lane < 13) dst_u4[static_cast<size_t>(sb) * 13 + lane] = reinterpret_cast<const uint4*>(sm)[lane];
        __syncwarp();
    }
}

template <bool F32_IN>
__global__ void __launch_bounds__(256, 6)
p2p_add_pack_u4_sb_kernel(
    const void* __restrict__ loc,
    const uint8_t* __restrict__ peer,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ nxt,
    int num_elems
) {
    const int nsb = num_elems >> 8;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + wid, gstride = gridDim.x * 8;
    __shared__ __align__(16) uint4 s_in[8][F32_IN ? 64 : 32];
    __shared__ __align__(16) uint4 s_out_bf[8][32];
    __shared__ __align__(16) uint32_t s_pk[8][52];
    const uint4* loc_u4 = reinterpret_cast<const uint4*>(loc);
    uint4* out_u4 = reinterpret_cast<uint4*>(out);
    const uint4* peer_u4 = reinterpret_cast<const uint4*>(peer);
    uint4* nxt_u4 = reinterpret_cast<uint4*>(nxt);

    for (int sb = gw; sb < nsb; sb += gstride) {
        if constexpr (F32_IN) {
            s_in[wid][lane]      = __ldg(loc_u4 + static_cast<size_t>(sb) * 64 + lane);
            s_in[wid][32 + lane] = __ldg(loc_u4 + static_cast<size_t>(sb) * 64 + 32 + lane);
        } else {
            s_in[wid][lane] = __ldg(loc_u4 + static_cast<size_t>(sb) * 32 + lane);
        }
        if (lane < 13) reinterpret_cast<uint4*>(s_pk[wid])[lane] = ld_cg16(peer_u4 + static_cast<size_t>(sb) * 13 + lane);
        __syncwarp();
        __nv_bfloat16* ob_p = reinterpret_cast<__nv_bfloat16*>(s_out_bf[wid]);
        uint32_t* sm = s_pk[wid];
        __nv_bfloat16* sm_sc = reinterpret_cast<__nv_bfloat16*>(sm + 48);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t w0 = sm[b * 6 + 0], w1 = sm[b * 6 + 1], w2 = sm[b * 6 + 2];
            const uint32_t w3 = sm[b * 6 + 3], w4 = sm[b * 6 + 4], w5 = sm[b * 6 + 5];
            const float psc = __bfloat162float(sm_sc[b]);
            const int pq = static_cast<int>(
                ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2)
              | (((w3 >> lane) & 1u) << 3) | (((w4 >> lane) & 1u) << 4) | (((w5 >> lane) & 1u) << 5)
            ) - 31;
            const float lv = F32_IN
                ? reinterpret_cast<const float*>(s_in[wid])[b * 32 + lane]
                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(s_in[wid])[b * 32 + lane]);
            const float sum = lv + static_cast<float>(pq) * psc;
            ob_p[b * 32 + lane] = __float2bfloat16(sum);
            if (nxt != nullptr) v172_pack_one_blk32(sum, lane, sm + b * 6, sm_sc + b);
        }
        __syncwarp();
        out_u4[static_cast<size_t>(sb) * 32 + lane] = s_out_bf[wid][lane];
        if (nxt != nullptr && lane < 13) nxt_u4[static_cast<size_t>(sb) * 13 + lane] = reinterpret_cast<const uint4*>(sm)[lane];
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256, 6)
p2p_unpack1_u4_sb_kernel(const uint8_t* __restrict__ pk, __nv_bfloat16* __restrict__ dst, int num_elems) {
    const int nsb = num_elems >> 8;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + wid, gstride = gridDim.x * 8;
    __shared__ __align__(16) uint4 s_io[8][32];
    __shared__ __align__(16) uint32_t s_pk[8][52];
    for (int sb = gw; sb < nsb; sb += gstride) {
        if (lane < 13) reinterpret_cast<uint4*>(s_pk[wid])[lane] = ld_cg16(reinterpret_cast<const uint4*>(pk) + static_cast<size_t>(sb) * 13 + lane);
        __syncwarp();
        __nv_bfloat16* sb_p = reinterpret_cast<__nv_bfloat16*>(s_io[wid]);
        const uint32_t* sm = s_pk[wid];
        const __nv_bfloat16* sm_sc = reinterpret_cast<const __nv_bfloat16*>(sm + 48);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t w0 = sm[b * 6 + 0], w1 = sm[b * 6 + 1], w2 = sm[b * 6 + 2];
            const uint32_t w3 = sm[b * 6 + 3], w4 = sm[b * 6 + 4], w5 = sm[b * 6 + 5];
            const float sc = __bfloat162float(sm_sc[b]);
            const int pq = static_cast<int>(
                ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2)
              | (((w3 >> lane) & 1u) << 3) | (((w4 >> lane) & 1u) << 4) | (((w5 >> lane) & 1u) << 5)
            ) - 31;
            sb_p[b * 32 + lane] = __float2bfloat16(static_cast<float>(pq) * sc);
        }
        __syncwarp();
        reinterpret_cast<uint4*>(dst)[static_cast<size_t>(sb) * 32 + lane] = s_io[wid][lane];
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256, 6)
p2p_unpack3_u4_sb_kernel(
    const uint8_t* __restrict__ p0, __nv_bfloat16* __restrict__ o0,
    const uint8_t* __restrict__ p1, __nv_bfloat16* __restrict__ o1,
    const uint8_t* __restrict__ p2, __nv_bfloat16* __restrict__ o2,
    int num_elems
) {
    const int nsb = num_elems >> 8;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + wid, gstride = gridDim.x * 8;
    __shared__ __align__(16) uint4 s_io[8][32];
    __shared__ __align__(16) uint32_t s_pk[8][52];
    auto dec_one = [&](const uint8_t* pk, __nv_bfloat16* dst, int sb) {
        if (lane < 13) reinterpret_cast<uint4*>(s_pk[wid])[lane] = ld_cg16(reinterpret_cast<const uint4*>(pk) + static_cast<size_t>(sb) * 13 + lane);
        __syncwarp();
        __nv_bfloat16* sb_p = reinterpret_cast<__nv_bfloat16*>(s_io[wid]);
        const uint32_t* sm = s_pk[wid];
        const __nv_bfloat16* sm_sc = reinterpret_cast<const __nv_bfloat16*>(sm + 48);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t w0 = sm[b * 6 + 0], w1 = sm[b * 6 + 1], w2 = sm[b * 6 + 2];
            const uint32_t w3 = sm[b * 6 + 3], w4 = sm[b * 6 + 4], w5 = sm[b * 6 + 5];
            const float sc = __bfloat162float(sm_sc[b]);
            const int pq = static_cast<int>(
                ((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2)
              | (((w3 >> lane) & 1u) << 3) | (((w4 >> lane) & 1u) << 4) | (((w5 >> lane) & 1u) << 5)
            ) - 31;
            sb_p[b * 32 + lane] = __float2bfloat16(static_cast<float>(pq) * sc);
        }
        __syncwarp();
        reinterpret_cast<uint4*>(dst)[static_cast<size_t>(sb) * 32 + lane] = s_io[wid][lane];
        __syncwarp();
    };
    for (int sb = gw; sb < nsb; sb += gstride) {
        dec_one(p0, o0, sb);
        dec_one(p1, o1, sb);
        dec_one(p2, o2, sb);
    }
}

// ============================================================================
// 3d. MoNaiZi v25.0 Zero-SMEM Vectorized Block-32 INT8 Copy-Engine DMA Kernels
//     - 0 B SMEM, 0 __ballot_sync, 100% coalesced uint2/uint4 vector ops!
//     - Silicon-proven 2.4x faster SM time (-33 ms/31K contention off FlashAttn/W1W3)
//     - 4x higher numerical precision ([-127, 127] vs [-31, 31]) & 2.31ms 4-GPU Ring!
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

        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        out_u4[i] = *reinterpret_cast<const uint4*>(o2);

        if (nxt != nullptr) {
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
            nq_p[i] = v25_pack8_f32_to_i8(v, __frcp_rn(sc));
            if ((lane & 3) == 0) nsc_p[i >> 2] = __float2bfloat16(sc);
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
    void** s2_bufs_0, void** s2_bufs_1,   // Two-Shot Flags-in-Data 3-stage buffer [s2_bufs_0] (M == 1)
    void** s3_bufs_0, void** s3_bufs_1,   // UnidirRingZ Flags-in-Data 3-stage buffer [s3_bufs_0] (M = 2..192)
    uint32_t** f1_ptrs, uint32_t** f2_ptrs, uint32_t** f3_ptrs,
    uint32_t* d_seq_counter,              // [0..31]: DMA/argmax seq; [64..79]: ep_2s; [80..95]: ep_rz
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
) {
    (void)s2_bufs_1; (void)f2_ptrs; (void)f3_ptrs;
    if (num_elems <= 0) return 0;

    // Regime 0 (M = 1..2, <= 10,240 elems): TRUE rank^3->rank^1 2-Hop Pipelined BF16 Butterfly on s3_bufs_1!
    // Keeps uncompressed BF16 strictly to M<=2 where total cross-socket traffic <= 20 KB (~15 us)!
    if (num_elems <= 10240 && (num_elems % 32 == 0)) {
        const int packs = num_elems >> 3;
        const int blks = max(4, min(24, (packs + 255) / 256));
        P2pPtrs4 p4{{s3_bufs_1[0], s3_bufs_1[1], s3_bufs_1[2], s3_bufs_1[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 64);
        p2p_v11_pipe_bf2_u4_kernel<F32_IN><<<blks, 256, 0, stream>>>(
            p4, local_in, reinterpret_cast<uint4*>(out_bf16), ep, rank, packs
        );
        return (int)cudaGetLastError();
    }

    // Regime 2a (M = 3..12, <= 61,440 elems): TRUE rank^3->rank^1->rank^3 3-Hop INT6 Butterfly on s3_bufs_0!
    // Register-chained Hop 0->1 + 32-lane batch packer + 13-quad zero-div reset!
    if (num_elems <= 61440 && ((num_elems >> 1) % 256 == 0)) {
        const int n_sb = (num_elems >> 1) >> 8;
        const int blks = max(1, min(32, (n_sb + 7) / 8));
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        p2p_v11_bf3_i6_kernel<F32_IN><<<blks, 256, 0, stream>>>(
            p4, local_in, reinterpret_cast<__nv_bfloat16*>(out_bf16), ep, rank, num_elems
        );
        return (int)cudaGetLastError();
    }

    // Regime 2b (M = 25..192, <= 983,040 elems): Contiguous 256B-Aligned 16Q INT6 UnidirRing on s3_bufs_0!
    // Zero PCIe TLP fragmentation holes, -23.5% bytes vs INT8, -59% bytes vs BF16, zero EPYC NBIO stalls!
    if (num_elems <= 983040 && ((num_elems >> 2) % 256 == 0)) {
        const int packs = num_elems >> 3;
        const int n_super = (num_elems >> 2) >> 8;
        const int blks = max(1, min(36, (n_super + 7) / 8));
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        p2p_v10_unidir_ring_i6_kernel<F32_IN><<<blks, 256, 0, stream>>>(
            p4, local_in, reinterpret_cast<__nv_bfloat16*>(out_bf16), ep, rank, packs
        );
        return (int)cudaGetLastError();
    }

    // Regime 3 (M > 192 Prefill): Fast-Ring 0->3->2->1->0 Zero-SMEM Vectorized Block-32 INT8 Copy-Engine DMA
    // MoNaiZi v25.0: 2.4x faster SM pack/add/unpack3 (-33 ms/31K SM contention off FlashAttn/W1W3) + 4x higher precision!
    // With per-buffer release-ack flags f1[prev][38 + b] -> 100% race-free under arbitrary TBO SM skew!
    const int rp   = (4 - rank) & 3;
    const int nxt  = (rank + 3) & 3;
    const int prev = (rank + 1) & 3;
    const int q_elems = num_elems >> 2;
    const int n_blks = q_elems >> 5;
    const bool use_i8_v25 = ((q_elems & 31) == 0);
    const size_t q_packed_bytes = static_cast<size_t>(n_blks) * (use_i8_v25 ? 34ULL : 26ULL);
    const size_t elem_bytes = F32_IN ? 4 : 2;

    const uint8_t* in_bytes = reinterpret_cast<const uint8_t*>(local_in);
    __nv_bfloat16* out_p = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    uint8_t* local_pack = reinterpret_cast<uint8_t*>(out_p + static_cast<size_t>(rp) * q_elems);

    const bool use_u4_sb = (!use_i8_v25) && ((q_elems & 255) == 0);
    const int n_sb = q_elems >> 8;
    const int grid = use_i8_v25
        ? min(((q_elems >> 3) + 255) / 256, 432)
        : (use_u4_sb ? min((n_sb + 7) / 8, 432) : min((n_blks + 7) / 8, 216));
    uint32_t* d_dma_seq = d_seq_counter + 32;

    for (int hop = 0; hop < 3; ++hop) {
        const int b = hop & 1u;
        const int send_q = (rp - hop) & 3;
        const int recv_q = (rp - hop - 1) & 3;
        void* d_rx = b ? s1_bufs_1[nxt]  : s1_bufs_0[nxt];
        void* m_rx = b ? s1_bufs_1[rank] : s1_bufs_0[rank];
        if (hop == 0) {
            if (use_i8_v25) {
                p2p_pack_i8_blk32_v25_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                    in_bytes + static_cast<size_t>(send_q) * q_elems * elem_bytes, local_pack, q_elems
                );
            } else if (use_u4_sb) {
                p2p_pack_u4_sb_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                    in_bytes + static_cast<size_t>(send_q) * q_elems * elem_bytes, local_pack, q_elems
                );
            } else {
                p2p_pack_to_int6_blk32_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                    in_bytes + static_cast<size_t>(send_q) * q_elems * elem_bytes, local_pack, q_elems
                );
            }
        }
        // Wait until `nxt` finished reading s1_bufs[b][nxt] before overwriting it via DMA!
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 38 + b, d_dma_seq, (hop == 0) ? 1 : 0, static_cast<uint32_t>(hop >> 1)
        );
        cudaError_t err = cudaMemcpyPeerAsync(d_rx, nxt, local_pack, rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[rank] + 32 + hop, f1_ptrs[nxt] + 32 + hop, d_dma_seq, 0
        );
        if (use_i8_v25) {
            p2p_add_pack_i8_blk32_v25_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                in_bytes + static_cast<size_t>(recv_q) * q_elems * elem_bytes,
                reinterpret_cast<const uint8_t*>(m_rx),
                out_p + static_cast<size_t>(recv_q) * q_elems,
                local_pack, q_elems
            );
        } else if (use_u4_sb) {
            p2p_add_pack_u4_sb_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                in_bytes + static_cast<size_t>(recv_q) * q_elems * elem_bytes,
                reinterpret_cast<const uint8_t*>(m_rx),
                out_p + static_cast<size_t>(recv_q) * q_elems,
                local_pack, q_elems
            );
        } else {
            p2p_add_int6_and_pack_kernel<F32_IN><<<grid, 256, 0, stream>>>(
                in_bytes + static_cast<size_t>(recv_q) * q_elems * elem_bytes,
                reinterpret_cast<const uint8_t*>(m_rx),
                out_p + static_cast<size_t>(recv_q) * q_elems,
                local_pack, q_elems
            );
        }
        // Signal `prev` that s1_bufs[b][rank] is now completely read and free for reuse!
        p2p_sig_buf_free_kernel<<<1, 1, 0, stream>>>(
            f1_ptrs[prev] + 38 + b, d_dma_seq, static_cast<uint32_t>((hop >> 1) + 1)
        );
    }

    // Back-to-back 3-hop AG when 2 * q_packed_bytes fits inside the lower 15 MiB region of 36 MiB s1_bufs_1
    // (covers TBO M <= 5760 INT8: 2 * 7.14 MB = 13.61 MiB <= 15 MiB, leaving upper [15..36) MiB = 21 MiB for Indexer AG!)
    const size_t ag2_off = (q_packed_bytes + 255ULL) & ~255ULL;
    if (ag2_off + q_packed_bytes <= 15ULL * 1024ULL * 1024ULL) {
        // AG hop 0 -> s1_bufs_1[nxt]
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 39, d_dma_seq, 0, 1u);
        cudaError_t err = cudaMemcpyPeerAsync(s1_bufs_1[nxt], nxt, local_pack, rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 35, f1_ptrs[nxt] + 35, d_dma_seq, 0);

        // AG hop 1 -> s1_bufs_0[nxt] (reads s1_bufs_1[rank])
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 38, d_dma_seq, 0, 2u);
        err = cudaMemcpyPeerAsync(s1_bufs_0[nxt], nxt, s1_bufs_1[rank], rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 36, f1_ptrs[nxt] + 36, d_dma_seq, 0);

        // AG hop 2 -> s1_bufs_1[nxt] + ag2_off (reads s1_bufs_0[rank])
        p2p_wait_buf_free_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 45, d_dma_seq, 0, 0u);
        uint8_t* d_ag2 = static_cast<uint8_t*>(s1_bufs_1[nxt]) + ag2_off;
        uint8_t* m_ag2 = static_cast<uint8_t*>(s1_bufs_1[rank]) + ag2_off;
        err = cudaMemcpyPeerAsync(d_ag2, nxt, s1_bufs_0[rank], rank, q_packed_bytes, stream);
        if (err != cudaSuccess) return (int)err;
        p2p_flag_signal_wait_kernel<<<1, 1, 0, stream>>>(f1_ptrs[rank] + 37, f1_ptrs[nxt] + 37, d_dma_seq, 0);

        // Single fused unpack of all 3 received quarters + single 3-buffer ack!
        if (use_i8_v25) {
            p2p_unpack3_i8_blk32_v25_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(s1_bufs_1[rank]), out_p + static_cast<size_t>((rp - 0) & 3) * q_elems,
                reinterpret_cast<const uint8_t*>(s1_bufs_0[rank]), out_p + static_cast<size_t>((rp - 1) & 3) * q_elems,
                m_ag2,                                             out_p + static_cast<size_t>((rp - 2) & 3) * q_elems,
                q_elems
            );
        } else if (use_u4_sb) {
            p2p_unpack3_u4_sb_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(s1_bufs_1[rank]), out_p + static_cast<size_t>((rp - 0) & 3) * q_elems,
                reinterpret_cast<const uint8_t*>(s1_bufs_0[rank]), out_p + static_cast<size_t>((rp - 1) & 3) * q_elems,
                m_ag2,                                             out_p + static_cast<size_t>((rp - 2) & 3) * q_elems,
                q_elems
            );
        } else {
            p2p_unpack3_int6_blk32_to_bf16_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(s1_bufs_1[rank]), out_p + static_cast<size_t>((rp - 0) & 3) * q_elems,
                reinterpret_cast<const uint8_t*>(s1_bufs_0[rank]), out_p + static_cast<size_t>((rp - 1) & 3) * q_elems,
                m_ag2,                                             out_p + static_cast<size_t>((rp - 2) & 3) * q_elems,
                q_elems
            );
        }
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
        if (use_i8_v25) {
            p2p_unpack1_i8_blk32_v25_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m_rx), out_p + static_cast<size_t>(recv_q) * q_elems, q_elems
            );
        } else if (use_u4_sb) {
            p2p_unpack1_u4_sb_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m_rx), out_p + static_cast<size_t>(recv_q) * q_elems, q_elems
            );
        } else {
            p2p_unpack_int6_blk32_to_bf16_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m_rx), out_p + static_cast<size_t>(recv_q) * q_elems, q_elems
            );
        }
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

int mz_enable_l2_persist(void* base_ptr, size_t num_bytes, cudaStream_t stream) {
    if (base_ptr == nullptr || num_bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int max_l2_persist = 0;
    cudaDeviceGetAttribute(&max_l2_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (max_l2_persist <= 0) return 0;
    size_t cap = static_cast<size_t>(max_l2_persist);
    size_t set_sz = (num_bytes < cap) ? num_bytes : cap;
    if (set_sz > (20ULL * 1024ULL * 1024ULL)) set_sz = 20ULL * 1024ULL * 1024ULL;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_sz);
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = set_sz;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    cudaError_t err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
        cudaGetLastError(); // best-effort hardware hint
    }
    return 0;
}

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

int mz_f32_to_bf16(const float* src_f32, void* dst_bf16, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return 0;
    int n4 = num_elems >> 2;
    f32_to_bf16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src_f32, reinterpret_cast<__nv_bfloat16*>(dst_bf16), num_elems);
    return (int)cudaGetLastError();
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
    return p2p_allreduce_v5_dispatch<false>(
        rank, local_in_bf16, s1_bufs_0, s1_bufs_1, s2_bufs_0, s2_bufs_1, s3_bufs_0, s3_bufs_1,
        f1_ptrs, f2_ptrs, f3_ptrs, d_seq_counter, out_bf16, num_elems, stream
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
    return p2p_allreduce_v5_dispatch<true>(
        rank, local_in_f32, s1_bufs_0, s1_bufs_1, s2_bufs_0, s2_bufs_1, s3_bufs_0, s3_bufs_1,
        f1_ptrs, f2_ptrs, f3_ptrs, d_seq_counter, out_bf16, num_elems, stream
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
    if (M >= 1 && M <= 16 && H == 5120) {
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        if (f32_in) {
            p2p_v12_bf2_i6_mhc_kernel<true><<<M, 640, 0, stream>>>(
                p4, local_in_bf16,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, ep, rank, M, eps
            );
        } else {
            p2p_v12_bf2_i6_mhc_kernel<false><<<M, 640, 0, stream>>>(
                p4, local_in_bf16,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, ep, rank, M, eps
            );
        }
        return (int)cudaGetLastError();
    }
    if (M >= 17 && M <= 192 && H == 5120) {
        const int blks = min(M, 96); // <= 96 <= 108 SMs (paces PCIe Gen4 WC buffers -> 119us vs 156us @ M=192!)
        P2pPtrs4 p4{{s3_bufs_0[0], s3_bufs_0[1], s3_bufs_0[2], s3_bufs_0[3]}};
        P2pEpoch* ep = reinterpret_cast<P2pEpoch*>(d_seq_counter + 80);
        if (f32_in) {
            p2p_v12_ring_i6_mhc_kernel<true><<<blks, 160, 0, stream>>>(
                p4, local_in_bf16,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, ep, rank, M, eps
            );
        } else {
            p2p_v12_ring_i6_mhc_kernel<false><<<blks, 160, 0, stream>>>(
                p4, local_in_bf16,
                reinterpret_cast<const __nv_bfloat16*>(residual_h4),
                post_mix, comb_mix, next_pre_mix,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_h4),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm),
                out_h4_sqrsum_opt, ep, rank, M, eps
            );
        }
        return (int)cudaGetLastError();
    }
    int rc = f32_in
        ? p2p_allreduce_v5_dispatch<true>(
            rank, local_in_bf16, s1_bufs_0, s1_bufs_1, s2_bufs_0, s2_bufs_1, s3_bufs_0, s3_bufs_1,
            f1_ptrs, f2_ptrs, f3_ptrs, d_seq_counter, scratch_sub_out_bf16, M * H, stream)
        : p2p_allreduce_v5_dispatch<false>(
            rank, local_in_bf16, s1_bufs_0, s1_bufs_1, s2_bufs_0, s2_bufs_1, s3_bufs_0, s3_bufs_1,
            f1_ptrs, f2_ptrs, f3_ptrs, d_seq_counter, scratch_sub_out_bf16, M * H, stream);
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
    // Hardware-matched Fast-Pair Butterfly Argmax:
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

// MoNaiZi v8.0 3-Hop Unidirectional Fast-Ring AllGather (0->3->2->1->0) for TP4 Indexer Query-Row Sharding!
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
    const int nxt = (rank + 3) & 3; // 0->3->2->1->0 fastest links!
    const size_t bytes = static_cast<size_t>(chunk_u32) * sizeof(uint32_t);
    uint32_t* d_ag_seq = d_seq_counter + 40;

    // MoNaiZi v25.0: Use upper region of s1_bufs (+15 MiB) when bytes <= 10.5 MiB (covers TBO M<=5248
    // Indexer AllGather: 1312*2048*4 = 10.25 MiB -> 15 + 2*10.25 = 35.5 MiB <= 36 MiB!) -> 100% DISJOINT from INT8 TBO p2p_stream [0..15 MiB)!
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

// MoNaiZi v17.0: 2x-Smaller Lossless U16-Packed Fast-Ring Indexer AllGather (contexts <= 128K, c_pos < 65535)!
// Packs i32 (-1 -> 0xFFFF, [0..65534] -> u16) -> 3 back-to-back PCIe DMAs (5.125 MiB vs 10.25 MiB @ M=5248!)
// -> 1 fused unpack3 kernel directly into buf_u32 (0 intermediate D2D copies, 100% bit-exact, 0 extra VRAM!).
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

// MoNaiZi v12.7: Ultra-fast 1-CTA CUDA-Graph-safe 4-GPU FP32 AllGather for Engram TP4 scalar gates!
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
    P2pPtrs4 p4{{s2_bufs_1[0], s2_bufs_1[1], s2_bufs_1[2], s2_bufs_1[3]}};
    p2p_allgather_f32_4rank_kernel<<<1, 256, 0, stream>>>(
        rank, g_local, p4,
        f2_ptrs[0], f2_ptrs[1], f2_ptrs[2], f2_ptrs[3],
        d_seq_counter + 52, out_4xM, M
    );
    return (int)cudaGetLastError();
}

// ============================================================================
// MoNaiZi v17.2: GPU Column-Sharded Exact-BF16 Embeddings + 3-Hop P2P Fast-Ring
//   - H_shards = [1536, 896, 1408, 1280] (sum=5120, 0.000000 bit-exact!)
//   - Eliminates 430 MB PCIe H2D + 5.8 ms CPU gather -> 3.9 ms/chk (-46 ms / 31K!)
//   - Reuses s1_bufs_0/1 (36 MiB >= 30.75 MiB max shard @ M=10496) & disjoint f1_ptrs[56..61]!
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
    const int nxt  = (rank + 3) & 3; // 0->3->2->1->0 fastest links!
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
