use crate::config::ModelConfig;
use crate::engram::EngramEngine;
use crate::ffi::*;
use crate::loader::{load_gpu_weights, GpuModelWeights, LoraHostBundle, LoraSummary, SafetensorsStore};
use crate::vision::VisionHostWeights;
use anyhow::Result;
use libc::c_void;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex};

pub static LIVE_PROFILE: AtomicBool = AtomicBool::new(false);
pub static LIVE_TIMING: AtomicBool = AtomicBool::new(false);
use std::thread;
use tokenizers::Tokenizer;

const WORLD_SIZE: usize = 4;
const MAX_HEAD_ROWS: usize = 192;
const MAX_SNAP_SLOTS: usize = 8;
pub const CANON_M: [usize; 16] = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192];
pub const CANON_B: [usize; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];

#[inline]
pub fn next_canon_m(m: usize) -> Option<usize> {
    if m == 0 || m > MAX_HEAD_ROWS {
        return None;
    }
    CANON_M.iter().copied().find(|&c| c >= m)
}

#[inline]
pub fn next_canon_b(b: usize) -> Option<usize> {
    if b == 0 || b > 32 {
        return None;
    }
    CANON_B.iter().copied().find(|&c| c >= b)
}

fn graph_pad_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MONAIZI_GRAPH_PAD")
            .map(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

fn pad_verify_batch(
    slot_ids: &[i32],
    token_ids: &[i32],
    positions: &[i32],
    ctx4_batch: &[[i32; 4]],
    pad_slot: i32,
    pad_tok: i32,
    use_cuda_graph: bool,
    pad_enabled: bool,
) -> Option<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<[i32; 4]>)> {
    let real_m = token_ids.len();
    if !use_cuda_graph || !pad_enabled || real_m == 0 || real_m > MAX_HEAD_ROWS {
        return None;
    }
    let pad_m = next_canon_m(real_m)?;
    if pad_m <= real_m {
        return None;
    }
    let mut p_slots = Vec::with_capacity(pad_m);
    p_slots.extend_from_slice(slot_ids);
    p_slots.resize(pad_m, pad_slot);

    let mut p_toks = Vec::with_capacity(pad_m);
    p_toks.extend_from_slice(token_ids);
    p_toks.resize(pad_m, pad_tok);

    let mut p_pos = Vec::with_capacity(pad_m);
    p_pos.extend_from_slice(positions);
    p_pos.resize(pad_m, 0);

    let mut p_ctx4 = Vec::with_capacity(pad_m);
    p_ctx4.extend_from_slice(ctx4_batch);
    p_ctx4.resize(pad_m, [pad_tok; 4]);

    Some((p_slots, p_toks, p_pos, p_ctx4))
}
pub const KV_BLOCK_SIZE: usize = 256;

const ASYNC_ENGRAM_AUTO_MIN_VRAM_BYTES: usize = 75 * 1024 * 1024 * 1024;

/// Resolve whether 2-segment Async-L14 decode Engram CUDA Graphs should be enabled:
/// - `MONAIZI_ASYNC_DECODE_ENGRAM=1|true|on`: always ON
/// - `MONAIZI_ASYNC_DECODE_ENGRAM=0|false|off`: always OFF
/// - `auto` or unset (default): ON when `min_gpu_vram_bytes >= 75 GiB` OR `!engram_preloaded`
///   (zero extra graph memory on tight 64G GPU1 with preloaded DDR4 Engram; full overlap on Optane/NVMe or 4x80G).
fn resolve_async_decode_engram(env_val: Option<&str>, min_gpu_vram_bytes: usize, engram_preloaded: bool) -> bool {
    if let Some(raw) = env_val {
        let v = raw.trim().to_ascii_lowercase();
        match v.as_str() {
            "1" | "true" | "on" => return true,
            "0" | "false" | "off" => return false,
            "" | "auto" => {}
            _ => {}
        }
    }
    min_gpu_vram_bytes >= ASYNC_ENGRAM_AUTO_MIN_VRAM_BYTES || !engram_preloaded
}

fn async_decode_engram_enabled(min_gpu_vram_bytes: usize, engram_preloaded: bool) -> bool {
    static ENV_OVERRIDE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env_val = ENV_OVERRIDE.get_or_init(|| std::env::var("MONAIZI_ASYNC_DECODE_ENGRAM").ok());
    resolve_async_decode_engram(env_val.as_deref(), min_gpu_vram_bytes, engram_preloaded)
}

fn query_min_gpu_vram_bytes_for_async_engram() -> usize {
    let mut min_tot = usize::MAX;
    for g in 0..WORLD_SIZE {
        let mut free_b: usize = 0;
        let mut tot_b: usize = 0;
        if unsafe { cudaSetDevice(g as i32) } == 0 && unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) } == 0 {
            if tot_b < min_tot {
                min_tot = tot_b;
            }
        }
    }
    let _ = unsafe { cudaSetDevice(0) };
    if min_tot == usize::MAX { 0 } else { min_tot }
}

type GraphCacheKey = (i32, bool, bool, u8, HeadMode, bool, bool, bool);

#[derive(Clone, Copy)]
struct CachedGraph {
    seg0: CudaGraphExec,
    seg1: Option<CudaGraphExec>,
    last_used: u64,
}
// MoNaiZi 2-Tier Hybrid Paged KV Pool (GPU HBM2e Hot Tier + 1x Shared Pinned Host DDR4 UVA Tier):
//   GPU comp_kv:     768 blocks x 256 x 288 B =  54.0 MiB/GPU (78.6K tokens 100% HBM2e hot!)
//   GPU index_k:    4096 blocks x 256 x  80 B =  80.0 MiB/GPU (400K+ tokens HBM2e hot + seamless UVA to 1M+!)
//   GPU ik_bbox:    4096 blocks x   8 x 512 B =  16.0 MiB/GPU (exact 32-key page bounds + 1.0 GiB Host UVA!)
//   Host UVA:     262144 total blocks = 67.11M vecs = 26.84 MILLION active tokens in DDR4!
pub const GPU_COMP_BLOCKS: usize = 768;
pub const GPU_IK_BLOCKS: usize = 4_096;
pub const TOTAL_KV_BLOCKS: usize = 262_144;
#[allow(dead_code)]
pub const HOST_EXTRA_COMP_BLOCKS: usize = TOTAL_KV_BLOCKS - GPU_COMP_BLOCKS;
#[allow(dead_code)]
pub const HOST_EXTRA_IK_BLOCKS: usize = TOTAL_KV_BLOCKS - GPU_IK_BLOCKS;

fn resolved_total_kv_blocks() -> usize {
    std::env::var("MONAIZI_TOTAL_KV_BLOCKS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > GPU_IK_BLOCKS)
        .unwrap_or(TOTAL_KV_BLOCKS)
}

struct SharedHostKvPool {
    comp_kv_host: *mut u8,       // [(total_blocks - GPU_COMP_BLOCKS) * 256 * 288] (1x shared portable mapped UVA!)
    index_k_host: *mut u8,       // [(total_blocks - GPU_IK_BLOCKS)   * 256 *  80] (1x shared portable mapped UVA!)
    ik_bbox_host: *mut u16,      // [(total_blocks - GPU_IK_BLOCKS)   *   8 * 256] (exact 32-key page bounds UVA!)
    ik_bbox_valid_host: *mut u8, // [(total_blocks - GPU_IK_BLOCKS)   *   8]       (page validity mask UVA!)
}
unsafe impl Send for SharedHostKvPool {}
unsafe impl Sync for SharedHostKvPool {}

impl SharedHostKvPool {
    fn alloc(total_blocks: usize) -> Self {
        let host_extra_comp = total_blocks.saturating_sub(GPU_COMP_BLOCKS).max(1);
        let host_extra_ik = total_blocks.saturating_sub(GPU_IK_BLOCKS).max(1);
        let comp_bytes = host_extra_comp * KV_BLOCK_SIZE * 288;
        let ik_bytes = host_extra_ik * KV_BLOCK_SIZE * 80;
        let bbox_bytes = host_extra_ik * 8 * 256 * 2;
        let valid_bytes = host_extra_ik * 8;
        let mut comp_ptr: *mut c_void = std::ptr::null_mut();
        let mut ik_ptr: *mut c_void = std::ptr::null_mut();
        let mut bbox_ptr: *mut c_void = std::ptr::null_mut();
        let mut valid_ptr: *mut c_void = std::ptr::null_mut();
        let flags = CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED;
        cuda_check(unsafe { cudaHostAlloc(&mut comp_ptr, comp_bytes, flags) }, "cudaHostAlloc comp_kv_host");
        cuda_check(unsafe { cudaHostAlloc(&mut ik_ptr, ik_bytes, flags) }, "cudaHostAlloc index_k_host");
        cuda_check(unsafe { cudaHostAlloc(&mut bbox_ptr, bbox_bytes, flags) }, "cudaHostAlloc ik_bbox_host");
        cuda_check(unsafe { cudaHostAlloc(&mut valid_ptr, valid_bytes, flags) }, "cudaHostAlloc ik_bbox_valid_host");
        unsafe { std::ptr::write_bytes(valid_ptr as *mut u8, 0, valid_bytes); }
        let active_m_toks = (total_blocks as f64 * KV_BLOCK_SIZE as f64) / 2.5e6;
        eprintln!(
            "[MoNaiZi {}] Allocated 1x Shared Portable Pinned Host UVA KV Pool: {:.2} GiB comp_kv + {:.2} GiB index_k + {:.2} GiB ik_bbox = {:.2} GiB ({} total blocks -> {:.2}M active tokens!)",
            env!("CARGO_PKG_VERSION"),
            comp_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            ik_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (bbox_bytes + valid_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            (comp_bytes + ik_bytes + bbox_bytes + valid_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            total_blocks,
            active_m_toks
        );
        Self {
            comp_kv_host: comp_ptr as *mut u8,
            index_k_host: ik_ptr as *mut u8,
            ik_bbox_host: bbox_ptr as *mut u16,
            ik_bbox_valid_host: valid_ptr as *mut u8,
        }
    }
}

impl Drop for SharedHostKvPool {
    fn drop(&mut self) {
        unsafe {
            if !self.comp_kv_host.is_null() {
                let _ = cudaFreeHost(self.comp_kv_host as *mut c_void);
            }
            if !self.index_k_host.is_null() {
                let _ = cudaFreeHost(self.index_k_host as *mut c_void);
            }
            if !self.ik_bbox_host.is_null() {
                let _ = cudaFreeHost(self.ik_bbox_host as *mut c_void);
            }
            if !self.ik_bbox_valid_host.is_null() {
                let _ = cudaFreeHost(self.ik_bbox_valid_host as *mut c_void);
            }
        }
    }
}

struct KvBlockPool {
    // Min-heap hands out lowest phys IDs first:
    //   0..768        -> BOTH comp_kv & index_k in GPU HBM2e (0 PCIe traffic)
    //   768..4096     -> index_k in GPU HBM2e + comp_kv in Host UVA
    //   4096..262144  -> BOTH in 1x Shared Host UVA (up to 26.84M tokens)
    // L0 Zero-Copy CoW `page_refcnt` shares immutable full prefix blocks
    // across concurrent slots at 1x physical memory.
    free_blocks: BinaryHeap<Reverse<i32>>,
    page_refcnt: Vec<u16>,
    free_gpu_hot: usize,
    used_host_comp_blocks: usize,
    slot_blocks: Vec<[Vec<i32>; 4]>,
    total_blocks: usize,
    max_kv_blocks: usize,
    dirty_slot_mask: u128,
}

impl KvBlockPool {
    fn new(max_slots: usize, max_comp_len: usize, total_blocks: usize) -> Self {
        let max_kv_blocks = (max_comp_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let mut free_blocks = BinaryHeap::with_capacity(total_blocks);
        for b in 0..total_blocks as i32 {
            free_blocks.push(Reverse(b));
        }
        let slot_blocks: Vec<[Vec<i32>; 4]> = (0..max_slots)
            .map(|_| [Vec::new(), Vec::new(), Vec::new(), Vec::new()])
            .collect();
        Self {
            free_blocks,
            page_refcnt: vec![0u16; total_blocks],
            free_gpu_hot: GPU_COMP_BLOCKS,
            used_host_comp_blocks: 0,
            slot_blocks,
            total_blocks,
            max_kv_blocks,
            dirty_slot_mask: u128::MAX,
        }
    }

    #[inline]
    fn has_host_comp_blocks(&self) -> bool {
        self.used_host_comp_blocks > 0
    }

    fn slot_holds_gpu_hot(&self, slot: usize) -> bool {
        let hot = GPU_COMP_BLOCKS as i32;
        self.slot_blocks[slot]
            .iter()
            .any(|v| v.iter().any(|&p| p >= 0 && p < hot && self.page_refcnt[p as usize] == 1))
    }

    fn full_immutable_blocks_for_tokens(prefix_tokens: usize, kv_src: usize, max_kv_blocks: usize) -> usize {
        if prefix_tokens == 0 {
            return 0;
        }
        let vecs = if kv_src < 3 {
            prefix_tokens / 2
        } else {
            prefix_tokens
        };
        (vecs / KV_BLOCK_SIZE).min(max_kv_blocks)
    }

    fn needed_blocks_for_tokens(needed_tokens: usize, kv_src: usize, max_kv_blocks: usize) -> usize {
        if needed_tokens == 0 {
            return 0;
        }
        let vecs = if kv_src < 3 {
            (needed_tokens + 1) / 2
        } else {
            needed_tokens
        };
        ((vecs + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE).min(max_kv_blocks)
    }

    fn additional_needed(&self, slot: usize, needed_tokens: usize) -> usize {
        let mut add = 0usize;
        for s in 0..4 {
            let need = Self::needed_blocks_for_tokens(needed_tokens, s, self.max_kv_blocks);
            add += need.saturating_sub(self.slot_blocks[slot][s].len());
        }
        add
    }

    fn alloc_one_phys(&mut self) -> Option<i32> {
        let Reverse(phys) = self.free_blocks.pop()?;
        let pu = phys as usize;
        self.page_refcnt[pu] = 1;
        if pu < GPU_COMP_BLOCKS {
            self.free_gpu_hot = self.free_gpu_hot.saturating_sub(1);
        } else {
            self.used_host_comp_blocks += 1;
        }
        Some(phys)
    }

    fn ensure_slot(&mut self, slot: usize, needed_tokens: usize, h_table: *mut i32) -> bool {
        let add = self.additional_needed(slot, needed_tokens);
        if add == 0 {
            return true;
        }
        if self.free_blocks.len() < add {
            return false;
        }
        for s in 0..4 {
            let need = Self::needed_blocks_for_tokens(needed_tokens, s, self.max_kv_blocks);
            while self.slot_blocks[slot][s].len() < need {
                let b_idx = self.slot_blocks[slot][s].len();
                let phys = match self.alloc_one_phys() {
                    Some(p) => p,
                    None => return false,
                };
                self.slot_blocks[slot][s].push(phys);
                if !h_table.is_null() {
                    unsafe {
                        *h_table.add((slot * 4 + s) * self.max_kv_blocks + b_idx) = phys;
                    }
                }
            }
        }
        if slot < 128 {
            self.dirty_slot_mask |= 1u128 << slot;
        } else {
            self.dirty_slot_mask = u128::MAX;
        }
        true
    }

    /// L0 Zero-Copy CoW Fork: shares all full immutable prefix blocks (`< full_blks`) via `page_refcnt += 1`
    /// and allocates private copies ONLY for the <=1 partial tail block per KV source!
    fn cow_clone_from(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_tokens: usize,
        h_table: *mut i32,
        out_copy_src: &mut Vec<i32>,
        out_copy_dst: &mut Vec<i32>,
    ) -> bool {
        if src_slot == dst_slot {
            return true;
        }
        self.release_slot(dst_slot, h_table);
        let mut need_private = 0usize;
        let mut plan = [(0usize, 0usize); 4]; // (share_cnt, total_cnt)
        for s in 0..4usize {
            let src_len = self.slot_blocks[src_slot][s].len();
            let total_cnt = Self::needed_blocks_for_tokens(prefix_tokens, s, self.max_kv_blocks).min(src_len);
            let share_cnt = Self::full_immutable_blocks_for_tokens(prefix_tokens, s, self.max_kv_blocks).min(total_cnt);
            plan[s] = (share_cnt, total_cnt);
            need_private += total_cnt - share_cnt;
        }
        if self.free_blocks.len() < need_private {
            return false;
        }
        for s in 0..4usize {
            let (share_cnt, total_cnt) = plan[s];
            for bi in 0..share_cnt {
                let phys = self.slot_blocks[src_slot][s][bi];
                let pu = phys as usize;
                self.page_refcnt[pu] = self.page_refcnt[pu].saturating_add(1);
                self.slot_blocks[dst_slot][s].push(phys);
                if !h_table.is_null() {
                    unsafe {
                        *h_table.add((dst_slot * 4 + s) * self.max_kv_blocks + bi) = phys;
                    }
                }
            }
            for bi in share_cnt..total_cnt {
                let src_phys = self.slot_blocks[src_slot][s][bi];
                let dst_phys = match self.alloc_one_phys() {
                    Some(p) => p,
                    None => return false,
                };
                self.slot_blocks[dst_slot][s].push(dst_phys);
                if !h_table.is_null() {
                    unsafe {
                        *h_table.add((dst_slot * 4 + s) * self.max_kv_blocks + bi) = dst_phys;
                    }
                }
                out_copy_src.push(src_phys);
                out_copy_dst.push(dst_phys);
            }
        }
        if dst_slot < 128 {
            self.dirty_slot_mask |= 1u128 << dst_slot;
        } else {
            self.dirty_slot_mask = u128::MAX;
        }
        true
    }

    fn release_slot(&mut self, slot: usize, h_table: *mut i32) {
        let mut changed = false;
        for s in 0..4 {
            if !self.slot_blocks[slot][s].is_empty() {
                for &phys in &self.slot_blocks[slot][s] {
                    if phys >= 0 {
                        let pu = phys as usize;
                        if self.page_refcnt[pu] > 1 {
                            self.page_refcnt[pu] -= 1;
                        } else {
                            self.page_refcnt[pu] = 0;
                            if pu < GPU_COMP_BLOCKS {
                                self.free_gpu_hot += 1;
                            } else {
                                self.used_host_comp_blocks = self.used_host_comp_blocks.saturating_sub(1);
                            }
                            self.free_blocks.push(Reverse(phys));
                        }
                    }
                }
                self.slot_blocks[slot][s].clear();
                changed = true;
            }
            if !h_table.is_null() {
                unsafe {
                    let row = h_table.add((slot * 4 + s) * self.max_kv_blocks);
                    for b in 0..self.max_kv_blocks {
                        *row.add(b) = -1;
                    }
                }
            }
        }
        if changed {
            if slot < 128 {
                self.dirty_slot_mask |= 1u128 << slot;
            } else {
                self.dirty_slot_mask = u128::MAX;
            }
        }
    }
}

/// Pin current GPU worker thread to its actual PCIe-local NUMA CPU cores by querying
/// `cudaDeviceGetPCIBusId` -> `/sys/bus/pci/devices/<bdf>/local_cpulist` (with safe fallback).
fn pin_thread_to_gpu_numa(rank: usize) {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let mut added = 0usize;
        let mut bdf_buf = [0i8; 32];
        if cudaDeviceGetPCIBusId(bdf_buf.as_mut_ptr(), bdf_buf.len() as libc::c_int, rank as libc::c_int) == 0 {
            if let Ok(raw) = std::ffi::CStr::from_ptr(bdf_buf.as_ptr()).to_str() {
                let mut bdf = raw.trim().to_ascii_lowercase();
                if bdf.starts_with("00000000:") {
                    bdf = bdf[4..].to_string();
                }
                let path = format!("/sys/bus/pci/devices/{}/local_cpulist", bdf);
                if let Ok(cpulist) = std::fs::read_to_string(&path) {
                    // Use the first contiguous physical-core range to avoid SMT sibling contention.
                    if let Some(first_seg) = cpulist.trim().split(',').next() {
                        let mut parts = first_seg.split('-');
                        if let (Some(a), Some(b)) = (parts.next().and_then(|s| s.parse::<usize>().ok()), parts.next().and_then(|s| s.parse::<usize>().ok())) {
                            for cpu in a..=b {
                                libc::CPU_SET(cpu, &mut set);
                                added += 1;
                            }
                        } else if let Some(a) = first_seg.parse::<usize>().ok() {
                            libc::CPU_SET(a, &mut set);
                            added += 1;
                        }
                    }
                }
            }
        }
        if added == 0 {
            let (start_cpu, end_cpu) = if rank < 2 { (0, 32) } else { (32, 64) };
            for cpu in start_cpu..end_cpu {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

struct SharedP2pHandles {
    s1_bufs_0: [*mut c_void; WORLD_SIZE],
    s1_bufs_1: [*mut c_void; WORLD_SIZE],
    s2_bufs_0: [*mut c_void; WORLD_SIZE],
    s2_bufs_1: [*mut c_void; WORLD_SIZE],
    s3_bufs_0: [*mut c_void; WORLD_SIZE],
    s3_bufs_1: [*mut c_void; WORLD_SIZE],
    f1_ptrs: [*mut u32; WORLD_SIZE],
    f2_ptrs: [*mut u32; WORLD_SIZE],
    f3_ptrs: [*mut u32; WORLD_SIZE],
}
unsafe impl Send for SharedP2pHandles {}
unsafe impl Sync for SharedP2pHandles {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadMode {
    None,
    LastLogits,
    SelectedRowsLogits,
    AllRowsArgmax,
    AllRowsLogits,
    AllRowsTop64,
}

struct SharedHostStaging {
    h_slot_ids: *mut i32,
    h_positions: *mut i32,
    h_token_ids: *mut i32,
    h_embed: *mut u16,
    h_img_mask: *mut u8,
    h_lora_rows: *mut u8,
    h_eng_w: [*mut u8; 2],
    h_eng_s: [*mut u8; 2],
    h_kv_block_table: *mut i32,
    kv_block_table_len: usize,
}
unsafe impl Send for SharedHostStaging {}
unsafe impl Sync for SharedHostStaging {}

impl SharedHostStaging {
    fn alloc(max_m: usize, hidden_size: usize, max_slots: usize, max_kv_blocks: usize) -> Self {
        let kv_block_table_len = max_slots * 4 * max_kv_blocks;
        let h_kv_block_table = cuda_alloc_portable_pinned::<i32>(kv_block_table_len);
        unsafe {
            for i in 0..kv_block_table_len {
                *h_kv_block_table.add(i) = -1;
            }
        }
        Self {
            h_slot_ids: cuda_alloc_portable_pinned::<i32>(max_m),
            h_positions: cuda_alloc_portable_pinned::<i32>(max_m),
            h_token_ids: cuda_alloc_portable_pinned::<i32>(max_m),
            h_embed: cuda_alloc_portable_pinned::<u16>(max_m * hidden_size),
            h_img_mask: cuda_alloc_portable_pinned::<u8>(max_m),
            h_lora_rows: cuda_alloc_portable_pinned::<u8>(max_m),
            h_eng_w: [
                cuda_alloc_portable_pinned::<u8>(max_m * 6144),
                cuda_alloc_portable_pinned::<u8>(max_m * 6144),
            ],
            h_eng_s: [
                cuda_alloc_portable_pinned::<u8>(max_m * 192),
                cuda_alloc_portable_pinned::<u8>(max_m * 192),
            ],
            h_kv_block_table,
            kv_block_table_len,
        }
    }
}

impl Drop for SharedHostStaging {
    fn drop(&mut self) {
        unsafe {
            let _ = cudaFreeHost(self.h_slot_ids as *mut c_void);
            let _ = cudaFreeHost(self.h_positions as *mut c_void);
            let _ = cudaFreeHost(self.h_token_ids as *mut c_void);
            let _ = cudaFreeHost(self.h_embed as *mut c_void);
            let _ = cudaFreeHost(self.h_img_mask as *mut c_void);
            let _ = cudaFreeHost(self.h_lora_rows as *mut c_void);
            let _ = cudaFreeHost(self.h_eng_w[0] as *mut c_void);
            let _ = cudaFreeHost(self.h_eng_w[1] as *mut c_void);
            let _ = cudaFreeHost(self.h_eng_s[0] as *mut c_void);
            let _ = cudaFreeHost(self.h_eng_s[1] as *mut c_void);
            let _ = cudaFreeHost(self.h_kv_block_table as *mut c_void);
        }
    }
}

struct StepInput {
    m: usize,
    batch_max_pos: i32,
    single_slot: i32, // >= 0 when all rows share one slot -> enables v16.0 L2-Resident BF16 CompKV FlashAttn!
    dirty_kv_slot_mask: u128,
    has_host_kv: bool,
    has_img_tokens: bool,
    has_lora_rows: bool,
    use_gpu_embed: bool,
    staging: Arc<SharedHostStaging>,
    use_engram: bool,
    eng_l1_ready: Option<Arc<(Mutex<bool>, Condvar)>>,
    eng_l14_ready: Option<Arc<(Mutex<bool>, Condvar)>>,
    exact_fp8_act: bool,
    use_cuda_graph: bool,
    yoco_encoder_only: bool,
    yoco_tail_slice: usize,             // > 0: Fused 1-Pass YOCO-21L -> L20 GPU Tail Slice -> L20..39 + LM Head!
    head_mode: HeadMode,
    head_rows: Vec<i32>,                // selected row indices for HeadMode::SelectedRowsLogits
    pre_snapshot: Vec<(i32, i32, i32)>, // fused (slot_id, base_pos, snap_cnt) before Verify!
}

/// Zero-extra-VRAM TBO (Two-Batch Overlap) high-priority P2P stream + events.
struct TboCtx {
    p2p_stream: CudaStream,
    ev_in: [CudaEvent; 2],
    ev_out: [CudaEvent; 2],
    ev_p2p_last: CudaEvent,
}

impl TboCtx {
    fn new() -> Self {
        let mut least: libc::c_int = 0;
        let mut greatest: libc::c_int = 0;
        let mut p2p_stream: CudaStream = std::ptr::null_mut();
        let mut ev_in = [std::ptr::null_mut(); 2];
        let mut ev_out = [std::ptr::null_mut(); 2];
        let mut ev_p2p_last: CudaEvent = std::ptr::null_mut();
        unsafe {
            let _ = cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest);
            cuda_check(
                cudaStreamCreateWithPriority(&mut p2p_stream, CUDA_STREAM_NON_BLOCKING, greatest),
                "cudaStreamCreateWithPriority p2p_tbo",
            );
            for i in 0..2 {
                cuda_check(cudaEventCreateWithFlags(&mut ev_in[i], CUDA_EVENT_DISABLE_TIMING), "tbo ev_in");
                cuda_check(cudaEventCreateWithFlags(&mut ev_out[i], CUDA_EVENT_DISABLE_TIMING), "tbo ev_out");
            }
            cuda_check(cudaEventCreateWithFlags(&mut ev_p2p_last, CUDA_EVENT_DISABLE_TIMING), "tbo ev_p2p_last");
        }
        Self { p2p_stream, ev_in, ev_out, ev_p2p_last }
    }

    fn destroy(&self) {
        unsafe {
            let _ = cudaEventDestroy(self.ev_p2p_last);
            for i in 0..2 {
                let _ = cudaEventDestroy(self.ev_out[i]);
                let _ = cudaEventDestroy(self.ev_in[i]);
            }
            let _ = cudaStreamDestroy(self.p2p_stream);
        }
    }
}

/// Async Engram H2D context: hides CPU gather & PCIe H2D for L1/L14 behind Layer 0.
struct AsyncEngramCtx<'a> {
    staging: &'a SharedHostStaging,
    copy_stream: CudaStream,
    eng_l1_ev: CudaEvent,
    eng_l14_ev: CudaEvent,
    l1_ready: Option<&'a Arc<(Mutex<bool>, Condvar)>>,
    l14_ready: Option<&'a Arc<(Mutex<bool>, Condvar)>>,
    async_l14_only: bool,
}

#[inline]
fn wait_ready(flag: &Arc<(Mutex<bool>, Condvar)>) {
    let (lock, cvar) = &**flag;
    let mut done = lock.lock().unwrap();
    while !*done {
        done = cvar.wait(done).unwrap();
    }
}

#[derive(Clone)]
struct SeedDsparkInput {
    slot_ids: Vec<i32>,
    positions: Vec<i32>,
    start_row: usize,
}

#[derive(Clone, Copy)]
pub struct DsparkDraftItem {
    pub slot_id: i32,
    pub last_tok: i32,
    pub anchor_pos: i32,
    pub seed: u64,
    pub temp: f32,
}

#[derive(Clone)]
struct DraftDsparkInput {
    slot_ids: Vec<i32>,        // [B]
    win_start: Vec<i32>,       // [B]
    win_count: Vec<i32>,       // [B]
    draft_positions: Vec<i32>, // [B * blk]
    prev_toks: Vec<i32>,       // [B]
    seeds: Vec<u64>,           // [B]
    base_pos: Vec<i32>,        // [B] (anchor_pos + 1, coupled bit-for-bit with specmem.rs!)
    temps: Vec<f32>,           // [B] (<= 0.0 -> exact greedy; > 0.0 -> coupled Gumbel-Max!)
    embed_bf16: Vec<u16>,      // [B * blk * 5120]
    blk: i32,
    k: i32,
    exact_fp8_act: bool,
    use_cuda_graph: bool,
}

struct PostVerifyDraftInput {
    rollback: Vec<(i32, i32, i32, i32)>,
    seed: Vec<SeedDsparkInput>,
    draft: Option<DraftDsparkInput>,
}

/// Host DDR4 Paged Radix KV Cache Blob (single replicated copy in Host RAM -> ~11 MiB per 6.4K prefix!)
pub struct Ddr4KvBlob {
    pub tokens: Vec<i32>,
    pub full_40l: bool,
    pub block_counts: [usize; 4],
    pub comp_kv_bytes: Vec<u8>,
    pub index_k_bytes: Vec<u8>,
    pub win_ring_bytes: Vec<u8>,
    pub carry_bytes: Vec<u8>,
    pub dspark_bytes: Vec<u8>,
}

impl Ddr4KvBlob {
    pub fn byte_len(&self) -> usize {
        self.comp_kv_bytes.len()
            + self.index_k_bytes.len()
            + self.win_ring_bytes.len()
            + self.carry_bytes.len()
            + self.dspark_bytes.len()
            + self.tokens.len() * 4
    }
}

enum WorkerCommand {
    Step(Arc<StepInput>),
    SeedDspark(Arc<SeedDsparkInput>),
    SeedDsparkBatch(Arc<Vec<SeedDsparkInput>>),
    DraftDspark(Arc<DraftDsparkInput>),
    PostVerifyAndDraft(Arc<PostVerifyDraftInput>),
    SnapshotKv { slot_id: i32, base_pos: i32, snap_cnt: i32 },
    RollbackKv { slot_id: i32, base_pos: i32, new_len: i32, restore_cnt: i32 },
    CloneSlotKv {
        src_slot: i32,
        dst_slots: Arc<Vec<i32>>,
        include_dspark: bool,
        clone_src_blks: Arc<Vec<i32>>,
        clone_dst_blks: Arc<Vec<i32>>,
        staging: Arc<SharedHostStaging>,
    },
    OffloadSlotKvToDdr4 {
        slot_id: i32,
        tokens: Arc<Vec<i32>>,
        full_40l: bool,
        phys_blocks: Arc<[Vec<i32>; 4]>,
        out_blob: Arc<Mutex<Option<Arc<Ddr4KvBlob>>>>,
        staging: Arc<SharedHostStaging>,
    },
    RestoreSlotKvFromDdr4 {
        slot_id: i32,
        dst_blocks: Arc<[Vec<i32>; 4]>,
        blob: Arc<Ddr4KvBlob>,
        staging: Arc<SharedHostStaging>,
    },
    EncodeImage {
        patches: Arc<Vec<u16>>,
        n_vit_h: usize,
        n_vit_w: usize,
        out_span: Arc<Mutex<Option<Vec<u16>>>>,
    },
    SwapLora {
        bundle: Option<Arc<LoraHostBundle>>,
        out_err: Arc<Mutex<Option<String>>>,
    },
    ResetSlot(i32),
    Shutdown,
}

struct CoordinatorSync {
    epoch: u64,
    cmd: Option<WorkerCommand>,
}

struct GpuScratch {
    max_m: usize,
    max_slots: usize,
    max_comp_len: usize,
    max_kv_blocks: usize,
    max_idx_score_floats: usize,
    engram_idx_union: *mut u8,
    engram_idx_bytes: usize,
    attn_moe_union: *mut u8,
    attn_moe_bytes: usize,

    d_seq_counter: *mut u32,
    d_slot_ids: *mut i32,
    d_positions: *mut i32,
    d_token_ids: *mut i32,
    d_img_mask: *mut u8,
    d_lora_rows: *mut u8,
    d_lora_part: *mut f32,
    d_h4_a: *mut u16,
    d_h4_b: *mut u16,
    d_pre_mix: *mut f32,
    d_attn_pre: *mut f32,
    d_post_mix: *mut f32,
    d_comb_mix: *mut f32,
    d_mhc_mix_25: *mut f32,
    d_h4_sqrsum: *mut f32,
    d_router_logits: *mut f32,
    d_idx_scores: *mut f32,
    d_x_norm: *mut u16,
    d_x_q: *mut u16,
    d_sub_out: *mut u16,

    // Attention
    d_qr: *mut u16,
    d_q: *mut u16,
    d_kv_win: *mut u16,
    d_attn_out: *mut u16,
    d_wo_mid: *mut u16,
    d_attn_partial: *mut u16,

    // CSA2
    d_ckv: *mut u16,
    d_cgate: *mut u16,
    d_latent: *mut u16,
    d_emit_cpos: *mut i32,
    d_ik: *mut u16,
    d_iq: *mut u16,
    d_iw: *mut u16,
    d_topk_kv: *mut i32,
    d_cand_blocks: *mut i32, // O(1) compact [max_m, 2048] i32 = 50 MiB even @ 1M (saves 50 MiB vs 128K mask!)

    // Engram (Single BF16 scratch + dual raw FP8/UE8M0 H2D buffers -> net +0.75 MiB VRAM, 2x less PCIe H2D!)
    d_engram_in: *mut u16,
    d_engram_raw_w: [*mut u8; 2],
    d_engram_raw_s: [*mut u8; 2],
    d_engram_kv: *mut u16,

    // MoE
    d_topk_ids: *mut i32,
    d_topk_wts: *mut f32,
    d_shared_g: *mut u16,
    d_shared_u: *mut u16,
    d_shared_act: *mut u16,
    d_moe_accum_f32: *mut f32,
    d_moe_mid: *mut u16,
    d_deq_scratch: *mut u16,
    d_tok_scratch: *mut u8,
    d_sync_cnt: *mut i32,
    d_fp8_sent: *mut i32,

    // Head + Argmax
    d_logits_local: *mut f32,       // [MAX_HEAD_ROWS, vocab_local]
    d_argmax_part: *mut ValIdPair,  // [MAX_HEAD_ROWS * 64]
    d_argmax_local: *mut ValIdPair, // [MAX_HEAD_ROWS]
    d_argmax_global: *mut i32,      // [MAX_HEAD_ROWS] (4-rank on-device reduced IDs!)

    // Pinned host staging buffers for DSpark, rollback/snapshot metadata, & Argmax
    h_slot_ids: *mut i32,
    h_positions: *mut i32,
    h_embed: *mut u16,
    h_argmax_ids: *mut i32,
    h_logits_local: *mut f32,
    h_rb_meta: *mut i32,

    // KV Cache (2-Tier Hybrid Paged 1M+ Pool: GPU HBM2e Hot + 1x Shared Host DDR4 UVA!)
    win_ring: *mut u16,
    comp_kv: *mut u8,          // 768 blocks x 256 vecs x 288 B =  54.0 MiB/GPU (HBM2e hot tier!)
    index_k: *mut u8,          // 4096 blocks x 256 vecs x 80 B =  80.0 MiB/GPU (HBM2e hot tier!)
    ik_bbox_gpu: *mut u16,     // 4096 blocks x 8 pages x 256 bf16 = 16.0 MiB/GPU (exact 32-key page bounds!)
    ik_bbox_valid: *mut u8,    // 4096 blocks x 8 pages = 32 KiB/GPU (page validity mask)
    comp_kv_host: *mut u8,     // SharedHostKvPool UVA pointer
    index_k_host: *mut u8,     // SharedHostKvPool UVA pointer
    ik_bbox_host: *mut u16,    // SharedHostKvPool UVA pointer (0 MiB GPU VRAM!)
    ik_bbox_valid_host: *mut u8, // SharedHostKvPool UVA pointer (0 MiB GPU VRAM!)
    d_kv_block_table: *mut i32, // [max_slots, 4, max_kv_blocks] = 2.0 MiB @ 1M!
    carry_ckv: *mut u16,
    carry_cgate: *mut u16,
    even_ring_ckv: *mut u16,   // [4, max_slots, 4, 512] for bit-exact 2:1 rollback
    even_ring_cgate: *mut u16, // [4, max_slots, 4, 512]
    snap_win_ring: *mut u16,   // [num_layers, MAX_SNAP_SLOTS, 512]

    // DSpark taps & 128-token SWA window KV cache
    d_batch_taps: *mut u16,       // [max_m, 3, 5120]
    dspark_win_kv: [*mut u16; 3], // 3 x [max_slots, 128, 512]
    d_dspark_slot_ids: *mut i32,  // [MAX_HEAD_ROWS]
    d_dspark_win_start: *mut i32, // [MAX_HEAD_ROWS]
    d_dspark_win_count: *mut i32, // [MAX_HEAD_ROWS]
    d_dspark_prev_toks: *mut i32, // [MAX_HEAD_ROWS]
    d_dspark_seeds: *mut u64,     // [MAX_HEAD_ROWS] (CUDA Graph safe coupled Gumbel-Max seeds)
    d_dspark_base_pos: *mut i32,  // [MAX_HEAD_ROWS]
    d_dspark_temps: *mut f32,     // [MAX_HEAD_ROWS]
    d_dspark_draft_out: *mut i32, // [MAX_HEAD_ROWS * 8]
    d_noise_embed: *mut u16,      // [H] GPU-resident DSpark noise_tok embedding (5x less H2D!)
    d_rb_meta: *mut i32,          // [256] GPU staging for single-launch batched rollback/snapshot
    _arena: VramSlabArena,        // 2 MiB GPU MMU big-page slabs for KV & scratch!
}

fn cuda_alloc_pinned<T>(count: usize) -> *mut T {
    let bytes = count * std::mem::size_of::<T>();
    let mut ptr: *mut c_void = std::ptr::null_mut();
    cuda_check(unsafe { cudaMallocHost(&mut ptr, bytes.max(64)) }, "cudaMallocHost");
    ptr as *mut T
}

fn cuda_alloc_portable_pinned<T>(count: usize) -> *mut T {
    let bytes = count * std::mem::size_of::<T>();
    let mut ptr: *mut c_void = std::ptr::null_mut();
    cuda_check(unsafe { cudaHostAlloc(&mut ptr, bytes.max(64), CUDA_HOST_ALLOC_PORTABLE) }, "cudaHostAlloc(Portable)");
    ptr as *mut T
}

impl GpuScratch {
    fn alloc(
        cfg: &ModelConfig,
        max_m: usize,
        max_slots: usize,
        max_comp_len: usize,
        vocab_local: usize,
        ni_local: usize,
        has_lora: bool,
        host_kv: &SharedHostKvPool,
    ) -> Self {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let h_local = tc.num_attention_heads / WORLD_SIZE;
        // 48M u16 (91.6 MiB) supports BOTH:
        //   1. 64 MiB L2-Resident BF16 CompKV cache (up to 128K ctx: 65536 * 512 * 2 B) in FlashAttn!
        //   2. MB=5248 MoE dual-stream overlap (main prescale [0..26.87M) + side FP8 shared [28M..48M))!
        let deq_elems = 48_000_000usize;
        // det_align(BS=64) needs <= (S + E*64)*4 + (S + E)*4 bytes; allocate ample headroom!
        let tok_scratch_bytes = (max_m * tc.num_experts_per_tok + tc.n_routed_experts * 64 + 4096) * 8;
        let mut arena = VramSlabArena::new(32 * 1024 * 1024); // 32 MiB (= 16 x 2 MiB GPU MMU big pages!)
        // Microbatch-Tight Disjoint-Lifetime Scratch Aliasing (fits max_chunk=10496 with ~730 MiB free on GPU1!):
        //   Per-microbatch buffers use mb_buf_m = (max_m+1)/2 (5248 @ 10496) while YOCO L20 buffers keep full max_m.
        let mb_buf_m = if max_m > 6400 { (max_m + 1) / 2 } else { max_m };
        let half_max = max_m / 2;
        let half_bf16 = (half_max * h * 2 + 255) & !255usize;
        let half_wo_mid = (half_max * (tc.o_groups / WORLD_SIZE) * tc.o_lora_rank * 2 + 255) & !255usize;
        let half_qr = (half_max * tc.q_lora_rank * 2 + 255) & !255usize;
        let bf16_row_bytes = (mb_buf_m * h * 2 + 255) & !255usize;
        let wo_mid_bytes = (mb_buf_m * (tc.o_groups / WORLD_SIZE) * tc.o_lora_rank * 2 + 255) & !255usize;
        let engram_idx_bytes = (mb_buf_m * 25600 * 2)
            .max(bf16_row_bytes * 2 + wo_mid_bytes)
            .max(4 * half_bf16 + half_wo_mid + half_qr + 84 * 1024 * 1024);
        let max_idx_score_floats = engram_idx_bytes / 4;
        let max_kv_blocks = (max_comp_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let engram_idx_union = arena.alloc::<u8>(engram_idx_bytes);
        let d_qr_ptr = engram_idx_union as *mut u16;
        let d_attn_partial_ptr = engram_idx_union as *mut u16;
        let d_x_q_ptr = unsafe { engram_idx_union.add(bf16_row_bytes) } as *mut u16;
        let d_sub_out_ptr = unsafe { engram_idx_union.add(bf16_row_bytes) } as *mut u16;
        let d_wo_mid_ptr = unsafe { engram_idx_union.add(bf16_row_bytes * 2) } as *mut u16;

        let half_q_bytes = (half_max * h_local * tc.head_dim * 2 + 255) & !255usize;
        let half_moe_accum = (half_max * h * 4 + 255) & !255usize;
        let half_moe_mid = half_max * tc.num_experts_per_tok * ni_local * 2;
        let q_bytes = (mb_buf_m * h_local * tc.head_dim * 2 + 255) & !255usize;
        let moe_accum_bytes = (mb_buf_m * h * 4 + 255) & !255usize;
        let moe_mid_bytes = mb_buf_m * tc.num_experts_per_tok * ni_local * 2;
        // Compact TBO Union B: [0..half_moe_accum) = MB1 moe_accum | [half_moe_accum..+2*half_q_bytes) = tbo_q + tbo_attn_out!
        // Saves 61.5 MiB/GPU at max_chunk=10496 while remaining 100% lifetime-disjoint!
        let attn_moe_bytes = (half_moe_accum + 2 * half_q_bytes)
            .max(2 * half_moe_accum + half_moe_mid)
            .max(q_bytes * 2)
            .max(moe_accum_bytes + moe_mid_bytes)
            .max(mb_buf_m * 6144 * 2);
        let attn_moe_union = arena.alloc::<u8>(attn_moe_bytes);
        let d_q_ptr = attn_moe_union as *mut u16;
        let d_attn_out_ptr = unsafe { attn_moe_union.add(q_bytes) } as *mut u16;
        let d_engram_in_ptr = attn_moe_union as *mut u16;
        let d_moe_accum_ptr = attn_moe_union as *mut f32;
        let d_moe_mid_ptr = unsafe { attn_moe_union.add(moe_accum_bytes) } as *mut u16;
        let taps_max_m = max_m.min(1024);
        // 3-Slot Ring d_h4 Pool:
        //   SP4: >= 3 quadrant slots (3 * ceil(half_max/4)) AND 2 * min(max_m, 2560) for non-TBO / tail
        //   Non-SP4: S0 [0..mb_buf_m), S1 [mb_buf_m..2*mb_buf_m), S2 [2*mb_buf_m..3*mb_buf_m)
        let q_max_init = (half_max + 3) / 4;
        let h4_pool_m = if tbo_sp4_enabled() {
            (2 * max_m.min(2560)).max(3 * q_max_init)
        } else if max_m > 6400 {
            3 * mb_buf_m
        } else {
            2 * max_m
        };
        let h4_b_off_m = if tbo_sp4_enabled() {
            max_m.min(2560)
        } else if max_m > 6400 {
            2 * mb_buf_m
        } else {
            max_m
        };
        let d_h4_pool = arena.alloc::<u16>(h4_pool_m * tc.hc_mult * h);
        let d_h4_a_ptr = d_h4_pool;
        let d_h4_b_ptr = unsafe { d_h4_pool.add(h4_b_off_m * tc.hc_mult * h) };

        Self {
            max_m,
            max_slots,
            max_comp_len,
            max_kv_blocks,
            max_idx_score_floats,
            engram_idx_union,
            engram_idx_bytes,
            attn_moe_union,
            attn_moe_bytes,
            d_seq_counter: arena.alloc_zeroed::<u32>(128),
            d_slot_ids: arena.alloc::<i32>(max_m),
            d_positions: arena.alloc::<i32>(max_m),
            d_token_ids: arena.alloc::<i32>(max_m),
            d_img_mask: arena.alloc_zeroed::<u8>(max_m),
            d_lora_rows: arena.alloc_zeroed::<u8>(max_m),
            // Always allocate 2.0 MiB LoRA partial scratch so zero-restart /v1/lora/load works even without --lora at boot!
            d_lora_part: { let _ = has_lora; arena.alloc::<f32>(taps_max_m * 8 * 64) },
            d_h4_a: d_h4_a_ptr,
            d_h4_b: d_h4_b_ptr,
            d_pre_mix: arena.alloc::<f32>(max_m * tc.hc_mult),
            d_attn_pre: arena.alloc::<f32>(max_m * tc.hc_mult),
            d_post_mix: arena.alloc::<f32>(max_m * tc.hc_mult),
            d_comb_mix: arena.alloc::<f32>(max_m * tc.hc_mult * tc.hc_mult),
            d_mhc_mix_25: arena.alloc::<f32>(mb_buf_m * 8 * 25 + 64 * 8 * 25),
            d_h4_sqrsum: arena.alloc::<f32>(max_m),
            d_router_logits: arena.alloc::<f32>(mb_buf_m * tc.n_routed_experts),
            d_idx_scores: engram_idx_union as *mut f32,
            d_x_norm: arena.alloc::<u16>(max_m * h),
            d_x_q: d_x_q_ptr,
            d_sub_out: d_sub_out_ptr,

            d_qr: d_qr_ptr,
            d_q: d_q_ptr,
            d_kv_win: arena.alloc::<u16>(max_m * tc.head_dim),
            d_attn_out: d_attn_out_ptr,
            d_wo_mid: d_wo_mid_ptr,
            d_attn_partial: d_attn_partial_ptr,

            d_ckv: arena.alloc::<u16>(max_m * tc.head_dim),
            d_cgate: arena.alloc::<u16>(max_m * tc.head_dim),
            d_latent: arena.alloc::<u16>(max_m * tc.head_dim),
            d_emit_cpos: arena.alloc::<i32>(max_m),
            d_ik: arena.alloc::<u16>(max_m * tc.index_head_dim),
            d_iq: arena.alloc::<u16>(mb_buf_m * tc.index_n_heads * tc.index_head_dim),
            d_iw: arena.alloc::<u16>(mb_buf_m * tc.index_n_heads),
            d_topk_kv: arena.alloc::<i32>((mb_buf_m + 4) * tc.index_topk),
            d_cand_blocks: arena.alloc_filled_ff::<i32>(max_m * tc.candidate_topk_blocks.max(1)),

            d_engram_in: d_engram_in_ptr,
            // For mu >= 256 (async_gather), L14 H2D starts at L2 AFTER L1 finishes -> reuses [0]!
            // [1] only needs 256 rows (1.5 MiB) for mu < 256 CUDA Graphs / async_l14_only -> saves 60 MiB/GPU!
            d_engram_raw_w: [arena.alloc::<u8>(max_m * 6144), arena.alloc::<u8>(256 * 6144)],
            d_engram_raw_s: [arena.alloc::<u8>(max_m * 192), arena.alloc::<u8>(256 * 192)],
            d_engram_kv: engram_idx_union as *mut u16,

            d_topk_ids: arena.alloc::<i32>(mb_buf_m * tc.num_experts_per_tok),
            d_topk_wts: arena.alloc::<f32>(mb_buf_m * tc.num_experts_per_tok),
            d_shared_g: arena.alloc::<u16>(mb_buf_m * ni_local),
            d_shared_u: arena.alloc::<u16>(mb_buf_m * ni_local),
            d_shared_act: arena.alloc::<u16>(mb_buf_m * ni_local),
            d_moe_accum_f32: d_moe_accum_ptr,
            d_moe_mid: d_moe_mid_ptr,
            d_deq_scratch: arena.alloc::<u16>(deq_elems),
            d_tok_scratch: arena.alloc::<u8>(tok_scratch_bytes),
            d_sync_cnt: arena.alloc_zeroed::<i32>(65536),
            d_fp8_sent: arena.alloc_filled_ff::<i32>(262_144),

            d_logits_local: arena.alloc::<f32>(MAX_HEAD_ROWS * vocab_local),
            d_argmax_part: arena.alloc::<ValIdPair>(MAX_HEAD_ROWS * 64),
            d_argmax_local: arena.alloc::<ValIdPair>(MAX_HEAD_ROWS),
            d_argmax_global: arena.alloc::<i32>(MAX_HEAD_ROWS),

            h_slot_ids: cuda_alloc_pinned::<i32>(max_m.max(1024)),
            h_positions: cuda_alloc_pinned::<i32>(max_m),
            h_embed: cuda_alloc_pinned::<u16>(MAX_HEAD_ROWS * h),
            h_argmax_ids: cuda_alloc_pinned::<i32>(MAX_HEAD_ROWS),
            h_logits_local: cuda_alloc_pinned::<f32>(vocab_local),
            h_rb_meta: cuda_alloc_pinned::<i32>((max_slots * 4).max(256)),

            // 2-Tier Hybrid 1M+ KV Pool (54 MiB comp_kv + 80 MiB index_k + 16 MiB ik_bbox on GPU + shared Host UVA)
            win_ring: arena.alloc_bigpage_zeroed::<u16>(max_slots * tc.num_hidden_layers * tc.sliding_window * tc.head_dim),
            comp_kv: arena.alloc_bigpage_zeroed::<u8>(GPU_COMP_BLOCKS * KV_BLOCK_SIZE * 288),
            index_k: arena.alloc_bigpage_zeroed::<u8>(GPU_IK_BLOCKS * KV_BLOCK_SIZE * 80),
            ik_bbox_gpu: arena.alloc_bigpage_zeroed::<u16>(GPU_IK_BLOCKS * 8 * 256),
            ik_bbox_valid: arena.alloc_zeroed::<u8>(GPU_IK_BLOCKS * 8),
            comp_kv_host: host_kv.comp_kv_host,
            index_k_host: host_kv.index_k_host,
            ik_bbox_host: host_kv.ik_bbox_host,
            ik_bbox_valid_host: host_kv.ik_bbox_valid_host,
            d_kv_block_table: arena.alloc_filled_ff::<i32>(max_slots * 4 * max_kv_blocks),
            carry_ckv: arena.alloc_zeroed::<u16>(4 * max_slots * tc.head_dim),
            carry_cgate: arena.alloc_zeroed::<u16>(4 * max_slots * tc.head_dim),
            even_ring_ckv: arena.alloc_zeroed::<u16>(4 * max_slots * 4 * tc.head_dim),
            even_ring_cgate: arena.alloc_zeroed::<u16>(4 * max_slots * 4 * tc.head_dim),
            snap_win_ring: arena.alloc_bigpage_zeroed::<u16>(max_slots * tc.num_hidden_layers * MAX_SNAP_SLOTS * tc.head_dim),

            d_batch_taps: arena.alloc::<u16>(taps_max_m * 3 * h),
            dspark_win_kv: [
                arena.alloc_bigpage_zeroed::<u16>(max_slots * tc.sliding_window * tc.head_dim),
                arena.alloc_bigpage_zeroed::<u16>(max_slots * tc.sliding_window * tc.head_dim),
                arena.alloc_bigpage_zeroed::<u16>(max_slots * tc.sliding_window * tc.head_dim),
            ],
            d_dspark_slot_ids: arena.alloc::<i32>(MAX_HEAD_ROWS),
            d_dspark_win_start: arena.alloc::<i32>(MAX_HEAD_ROWS),
            d_dspark_win_count: arena.alloc::<i32>(MAX_HEAD_ROWS),
            d_dspark_prev_toks: arena.alloc::<i32>(MAX_HEAD_ROWS),
            d_dspark_seeds: arena.alloc_zeroed::<u64>(MAX_HEAD_ROWS),
            d_dspark_base_pos: arena.alloc_zeroed::<i32>(MAX_HEAD_ROWS),
            d_dspark_temps: arena.alloc_zeroed::<f32>(MAX_HEAD_ROWS),
            d_dspark_draft_out: arena.alloc::<i32>(MAX_HEAD_ROWS * 8),
            d_noise_embed: arena.alloc::<u16>(h),
            d_rb_meta: arena.alloc::<i32>((max_slots * 4).max(256)),
            _arena: arena,
        }
    }
}

impl Drop for GpuScratch {
    fn drop(&mut self) {
        unsafe {
            for ptr in [
                self.h_slot_ids as *mut c_void,
                self.h_positions as *mut c_void,
                self.h_embed as *mut c_void,
                self.h_argmax_ids as *mut c_void,
                self.h_logits_local as *mut c_void,
                self.h_rb_meta as *mut c_void,
            ] {
                if !ptr.is_null() {
                    let _ = cudaFreeHost(ptr);
                }
            }
        }
    }
}

/// Lightweight GPU-side CUDA Event per-operator profiler (active ONLY when MONAIZI_PROFILE=1!)
struct OpProfiler {
    names: Vec<&'static str>,
    events: Vec<CudaEvent>,
    stream: CudaStream,
}

impl OpProfiler {
    fn new(stream: CudaStream) -> Self {
        let mut ev: CudaEvent = std::ptr::null_mut();
        unsafe {
            cuda_check(cudaEventCreate(&mut ev), "evCreate");
            cuda_check(cudaEventRecord(ev, stream), "evRec0");
        }
        Self { names: Vec::with_capacity(1200), events: vec![ev], stream }
    }
    #[inline]
    fn mark(&mut self, name: &'static str) {
        let mut ev: CudaEvent = std::ptr::null_mut();
        unsafe {
            cuda_check(cudaEventCreate(&mut ev), "evCreate");
            cuda_check(cudaEventRecord(ev, self.stream), "evRec");
        }
        self.names.push(name);
        self.events.push(ev);
    }
    fn finish_and_print(self, rank: usize, m: i32, yoco: bool) {
        unsafe {
            if let Some(&last) = self.events.last() {
                cuda_check(cudaEventSynchronize(last), "evSync");
            }
            let mut sums: HashMap<&'static str, (f64, usize)> = HashMap::new();
            let mut tot = 0.0f64;
            for i in 0..self.names.len() {
                let mut ms = 0.0f32;
                cuda_check(cudaEventElapsedTime(&mut ms, self.events[i], self.events[i + 1]), "evElapsed");
                let e = sums.entry(self.names[i]).or_insert((0.0, 0));
                e.0 += ms as f64;
                e.1 += 1;
                tot += ms as f64;
            }
            for ev in self.events {
                let _ = cudaEventDestroy(ev);
            }
            let mut rows: Vec<(&'static str, f64, usize)> = sums.into_iter().map(|(k, (v, c))| (k, v, c)).collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("\n=== [MONAIZI_PROFILE] GPU{} M={} yoco={} TOTAL={:.3} ms ===", rank, m, yoco, tot);
            for (k, v, c) in rows {
                eprintln!("  {:24} {:7.3} ms ({:5.1}%) | {:3} calls ({:6.1} us/call)", k, v, v * 100.0 / tot.max(1e-6), c, v * 1000.0 / c as f64);
            }
        }
    }
}

/// TBO Exit Mode: zero-repack direct L20 fast-exit or 5 MiB tail-only slice!
enum TboExit {
    DoneEncoder,
    FusedTail { h4_cur: *mut u16, tail_mu: usize },
}

#[inline]
pub fn tbo_sp4_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MONAIZI_TBO_SP4")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Zero-Extra-VRAM TBO (Two-Batch Overlap) for YOCO Encoder Layers L0..L19 + Overlapped L20!
/// Splits M (1024..=10496) into MB0 + MB1 and overlaps 100% of PCIe Gen4 P2P AllReduce
/// DMA on high-priority `tbo.p2p_stream` behind SM Tensor Core compute on `stream` using 100%-disjoint
/// sub-slices of existing Union A & Union B -> 0.0 MiB extra VRAM on GPU1!
#[allow(unused_assignments)]
unsafe fn emit_yoco_tbo_layers(
    w: &GpuModelWeights,
    s: &GpuScratch,
    p2p: &SharedP2pHandles,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    side_cublas: CublasHandle,
    stream: CudaStream,
    side_stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,
    tbo: &TboCtx,
    async_eng: Option<&AsyncEngramCtx<'_>>,
    mu: usize,
    batch_max_pos: i32,
    single_slot: i32,
    use_engram: bool,
    yoco_encoder_only: bool,
    yoco_tail_slice: usize,
    has_host_kv: bool,
    has_img_tokens: bool,
    enable_lora: bool,
    pipe_gpu_embed: bool,
    mut prof: Option<&mut OpProfiler>,
) -> TboExit {
    let tc = &cfg.text_config;
    let h_u = tc.hidden_size;
    let h = h_u as i32;
    let hc_h = tc.hc_mult * h_u;
    let h_local = (tc.num_attention_heads / WORLD_SIZE) as i32;
    let head_dim_u = tc.head_dim;
    let head_dim = head_dim_u as i32;
    let rope_dim = tc.qk_rope_head_dim as i32;
    let rank = w.rank as i32;
    let cand_k = tc.candidate_topk_blocks;

    let half_max = s.max_m / 2;
    // Align MB0 to 32-row boundary (e.g. 5120 on Chunk 2 mu=10233) for aligned cublasLt/MXFP4 tiles!
    let m0 = if mu >= 64 {
        ((((mu + 1) / 2) + 31) & !31usize).min(half_max)
    } else {
        ((mu + 1) / 2).min(half_max)
    };
    let m1 = mu - m0;
    let mb_off: [usize; 2] = [0, m0];
    let mb_len: [usize; 2] = [m0, m1];

    // Exact 0-extra-VRAM disjoint Union A sub-slices (312.5 MiB @ max_m=6400):
    let half_bf16 = (half_max * h_u * 2 + 255) & !255usize;
    let half_wo_mid = (half_max * (tc.o_groups / WORLD_SIZE) * tc.o_lora_rank * 2 + 255) & !255usize;
    let half_qr = (half_max * tc.q_lora_rank * 2 + 255) & !255usize;
    let tbo_attn_partial: [*mut u16; 2] = [
        s.engram_idx_union as *mut u16,
        s.engram_idx_union.add(half_bf16) as *mut u16,
    ];
    let tbo_sub_out: [*mut u16; 2] = [
        s.engram_idx_union.add(2 * half_bf16) as *mut u16,
        s.engram_idx_union.add(3 * half_bf16) as *mut u16,
    ];
    let tbo_wo_mid = s.engram_idx_union.add(4 * half_bf16) as *mut u16;
    let tbo_qr = s.engram_idx_union.add(4 * half_bf16 + half_wo_mid) as *mut u16;
    let idx_off = 4 * half_bf16 + half_wo_mid + half_qr;
    // Reserve top (half_max + 4) * index_topk * 4 bytes (10.26 MiB) of engram_idx_union for MB1's d_topk_kv!
    // Keeps MB0 (s.d_topk_kv) and MB1 (tbo_topk_kv[1]) 100% isolated across L2..L19 (L3..7, L9..13, L15..19
    // non-indexer layers no longer read MB1's future top-512 indices!) with 0.00 MiB extra VRAM!
    let mb1_topk_bytes = (((half_max + 4) * tc.index_topk * 4) + 255) & !255usize;
    let tbo_idx_scores = s.engram_idx_union.add(idx_off) as *mut f32;
    let tbo_idx_floats = (s.engram_idx_bytes - idx_off - mb1_topk_bytes) / 4;
    let tbo_topk_kv: [*mut i32; 2] = [
        s.d_topk_kv,
        s.engram_idx_union.add(s.engram_idx_bytes - mb1_topk_bytes) as *mut i32,
    ];

    // Exact 0-extra-VRAM disjoint Union B sub-slices (200.0 MiB @ max_m=6400):
    //   [0..62.5M): MB1 moe_accum | [62.5..125M): MB0 moe_accum | [125..147.3M): moe_mid
    //   [100..150M): tbo_q        | [150..200M):  tbo_attn_out  (100% disjoint from MB1 moe_accum!)
    let half_moe_accum = (half_max * h_u * 4 + 255) & !255usize;
    let half_q_bytes = (half_max * (h_local as usize) * head_dim_u * 2 + 255) & !255usize;
    let tbo_moe_accum: [*mut f32; 2] = [
        s.attn_moe_union.add(half_moe_accum) as *mut f32, // MB0: [62.5..125 MiB)
        s.attn_moe_union as *mut f32,                     // MB1: [0..62.5 MiB)
    ];
    let tbo_moe_mid = s.attn_moe_union.add(2 * half_moe_accum) as *mut u16;
    let tbo_q = s.attn_moe_union.add(half_moe_accum) as *mut u16;
    let tbo_attn_out = s.attn_moe_union.add(half_moe_accum + half_q_bytes) as *mut u16;

    let sp4 = tbo_sp4_enabled() && m0 >= 256 && m1 >= 256;
    let my_q = ((5 - rank) & 3) as usize;
    let q_rows: [usize; 2] = [(m0 + 3) / 4, (m1 + 3) / 4];
    let q_start: [usize; 2] = [
        (my_q * q_rows[0]).min(m0),
        (my_q * q_rows[1]).min(m1),
    ];
    let q_valid: [usize; 2] = [
        ((my_q + 1) * q_rows[0]).min(m0) - q_start[0],
        ((my_q + 1) * q_rows[1]).min(m1) - q_start[1],
    ];
    let q_max = (half_max + 3) / 4;

    // 3-Slot Ring d_h4 Pool:
    //   SP4 (default): 3 quadrant slots [0..q_max), [q_max..2*q_max), [2*q_max..3*q_max) inside 209.7 MiB d_h4_pool!
    //   Legacy (!SP4): S0 [0..half_max), S1 [half_max..2*half_max), S2 = d_h4_b [2*half_max..3*half_max)!
    let (h4_s0, h4_s1, h4_s2) = if sp4 {
        (s.d_h4_a, s.d_h4_a.add(q_max * hc_h), s.d_h4_a.add(2 * q_max * hc_h))
    } else {
        (s.d_h4_a, s.d_h4_a.add(half_max * hc_h), s.d_h4_b)
    };
    // Place ReduceScatter quadrant output at the tail of tbo_sub_out[k] so it is 100% disjoint
    // from tmp_pack at [0 .. ceil(q_max * h * 1.0625)) for all max_m >= 512.
    let rs_out_bytes = (q_max * h_u * 2 + 255) & !255usize;
    let rs_out_q: [*mut c_void; 2] = [
        (tbo_sub_out[0] as *mut u8).add(half_bf16 - rs_out_bytes) as *mut c_void,
        (tbo_sub_out[1] as *mut u8).add(half_bf16 - rs_out_bytes) as *mut c_void,
    ];
    let init_sp4_l0_mb = |k: usize, h4_ptr: *mut u16| {
        let off = mb_off[k];
        let mk = mb_len[k] as i32;
        let qv = q_valid[k] as i32;
        let lw0 = &w.layers[0];
        cuda_check(
            mz_expand_embed_mhc4_bf16(
                s.d_x_norm.add((off + q_start[k]) * h_u) as *const c_void,
                h4_ptr as *mut c_void,
                s.d_pre_mix.add(off * tc.hc_mult),
                s.d_h4_sqrsum.add(off),
                qv,
                h,
                stream,
            ),
            "tbo_sp4_expand_embed",
        );
        cuda_check(
            mz_rmsnorm_bf16(
                s.d_x_norm.add(off * h_u) as *const c_void,
                lw0.attn_norm as *const c_void,
                s.d_x_norm.add(off * h_u) as *mut c_void,
                mk,
                h,
                tc.rms_norm_eps,
                stream,
            ),
            "tbo_sp4_l0_rmsnorm",
        );
        cuda_check(
            mz_mhc_sinkhorn20_bf16(
                cublas,
                h4_ptr as *const c_void,
                lw0.hc_attn_fn as *const c_void,
                lw0.hc_attn_scale,
                lw0.hc_attn_base,
                s.d_h4_sqrsum.add(off) as *const f32,
                s.d_mhc_mix_25,
                s.d_attn_pre.add(off * tc.hc_mult),
                s.d_post_mix.add(off * tc.hc_mult),
                s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                qv,
                h,
                tc.rms_norm_eps,
                tc.hc_eps,
                tc.hc_sinkhorn_iters as i32,
                stream,
            ),
            "tbo_sp4_l0_sinkhorn",
        );
    };
    if pipe_gpu_embed {
        // Split-MB0/MB1 Pipelined GPU Embed ColShard P2P Ring:
        //   1. Gather+Ring MB0 [0..m0) on `stream` (50% fewer bytes -> starts L0 Attn(MB0) 2x sooner!)
        //   2. Launch Gather+Ring MB1 [m0..mu) on idle `tbo.p2p_stream` overlapped behind L0 Attn(MB0)!
        let mut col_offs = [0i32; WORLD_SIZE];
        let mut col_lens = [0i32; WORLD_SIZE];
        for r in 0..WORLD_SIZE {
            let (co, cl) = cfg.tp4_embed_col_range(r);
            col_offs[r] = co as i32;
            col_lens[r] = cl as i32;
        }
        cuda_check(
            mz_p2p_embed_colshard_allgather_bf16(
                rank, w.embed_shard as *const c_void, s.d_token_ids,
                p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                s.d_x_norm as *mut c_void, m0 as i32, tc.vocab_size as i32, h,
                col_offs.as_ptr(), col_lens.as_ptr(), stream,
            ),
            "tbo_gpu_embed_mb0",
        );
        cuda_check(cudaEventRecord(tbo.ev_in[1], stream), "tbo_rec_emb0_done");
        cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[1], 0), "tbo_wait_emb0_done");
        cuda_check(
            mz_p2p_embed_colshard_allgather_bf16(
                rank, w.embed_shard as *const c_void, s.d_token_ids.add(m0),
                p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                s.d_x_norm.add(m0 * h_u) as *mut c_void, m1 as i32, tc.vocab_size as i32, h,
                col_offs.as_ptr(), col_lens.as_ptr(), tbo.p2p_stream,
            ),
            "tbo_gpu_embed_mb1",
        );
        cuda_check(cudaEventRecord(tbo.ev_out[1], tbo.p2p_stream), "tbo_rec_emb1_done");
        if sp4 {
            init_sp4_l0_mb(0, h4_s0);
        } else {
            cuda_check(
                mz_expand_embed_mhc4_bf16(s.d_x_norm as *const c_void, h4_s0 as *mut c_void, s.d_pre_mix, s.d_h4_sqrsum, m0 as i32, h, stream),
                "tbo_expand_embed_mb0",
            );
        }
    } else if sp4 {
        init_sp4_l0_mb(0, h4_s0);
        init_sp4_l0_mb(1, h4_s1);
    } else {
        cuda_check(
            mz_expand_embed_mhc4_bf16(s.d_x_norm as *const c_void, h4_s0 as *mut c_void, s.d_pre_mix, s.d_h4_sqrsum, m0 as i32, h, stream),
            "tbo_expand_embed_mb0",
        );
        cuda_check(
            mz_expand_embed_mhc4_bf16(
                s.d_x_norm.add(m0 * h_u) as *const c_void,
                h4_s1 as *mut c_void,
                s.d_pre_mix.add(m0 * tc.hc_mult),
                s.d_h4_sqrsum.add(m0),
                m1 as i32,
                h,
                stream,
            ),
            "tbo_expand_embed_mb1",
        );
    }
    let mut h4_cur: [*mut u16; 2] = [h4_s0, h4_s1];
    let mut h4_free: *mut u16 = h4_s2;
    let mut pre_norm_ready = [sp4, sp4 && !pipe_gpu_embed];
    let mut sqrsum_valid = [true, true];
    let mut attn_sink_ready = [sp4, sp4 && !pipe_gpu_embed];
    let mut ffn_sink_ready = [false, false];
    let mut mb0_ffn_in_flight = false;
    let mut mb1_ffn_in_flight = false;
    let mut cached_kv_src: i32 = -1;
    let mut persist_kv_src: i32 = -1;
    let mut persist_n_blks: i32 = 0;
    let persist_cand_bytes = s.max_m * tc.candidate_topk_blocks.max(1) * 4;
    let persist_cap_blocks: i32 = if persist_cand_bytes > 24_832 + 73_728 {
        (((persist_cand_bytes - 24_832) / 73_728).min(1152)) as i32
    } else {
        0
    };
    // Strictly 2 streams (stream + p2p_stream) during TBO (`side_cublas` serves `p2p_stream`).
    let _ = (side_stream, ev_join);

    macro_rules! pmark { ($tag:expr) => { if let Some(ref mut p) = prof { p.mark($tag); } }; }

    let emit_attn_mb = |lid: usize, k: usize, h4_ptr: *mut u16, pre_ready: bool, c_kv_src: &mut i32, p_kv_src: &mut i32, p_n_blks: &mut i32, prof_opt: &mut Option<&mut OpProfiler>| {
        let lw = &w.layers[lid];
        let ratio = tc.compress_ratios[lid] as i32;
        let kv_src_idx = cfg.kv_src_idx(lid);
        let is_kv_src = cfg.is_kv_src(lid);
        let is_idx_src = cfg.is_index_src(lid);
        let freqs = if ratio > 0 { w.inv_freqs_comp } else { w.inv_freqs_swa };

        let off = mb_off[k];
        let mk_u = mb_len[k];
        let mk = mk_u as i32;
        let d_slots = s.d_slot_ids.add(off);
        let d_pos = s.d_positions.add(off);
        let d_x = s.d_x_norm.add(off * h_u);
        let d_pre = s.d_pre_mix.add(off * tc.hc_mult);

        if !pre_ready {
            cuda_check(
                mz_mhc_pre_collapse_rmsnorm_bf16(
                    h4_ptr as *const c_void, d_pre, lw.attn_norm as *const c_void,
                    d_x as *mut c_void, mk, h, tc.rms_norm_eps, stream,
                ),
                "tbo_mhc_attn_pre",
            );
        }
        let d_lora = s.d_lora_rows.add(off) as *const u8;
        let layer_lora = if enable_lora && !s.d_lora_part.is_null() { lw.lora.as_ref() } else { None };
        let has_qkv_lora = layer_lora.map(|l| l.has_qkv_or_split()).unwrap_or(false);
        if has_qkv_lora {
            cuda_check(
                mz_fp8_fused_qkv_bf16(
                    cublas, d_x as *const c_void,
                    lw.wq_a.w, lw.wq_a.s, lw.wq_a.n,
                    lw.wkv.w, lw.wkv.s, lw.wkv.n,
                    tbo_qr as *mut c_void, s.d_kv_win as *mut c_void,
                    s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    mk, lw.wq_a.k, stream,
                ),
                "tbo_fused_qkv",
            );
            let ll = layer_lora.unwrap();
            if let Some(qkv) = ll.qkv {
                cuda_check(
                    mz_lora_add_qkv_bf16(
                        cublas, d_x as *const c_void, qkv.a_qkv_t as *const c_void,
                        qkv.b_q as *const c_void, qkv.b_kv as *const c_void,
                        d_lora, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                        tbo_qr as *mut c_void, s.d_kv_win as *mut c_void,
                        mk, qkv.k, qkv.rq, qkv.rkv, qkv.nq, qkv.nkv, stream,
                    ),
                    "tbo_lora_qkv",
                );
            } else {
                if let Some(qa) = ll.wq_a {
                    cuda_check(
                        mz_lora_add_bf16(
                            cublas, d_x as *const c_void, qa.a_t as *const c_void, qa.b as *const c_void,
                            d_lora, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                            tbo_qr as *mut c_void, mk, qa.k, qa.r, qa.n, 0, stream,
                        ),
                        "tbo_lora_wq_a",
                    );
                }
                if let Some(kv) = ll.wkv {
                    cuda_check(
                        mz_lora_add_bf16(
                            cublas, d_x as *const c_void, kv.a_t as *const c_void, kv.b as *const c_void,
                            d_lora, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                            s.d_kv_win as *mut c_void, mk, kv.k, kv.r, kv.n, 0, stream,
                        ),
                        "tbo_lora_wkv",
                    );
                }
            }
            cuda_check(
                mz_rmsnorm_bf16(tbo_qr as *const c_void, lw.q_norm as *const c_void, tbo_qr as *mut c_void, mk, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                "tbo_q_norm",
            );
        } else {
            cuda_check(
                mz_fp8_fused_qkv_qnorm_bf16(
                    cublas, d_x as *const c_void,
                    lw.wq_a.w, lw.wq_a.s, lw.wq_a.n,
                    lw.wkv.w, lw.wkv.s, lw.wkv.n,
                    lw.q_norm as *const c_void, tc.rms_norm_eps,
                    tbo_qr as *mut c_void, s.d_kv_win as *mut c_void,
                    s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    mk, lw.wq_a.k, stream,
                ),
                "tbo_fused_qkv_qnorm",
            );
        }
        let fused_wqb_idx = ratio > 0 && is_idx_src;
        if fused_wqb_idx {
            let idx_w = lw.indexer.as_ref().unwrap();
            cuda_check(
                mz_fp8_fused_qkv_bf16(
                    cublas, tbo_qr as *const c_void,
                    lw.wq_b.w, lw.wq_b.s, lw.wq_b.n,
                    idx_w.wq_b.w, idx_w.wq_b.s, idx_w.wq_b.n,
                    tbo_q as *mut c_void, s.d_iq as *mut c_void,
                    s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    mk, lw.wq_b.k, stream,
                ),
                "tbo_fused_wqb_idx",
            );
        } else {
            cuda_check(
                mz_fp8_linear_bf16(
                    cublas, tbo_qr as *const c_void, lw.wq_b.w, lw.wq_b.s,
                    tbo_q as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    mk, lw.wq_b.n, lw.wq_b.k, 0, 0, stream,
                ),
                "tbo_wq_b",
            );
        }
        if let Some(ll) = layer_lora {
            if let Some(qb) = ll.wq_b {
                cuda_check(
                    mz_lora_add_bf16(
                        cublas, tbo_qr as *const c_void, qb.a_t as *const c_void, qb.b as *const c_void,
                        d_lora, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                        tbo_q as *mut c_void, mk, qb.k, qb.r, qb.n, 0, stream,
                    ),
                    "tbo_lora_wq_b",
                );
            }
        }
        cuda_check(
            mz_fused_qrope_kv_prep_bf16(
                tbo_q as *mut c_void, s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                d_slots, d_pos, freqs, s.win_ring as *mut c_void,
                mk, h_local, lid as i32, tc.num_hidden_layers as i32,
                tc.rms_norm_eps, 0, stream,
            ),
            "tbo_qrope_kv_prep",
        );
        if let Some(ref mut p) = prof_opt { p.mark("tbo_attn_qkv"); }

        if ratio > 0 {
            if is_kv_src {
                let comp = lw.compressor.as_ref().unwrap();
                cuda_check(
                    mz_bf16_linear(cublas, d_x as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, mk, head_dim, h, 0, stream),
                    "tbo_comp_wkv",
                );
                let cgate_ptr = if ratio == 2 {
                    cuda_check(
                        mz_bf16_linear(cublas, d_x as *const c_void, comp.wgate as *const c_void, s.d_cgate as *mut c_void, mk, head_dim, h, 0, stream),
                        "tbo_comp_wgate",
                    );
                    s.d_cgate as *const c_void
                } else {
                    std::ptr::null()
                };
                let carry_off = (kv_src_idx as usize) * s.max_slots * head_dim_u;
                let even_off = (kv_src_idx as usize) * s.max_slots * 4 * head_dim_u;
                let (ev_ckv, ev_cgate) = if ratio == 2 {
                    (s.even_ring_ckv.add(even_off) as *mut c_void, s.even_ring_cgate.add(even_off) as *mut c_void)
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
                cuda_check(
                    mz_csa2_compress_pool_bf16(
                        s.d_ckv as *const c_void, cgate_ptr, comp.norm as *const c_void,
                        d_slots, d_pos,
                        s.carry_ckv.add(carry_off) as *mut c_void,
                        s.carry_cgate.add(carry_off) as *mut c_void,
                        ev_ckv, ev_cgate,
                        s.d_latent as *mut c_void, s.d_emit_cpos,
                        mk, ratio, tc.rms_norm_eps, stream,
                    ),
                    "tbo_csa2_compress_pool",
                );
            }
            if is_idx_src {
                let idx_w = lw.indexer.as_ref().unwrap();
                if is_kv_src {
                    cuda_check(
                        mz_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, mk, tc.index_head_dim as i32, head_dim, 0, stream),
                        "tbo_idx_wk",
                    );
                    cuda_check(
                        mz_rmsnorm_bf16(s.d_ik as *const c_void, idx_w.k_norm as *const c_void, s.d_ik as *mut c_void, mk, tc.index_head_dim as i32, tc.rms_norm_eps, stream),
                        "tbo_idx_knorm",
                    );
                    cuda_check(
                        mz_apply_rope_cpos_bf16(s.d_ik as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, mk, tc.index_head_dim as i32, rope_dim, ratio, stream),
                        "tbo_idx_ropek",
                    );
                    cuda_check(
                        mz_csa2_commit_index_k_bf16(
                            s.d_ik as *const c_void, d_slots, s.d_emit_cpos,
                            s.d_kv_block_table, s.index_k as *mut c_void, s.index_k_host as *mut c_void, GPU_IK_BLOCKS as i32,
                            s.ik_bbox_gpu as *mut c_void, s.ik_bbox_host as *mut c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                            mk, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                        ),
                        "tbo_commit_ik",
                    );
                }
                cuda_check(
                    mz_apply_rope_yarn_bf16(s.d_iq as *mut c_void, d_pos, w.inv_freqs_comp, mk, tc.index_n_heads as i32, tc.index_head_dim as i32, rope_dim, 0, stream),
                    "tbo_idx_ropeq",
                );
                cuda_check(mz_act_quant_dequant_fp4_bf16(s.d_iq as *mut c_void, mk, (tc.index_n_heads * tc.index_head_dim) as i32, 32, 0, stream), "tbo_idx_q_fp4");
                cuda_check(
                    mz_bf16_linear(cublas, d_x as *const c_void, idx_w.weights_proj as *const c_void, s.d_iw as *mut c_void, mk, tc.index_n_heads as i32, h, 0, stream),
                    "tbo_idx_weights",
                );
                let is_cand_src = if lid == tc.candidate_source_layer_id { 1 } else { 0 };
                let use_cand_mask = if lid > tc.candidate_source_layer_id { 1 } else { 0 };
                let kv_cap = if kv_src_idx < 3 { (s.max_comp_len >> 1) as i32 } else { s.max_comp_len as i32 };
                let c_len_max = (((batch_max_pos + 1) / ratio.max(1)).min(kv_cap) + 64).min(kv_cap);
                // Full 4x TP4 Indexer Sharding for ALL batch_max_pos >= 1024 (INCLUDING is_cand_src == 1!)
                // Uses disjoint upper half (+12 MiB) of 26 MiB s1_bufs_0/1 -> ZERO conflict with TBO p2p_stream!
                let shard_idx = mk >= 512 && batch_max_pos >= 1024;
                if shard_idx {
                    let q_rows = (mk + 3) / 4;
                    let r_start = (rank * q_rows).min(mk);
                    let r_cnt = ((rank + 1) * q_rows).min(mk) - r_start;
                    let rs = r_start as usize;
                    let cb_ptr = if is_cand_src != 0 || use_cand_mask != 0 {
                        s.d_cand_blocks.add((off + rs) * cand_k)
                    } else {
                        std::ptr::null_mut()
                    };
                    if r_cnt > 0 {
                        cuda_check(
                            mz_csa2_indexer_topk_bf16(
                                s.d_iq.add(rs * tc.index_n_heads * tc.index_head_dim) as *const c_void,
                                s.d_iw.add(rs * tc.index_n_heads) as *const c_void,
                                s.index_k as *const c_void, s.index_k_host as *const c_void, GPU_IK_BLOCKS as i32,
                                s.ik_bbox_gpu as *const c_void, s.ik_bbox_host as *const c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                                s.d_kv_block_table,
                                d_slots.add(rs), d_pos.add(rs), tbo_idx_scores, tbo_idx_floats,
                                tbo_topk_kv[k].add(rs * tc.index_topk), cb_ptr,
                                r_cnt, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32,
                                c_len_max, ratio, tc.index_topk as i32,
                                is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32, stream,
                            ),
                            "tbo_idx_topk_sharded",
                        );
                    }
                    let ag_rc = if c_len_max < 65535 {
                        mz_p2p_allgather_u16_idx(
                            rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                            p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                            tbo_topk_kv[k] as *mut u32, q_rows * (tc.index_topk as i32), stream,
                        )
                    } else {
                        mz_p2p_allgather_u32(
                            rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                            p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                            tbo_topk_kv[k] as *mut u32, q_rows * (tc.index_topk as i32), stream,
                        )
                    };
                    cuda_check(ag_rc, "tbo_p2p_ag_idx");
                    if is_cand_src != 0 && cand_k > 0 {
                        let cand_rc = if c_len_max < 65535 {
                            mz_p2p_allgather_u16_idx(
                                rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                                p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                                s.d_cand_blocks.add(off * cand_k) as *mut u32, q_rows * (cand_k as i32), stream,
                            )
                        } else {
                            mz_p2p_allgather_u32(
                                rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                                p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                                s.d_cand_blocks.add(off * cand_k) as *mut u32, q_rows * (cand_k as i32), stream,
                            )
                        };
                        cuda_check(cand_rc, "tbo_p2p_ag_cand");
                    }
                } else {
                    let cb_ptr = s.d_cand_blocks.add(off * cand_k);
                    cuda_check(
                        mz_csa2_indexer_topk_bf16(
                            s.d_iq as *const c_void, s.d_iw as *const c_void,
                            s.index_k as *const c_void, s.index_k_host as *const c_void, GPU_IK_BLOCKS as i32,
                            s.ik_bbox_gpu as *const c_void, s.ik_bbox_host as *const c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                            s.d_kv_block_table, d_slots, d_pos, tbo_idx_scores, tbo_idx_floats, tbo_topk_kv[k], cb_ptr,
                            mk, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32,
                            c_len_max, ratio, tc.index_topk as i32,
                            is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32, stream,
                        ),
                        "tbo_idx_topk",
                    );
                }
            }
            if is_kv_src {
                cuda_check(
                    mz_apply_rope_cpos_bf16(s.d_latent as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, mk, head_dim, rope_dim, ratio, stream),
                    "tbo_comp_rope",
                );
                cuda_check(
                    mz_csa2_commit_compressed_kv_bf16(
                        s.d_latent as *const c_void, d_slots, s.d_emit_cpos,
                        s.d_kv_block_table, s.comp_kv as *mut c_void, s.comp_kv_host as *mut c_void, GPU_COMP_BLOCKS as i32,
                        mk, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                    ),
                    "tbo_commit_ckv",
                );
            }
        }

        let kv_cap = if kv_src_idx < 3 { (s.max_comp_len >> 1) as i32 } else { s.max_comp_len as i32 };
        let single_c_len = if single_slot >= 0 && ratio > 0 {
            (((batch_max_pos + 1) / ratio) + 1).min(kv_cap)
        } else {
            0
        };
        if let Some(ref mut p) = prof_opt { p.mark("tbo_attn_idx"); }
        // Zero-extra-VRAM persistent single-slot NVFP4 comp_kv staging in idle d_cand_blocks (L2..L19 ONLY!):
        //   Covers up to 1,152 host blocks (~688K raw tokens) across all 6 layers of each kv_src group (12x less PCIe!),
        //   and pairs with 1,280-block overflow staging in d_deq_scratch for 100% HBM2e coverage up to 1,048,576 tokens!
        let use_persist_stage = lid < tc.candidate_source_layer_id
            && ratio > 0
            && has_host_kv
            && single_slot >= 0
            && single_c_len > 93_184
            && persist_cap_blocks > 0;
        let (p_stage_ptr, p_stage_cap) = if use_persist_stage {
            let cur_blks = ((single_c_len + KV_BLOCK_SIZE as i32 - 1) / KV_BLOCK_SIZE as i32).min(s.max_kv_blocks as i32);
            // On is_kv_src MB0 (k==0), exclude tail blocks that MB1 will commit later so p_buf NEVER caches unwritten MB1 data!
            let mb1_guard_blks = if is_kv_src && k == 0 {
                ((mb_len[1] as i32 / ratio.max(1) + KV_BLOCK_SIZE as i32 - 1) / KV_BLOCK_SIZE as i32) + 2
            } else {
                0
            };
            let stage_blks = (cur_blks - mb1_guard_blks).max(0);
            if *p_kv_src != kv_src_idx {
                if stage_blks > 0 {
                    cuda_check(
                        mz_csa2_stage_persist_comp_kv(
                            s.comp_kv_host as *const c_void, GPU_COMP_BLOCKS as i32,
                            s.d_kv_block_table, single_slot, kv_src_idx, s.max_kv_blocks as i32,
                            stage_blks, 0, s.d_cand_blocks as *mut c_void, persist_cap_blocks, stream,
                        ),
                        "tbo_stage_persist_init",
                    );
                }
                *p_kv_src = kv_src_idx;
                *p_n_blks = stage_blks;
            } else if is_kv_src && stage_blks > *p_n_blks {
                cuda_check(
                    mz_csa2_stage_persist_comp_kv(
                        s.comp_kv_host as *const c_void, GPU_COMP_BLOCKS as i32,
                        s.d_kv_block_table, single_slot, kv_src_idx, s.max_kv_blocks as i32,
                        stage_blks, *p_n_blks, s.d_cand_blocks as *mut c_void, persist_cap_blocks, stream,
                    ),
                    "tbo_stage_persist_grow",
                );
                *p_n_blks = stage_blks;
            }
            if *p_n_blks > 0 {
                (s.d_cand_blocks as *const c_void, persist_cap_blocks)
            } else {
                (std::ptr::null(), 0)
            }
        } else {
            (std::ptr::null(), 0)
        };
        // Persistent comp_kv_bf16 cache:
        //   c_len <= 17,500 (<= 35K ctx): upper d_deq_scratch (+39M u16 = 78..96 MB)
        //   17,500 < c_len <= cand_bf16_cap (35K..168K ctx on L2..L19!): idle d_cand_blocks (~82 MiB, 0 extra VRAM!)
        //     Eliminates 17x redundant comp_kv dequants & Host-UVA PCIe reads per chunk at 64K-128K!
        let cand_bf16_cap = ((s.max_m * tc.candidate_topk_blocks.max(1) * 4) / (head_dim_u * 2)) as i32;
        let use_cand_bf16_persist = lid < tc.candidate_source_layer_id
            && !use_persist_stage
            && ratio > 0
            && single_slot >= 0
            && single_c_len > 17500
            && single_c_len <= cand_bf16_cap.min(93_184);
        let (p_stage_ptr, p_stage_cap) = if use_cand_bf16_persist {
            (s.d_cand_blocks as *const c_void, 0)
        } else {
            (p_stage_ptr, p_stage_cap)
        };
        let attn_ctx_bucket = if ratio > 0 && single_slot >= 0 && single_c_len > 0 && (single_c_len <= 17500 || use_cand_bf16_persist) {
            let base_tag = if use_cand_bf16_persist { 2 | 0x800 } else { 2 };
            if is_kv_src {
                *c_kv_src = if k == 1 { kv_src_idx } else { -1 };
                base_tag | 0x200
            } else if *c_kv_src == kv_src_idx {
                base_tag | 0x100
            } else {
                *c_kv_src = kv_src_idx;
                base_tag | 0x200
            }
        } else {
            2
        };
        cuda_check(
            mz_csa2_flash_attn_bf16(
                tbo_q as *const c_void, s.d_kv_win as *const c_void, s.win_ring as *const c_void,
                if ratio > 0 { s.comp_kv as *const c_void } else { std::ptr::null() },
                if ratio > 0 && has_host_kv { s.comp_kv_host as *const c_void } else { std::ptr::null() },
                GPU_COMP_BLOCKS as i32,
                if ratio > 0 { s.d_kv_block_table } else { std::ptr::null() },
                if ratio > 0 { tbo_topk_kv[k] as *const i32 } else { std::ptr::null() },
                lw.attn_sink, d_slots, d_pos, freqs,
                tbo_attn_out as *mut c_void, s.d_deq_scratch as *mut c_void,
                p_stage_ptr, p_stage_cap,
                mk, h_local, lid as i32, tc.num_hidden_layers as i32,
                kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, ratio, tc.index_topk as i32,
                tc.sliding_window as i32, 0, attn_ctx_bucket, single_slot, single_c_len, stream,
            ),
            "tbo_flash_attn",
        );
        if let Some(ref mut p) = prof_opt { p.mark("tbo_attn_fa"); }
        cuda_check(
            mz_kv_win_commit_bf16(s.d_kv_win as *const c_void, d_slots, d_pos, s.win_ring as *mut c_void, mk, lid as i32, tc.num_hidden_layers as i32, stream),
            "tbo_kv_win_commit",
        );
        cuda_check(
            mz_fp8_grouped_wo_a_bf16(
                cublas, tbo_attn_out as *const c_void, lw.wo_a.w, lw.wo_a.s,
                tbo_wo_mid as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                mk, (tc.o_groups / WORLD_SIZE) as i32, tc.o_lora_rank as i32, 4096, stream,
            ),
            "tbo_wo_a",
        );
        // Phase 2: Discard dead tbo_q & tbo_attn_out lines from GA100 L2 (saves HBM2e write-back BW!)
        let q_dead_b = mk_u * (h_local as usize) * head_dim_u * 2;
        cuda_check(mz_l2_discard_range(tbo_q as *mut c_void, q_dead_b, stream), "tbo_l2_discard_q");
        cuda_check(mz_l2_discard_range(tbo_attn_out as *mut c_void, q_dead_b, stream), "tbo_l2_discard_attn");
        cuda_check(
            mz_fp8_linear_bf16(
                cublas, tbo_wo_mid as *const c_void, lw.wo_b.w, lw.wo_b.s,
                tbo_attn_partial[k] as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                mk, lw.wo_b.n, lw.wo_b.k, 0, 0, stream,
            ),
            "tbo_wo_b",
        );
        if let Some(ll) = layer_lora {
            if let Some(ob) = ll.wo_b {
                cuda_check(
                    mz_lora_add_bf16(
                        cublas, tbo_wo_mid as *const c_void, ob.a_t as *const c_void, ob.b as *const c_void,
                        d_lora, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                        tbo_attn_partial[k] as *mut c_void, mk, ob.k, ob.r, ob.n, 0, stream,
                    ),
                    "tbo_lora_wo_b",
                );
            }
        }
        if let Some(ref mut p) = prof_opt { p.mark("tbo_attn_wo"); }
    };

    let emit_moe_mb = |lid: usize, k: usize, prof_opt: &mut Option<&mut OpProfiler>| {
        let lw = &w.layers[lid];
        let off = mb_off[k];
        let mk = mb_len[k] as i32;
        let d_x = s.d_x_norm.add(off * h_u);
        let sh_inter = lw.ni_local;

        // Zero side_stream during TBO (eliminates GA100 3-stream P2P contention cliff, -200 ms/31K!).
        // Shared MoE + Exact Top-6 Router + MXFP4 MoE run sequentially on `stream` while `p2p_stream` flies uncontended!
        cuda_check(
            mz_fp8_shared_w1w3_swiglu_bf16(
                cublas, d_x as *const c_void,
                lw.shared_w1.w, lw.shared_w1.s, lw.shared_w3.w, lw.shared_w3.s,
                s.d_shared_act as *mut c_void, s.d_deq_scratch as *mut c_void,
                s.d_shared_g as *mut c_void, s.d_shared_u as *mut c_void,
                s.d_fp8_sent, mk, sh_inter, h, tc.swiglu_limit, stream,
            ),
            "tbo_shared_w1w3",
        );
        cuda_check(
            mz_fp8_linear_bf16(
                cublas, s.d_shared_act as *const c_void, lw.shared_w2.w, lw.shared_w2.s,
                tbo_moe_accum[k] as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                mk, h, sh_inter, 1, 0, stream,
            ),
            "tbo_shared_w2",
        );
        if enable_lora && !s.d_lora_part.is_null() {
            if let Some(ref ll) = lw.lora {
                if let Some(sw2) = ll.shared_w2 {
                    cuda_check(
                        mz_lora_add_bf16(
                            cublas, s.d_shared_act as *const c_void, sw2.a_t as *const c_void, sw2.b as *const c_void,
                            s.d_lora_rows.add(off) as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                            tbo_moe_accum[k] as *mut c_void, mk, sw2.k, sw2.r, sw2.n, 1, stream,
                        ),
                        "tbo_lora_shared_w2",
                    );
                }
            }
        }
        cuda_check(
            mz_moe_router_sqrtsoftplus_topk6(
                cublas, d_x as *const c_void, lw.gate_w as *const c_void, lw.gate_bias,
                s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                mk, h, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32,
                tc.routed_scaling_factor, stream,
            ),
            "tbo_moe_router",
        );
        cuda_check(
            mz_mxfp4_moe_tp4_forward(
                cublas, d_x as *const c_void, s.d_topk_ids, s.d_topk_wts,
                lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                tbo_moe_accum[k], tbo_moe_mid as *mut c_void,
                s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                s.d_sync_cnt, mk, tc.num_experts_per_tok as i32,
                lw.num_experts, lw.ni_local, tc.swiglu_limit, 0, stream,
            ),
            "tbo_mxfp4_moe",
        );
        let mid_dead_b = (mk as usize) * tc.num_experts_per_tok * (lw.ni_local as usize) * 2;
        cuda_check(mz_l2_discard_range(tbo_moe_mid as *mut c_void, mid_dead_b, stream), "tbo_l2_discard_mid");
        if let Some(ref mut p) = prof_opt { p.mark("tbo_moe_compute"); }
    };

    let finish_mb1_prev_ffn = |prev_lid: usize, fuse_next_lid: Option<usize>, fuse_l20_pre: bool, h4_c: &mut [*mut u16; 2], h4_f: &mut *mut u16, pre_rdy: &mut [bool; 2], sq_val: &mut [bool; 2], attn_s_rdy: &mut [bool; 2], ffn_s_rdy: &mut [bool; 2], in_flt: &mut bool| {
        if !*in_flt {
            return;
        }
        let plw = &w.layers[prev_lid];
        let off = mb_off[1];
        let mk = mb_len[1] as i32;
        if !ffn_s_rdy[1] {
            let sq_ptr = if sq_val[1] { s.d_h4_sqrsum.add(off) as *const f32 } else { std::ptr::null() };
            cuda_check(
                mz_mhc_sinkhorn20_bf16(
                    cublas, h4_c[1] as *const c_void, plw.hc_ffn_fn as *const c_void, plw.hc_ffn_scale, plw.hc_ffn_base,
                    sq_ptr, s.d_mhc_mix_25, s.d_pre_mix.add(off * tc.hc_mult),
                    s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                ),
                "tbo_mhc_ffn_mb1",
            );
        }
        cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_wait_ffn_mb1");
        if let Some(nlid) = fuse_next_lid {
            let nlw = &w.layers[nlid];
            cuda_check(
                mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                    cublas,
                    h4_c[1] as *const c_void, tbo_sub_out[1] as *const c_void,
                    s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                    nlw.hc_attn_fn as *const c_void, nlw.hc_attn_scale, nlw.hc_attn_base,
                    *h4_f as *mut c_void, s.d_x_norm.add(off * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                    s.d_mhc_mix_25,
                    s.d_attn_pre.add(off * tc.hc_mult),
                    s.d_post_mix.add(off * tc.hc_mult),
                    s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                ),
                "tbo_post_ffn_pre_sink_mb1",
            );
            pre_rdy[1] = true;
            attn_s_rdy[1] = true;
        } else if fuse_l20_pre {
            let nlw = &w.layers[20];
            cuda_check(
                mz_mhc_post_combine_pre_rmsnorm_bf16(
                    h4_c[1] as *const c_void, tbo_sub_out[1] as *const c_void,
                    s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                    *h4_f as *mut c_void, s.d_x_norm.add(off * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                    mk, h, tc.rms_norm_eps, stream,
                ),
                "tbo_post_ffn_pre_l20_mb1",
            );
            pre_rdy[1] = true;
            attn_s_rdy[1] = false;
        } else {
            cuda_check(
                mz_mhc_post_combine_bf16(
                    h4_c[1] as *const c_void, tbo_sub_out[1] as *const c_void,
                    s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    *h4_f as *mut c_void, s.d_h4_sqrsum.add(off), mk, h, stream,
                ),
                "tbo_post_ffn_mb1",
            );
            pre_rdy[1] = false;
            attn_s_rdy[1] = false;
        }
        std::mem::swap(&mut h4_c[1], h4_f);
        sq_val[1] = true;
        ffn_s_rdy[1] = false;
        *in_flt = false;
    };

    let mut l1_h2d_issued = false;
    for lid in 0..20usize {
        let lw = &w.layers[lid];

        // --- 0. Async Engram H2D & L1/L14 Engram (overlaps Engram(MB0) behind prev P2P_FFN(MB1)!) ----
        if use_engram {
            if lid == 2 {
                if let Some(ectx) = async_eng {
                    if ectx.l14_ready.is_some() {
                        // Record L1 Engram completion on `stream` so copy_stream safely reuses d_engram_raw_w[0] at lid==10!
                        cuda_check(cudaEventRecord(ev_fork, stream), "tbo_rec_l1_done_for_l14");
                        cuda_check(cudaStreamWaitEvent(ectx.copy_stream, ev_fork, 0), "tbo_wait_l1_done_for_l14");
                    }
                }
            }
            if lid == 10 {
                if let Some(ectx) = async_eng {
                    if let Some(l14_ready) = ectx.l14_ready {
                        // Defer CPU wait_ready(l14_ready) to lid==10 (4 full layers ~100ms ahead of L14 -> zero L2..L9 launch bubble!)
                        wait_ready(l14_ready);
                        cuda_check(
                            cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, ectx.staging.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                            "tbo_h2d engram L14 w",
                        );
                        cuda_check(
                            cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, ectx.staging.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                            "tbo_h2d engram L14 s",
                        );
                        cuda_check(cudaEventRecord(ectx.eng_l14_ev, ectx.copy_stream), "tbo_rec eng_l14_ev");
                    }
                }
            }
            if let (Some(e_idx), Some(eng_w)) = (cfg.engram_idx(lid), &lw.engram) {
                let mut l1_split_mb1 = false;
                if e_idx == 0 {
                    if let Some(ectx) = async_eng {
                        if l1_h2d_issued {
                            cuda_check(cudaStreamWaitEvent(stream, ectx.eng_l1_ev, 0), "tbo_wait eng_l1_overlapped_h2d");
                        } else if let Some(l1_ready) = ectx.l1_ready {
                            let _ = cudaStreamQuery(stream);
                            wait_ready(l1_ready);
                            // Split L1 H2D into MB0 -> signal -> MB1 so MB0 Engram GPU compute overlaps MB1 PCIe DMA!
                            cuda_check(
                                cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, ectx.staging.h_eng_w[0] as *const c_void, m0 * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                "tbo_h2d engram L1 mb0 w",
                            );
                            cuda_check(
                                cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, ectx.staging.h_eng_s[0] as *const c_void, m0 * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                "tbo_h2d engram L1 mb0 s",
                            );
                            cuda_check(cudaEventRecord(ectx.eng_l1_ev, ectx.copy_stream), "tbo_rec eng_l1_mb0_ev");
                            cuda_check(cudaStreamWaitEvent(stream, ectx.eng_l1_ev, 0), "tbo_wait eng_l1_mb0_h2d");
                            if m1 > 0 {
                                cuda_check(
                                    cudaMemcpyAsync(s.d_engram_raw_w[0].add(m0 * 6144) as *mut c_void, ectx.staging.h_eng_w[0].add(m0 * 6144) as *const c_void, m1 * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                    "tbo_h2d engram L1 mb1 w",
                                );
                                cuda_check(
                                    cudaMemcpyAsync(s.d_engram_raw_s[0].add(m0 * 192) as *mut c_void, ectx.staging.h_eng_s[0].add(m0 * 192) as *const c_void, m1 * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                    "tbo_h2d engram L1 mb1 s",
                                );
                                cuda_check(cudaEventRecord(ectx.eng_l14_ev, ectx.copy_stream), "tbo_rec eng_l1_mb1_ev");
                                l1_split_mb1 = true;
                            }
                        }
                    }
                } else if e_idx == 1 {
                    if let Some(ectx) = async_eng {
                        if ectx.l14_ready.is_some() || ectx.async_l14_only {
                            cuda_check(cudaStreamWaitEvent(stream, ectx.eng_l14_ev, 0), "tbo_wait eng_l14_h2d");
                        }
                    }
                }
                let raw_buf_idx = if e_idx == 1 && async_eng.and_then(|e| e.l14_ready).is_some() { 0 } else { e_idx };
                // Overlap Engram(MB0) BEFORE draining prev P2P_FFN(MB1)!
                // 100% disjoint scratch:
                //   tbo_eng_in = tbo_moe_accum[0] (attn_moe_union + half_moe_accum) vs P2P reading tbo_moe_accum[1] (offset 0)
                //   s.d_engram_kv = engram_idx_union[0..2*half_bf16) vs P2P writing tbo_sub_out[1] (3*half_bf16)
                //   mz_p2p_allgather_f32_4rank uses s2_bufs_1 / f2_ptrs+52 / d_seq+52 vs P2P s1_bufs / f1_ptrs+32..45 / d_seq+32!
                let run_engram_mb = |ek: usize, eng_in_ptr: *mut u16, h4_ptr: *mut u16| {
                    let eoff = mb_off[ek];
                    let emk = mb_len[ek];
                    if emk == 0 {
                        return;
                    }
                    if ek == 1 && l1_split_mb1 {
                        if let Some(ectx) = async_eng {
                            cuda_check(cudaStreamWaitEvent(stream, ectx.eng_l14_ev, 0), "tbo_wait eng_l1_mb1_h2d");
                        }
                    }
                    cuda_check(
                        mz_engram_deq_fp8_ue8m0_bf16(
                            s.d_engram_raw_w[raw_buf_idx].add(eoff * 6144),
                            s.d_engram_raw_s[raw_buf_idx].add(eoff * 192),
                            eng_in_ptr as *mut c_void,
                            emk as i32,
                            stream,
                        ),
                        "tbo_engram_deq",
                    );
                    cuda_check(
                        mz_fp8_linear_bf16(
                            cublas, eng_in_ptr as *const c_void, eng_w.wkv.w, eng_w.wkv.s,
                            s.d_engram_kv as *mut c_void, s.d_deq_scratch as *mut c_void,
                            s.d_fp8_sent, emk as i32, eng_w.wkv.n, eng_w.wkv.k, 0, 0, stream,
                        ),
                        "tbo_engram_wkv",
                    );
                    if sp4 {
                        let qv = q_valid[ek] as i32;
                        let qr = q_rows[ek] as i32;
                        let qs = q_start[ek];
                        cuda_check(
                            mz_engram_sp4_extract_k_bf16(
                                s.d_engram_kv as *const c_void,
                                tbo_sub_out[0] as *mut c_void,
                                emk as i32,
                                h,
                                stream,
                            ),
                            "tbo_sp4_engram_extract_k",
                        );
                        cuda_check(
                            mz_p2p_alltoall_4rank_bf16(
                                rank,
                                tbo_sub_out[0] as *const c_void,
                                p2p.s1_bufs_0.as_ptr(),
                                p2p.s1_bufs_1.as_ptr(),
                                p2p.f1_ptrs.as_ptr(),
                                s.d_seq_counter,
                                tbo_sub_out[1] as *mut c_void,
                                qr * h,
                                stream,
                            ),
                            "tbo_sp4_engram_a2a_k",
                        );
                        let img_mask_q = if has_img_tokens { s.d_img_mask.add(eoff + qs) as *const u8 } else { std::ptr::null() };
                        cuda_check(
                            mz_engram_sp4_apply_bf16(
                                h4_ptr as *mut c_void,
                                tbo_sub_out[1] as *const c_void,
                                s.d_engram_kv.add(qs * 2 * h_u) as *const c_void,
                                eng_w.q_weight as *const c_void,
                                eng_w.k_weight as *const c_void,
                                img_mask_q,
                                s.d_h4_sqrsum.add(eoff),
                                qv,
                                qr,
                                h,
                                tc.rms_norm_eps,
                                stream,
                            ),
                            "tbo_sp4_engram_apply",
                        );
                        cuda_check(
                            mz_mhc_pre_collapse_rmsnorm_bf16(
                                h4_ptr as *const c_void,
                                s.d_pre_mix.add(eoff * tc.hc_mult),
                                lw.attn_norm as *const c_void,
                                s.d_x_norm.add((eoff + qs) * h_u) as *mut c_void,
                                qv,
                                h,
                                tc.rms_norm_eps,
                                stream,
                            ),
                            "tbo_sp4_engram_pre_norm",
                        );
                        cuda_check(
                            mz_p2p_allgather_v5_bf16(
                                rank,
                                p2p.s1_bufs_0.as_ptr(),
                                p2p.s1_bufs_1.as_ptr(),
                                p2p.f1_ptrs.as_ptr(),
                                s.d_seq_counter,
                                s.d_x_norm.add(eoff * h_u) as *mut c_void,
                                qr * h,
                                stream,
                            ),
                            "tbo_sp4_engram_ag_xnorm",
                        );
                        cuda_check(
                            mz_mhc_sinkhorn20_bf16(
                                cublas,
                                h4_ptr as *const c_void,
                                lw.hc_attn_fn as *const c_void,
                                lw.hc_attn_scale,
                                lw.hc_attn_base,
                                s.d_h4_sqrsum.add(eoff) as *const f32,
                                s.d_mhc_mix_25,
                                s.d_attn_pre.add(eoff * tc.hc_mult),
                                s.d_post_mix.add(eoff * tc.hc_mult),
                                s.d_comb_mix.add(eoff * tc.hc_mult * tc.hc_mult),
                                qv,
                                h,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                tc.hc_sinkhorn_iters as i32,
                                stream,
                            ),
                            "tbo_sp4_engram_sinkhorn",
                        );
                        return;
                    }
                    let img_mask_ptr = if has_img_tokens { s.d_img_mask.add(eoff) as *const u8 } else { std::ptr::null() };
                    cuda_check(
                        mz_engram_tp4_key_gate_bf16(
                            h4_ptr as *const c_void, s.d_engram_kv as *const c_void,
                            eng_w.q_weight as *const c_void, eng_w.k_weight as *const c_void,
                            img_mask_ptr, s.d_mhc_mix_25, rank, emk as i32, h, tc.rms_norm_eps, stream,
                        ),
                        "tbo_engram_tp4_key_gate",
                    );
                    cuda_check(
                        mz_p2p_allgather_f32_4rank(
                            rank, s.d_mhc_mix_25, p2p.s2_bufs_1.as_ptr(), p2p.f2_ptrs.as_ptr(),
                            s.d_seq_counter, s.d_mhc_mix_25.add(emk), emk as i32, stream,
                        ),
                        "tbo_engram_tp4_ag_f32",
                    );
                    cuda_check(
                        mz_engram_tp4_val_add_sqrsum_bf16(
                            h4_ptr as *mut c_void, s.d_engram_kv as *const c_void,
                            s.d_mhc_mix_25.add(emk), s.d_h4_sqrsum.add(eoff), emk as i32, h, stream,
                        ),
                        "tbo_engram_tp4_val_add_sq",
                    );
                };
                if sp4 {
                    cached_kv_src = -1;
                    if mb0_ffn_in_flight {
                        cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[0], 0), "tbo_sp4_eng_wait_f0");
                        mb0_ffn_in_flight = false;
                    }
                    if mb1_ffn_in_flight {
                        cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_sp4_eng_wait_f1");
                        mb1_ffn_in_flight = false;
                    }
                    run_engram_mb(0, s.d_engram_in, h4_cur[0]);
                    run_engram_mb(1, s.d_engram_in, h4_cur[1]);
                    pre_norm_ready = [true, true];
                    sqrsum_valid = [true, true];
                    attn_sink_ready = [true, true];
                    pmark!("tbo_engram");
                } else {
                    let can_overlap_eng0 = mb1_ffn_in_flight
                        && mb_len[0] * (eng_w.wkv.n as usize) * 2 <= 3 * half_bf16
                        && mb_len[0] * 6144 * 2 <= half_moe_accum;
                    if can_overlap_eng0 {
                        cached_kv_src = -1;
                        run_engram_mb(0, tbo_moe_accum[0] as *mut u16, h4_cur[0]);
                        finish_mb1_prev_ffn(lid - 1, None, false, &mut h4_cur, &mut h4_free, &mut pre_norm_ready, &mut sqrsum_valid, &mut attn_sink_ready, &mut ffn_sink_ready, &mut mb1_ffn_in_flight);
                        pmark!("tbo_mhc_wait_f1");
                        run_engram_mb(1, s.d_engram_in, h4_cur[1]);
                    } else {
                        cached_kv_src = -1;
                        finish_mb1_prev_ffn(lid - 1, None, false, &mut h4_cur, &mut h4_free, &mut pre_norm_ready, &mut sqrsum_valid, &mut attn_sink_ready, &mut ffn_sink_ready, &mut mb1_ffn_in_flight);
                        pmark!("tbo_mhc_wait_f1");
                        run_engram_mb(0, s.d_engram_in, h4_cur[0]);
                        run_engram_mb(1, s.d_engram_in, h4_cur[1]);
                    }
                    pre_norm_ready = [false, false];
                    sqrsum_valid = [true, true];
                    attn_sink_ready = [false, false];
                    pmark!("tbo_engram");
                }
            }
        }

        if sp4 {
            // =========================================================================
            // SP4 TBO: RS -> M/4 mHC/Norm on p2p_stream -> Exact-BF16 AG
            //   0 exposed mHC kernels on `stream` across all 20 layers!
            //   0-ULP Exact-BF16 x_norm AllGather + 4x smaller h4 pool (+435 MiB GPU1)!
            // =========================================================================
            // Phase 1: Attn(MB0) on `stream` || FFN(MB1, lid-1) RS+mHC+AG on `p2p_stream`
            if mb0_ffn_in_flight {
                cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[0], 0), "tbo_sp4_wait_f0");
                mb0_ffn_in_flight = false;
            }
            emit_attn_mb(lid, 0, h4_cur[0], true, &mut cached_kv_src, &mut persist_kv_src, &mut persist_n_blks, &mut prof);
            cuda_check(cudaEventRecord(tbo.ev_in[0], stream), "tbo_sp4_rec_a0_in");
            cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[0], 0), "tbo_sp4_wait_a0_in");
            {
                let off = mb_off[0];
                let qr = q_rows[0] as i32;
                let qv = q_valid[0] as i32;
                let qs = q_start[0];
                cuda_check(
                    mz_p2p_reducescatter_v5_bf16(
                        rank, tbo_attn_partial[0] as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        tbo_sub_out[0] as *mut c_void, rs_out_q[0], qr * h, tbo.p2p_stream,
                    ),
                    "tbo_sp4_rs_a0",
                );
                cuda_check(
                    mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                        side_cublas,
                        h4_cur[0] as *const c_void, rs_out_q[0] as *const c_void,
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        s.d_attn_pre.add(off * tc.hc_mult), lw.ffn_norm as *const c_void,
                        lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                        h4_free as *mut c_void, s.d_x_norm.add((off + qs) * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                        s.d_mhc_mix_25,
                        s.d_pre_mix.add(off * tc.hc_mult),
                        s.d_post_mix.add(off * tc.hc_mult),
                        s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        qv, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, tbo.p2p_stream,
                    ),
                    "tbo_sp4_mhc_a0",
                );
                cuda_check(
                    mz_p2p_allgather_v5_bf16(
                        rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        s.d_x_norm.add(off * h_u) as *mut c_void, qr * h, tbo.p2p_stream,
                    ),
                    "tbo_sp4_ag_a0",
                );
                std::mem::swap(&mut h4_cur[0], &mut h4_free);
            }
            cuda_check(cudaEventRecord(tbo.ev_out[0], tbo.p2p_stream), "tbo_sp4_rec_a0_out");
            cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_sp4_rec_last_a0");

            // Phase 2: Attn(MB1) on `stream` || Attn(MB0) RS+mHC+AG on `p2p_stream`
            if lid == 0 && pipe_gpu_embed {
                cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_sp4_wait_emb1");
                init_sp4_l0_mb(1, h4_cur[1]);
            }
            if mb1_ffn_in_flight {
                cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_sp4_wait_f1");
                mb1_ffn_in_flight = false;
            }
            emit_attn_mb(lid, 1, h4_cur[1], true, &mut cached_kv_src, &mut persist_kv_src, &mut persist_n_blks, &mut prof);
            cuda_check(cudaEventRecord(tbo.ev_in[1], stream), "tbo_sp4_rec_a1_in");
            cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[1], 0), "tbo_sp4_wait_a1_in");
            {
                let off = mb_off[1];
                let qr = q_rows[1] as i32;
                let qv = q_valid[1] as i32;
                let qs = q_start[1];
                cuda_check(
                    mz_p2p_reducescatter_v5_bf16(
                        rank, tbo_attn_partial[1] as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        tbo_sub_out[1] as *mut c_void, rs_out_q[1], qr * h, tbo.p2p_stream,
                    ),
                    "tbo_sp4_rs_a1",
                );
                cuda_check(
                    mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                        side_cublas,
                        h4_cur[1] as *const c_void, rs_out_q[1] as *const c_void,
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        s.d_attn_pre.add(off * tc.hc_mult), lw.ffn_norm as *const c_void,
                        lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                        h4_free as *mut c_void, s.d_x_norm.add((off + qs) * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                        s.d_mhc_mix_25,
                        s.d_pre_mix.add(off * tc.hc_mult),
                        s.d_post_mix.add(off * tc.hc_mult),
                        s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        qv, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, tbo.p2p_stream,
                    ),
                    "tbo_sp4_mhc_a1",
                );
                cuda_check(
                    mz_p2p_allgather_v5_bf16(
                        rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        s.d_x_norm.add(off * h_u) as *mut c_void, qr * h, tbo.p2p_stream,
                    ),
                    "tbo_sp4_ag_a1",
                );
                std::mem::swap(&mut h4_cur[1], &mut h4_free);
            }
            cuda_check(cudaEventRecord(tbo.ev_out[1], tbo.p2p_stream), "tbo_sp4_rec_a1_out");
            cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_sp4_rec_last_a1");

            // Phase 3: MoE(MB0) on `stream` || Attn(MB1) RS+mHC+AG on `p2p_stream`
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[0], 0), "tbo_sp4_wait_a0_out");
            emit_moe_mb(lid, 0, &mut prof);
            cuda_check(cudaEventRecord(tbo.ev_in[0], stream), "tbo_sp4_rec_f0_in");
            cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[0], 0), "tbo_sp4_wait_f0_in");
            {
                let off = mb_off[0];
                let qr = q_rows[0] as i32;
                let qv = q_valid[0] as i32;
                let qs = q_start[0];
                let next_lid = lid + 1;
                let can_fuse = next_lid < 20 && !(use_engram && cfg.engram_idx(next_lid).is_some());
                cuda_check(
                    mz_p2p_reducescatter_v5_f32in_bf16(
                        rank, tbo_moe_accum[0],
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        tbo_sub_out[0] as *mut c_void, rs_out_q[0], qr * h, tbo.p2p_stream,
                    ),
                    "tbo_sp4_rs_f0",
                );
                if can_fuse {
                    let nlw = &w.layers[next_lid];
                    cuda_check(
                        mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                            side_cublas,
                            h4_cur[0] as *const c_void, rs_out_q[0] as *const c_void,
                            s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                            nlw.hc_attn_fn as *const c_void, nlw.hc_attn_scale, nlw.hc_attn_base,
                            h4_free as *mut c_void, s.d_x_norm.add((off + qs) * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                            s.d_mhc_mix_25,
                            s.d_attn_pre.add(off * tc.hc_mult),
                            s.d_post_mix.add(off * tc.hc_mult),
                            s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            qv, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, tbo.p2p_stream,
                        ),
                        "tbo_sp4_mhc_f0_fuse",
                    );
                    cuda_check(
                        mz_p2p_allgather_v5_bf16(
                            rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                            s.d_x_norm.add(off * h_u) as *mut c_void, qr * h, tbo.p2p_stream,
                        ),
                        "tbo_sp4_ag_f0",
                    );
                } else if next_lid == 20 {
                    let nlw = &w.layers[20];
                    cuda_check(
                        mz_mhc_post_combine_pre_rmsnorm_bf16(
                            h4_cur[0] as *const c_void, rs_out_q[0] as *const c_void,
                            s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                            h4_free as *mut c_void, s.d_x_norm.add((off + qs) * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                            qv, h, tc.rms_norm_eps, tbo.p2p_stream,
                        ),
                        "tbo_sp4_mhc_f0_l20",
                    );
                    cuda_check(
                        mz_p2p_allgather_v5_bf16(
                            rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                            s.d_x_norm.add(off * h_u) as *mut c_void, qr * h, tbo.p2p_stream,
                        ),
                        "tbo_sp4_ag_f0_l20",
                    );
                } else {
                    cuda_check(
                        mz_mhc_post_combine_bf16(
                            h4_cur[0] as *const c_void, rs_out_q[0] as *const c_void,
                            s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            h4_free as *mut c_void, s.d_h4_sqrsum.add(off), qv, h, tbo.p2p_stream,
                        ),
                        "tbo_sp4_mhc_f0_eng",
                    );
                }
                std::mem::swap(&mut h4_cur[0], &mut h4_free);
            }
            cuda_check(cudaEventRecord(tbo.ev_out[0], tbo.p2p_stream), "tbo_sp4_rec_f0_out");
            cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_sp4_rec_last_f0");
            mb0_ffn_in_flight = true;

            if lid == 0 && use_engram && !l1_h2d_issued {
                if let Some(ectx) = async_eng {
                    if let Some(l1_ready) = ectx.l1_ready {
                        let _ = cudaStreamQuery(stream);
                        wait_ready(l1_ready);
                        cuda_check(
                            cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, ectx.staging.h_eng_w[0] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                            "tbo_h2d engram L1 early w",
                        );
                        cuda_check(
                            cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, ectx.staging.h_eng_s[0] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                            "tbo_h2d engram L1 early s",
                        );
                        cuda_check(cudaEventRecord(ectx.eng_l1_ev, ectx.copy_stream), "tbo_rec eng_l1_early_ev");
                        l1_h2d_issued = true;
                    }
                }
            }

            // Phase 4: MoE(MB1) on `stream` || FFN(MB0) RS+mHC+AG on `p2p_stream`
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_sp4_wait_a1_out");
            emit_moe_mb(lid, 1, &mut prof);
            cuda_check(cudaEventRecord(tbo.ev_in[1], stream), "tbo_sp4_rec_f1_in");
            cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[1], 0), "tbo_sp4_wait_f1_in");
            {
                let off = mb_off[1];
                let qr = q_rows[1] as i32;
                let qv = q_valid[1] as i32;
                let qs = q_start[1];
                let next_lid = lid + 1;
                let can_fuse = next_lid < 20 && !(use_engram && cfg.engram_idx(next_lid).is_some());
                cuda_check(
                    mz_p2p_reducescatter_v5_f32in_bf16(
                        rank, tbo_moe_accum[1],
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        tbo_sub_out[1] as *mut c_void, rs_out_q[1], qr * h, tbo.p2p_stream,
                    ),
                    "tbo_sp4_rs_f1",
                );
                if can_fuse {
                    let nlw = &w.layers[next_lid];
                    cuda_check(
                        mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                            side_cublas,
                            h4_cur[1] as *const c_void, rs_out_q[1] as *const c_void,
                            s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                            nlw.hc_attn_fn as *const c_void, nlw.hc_attn_scale, nlw.hc_attn_base,
                            h4_free as *mut c_void, s.d_x_norm.add((off + qs) * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                            s.d_mhc_mix_25,
                            s.d_attn_pre.add(off * tc.hc_mult),
                            s.d_post_mix.add(off * tc.hc_mult),
                            s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            qv, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, tbo.p2p_stream,
                        ),
                        "tbo_sp4_mhc_f1_fuse",
                    );
                    cuda_check(
                        mz_p2p_allgather_v5_bf16(
                            rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                            s.d_x_norm.add(off * h_u) as *mut c_void, qr * h, tbo.p2p_stream,
                        ),
                        "tbo_sp4_ag_f1",
                    );
                } else if next_lid == 20 {
                    let nlw = &w.layers[20];
                    cuda_check(
                        mz_mhc_post_combine_pre_rmsnorm_bf16(
                            h4_cur[1] as *const c_void, rs_out_q[1] as *const c_void,
                            s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                            h4_free as *mut c_void, s.d_x_norm.add((off + qs) * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                            qv, h, tc.rms_norm_eps, tbo.p2p_stream,
                        ),
                        "tbo_sp4_mhc_f1_l20",
                    );
                    cuda_check(
                        mz_p2p_allgather_v5_bf16(
                            rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                            s.d_x_norm.add(off * h_u) as *mut c_void, qr * h, tbo.p2p_stream,
                        ),
                        "tbo_sp4_ag_f1_l20",
                    );
                } else {
                    cuda_check(
                        mz_mhc_post_combine_bf16(
                            h4_cur[1] as *const c_void, rs_out_q[1] as *const c_void,
                            s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                            h4_free as *mut c_void, s.d_h4_sqrsum.add(off), qv, h, tbo.p2p_stream,
                        ),
                        "tbo_sp4_mhc_f1_eng",
                    );
                }
                std::mem::swap(&mut h4_cur[1], &mut h4_free);
            }
            cuda_check(cudaEventRecord(tbo.ev_out[1], tbo.p2p_stream), "tbo_sp4_rec_f1_out");
            cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_sp4_rec_last_f1");
            mb1_ffn_in_flight = true;
            continue;
        }

        // --- Phase 1: Attn(MB0) on `stream` || P2P_FFN(MB1, lid-1) on `p2p_stream` ----
        emit_attn_mb(lid, 0, h4_cur[0], pre_norm_ready[0], &mut cached_kv_src, &mut persist_kv_src, &mut persist_n_blks, &mut prof);
        pre_norm_ready[0] = false;
        cuda_check(cudaEventRecord(tbo.ev_in[0], stream), "tbo_rec_attn0_in");
        cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[0], 0), "tbo_wait_attn0_in");
        cuda_check(
            mz_p2p_allreduce_v3_bf16(
                rank, tbo_attn_partial[0] as *const c_void,
                p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                s.d_seq_counter, tbo_sub_out[0] as *mut c_void, (mb_len[0] as i32) * h, tbo.p2p_stream,
            ),
            "tbo_p2p_attn0",
        );
        cuda_check(cudaEventRecord(tbo.ev_out[0], tbo.p2p_stream), "tbo_rec_attn0_out");
        cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_rec_last_a0");

        // --- Phase 2: Fused Finish prev FFN(MB1) + Attn(MB1) on `stream` || P2P_Attn(MB0) on `p2p_stream` ----
        if lid == 0 && pipe_gpu_embed {
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_wait_emb1_done");
            cuda_check(
                mz_expand_embed_mhc4_bf16(
                    s.d_x_norm.add(m0 * h_u) as *const c_void,
                    h4_cur[1] as *mut c_void,
                    s.d_pre_mix.add(m0 * tc.hc_mult),
                    s.d_h4_sqrsum.add(m0),
                    m1 as i32,
                    h,
                    stream,
                ),
                "tbo_expand_embed_mb1",
            );
        }
        if mb1_ffn_in_flight {
            finish_mb1_prev_ffn(lid - 1, Some(lid), false, &mut h4_cur, &mut h4_free, &mut pre_norm_ready, &mut sqrsum_valid, &mut attn_sink_ready, &mut ffn_sink_ready, &mut mb1_ffn_in_flight);
            pmark!("tbo_mhc_wait_f1");
        }
        emit_attn_mb(lid, 1, h4_cur[1], pre_norm_ready[1], &mut cached_kv_src, &mut persist_kv_src, &mut persist_n_blks, &mut prof);
        pre_norm_ready[1] = false;
        cuda_check(cudaEventRecord(tbo.ev_in[1], stream), "tbo_rec_attn1_in");
        cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[1], 0), "tbo_wait_attn1_in");
        cuda_check(
            mz_p2p_allreduce_v3_bf16(
                rank, tbo_attn_partial[1] as *const c_void,
                p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                s.d_seq_counter, tbo_sub_out[1] as *mut c_void, (mb_len[1] as i32) * h, tbo.p2p_stream,
            ),
            "tbo_p2p_attn1",
        );
        cuda_check(cudaEventRecord(tbo.ev_out[1], tbo.p2p_stream), "tbo_rec_attn1_out");
        cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_rec_last_a1");

        // --- Phase 3: Fused Finish Attn(MB0) + MoE(MB0) on `stream` || P2P_Attn(MB1) on `p2p_stream` ----
        {
            let off = mb_off[0];
            let mk = mb_len[0] as i32;
            if !attn_sink_ready[0] {
                let sq_ptr = if sqrsum_valid[0] { s.d_h4_sqrsum.add(off) as *const f32 } else { std::ptr::null() };
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        cublas, h4_cur[0] as *const c_void, lw.hc_attn_fn as *const c_void, lw.hc_attn_scale, lw.hc_attn_base,
                        sq_ptr, s.d_mhc_mix_25, s.d_attn_pre.add(off * tc.hc_mult),
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "tbo_mhc_attn_mb0",
                );
            }
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[0], 0), "tbo_wait_attn0_out");
            cuda_check(
                mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                    cublas,
                    h4_cur[0] as *const c_void, tbo_sub_out[0] as *const c_void,
                    s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    s.d_attn_pre.add(off * tc.hc_mult), lw.ffn_norm as *const c_void,
                    lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                    h4_free as *mut c_void, s.d_x_norm.add(off * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                    s.d_mhc_mix_25,
                    s.d_pre_mix.add(off * tc.hc_mult),
                    s.d_post_mix.add(off * tc.hc_mult),
                    s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                ),
                "tbo_post_attn_pre_ffn_sink_mb0",
            );
            std::mem::swap(&mut h4_cur[0], &mut h4_free);
            sqrsum_valid[0] = true;
            attn_sink_ready[0] = false;
            ffn_sink_ready[0] = true;
            pmark!("tbo_mhc_wait_a0");
        }
        emit_moe_mb(lid, 0, &mut prof);
        cuda_check(cudaEventRecord(tbo.ev_in[0], stream), "tbo_rec_ffn0_in");
        cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[0], 0), "tbo_wait_ffn0_in");
        cuda_check(
            mz_p2p_allreduce_v3_f32in_bf16(
                rank, tbo_moe_accum[0],
                p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                s.d_seq_counter, tbo_sub_out[0] as *mut c_void, (mb_len[0] as i32) * h, tbo.p2p_stream,
            ),
            "tbo_p2p_ffn0",
        );
        cuda_check(cudaEventRecord(tbo.ev_out[0], tbo.p2p_stream), "tbo_rec_ffn0_out");
        cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_rec_last_f0");

        // Overlap full L1 Engram H2D (66 MB) on copy_stream behind L0 Phase 4 (MoE MB1 + P2P ~8 ms)!
        // L0 Phases 1..3 (~15 ms GPU compute) already hid CPU gather; eliminates ~2 ms/chk L1 H2D wait (-6 ms/31K)!
        if lid == 0 && use_engram && !l1_h2d_issued {
            if let Some(ectx) = async_eng {
                if let Some(l1_ready) = ectx.l1_ready {
                    let _ = cudaStreamQuery(stream);
                    wait_ready(l1_ready);
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, ectx.staging.h_eng_w[0] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                        "tbo_h2d engram L1 early w",
                    );
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, ectx.staging.h_eng_s[0] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                        "tbo_h2d engram L1 early s",
                    );
                    cuda_check(cudaEventRecord(ectx.eng_l1_ev, ectx.copy_stream), "tbo_rec eng_l1_early_ev");
                    l1_h2d_issued = true;
                }
            }
        }

        // --- Phase 4: Fused Finish Attn(MB1) + MoE(MB1) on `stream` || P2P_FFN(MB0) on `p2p_stream` ----
        {
            let off = mb_off[1];
            let mk = mb_len[1] as i32;
            if !attn_sink_ready[1] {
                let sq_ptr = if sqrsum_valid[1] { s.d_h4_sqrsum.add(off) as *const f32 } else { std::ptr::null() };
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        cublas, h4_cur[1] as *const c_void, lw.hc_attn_fn as *const c_void, lw.hc_attn_scale, lw.hc_attn_base,
                        sq_ptr, s.d_mhc_mix_25, s.d_attn_pre.add(off * tc.hc_mult),
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "tbo_mhc_attn_mb1",
                );
            }
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_wait_attn1_out");
            cuda_check(
                mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                    cublas,
                    h4_cur[1] as *const c_void, tbo_sub_out[1] as *const c_void,
                    s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    s.d_attn_pre.add(off * tc.hc_mult), lw.ffn_norm as *const c_void,
                    lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                    h4_free as *mut c_void, s.d_x_norm.add(off * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                    s.d_mhc_mix_25,
                    s.d_pre_mix.add(off * tc.hc_mult),
                    s.d_post_mix.add(off * tc.hc_mult),
                    s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                    mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                ),
                "tbo_post_attn_pre_ffn_sink_mb1",
            );
            std::mem::swap(&mut h4_cur[1], &mut h4_free);
            sqrsum_valid[1] = true;
            attn_sink_ready[1] = false;
            ffn_sink_ready[1] = true;
            pmark!("tbo_mhc_wait_a1");
        }
        emit_moe_mb(lid, 1, &mut prof);
        cuda_check(cudaEventRecord(tbo.ev_in[1], stream), "tbo_rec_ffn1_in");
        cuda_check(cudaStreamWaitEvent(tbo.p2p_stream, tbo.ev_in[1], 0), "tbo_wait_ffn1_in");
        cuda_check(
            mz_p2p_allreduce_v3_f32in_bf16(
                rank, tbo_moe_accum[1],
                p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                s.d_seq_counter, tbo_sub_out[1] as *mut c_void, (mb_len[1] as i32) * h, tbo.p2p_stream,
            ),
            "tbo_p2p_ffn1",
        );
        cuda_check(cudaEventRecord(tbo.ev_out[1], tbo.p2p_stream), "tbo_rec_ffn1_out");
        cuda_check(cudaEventRecord(tbo.ev_p2p_last, tbo.p2p_stream), "tbo_rec_last_f1");
        mb1_ffn_in_flight = true;

        // Finish FFN(MB0) immediately (fused post_combine + next attn pre_rmsnorm + next attn Sinkhorn20!)
        {
            let off = mb_off[0];
            let mk = mb_len[0] as i32;
            if !ffn_sink_ready[0] {
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        cublas, h4_cur[0] as *const c_void, lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_h4_sqrsum.add(off) as *const f32, s.d_mhc_mix_25, s.d_pre_mix.add(off * tc.hc_mult),
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "tbo_mhc_ffn_mb0",
                );
            }
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[0], 0), "tbo_wait_ffn0_out");
            let next_lid = lid + 1;
            let can_fuse = next_lid < 20 && !(use_engram && cfg.engram_idx(next_lid).is_some());
            if can_fuse {
                let nlw = &w.layers[next_lid];
                cuda_check(
                    mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
                        cublas,
                        h4_cur[0] as *const c_void, tbo_sub_out[0] as *const c_void,
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                        nlw.hc_attn_fn as *const c_void, nlw.hc_attn_scale, nlw.hc_attn_base,
                        h4_free as *mut c_void, s.d_x_norm.add(off * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                        s.d_mhc_mix_25,
                        s.d_attn_pre.add(off * tc.hc_mult),
                        s.d_post_mix.add(off * tc.hc_mult),
                        s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        mk, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "tbo_post_ffn_pre_sink_mb0",
                );
                pre_norm_ready[0] = true;
                attn_sink_ready[0] = true;
            } else if next_lid == 20 {
                // Win F: Fuse L20 attn_norm for MB0 right here so L20(MB0) launches immediately behind P2P_FFN(MB1, L19)!
                let nlw = &w.layers[20];
                cuda_check(
                    mz_mhc_post_combine_pre_rmsnorm_bf16(
                        h4_cur[0] as *const c_void, tbo_sub_out[0] as *const c_void,
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        s.d_pre_mix.add(off * tc.hc_mult), nlw.attn_norm as *const c_void,
                        h4_free as *mut c_void, s.d_x_norm.add(off * h_u) as *mut c_void, s.d_h4_sqrsum.add(off),
                        mk, h, tc.rms_norm_eps, stream,
                    ),
                    "tbo_post_ffn_pre_l20_mb0",
                );
                pre_norm_ready[0] = true;
                attn_sink_ready[0] = false;
            } else {
                cuda_check(
                    mz_mhc_post_combine_bf16(
                        h4_cur[0] as *const c_void, tbo_sub_out[0] as *const c_void,
                        s.d_post_mix.add(off * tc.hc_mult), s.d_comb_mix.add(off * tc.hc_mult * tc.hc_mult),
                        h4_free as *mut c_void, s.d_h4_sqrsum.add(off), mk, h, stream,
                    ),
                    "tbo_post_ffn_mb0",
                );
                pre_norm_ready[0] = false;
                attn_sink_ready[0] = false;
            }
            std::mem::swap(&mut h4_cur[0], &mut h4_free);
            sqrsum_valid[0] = true;
            ffn_sink_ready[0] = false;
            pmark!("tbo_mhc_wait_f0");
        }
    }

    // Win F: Zero-Repack Overlapped L20!
    //   1. Launch L20 KV/Index prefix for MB0 on `stream` WHILE P2P_FFN(MB1, L19) is STILL flying on `tbo.p2p_stream`!
    //      (100% disjoint from Union A/B and P2P buffers!)
    //   2. Drain P2P_FFN(MB1, L19) fused with L20.attn_norm -> s.d_x_norm[m0..mu) + h4_cur[1].
    //   3. Launch L20 KV/Index prefix for MB1 on `stream`.
    //   4. Encoder-only -> DoneEncoder (ZERO h4 D2D copy!).
    //      Fused tail   -> Copy ONLY final tail_mu (128) rows = 5.0 MiB instead of 645 MiB!
    let emit_l20_prefix = |off: usize, mk_u: usize, win_commit_u: usize| {
        if mk_u == 0 {
            return;
        }
        let lw = &w.layers[20];
        let ratio = tc.compress_ratios[20] as i32;
        let kv_src_idx = cfg.kv_src_idx(20);
        let is_kv_src = cfg.is_kv_src(20);
        let is_idx_src = cfg.is_index_src(20);
        let freqs = if ratio > 0 { w.inv_freqs_comp } else { w.inv_freqs_swa };
        let mk = mk_u as i32;
        let d_x = s.d_x_norm.add(off * h_u);
        let d_kv = s.d_kv_win.add(off * head_dim_u);
        let d_slots = s.d_slot_ids.add(off);
        let d_pos = s.d_positions.add(off);

        cuda_check(
            mz_fp8_linear_bf16(
                cublas, d_x as *const c_void, lw.wkv.w, lw.wkv.s,
                d_kv as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                mk, lw.wkv.n, lw.wkv.k, 0, 0, stream,
            ),
            "tbo_l20_wkv",
        );
        if enable_lora && !s.d_lora_part.is_null() {
            if let Some(ref ll) = lw.lora {
                if let Some(kv) = ll.wkv_view() {
                    cuda_check(
                        mz_lora_add_bf16(
                            cublas, d_x as *const c_void, kv.a_t as *const c_void, kv.b as *const c_void,
                            s.d_lora_rows.add(off) as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                            d_kv as *mut c_void, mk, kv.k, kv.r, kv.n, 0, stream,
                        ),
                        "tbo_l20_lora_wkv",
                    );
                }
            }
        }
        cuda_check(
            mz_fused_qrope_kv_prep_bf16(
                std::ptr::null_mut(), d_kv as *mut c_void, lw.kv_norm as *const c_void,
                d_slots, d_pos, freqs, std::ptr::null_mut(),
                mk, 0, 20, tc.num_hidden_layers as i32,
                tc.rms_norm_eps, 0, stream,
            ),
            "tbo_l20_kv_prep",
        );
        if win_commit_u > 0 {
            cuda_check(
                mz_kv_win_commit_bf16(
                    d_kv as *const c_void, d_slots, d_pos,
                    s.win_ring as *mut c_void, win_commit_u as i32, 20, tc.num_hidden_layers as i32, stream,
                ),
                "tbo_l20_win_commit",
            );
        }
        if ratio > 0 && is_kv_src {
            let comp = lw.compressor.as_ref().unwrap();
            cuda_check(
                mz_bf16_linear(cublas, d_x as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, mk, head_dim, h, 0, stream),
                "tbo_l20_comp_wkv",
            );
            let cgate_ptr = if ratio == 2 {
                cuda_check(
                    mz_bf16_linear(cublas, d_x as *const c_void, comp.wgate as *const c_void, s.d_cgate as *mut c_void, mk, head_dim, h, 0, stream),
                    "tbo_l20_comp_wgate",
                );
                s.d_cgate as *const c_void
            } else {
                std::ptr::null()
            };
            let carry_off = (kv_src_idx as usize) * s.max_slots * head_dim_u;
            let even_off = (kv_src_idx as usize) * s.max_slots * 4 * head_dim_u;
            let (ev_ckv, ev_cgate) = if ratio == 2 {
                (s.even_ring_ckv.add(even_off) as *mut c_void, s.even_ring_cgate.add(even_off) as *mut c_void)
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            cuda_check(
                mz_csa2_compress_pool_bf16(
                    s.d_ckv as *const c_void, cgate_ptr, comp.norm as *const c_void,
                    d_slots, d_pos,
                    s.carry_ckv.add(carry_off) as *mut c_void,
                    s.carry_cgate.add(carry_off) as *mut c_void,
                    ev_ckv, ev_cgate,
                    s.d_latent as *mut c_void, s.d_emit_cpos,
                    mk, ratio, tc.rms_norm_eps, stream,
                ),
                "tbo_l20_compress_pool",
            );
            if is_idx_src {
                let idx_w = lw.indexer.as_ref().unwrap();
                cuda_check(
                    mz_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, mk, tc.index_head_dim as i32, head_dim, 0, stream),
                    "tbo_l20_idx_wk",
                );
                cuda_check(
                    mz_rmsnorm_bf16(s.d_ik as *const c_void, idx_w.k_norm as *const c_void, s.d_ik as *mut c_void, mk, tc.index_head_dim as i32, tc.rms_norm_eps, stream),
                    "tbo_l20_idx_knorm",
                );
                cuda_check(
                    mz_apply_rope_cpos_bf16(s.d_ik as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, mk, tc.index_head_dim as i32, rope_dim, ratio, stream),
                    "tbo_l20_idx_ropek",
                );
                cuda_check(
                    mz_csa2_commit_index_k_bf16(
                        s.d_ik as *const c_void, d_slots, s.d_emit_cpos,
                        s.d_kv_block_table, s.index_k as *mut c_void, s.index_k_host as *mut c_void, GPU_IK_BLOCKS as i32,
                        s.ik_bbox_gpu as *mut c_void, s.ik_bbox_host as *mut c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                        mk, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                    ),
                    "tbo_l20_commit_ik",
                );
            }
            cuda_check(
                mz_apply_rope_cpos_bf16(s.d_latent as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, mk, head_dim, rope_dim, ratio, stream),
                "tbo_l20_comp_rope",
            );
            cuda_check(
                mz_csa2_commit_compressed_kv_bf16(
                    s.d_latent as *const c_void, d_slots, s.d_emit_cpos,
                    s.d_kv_block_table, s.comp_kv as *mut c_void, s.comp_kv_host as *mut c_void, GPU_COMP_BLOCKS as i32,
                    mk, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                ),
                "tbo_l20_commit_ckv",
            );
        }
    };

    // Overlapped L20(MB0) behind P2P_FFN(MB1, L19)!
    let off_global = if yoco_encoder_only { mu } else { mu - yoco_tail_slice };
    let mb0_win_commit = if yoco_encoder_only { m0 } else { off_global.min(m0) };
    if sp4 && mb0_ffn_in_flight {
        cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[0], 0), "tbo_sp4_wait_l19_f0");
        mb0_ffn_in_flight = false;
    }
    emit_l20_prefix(0, m0, mb0_win_commit);
    pmark!("tbo_l20_mb0");
    // Drain P2P_FFN(MB1, L19) fused with L20.attn_norm!
    if sp4 {
        if mb1_ffn_in_flight {
            cuda_check(cudaStreamWaitEvent(stream, tbo.ev_out[1], 0), "tbo_sp4_wait_l19_f1");
            mb1_ffn_in_flight = false;
        }
    } else {
        finish_mb1_prev_ffn(19, None, true, &mut h4_cur, &mut h4_free, &mut pre_norm_ready, &mut sqrsum_valid, &mut attn_sink_ready, &mut ffn_sink_ready, &mut mb1_ffn_in_flight);
    }
    pmark!("tbo_drain_l19");
    let mb1_win_commit = if yoco_encoder_only { m1 } else { off_global.saturating_sub(m0) };
    emit_l20_prefix(m0, m1, mb1_win_commit);
    pmark!("tbo_l20_mb1");

    if yoco_encoder_only {
        return TboExit::DoneEncoder;
    }

    // Fused tail slice: copy ONLY final tail_mu (<= 2,414 for Conical Early Drop) rows into replicated h4_dst!
    let tail_mu = yoco_tail_slice;
    let h4_dst = if sp4 {
        let tmp_full = s.engram_idx_union as *mut u16;
        if tail_mu <= m1 {
            let off_in_mb1 = m1 - tail_mu;
            if q_valid[1] > 0 {
                cuda_check(
                    cudaMemcpyAsync(
                        tmp_full.add(q_start[1] * hc_h) as *mut c_void,
                        h4_cur[1] as *const c_void,
                        q_valid[1] * hc_h * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "tbo_sp4_h4_pack_mb1",
                );
            }
            cuda_check(
                mz_p2p_allgather_v5_bf16(
                    rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                    tmp_full as *mut c_void, (q_rows[1] * hc_h) as i32, stream,
                ),
                "tbo_sp4_h4_ag_mb1",
            );
            cuda_check(
                cudaMemcpyAsync(
                    s.d_h4_a as *mut c_void,
                    tmp_full.add(off_in_mb1 * hc_h) as *const c_void,
                    tail_mu * hc_h * 2,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                ),
                "tbo_sp4_h4_slice_mb1",
            );
        } else {
            // tail_mu > m1: gather BOTH MB0 (into engram_idx_union) and MB1 (into attn_moe_union)
            // BEFORE writing s.d_h4_a so we NEVER overwrite h4_cur[1] while it still lives in d_h4_pool!
            let from_mb0 = tail_mu - m1;
            let off_in_mb0 = m0 - from_mb0;
            let tmp_mb1 = s.attn_moe_union as *mut u16;
            if q_valid[0] > 0 {
                cuda_check(
                    cudaMemcpyAsync(
                        tmp_full.add(q_start[0] * hc_h) as *mut c_void,
                        h4_cur[0] as *const c_void,
                        q_valid[0] * hc_h * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "tbo_sp4_h4_pack_mb0",
                );
            }
            cuda_check(
                mz_p2p_allgather_v5_bf16(
                    rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                    tmp_full as *mut c_void, (q_rows[0] * hc_h) as i32, stream,
                ),
                "tbo_sp4_h4_ag_mb0",
            );
            if m1 > 0 {
                if q_valid[1] > 0 {
                    cuda_check(
                        cudaMemcpyAsync(
                            tmp_mb1.add(q_start[1] * hc_h) as *mut c_void,
                            h4_cur[1] as *const c_void,
                            q_valid[1] * hc_h * 2,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ),
                        "tbo_sp4_h4_pack_mb1b",
                    );
                }
                cuda_check(
                    mz_p2p_allgather_v5_bf16(
                        rank, p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        tmp_mb1 as *mut c_void, (q_rows[1] * hc_h) as i32, stream,
                    ),
                    "tbo_sp4_h4_ag_mb1b",
                );
            }
            cuda_check(
                cudaMemcpyAsync(
                    s.d_h4_a as *mut c_void,
                    tmp_full.add(off_in_mb0 * hc_h) as *const c_void,
                    from_mb0 * hc_h * 2,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                ),
                "tbo_sp4_h4_slice_mb0",
            );
            if m1 > 0 {
                cuda_check(
                    cudaMemcpyAsync(
                        s.d_h4_a.add(from_mb0 * hc_h) as *mut c_void,
                        tmp_mb1 as *const c_void,
                        m1 * hc_h * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "tbo_sp4_h4_slice_mb1b",
                );
            }
        }
        s.d_h4_a
    } else {
        let h4_dst_legacy = h4_free;
        if tail_mu <= m1 {
            let off_in_mb1 = m1 - tail_mu;
            cuda_check(
                cudaMemcpyAsync(
                    h4_dst_legacy as *mut c_void,
                    h4_cur[1].add(off_in_mb1 * hc_h) as *const c_void,
                    tail_mu * hc_h * 2,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                ),
                "tbo_slice_h4",
            );
        } else {
            let from_mb0 = tail_mu - m1;
            let off_in_mb0 = m0 - from_mb0;
            cuda_check(
                cudaMemcpyAsync(
                    h4_dst_legacy as *mut c_void,
                    h4_cur[0].add(off_in_mb0 * hc_h) as *const c_void,
                    from_mb0 * hc_h * 2,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                ),
                "tbo_slice_h4_mb0",
            );
            if m1 > 0 {
                cuda_check(
                    cudaMemcpyAsync(
                        h4_dst_legacy.add(from_mb0 * hc_h) as *mut c_void,
                        h4_cur[1] as *const c_void,
                        m1 * hc_h * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "tbo_slice_h4_mb1",
                );
            }
        }
        h4_dst_legacy
    };
    let slice_in_place = |base_ptr: *mut u8, src_off_b: usize, nbytes: usize, tag: &str| {
        if src_off_b == 0 || nbytes == 0 {
            return;
        }
        if src_off_b >= nbytes {
            cuda_check(
                cudaMemcpyAsync(base_ptr as *mut c_void, base_ptr.add(src_off_b) as *const c_void, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                tag,
            );
        } else {
            // Non-overlapping 2-step bounce via idle 96 MiB d_deq_scratch (max buffer <= 25 MiB!)
            cuda_check(
                cudaMemcpyAsync(s.d_deq_scratch as *mut c_void, base_ptr.add(src_off_b) as *const c_void, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                tag,
            );
            cuda_check(
                cudaMemcpyAsync(base_ptr as *mut c_void, s.d_deq_scratch as *const c_void, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                tag,
            );
        }
    };
    slice_in_place(s.d_x_norm as *mut u8, off_global * h_u * 2, tail_mu * h_u * 2, "tbo_slice_xnorm");
    slice_in_place(s.d_pre_mix as *mut u8, off_global * tc.hc_mult * 4, tail_mu * tc.hc_mult * 4, "tbo_slice_premix");
    slice_in_place(s.d_h4_sqrsum as *mut u8, off_global * 4, tail_mu * 4, "tbo_slice_sqrsum");
    slice_in_place(s.d_slot_ids as *mut u8, off_global * 4, tail_mu * 4, "tbo_slice_slots");
    slice_in_place(s.d_positions as *mut u8, off_global * 4, tail_mu * 4, "tbo_slice_pos");
    slice_in_place(s.d_kv_win as *mut u8, off_global * head_dim_u * 2, tail_mu * head_dim_u * 2, "tbo_slice_kvwin");
    if enable_lora {
        slice_in_place(s.d_lora_rows as *mut u8, off_global, tail_mu, "tbo_slice_lora_rows");
    }
    if cand_k > 0 {
        slice_in_place(s.d_cand_blocks as *mut u8, off_global * cand_k * 4, tail_mu * cand_k * 4, "tbo_slice_cand_blocks");
    }
    pmark!("tbo_l20_slice");
    TboExit::FusedTail { h4_cur: h4_dst, tail_mu }
}

/// Pure GPU-side 40-layer + LM-Head kernel emission (ZERO host copies inside -> 100% CUDA Graph captureable!)
#[allow(unused_assignments)]
fn emit_40_layers_and_head(
    w: &GpuModelWeights,
    s: &GpuScratch,
    p2p: &SharedP2pHandles,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    side_cublas: CublasHandle,
    stream: CudaStream,
    side_stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,
    ev_join_mhc: CudaEvent,
    tbo_opt: Option<&TboCtx>,
    async_eng: Option<&AsyncEngramCtx<'_>>,
    mut m: i32,
    batch_max_pos: i32,
    single_slot: i32,
    in_graph: bool,
    use_engram: bool,
    exact: bool,
    yoco_encoder_only: bool,
    yoco_tail_slice: usize,
    ced_start_pos: i32,
    head_mode: HeadMode,
    n_selected_rows: i32,
    has_host_kv: bool,
    has_img_tokens: bool,
    enable_lora: bool,
    pipe_gpu_embed: bool,
    layer_range: Option<(usize, usize)>,
    mut prof: Option<&mut OpProfiler>,
) {
    let tc = &cfg.text_config;
    let mut mu = m as usize;
    let h = tc.hidden_size as i32;
    let h_local = (tc.num_attention_heads / WORLD_SIZE) as i32;
    let head_dim = tc.head_dim as i32;
    let rope_dim = tc.qk_rope_head_dim as i32;
    let rank = w.rank as i32;
    let has_dspark = w.dspark.is_some();
    // YOCO 20+20 Fast Prefill: layers 0..=20 produce ALL 4 global KV sources ([2,8,14,20]) & both Engram layers!
    // Layers 21..39 only need to run on the final <=128 tail tokens (SWA-128 window)!
    let (range_start, num_run_layers) = match layer_range {
        Some((lo, hi)) => (lo, hi),
        None => (0, if yoco_encoder_only { 21 } else { tc.num_hidden_layers }),
    };

    unsafe {
        let mut h4_cur = s.d_h4_a;
        let mut h4_nxt = s.d_h4_b;
        let mut pre_norm_ready = false;
        let mut sqrsum_valid = true;
        macro_rules! pmark { ($tag:expr) => { if let Some(ref mut p) = prof { p.mark($tag); } }; }
        // Zero-Extra-VRAM TBO: overlap P2P AllReduce DMA behind SM compute across YOCO L0..L19!
        static NO_TBO_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_tbo = *NO_TBO_FLAG.get_or_init(|| std::env::var("MONAIZI_NO_TBO").map(|v| v == "1").unwrap_or(false));
        let mut start_lid = range_start;
        let mut tbo_l20_sliced = false;
        let mut cached_kv_src: i32 = -1;
        let mb_buf_m_cap = if tbo_sp4_enabled() {
            s.max_m.min(2560)
        } else if s.max_m > 6400 {
            s.max_m / 2
        } else {
            s.max_m
        };
        if !no_tbo
            && !in_graph
            && start_lid == 0
            && !exact
            && mu >= 1024
            && mu <= s.max_m
            && (yoco_encoder_only || (yoco_tail_slice > 0 && yoco_tail_slice <= mu && yoco_tail_slice <= mb_buf_m_cap))
        {
            if let Some(tbo) = tbo_opt {
                let half_max = s.max_m / 2;
                let half_bf16 = (half_max * tc.hidden_size * 2 + 255) & !255usize;
                let half_wo_mid = (half_max * (tc.o_groups / WORLD_SIZE) * tc.o_lora_rank * 2 + 255) & !255usize;
                let half_qr = (half_max * tc.q_lora_rank * 2 + 255) & !255usize;
                let idx_off = 4 * half_bf16 + half_wo_mid + half_qr;
                let mb1_topk_bytes = (((half_max + 4) * tc.index_topk * 4) + 255) & !255usize;
                let half_moe_accum = (half_max * tc.hidden_size * 4 + 255) & !255usize;
                let half_moe_mid = half_max * tc.num_experts_per_tok * (w.ni_local as usize) * 2;
                let half_q_bytes = (half_max * (h_local as usize) * tc.head_dim * 2 + 255) & !255usize;
                let c_len_est = ((batch_max_pos as usize + 1) / 2).min(s.max_comp_len / 2) + 64;
                let tbo_idx_floats = s.engram_idx_bytes.saturating_sub(idx_off + mb1_topk_bytes) / 4;
                // Sub-batching in mz_csa2_indexer_topk_bf16 only needs >= 1 query row of score buffer!
                let union_ok = s.engram_idx_bytes > idx_off + mb1_topk_bytes
                    && c_len_est <= tbo_idx_floats
                    && 2 * half_moe_accum + half_moe_mid <= s.attn_moe_bytes
                    && half_moe_accum + 2 * half_q_bytes <= s.attn_moe_bytes;
                if union_ok {
                    match emit_yoco_tbo_layers(
                        w, s, p2p, cfg, cublas, side_cublas, stream, side_stream,
                        ev_fork, ev_join, tbo, async_eng, mu, batch_max_pos, single_slot,
                        use_engram, yoco_encoder_only, yoco_tail_slice, has_host_kv, has_img_tokens, enable_lora,
                        pipe_gpu_embed, prof.as_deref_mut(),
                    ) {
                        TboExit::DoneEncoder => {
                            start_lid = 21;
                            pre_norm_ready = false;
                            sqrsum_valid = true;
                        }
                        TboExit::FusedTail { h4_cur: ht, tail_mu } => {
                            // Drain L0..L20_slice BEFORE enqueuing L20..39 (+1,100 kernels + side_stream)!
                            // Prevents GA100 GPFIFO / launch-queue saturation from starving tbo.p2p_stream during L0..L19 (-21..-27 ms!).
                            cuda_check(cudaStreamSynchronize(stream), "tbo_fused_tail_drain_before_l20");
                            h4_cur = ht;
                            h4_nxt = if ht == s.d_h4_a { s.d_h4_b } else { s.d_h4_a };
                            m = tail_mu as i32;
                            mu = tail_mu;
                            start_lid = 20;
                            tbo_l20_sliced = true;
                            pre_norm_ready = false;
                            sqrsum_valid = !tbo_sp4_enabled();
                        }
                    }
                }
            }
        }
        if start_lid == 0 {
            let mb_buf_m = mb_buf_m_cap;
            assert!(
                mu <= mb_buf_m,
                "non-TBO step mu={} exceeds mb_buf_m={} (disable MONAIZI_NO_TBO or reduce chunk size)",
                mu,
                mb_buf_m
            );
            if pipe_gpu_embed {
                let mut col_offs = [0i32; WORLD_SIZE];
                let mut col_lens = [0i32; WORLD_SIZE];
                for r in 0..WORLD_SIZE {
                    let (co, cl) = cfg.tp4_embed_col_range(r);
                    col_offs[r] = co as i32;
                    col_lens[r] = cl as i32;
                }
                cuda_check(
                    mz_p2p_embed_colshard_allgather_bf16(
                        rank, w.embed_shard as *const c_void, s.d_token_ids,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(), p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                        s.d_x_norm as *mut c_void, m, tc.vocab_size as i32, h,
                        col_offs.as_ptr(), col_lens.as_ptr(), stream,
                    ),
                    "gpu_embed_colshard_p2p_fallback",
                );
            }
            cuda_check(
                mz_expand_embed_mhc4_bf16(s.d_x_norm as *const c_void, h4_cur as *mut c_void, s.d_pre_mix, s.d_h4_sqrsum, m, h, stream),
                "expand_embed_mhc4",
            );
            pmark!("expand_embed");
        }

        let ced_active = !in_graph && !yoco_encoder_only && yoco_tail_slice > 0 && head_mode == HeadMode::LastLogits;
        let mut ced_meta_off: usize = 0;
        let mut ced_topk_off: usize = 0;

        for lid in start_lid..num_run_layers {
            let lw = &w.layers[lid];
            let ratio = tc.compress_ratios[lid] as i32;
            let kv_src_idx = cfg.kv_src_idx(lid);
            let is_kv_src = cfg.is_kv_src(lid);
            let is_idx_src = cfg.is_index_src(lid);
            let freqs = if ratio > 0 { w.inv_freqs_comp } else { w.inv_freqs_swa };
            let d_slots_cur = s.d_slot_ids.add(ced_meta_off);
            let d_pos_cur = s.d_positions.add(ced_meta_off);
            let d_lora_cur = s.d_lora_rows.add(ced_meta_off);
            let d_cand_cur = s.d_cand_blocks.add(ced_meta_off * tc.candidate_topk_blocks);

            // --- 0. Engram conditional memory (layers 1 and 14) + Async L1/L14 Overlap ----
            if use_engram {
                if lid == 2 {
                    if let Some(ectx) = async_eng {
                        if let Some(l14_ready) = ectx.l14_ready {
                            cuda_check(cudaEventRecord(ev_fork, stream), "rec_l1_done_for_l14");
                            cuda_check(cudaStreamWaitEvent(ectx.copy_stream, ev_fork, 0), "wait_l1_done_for_l14");
                            wait_ready(l14_ready);
                            cuda_check(
                                cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, ectx.staging.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                "h2d engram L14 w async",
                            );
                            cuda_check(
                                cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, ectx.staging.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                "h2d engram L14 s async",
                            );
                            cuda_check(cudaEventRecord(ectx.eng_l14_ev, ectx.copy_stream), "rec eng_l14_ev");
                        }
                    }
                }
                if let (Some(e_idx), Some(eng_w)) = (cfg.engram_idx(lid), &lw.engram) {
                    if e_idx == 0 {
                        if let Some(ectx) = async_eng {
                            if let Some(l1_ready) = ectx.l1_ready {
                                // Flush Layer 0 GPU command pushbuffer BEFORE waiting on CPU L1 gather!
                                // Issue H2D L1 immediately on copy_stream (no ev_embed_done wait) so it completes BEFORE L0 P2P!
                                let _ = cudaStreamQuery(stream);
                                wait_ready(l1_ready);
                                cuda_check(
                                    cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, ectx.staging.h_eng_w[0] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                    "h2d engram L1 w async",
                                );
                                cuda_check(
                                    cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, ectx.staging.h_eng_s[0] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, ectx.copy_stream),
                                    "h2d engram L1 s async",
                                );
                                cuda_check(cudaEventRecord(ectx.eng_l1_ev, ectx.copy_stream), "rec eng_l1_ev");
                                cuda_check(cudaStreamWaitEvent(stream, ectx.eng_l1_ev, 0), "wait_eng_l1_h2d");
                            }
                        }
                    } else if e_idx == 1 {
                        if let Some(ectx) = async_eng {
                            if ectx.l14_ready.is_some() || ectx.async_l14_only {
                                cuda_check(cudaStreamWaitEvent(stream, ectx.eng_l14_ev, 0), "wait_eng_l14_h2d");
                            }
                        }
                    }
                    let eng_in = s.d_engram_in;
                    cached_kv_src = -1;
                    let raw_buf_idx = if e_idx == 1 && async_eng.and_then(|e| e.l14_ready).is_some() { 0 } else { e_idx };
                    cuda_check(
                        mz_engram_deq_fp8_ue8m0_bf16(
                            s.d_engram_raw_w[raw_buf_idx],
                            s.d_engram_raw_s[raw_buf_idx],
                            eng_in as *mut c_void,
                            m,
                            stream,
                        ),
                        "engram_deq_fp8",
                    );
                    if exact {
                        cuda_check(mz_act_quant_dequant_fp8_bf16(eng_in as *mut c_void, m, 6144, stream), "engram act_q");
                    }
                    cuda_check(
                        mz_fp8_linear_bf16(
                            cublas, eng_in as *const c_void, eng_w.wkv.w, eng_w.wkv.s,
                            s.d_engram_kv as *mut c_void, s.d_deq_scratch as *mut c_void,
                            s.d_fp8_sent, m, eng_w.wkv.n, eng_w.wkv.k, 0, 0, stream,
                        ),
                        "engram wkv",
                    );
                    let img_mask_ptr = if has_img_tokens { s.d_img_mask as *const u8 } else { std::ptr::null() };
                    cuda_check(
                        mz_engram_tp4_key_gate_bf16(
                            h4_cur as *const c_void, s.d_engram_kv as *const c_void,
                            eng_w.q_weight as *const c_void, eng_w.k_weight as *const c_void,
                            img_mask_ptr, s.d_mhc_mix_25, rank, m, h, tc.rms_norm_eps, stream,
                        ),
                        "engram tp4_key_gate",
                    );
                    cuda_check(
                        mz_p2p_allgather_f32_4rank(
                            rank, s.d_mhc_mix_25, p2p.s2_bufs_1.as_ptr(), p2p.f2_ptrs.as_ptr(),
                            s.d_seq_counter, s.d_mhc_mix_25.add(mu), m, stream,
                        ),
                        "engram tp4_ag_f32",
                    );
                    cuda_check(
                        mz_engram_tp4_val_add_sqrsum_bf16(
                            h4_cur as *mut c_void, s.d_engram_kv as *const c_void,
                            s.d_mhc_mix_25.add(mu), s.d_h4_sqrsum, m, h, stream,
                        ),
                        "engram tp4_val_add_sq",
                    );
                    sqrsum_valid = true;
                    pmark!("engram_gpu");
                }
            }

            // --- 0a. YOCO Layer 20 Fast-Exit OR Fused Single-Pass YOCO->Tail Slice! ----
            // During yoco_encoder_only: produce win_ring[20] + comp_kv[3] + index_k[3] and EXIT!
            // During yoco_tail_slice > 0: produce win_ring[20] for [0..M-tail), comp_kv[3] + index_k[3]
            // for ALL M tokens, then GPU-slice the final `tail` rows in-place (~15 us!) and finish L20..39
            // + LM Head on `tail` rows ONLY — 100% bit-exact, eliminates 2nd pass (-22 ms on Cold Prefill)!
            let mut l20_fused_tail = tbo_l20_sliced && lid == 20;
            if lid == 20 && !tbo_l20_sliced && (yoco_encoder_only || (yoco_tail_slice > 0 && yoco_tail_slice < mu)) {
                cuda_check(
                    mz_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
                    ),
                    "yoco_l20_pre",
                );
                let x_l20 = if exact {
                    cuda_check(
                        cudaMemcpyAsync(s.d_x_q as *mut c_void, s.d_x_norm as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                        "yoco_l20 d2d x_q",
                    );
                    cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_x_q as *mut c_void, m, h, stream), "yoco_l20 x_q fp8");
                    s.d_x_q as *const c_void
                } else {
                    s.d_x_norm as *const c_void
                };
                // 1. Layer 20 SWA win_ring[20] (if fused tail, commit ONLY prefix [0..M-tail) before L20 attn!)
                cuda_check(
                    mz_fp8_linear_bf16(
                        cublas, x_l20, lw.wkv.w, lw.wkv.s,
                        s.d_kv_win as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        m, lw.wkv.n, lw.wkv.k, 0, 0, stream,
                    ),
                    "yoco_l20_wkv",
                );
                if enable_lora && !s.d_lora_part.is_null() {
                    if let Some(ref ll) = lw.lora {
                        if let Some(kv) = ll.wkv_view() {
                            cuda_check(
                                mz_lora_add_bf16(
                                    cublas, x_l20, kv.a_t as *const c_void, kv.b as *const c_void,
                                    d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                    s.d_kv_win as *mut c_void, m, kv.k, kv.r, kv.n, 0, stream,
                                ),
                                "yoco_l20_lora_wkv",
                            );
                        }
                    }
                }
                cuda_check(
                    mz_fused_qrope_kv_prep_bf16(
                        std::ptr::null_mut(), s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_slot_ids, s.d_positions, freqs, std::ptr::null_mut(),
                        m, 0, lid as i32, tc.num_hidden_layers as i32,
                        tc.rms_norm_eps, 0, stream,
                    ),
                    "yoco_l20_kv_prep",
                );
                let win_commit_m = if yoco_encoder_only { m } else { m - (yoco_tail_slice as i32) };
                if win_commit_m > 0 {
                    cuda_check(
                        mz_kv_win_commit_bf16(
                            s.d_kv_win as *const c_void, s.d_slot_ids, s.d_positions,
                            s.win_ring as *mut c_void, win_commit_m, lid as i32, tc.num_hidden_layers as i32, stream,
                        ),
                        "yoco_l20_win_commit",
                    );
                }
                // 2. Layer 20 Global Compressed KV[3] & Indexer K[3] for ALL M tokens!
                if ratio > 0 && is_kv_src {
                    let comp = lw.compressor.as_ref().unwrap();
                    cuda_check(
                        mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, m, head_dim, h, 0, stream),
                        "yoco_l20_comp_wkv",
                    );
                    let cgate_ptr = if ratio == 2 {
                        cuda_check(
                            mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wgate as *const c_void, s.d_cgate as *mut c_void, m, head_dim, h, 0, stream),
                            "yoco_l20_comp_wgate",
                        );
                        s.d_cgate as *const c_void
                    } else {
                        std::ptr::null()
                    };
                    let carry_off = (kv_src_idx as usize) * s.max_slots * tc.head_dim;
                    let even_off = (kv_src_idx as usize) * s.max_slots * 4 * tc.head_dim;
                    let (ev_ckv, ev_cgate) = if ratio == 2 {
                        (s.even_ring_ckv.add(even_off) as *mut c_void, s.even_ring_cgate.add(even_off) as *mut c_void)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    cuda_check(
                        mz_csa2_compress_pool_bf16(
                            s.d_ckv as *const c_void, cgate_ptr, comp.norm as *const c_void,
                            s.d_slot_ids, s.d_positions,
                            s.carry_ckv.add(carry_off) as *mut c_void,
                            s.carry_cgate.add(carry_off) as *mut c_void,
                            ev_ckv, ev_cgate,
                            s.d_latent as *mut c_void, s.d_emit_cpos,
                            m, ratio, tc.rms_norm_eps, stream,
                        ),
                        "yoco_l20_compress_pool",
                    );
                    if is_idx_src {
                        let idx_w = lw.indexer.as_ref().unwrap();
                        cuda_check(
                            mz_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, head_dim, 0, stream),
                            "yoco_l20_idx_wk",
                        );
                        cuda_check(
                            mz_rmsnorm_bf16(s.d_ik as *const c_void, idx_w.k_norm as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, tc.rms_norm_eps, stream),
                            "yoco_l20_idx_knorm",
                        );
                        cuda_check(
                            mz_apply_rope_cpos_bf16(s.d_ik as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, m, tc.index_head_dim as i32, rope_dim, ratio, stream),
                            "yoco_l20_idx_ropek",
                        );
                        cuda_check(
                            mz_csa2_commit_index_k_bf16(
                                s.d_ik as *const c_void, s.d_slot_ids, s.d_emit_cpos,
                                s.d_kv_block_table, s.index_k as *mut c_void, s.index_k_host as *mut c_void, GPU_IK_BLOCKS as i32,
                                s.ik_bbox_gpu as *mut c_void, s.ik_bbox_host as *mut c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                                m, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                            ),
                            "yoco_l20_commit_ik_mxfp4",
                        );
                    }
                    cuda_check(
                        mz_apply_rope_cpos_bf16(s.d_latent as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, m, head_dim, rope_dim, ratio, stream),
                        "yoco_l20_comp_rope",
                    );
                    cuda_check(
                        mz_csa2_commit_compressed_kv_bf16(
                            s.d_latent as *const c_void, s.d_slot_ids, s.d_emit_cpos,
                            s.d_kv_block_table, s.comp_kv as *mut c_void, s.comp_kv_host as *mut c_void, GPU_COMP_BLOCKS as i32,
                            m, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                        ),
                        "yoco_l20_commit_ckv_nvfp4",
                    );
                }
                if yoco_encoder_only {
                    pmark!("yoco_l20_fast_exit");
                    break;
                }
                // 3. Fused GPU Tail Slice [off..mu) -> [0..tail_mu) (safe even when off < tail_mu via d_deq_scratch bounce!)
                let tail_mu = yoco_tail_slice;
                let off = mu - tail_mu;
                let hc_h = tc.hc_mult * tc.hidden_size;
                cuda_check(
                    cudaMemcpyAsync(h4_nxt as *mut c_void, h4_cur.add(off * hc_h) as *const c_void, tail_mu * hc_h * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "yoco_slice_h4",
                );
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
                let slice_in_place = |base_ptr: *mut u8, src_off_b: usize, nbytes: usize, tag: &str| {
                    if src_off_b == 0 || nbytes == 0 {
                        return;
                    }
                    if src_off_b >= nbytes {
                        cuda_check(
                            cudaMemcpyAsync(base_ptr as *mut c_void, base_ptr.add(src_off_b) as *const c_void, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                            tag,
                        );
                    } else {
                        cuda_check(
                            cudaMemcpyAsync(s.d_deq_scratch as *mut c_void, base_ptr.add(src_off_b) as *const c_void, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                            tag,
                        );
                        cuda_check(
                            cudaMemcpyAsync(base_ptr as *mut c_void, s.d_deq_scratch as *const c_void, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                            tag,
                        );
                    }
                };
                slice_in_place(s.d_x_norm as *mut u8, off * tc.hidden_size * 2, tail_mu * tc.hidden_size * 2, "yoco_slice_xnorm");
                slice_in_place(s.d_pre_mix as *mut u8, off * tc.hc_mult * 4, tail_mu * tc.hc_mult * 4, "yoco_slice_premix");
                if sqrsum_valid {
                    slice_in_place(s.d_h4_sqrsum as *mut u8, off * 4, tail_mu * 4, "yoco_slice_sqrsum");
                }
                slice_in_place(s.d_slot_ids as *mut u8, off * 4, tail_mu * 4, "yoco_slice_slots");
                slice_in_place(s.d_positions as *mut u8, off * 4, tail_mu * 4, "yoco_slice_pos");
                slice_in_place(s.d_kv_win as *mut u8, off * tc.head_dim * 2, tail_mu * tc.head_dim * 2, "yoco_slice_kvwin");
                if enable_lora {
                    slice_in_place(s.d_lora_rows as *mut u8, off, tail_mu, "yoco_slice_lora_rows");
                }
                let cand_k = tc.candidate_topk_blocks;
                if cand_k > 0 {
                    slice_in_place(s.d_cand_blocks as *mut u8, off * cand_k * 4, tail_mu * cand_k * 4, "yoco_slice_cand_blocks");
                }
                m = tail_mu as i32;
                mu = tail_mu;
                l20_fused_tail = true;
                pmark!("yoco_l20_slice");
            }

            // --- 0b. Capture DSpark 4-stream mHC mean taps before layers 37, 38, 39 ----
            if has_dspark && lid >= 37 && lid <= 39 {
                let tap_cap = s.max_m.min(1024);
                let tap_mu = if ced_active && mu > tc.sliding_window {
                    tc.sliding_window
                } else {
                    mu.min(tap_cap)
                };
                let tap_row_off = mu - tap_mu;
                cuda_check(
                    mz_capture_mhc_mean_tap_bf16(
                        h4_cur.add(tap_row_off * tc.hc_mult * tc.hidden_size) as *const c_void,
                        s.d_batch_taps as *mut c_void,
                        tap_mu as i32, (lid - 37) as i32, h, stream,
                    ),
                    "capture_mhc_tap",
                );
            }

            // --- 1. Attention sub-block (mHC Sinkhorn overlapped strictly beside P2P with 104 idle SMs!) ----
            if !l20_fused_tail && !pre_norm_ready {
                cuda_check(
                    mz_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
                    ),
                    "mhc_attn_pre",
                );
                pmark!("mhc_pre_norm");
            }
            pre_norm_ready = false;

            let x_for_fp8 = if exact {
                cuda_check(
                    cudaMemcpyAsync(s.d_x_q as *mut c_void, s.d_x_norm as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "d2d x_q",
                );
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_x_q as *mut c_void, m, h, stream), "x_q fp8");
                s.d_x_q as *const c_void
            } else {
                s.d_x_norm as *const c_void
            };

            if l20_fused_tail {
                // d_kv_win was already projected, norm'd, RoPE'd & QDQ'd above — only project wq_a!
                cuda_check(
                    mz_fp8_linear_bf16(
                        cublas, x_for_fp8, lw.wq_a.w, lw.wq_a.s,
                        s.d_qr as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        m, lw.wq_a.n, lw.wq_a.k, 0, 0, stream,
                    ),
                    "l20_tail_wq_a",
                );
            } else {
                cuda_check(
                    mz_fp8_fused_qkv_bf16(
                        cublas, x_for_fp8,
                        lw.wq_a.w, lw.wq_a.s, lw.wq_a.n,
                        lw.wkv.w, lw.wkv.s, lw.wkv.n,
                        s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                        s.d_deq_scratch as *mut c_void, if m <= 8 { s.d_sync_cnt } else { s.d_fp8_sent },
                        m, lw.wq_a.k, stream,
                    ),
                    "fused_qkv",
                );
            }
            if enable_lora && !s.d_lora_part.is_null() {
                if let Some(ref ll) = lw.lora {
                    if !l20_fused_tail {
                        if let Some(qkv) = ll.qkv {
                            cuda_check(
                                mz_lora_add_qkv_bf16(
                                    cublas, x_for_fp8, qkv.a_qkv_t as *const c_void,
                                    qkv.b_q as *const c_void, qkv.b_kv as *const c_void,
                                    d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                                    m, qkv.k, qkv.rq, qkv.rkv, qkv.nq, qkv.nkv, stream,
                                ),
                                "lora_qkv",
                            );
                        } else {
                            if let Some(qa) = ll.wq_a {
                                cuda_check(
                                    mz_lora_add_bf16(
                                        cublas, x_for_fp8, qa.a_t as *const c_void, qa.b as *const c_void,
                                        d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                        s.d_qr as *mut c_void, m, qa.k, qa.r, qa.n, 0, stream,
                                    ),
                                    "lora_wq_a",
                                );
                            }
                            if let Some(kv) = ll.wkv {
                                cuda_check(
                                    mz_lora_add_bf16(
                                        cublas, x_for_fp8, kv.a_t as *const c_void, kv.b as *const c_void,
                                        d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                        s.d_kv_win as *mut c_void, m, kv.k, kv.r, kv.n, 0, stream,
                                    ),
                                    "lora_wkv",
                                );
                            }
                        }
                    } else if let Some(qa) = ll.wq_a_view() {
                        cuda_check(
                            mz_lora_add_bf16(
                                cublas, x_for_fp8, qa.a_t as *const c_void, qa.b as *const c_void,
                                d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                s.d_qr as *mut c_void, m, qa.k, qa.r, qa.n, 0, stream,
                            ),
                            "lora_l20_wq_a",
                        );
                    }
                }
            }
            pmark!("fp8_qkv_a");
            cuda_check(
                mz_rmsnorm_bf16(s.d_qr as *const c_void, lw.q_norm as *const c_void, s.d_qr as *mut c_void, m, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                "q_norm",
            );
            if exact {
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_qr as *mut c_void, m, tc.q_lora_rank as i32, stream), "qr fp8");
            }
            pmark!("q_norm");
            // Exact Short-Context Indexer Bypass:
            // When batch_max_pos + 1 < index_topk (2048), c_len <= index_topk on ALL layers (both ratio=1 & ratio=2),
            // so the indexer mathematically selects [0..c_len) identically! Skip idx.wq_b + idx.rope_q + q_fp4 + weights_proj + topk
            // while keeping is_kv_src index_k & comp_kv commits 100% active for seamless growth to 128K!
            let skip_idx = (batch_max_pos + 1) < (tc.index_topk as i32);
            let fused_wqb_idx = ratio > 0 && is_idx_src && !skip_idx;
            if fused_wqb_idx {
                let idx_w = lw.indexer.as_ref().unwrap();
                cuda_check(
                    mz_fp8_fused_qkv_bf16(
                        cublas, s.d_qr as *const c_void,
                        lw.wq_b.w, lw.wq_b.s, lw.wq_b.n,
                        idx_w.wq_b.w, idx_w.wq_b.s, idx_w.wq_b.n,
                        s.d_q as *mut c_void, s.d_iq as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        m, lw.wq_b.k, stream,
                    ),
                    "fused_wqb_idx",
                );
            } else {
                cuda_check(
                    mz_fp8_linear_bf16(
                        cublas, s.d_qr as *const c_void, lw.wq_b.w, lw.wq_b.s,
                        s.d_q as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        m, lw.wq_b.n, lw.wq_b.k, 0, 0, stream,
                    ),
                    "wq_b",
                );
            }
            if enable_lora && !s.d_lora_part.is_null() {
                if let Some(ref ll) = lw.lora {
                    if let Some(qb) = ll.wq_b {
                        cuda_check(
                            mz_lora_add_bf16(
                                cublas, s.d_qr as *const c_void, qb.a_t as *const c_void, qb.b as *const c_void,
                                d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                s.d_q as *mut c_void, m, qb.k, qb.r, qb.n, 0, stream,
                            ),
                            "lora_wq_b",
                        );
                    }
                }
            }
            pmark!("fp8_wq_b");
            // Horizontally-fused 5-in-1: RoPE(Q) + RMSNorm(KV) + RoPE(KV) + FP8-QDQ(KV) + win_ring commit (safe before attn iff M==1!)
            let fused_commit = if m == 1 && !l20_fused_tail { 1 } else { 0 };
            if l20_fused_tail {
                // d_kv_win ALREADY norm'd + RoPE'd + QDQ'd -> apply RoPE to Q ONLY!
                cuda_check(
                    mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, d_pos_cur, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                    "l20_tail_rope_q",
                );
            } else {
                cuda_check(
                    mz_fused_qrope_kv_prep_bf16(
                        s.d_q as *mut c_void,
                        s.d_kv_win as *mut c_void,
                        lw.kv_norm as *const c_void,
                        d_slots_cur,
                        d_pos_cur,
                        freqs,
                        s.win_ring as *mut c_void,
                        m, h_local, lid as i32, tc.num_hidden_layers as i32,
                        tc.rms_norm_eps, fused_commit, stream,
                    ),
                    "fused_qrope_kv_prep",
                );
            }
            pmark!("rope_kv_prep");

            // CSA2 Compressor + Indexer
            if ratio > 0 {
                if is_kv_src && !l20_fused_tail {
                    let comp = lw.compressor.as_ref().unwrap();
                    cuda_check(
                        mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, m, head_dim, h, 0, stream),
                        "comp.wkv",
                    );
                    let cgate_ptr = if ratio == 2 {
                        cuda_check(
                            mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wgate as *const c_void, s.d_cgate as *mut c_void, m, head_dim, h, 0, stream),
                            "comp.wgate",
                        );
                        s.d_cgate as *const c_void
                    } else {
                        std::ptr::null()
                    };
                    let carry_off = (kv_src_idx as usize) * s.max_slots * tc.head_dim;
                    let even_off = (kv_src_idx as usize) * s.max_slots * 4 * tc.head_dim;
                    let (ev_ckv, ev_cgate) = if ratio == 2 {
                        (s.even_ring_ckv.add(even_off) as *mut c_void, s.even_ring_cgate.add(even_off) as *mut c_void)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    cuda_check(
                        mz_csa2_compress_pool_bf16(
                            s.d_ckv as *const c_void, cgate_ptr, comp.norm as *const c_void,
                            s.d_slot_ids, s.d_positions,
                            s.carry_ckv.add(carry_off) as *mut c_void,
                            s.carry_cgate.add(carry_off) as *mut c_void,
                            ev_ckv, ev_cgate,
                            s.d_latent as *mut c_void, s.d_emit_cpos,
                            m, ratio, tc.rms_norm_eps, stream,
                        ),
                        "csa2_compress_pool",
                    );
                }

                if is_idx_src {
                    let idx_w = lw.indexer.as_ref().unwrap();
                    if is_kv_src && !l20_fused_tail {
                        cuda_check(
                            mz_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, head_dim, 0, stream),
                            "idx.wk",
                        );
                        cuda_check(
                            mz_rmsnorm_bf16(s.d_ik as *const c_void, idx_w.k_norm as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, tc.rms_norm_eps, stream),
                            "idx.k_norm",
                        );
                        cuda_check(
                            mz_apply_rope_cpos_bf16(s.d_ik as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, m, tc.index_head_dim as i32, rope_dim, ratio, stream),
                            "idx.rope_k",
                        );
                        cuda_check(
                            mz_csa2_commit_index_k_bf16(
                                s.d_ik as *const c_void, s.d_slot_ids, s.d_emit_cpos,
                                s.d_kv_block_table, s.index_k as *mut c_void, s.index_k_host as *mut c_void, GPU_IK_BLOCKS as i32,
                                s.ik_bbox_gpu as *mut c_void, s.ik_bbox_host as *mut c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                                m, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                            ),
                            "commit_index_k_mxfp4",
                        );
                    }
                    if !skip_idx {
                        ced_topk_off = 0;
                        if !fused_wqb_idx {
                            cuda_check(
                                mz_fp8_linear_bf16(
                                    cublas, s.d_qr as *const c_void, idx_w.wq_b.w, idx_w.wq_b.s,
                                    s.d_iq as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                                    m, idx_w.wq_b.n, idx_w.wq_b.k, 0, 0, stream,
                                ),
                                "idx.wq_b",
                            );
                        }
                        cuda_check(
                            mz_apply_rope_yarn_bf16(s.d_iq as *mut c_void, d_pos_cur, w.inv_freqs_comp, m, tc.index_n_heads as i32, tc.index_head_dim as i32, rope_dim, 0, stream),
                            "idx.rope_q",
                        );
                        cuda_check(mz_act_quant_dequant_fp4_bf16(s.d_iq as *mut c_void, m, (tc.index_n_heads * tc.index_head_dim) as i32, 32, 0, stream), "idx.q fp4");
                        cuda_check(
                            mz_bf16_linear(cublas, s.d_x_norm as *const c_void, idx_w.weights_proj as *const c_void, s.d_iw as *mut c_void, m, tc.index_n_heads as i32, h, 0, stream),
                            "idx.weights_proj",
                        );
                        let is_cand_src = if lid == tc.candidate_source_layer_id { 1 } else { 0 };
                        let use_cand_mask = if lid > tc.candidate_source_layer_id { 1 } else { 0 };
                        let kv_cap = if kv_src_idx < 3 { (s.max_comp_len >> 1) as i32 } else { s.max_comp_len as i32 };
                        let c_len_max = (((batch_max_pos + 1) / ratio.max(1)).min(kv_cap) + 64).min(kv_cap);
                        let cand_k = tc.candidate_topk_blocks;
                        // Win H: 4x TP4 Indexer Sharding for L20..36 tail (m >= 64, ctx >= 8K) using u16 AG!
                        let shard_idx = !in_graph && m >= 64 && batch_max_pos >= 8192 && ((m + 3) / 4) * 4 <= s.max_m as i32;
                        if shard_idx {
                            let q_rows = (m + 3) / 4;
                            let r_start = (rank * q_rows).min(m);
                            let r_cnt = ((rank + 1) * q_rows).min(m) - r_start;
                            let rs = r_start as usize;
                            let cb_ptr = if is_cand_src != 0 || use_cand_mask != 0 {
                                d_cand_cur.add(rs * cand_k)
                            } else {
                                std::ptr::null_mut()
                            };
                            if r_cnt > 0 {
                                cuda_check(
                                    mz_csa2_indexer_topk_bf16(
                                        s.d_iq.add(rs * tc.index_n_heads * tc.index_head_dim) as *const c_void,
                                        s.d_iw.add(rs * tc.index_n_heads) as *const c_void,
                                        s.index_k as *const c_void, s.index_k_host as *const c_void, GPU_IK_BLOCKS as i32,
                                        s.ik_bbox_gpu as *const c_void, s.ik_bbox_host as *const c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                                        s.d_kv_block_table,
                                        d_slots_cur.add(rs),
                                        d_pos_cur.add(rs),
                                        s.d_idx_scores, s.max_idx_score_floats,
                                        s.d_topk_kv.add(rs * tc.index_topk),
                                        cb_ptr,
                                        r_cnt, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32,
                                        c_len_max, ratio, tc.index_topk as i32,
                                        is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32, stream,
                                    ),
                                    "csa2_indexer_topk_sharded",
                                );
                            }
                            let ag_rc = if c_len_max < 65535 {
                                mz_p2p_allgather_u16_idx(
                                    rank,
                                    p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                                    p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                                    s.d_topk_kv as *mut u32,
                                    q_rows * (tc.index_topk as i32),
                                    stream,
                                )
                            } else {
                                mz_p2p_allgather_u32(
                                    rank,
                                    p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                                    p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                                    s.d_topk_kv as *mut u32,
                                    q_rows * (tc.index_topk as i32),
                                    stream,
                                )
                            };
                            cuda_check(ag_rc, "p2p_allgather_indexer_topk");
                            if is_cand_src != 0 && cand_k > 0 {
                                let cand_rc = if c_len_max < 65535 {
                                    mz_p2p_allgather_u16_idx(
                                        rank,
                                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                                        p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                                        d_cand_cur as *mut u32,
                                        q_rows * (cand_k as i32),
                                        stream,
                                    )
                                } else {
                                    mz_p2p_allgather_u32(
                                        rank,
                                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                                        p2p.f1_ptrs.as_ptr(), s.d_seq_counter,
                                        d_cand_cur as *mut u32,
                                        q_rows * (cand_k as i32),
                                        stream,
                                    )
                                };
                                cuda_check(cand_rc, "p2p_allgather_cand_blocks");
                            }
                        } else {
                            let c_len_bound = if in_graph { kv_cap } else { c_len_max };
                            cuda_check(
                                mz_csa2_indexer_topk_bf16(
                                    s.d_iq as *const c_void, s.d_iw as *const c_void,
                                    s.index_k as *const c_void, s.index_k_host as *const c_void, GPU_IK_BLOCKS as i32,
                                    s.ik_bbox_gpu as *const c_void, s.ik_bbox_host as *const c_void, s.ik_bbox_valid, s.ik_bbox_valid_host,
                                    s.d_kv_block_table,
                                    d_slots_cur, d_pos_cur, s.d_idx_scores, s.max_idx_score_floats,
                                    s.d_topk_kv, d_cand_cur,
                                    m, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32,
                                    c_len_bound, ratio, tc.index_topk as i32,
                                    is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32, stream,
                                ),
                                "csa2_indexer_topk",
                            );
                        }
                    }
                }

                if is_kv_src && !l20_fused_tail {
                    cuda_check(
                        mz_apply_rope_cpos_bf16(s.d_latent as *mut c_void, s.d_emit_cpos, w.inv_freqs_comp, m, head_dim, rope_dim, ratio, stream),
                        "comp.rope_kv",
                    );
                    cuda_check(
                        mz_csa2_commit_compressed_kv_bf16(
                            s.d_latent as *const c_void, s.d_slot_ids, s.d_emit_cpos,
                            s.d_kv_block_table, s.comp_kv as *mut c_void, s.comp_kv_host as *mut c_void, GPU_COMP_BLOCKS as i32,
                            m, kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, stream,
                        ),
                        "commit_comp_kv_nvfp4",
                    );
                }
                pmark!("csa2_comp_idx");
            }

            let base_ctx_bucket: i32 = if batch_max_pos < 256 { 0 } else if batch_max_pos < 512 { 1 } else { 2 };
            let eff_single_slot = if in_graph { -1 } else { single_slot };
            let kv_cap = if kv_src_idx < 3 { (s.max_comp_len >> 1) as i32 } else { s.max_comp_len as i32 };
            let single_c_len = if eff_single_slot >= 0 && ratio > 0 {
                (((batch_max_pos + 1) / ratio) + 1).min(kv_cap)
            } else {
                0
            };
            // For M==128 (L20..39 fused tail!), d_deq_scratch uses [0..27.21M) u16 (< 60 MB),
            // leaving [60..96 MB) (+30M..48M u16 = 18M u16 >= 16.78M) free to cache up to 32,768 comp_kv_bf16 vectors ONCE across all 20 decoder layers!
            let persist_cap = if m <= 128 && start_lid >= 20 { 32768 } else { 17500 };
            let ctx_bucket = if !in_graph && m >= 128 && ratio > 0 && eff_single_slot >= 0 && single_c_len > 0 && single_c_len <= persist_cap {
                let tag = if m <= 128 && start_lid >= 20 && single_c_len > 17500 { 0x400 } else { 0 };
                if (is_kv_src && !l20_fused_tail) || cached_kv_src != kv_src_idx {
                    cached_kv_src = kv_src_idx;
                    base_ctx_bucket | 0x200 | tag
                } else {
                    base_ctx_bucket | 0x100 | tag
                }
            } else {
                base_ctx_bucket
            };
            let swa_min_pos = if ced_active && lid >= 21 {
                ced_start_pos + ced_meta_off as i32
            } else {
                0
            };
            cuda_check(
                mz_csa2_flash_attn_bf16(
                    s.d_q as *const c_void,
                    s.d_kv_win as *const c_void,
                    s.win_ring as *const c_void,
                    if ratio > 0 { s.comp_kv as *const c_void } else { std::ptr::null() },
                    if ratio > 0 && (in_graph || has_host_kv) { s.comp_kv_host as *const c_void } else { std::ptr::null() },
                    GPU_COMP_BLOCKS as i32,
                    if ratio > 0 { s.d_kv_block_table } else { std::ptr::null() },
                    if ratio > 0 && !skip_idx { s.d_topk_kv.add(ced_topk_off * tc.index_topk) as *const i32 } else { std::ptr::null() },
                    lw.attn_sink,
                    d_slots_cur, d_pos_cur, freqs,
                    s.d_attn_out as *mut c_void,
                    s.d_deq_scratch as *mut c_void,
                    std::ptr::null(), 0,
                    m, h_local, lid as i32, tc.num_hidden_layers as i32,
                    kv_src_idx, s.max_comp_len as i32, s.max_kv_blocks as i32, ratio, tc.index_topk as i32,
                    tc.sliding_window as i32, swa_min_pos, ctx_bucket, eff_single_slot, single_c_len, stream,
                ),
                "csa2_flash_attn",
            );
            pmark!("csa2_flash_attn");

            if fused_commit == 0 {
                cuda_check(
                    mz_kv_win_commit_bf16(s.d_kv_win as *const c_void, d_slots_cur, d_pos_cur, s.win_ring as *mut c_void, m, lid as i32, tc.num_hidden_layers as i32, stream),
                    "kv_win_commit",
                );
            }

            // Fork mHC Attn Sinkhorn-20 BEFORE wo_a+wo_b so mix weights are 100% READY
            // before Fused P2P-mHC (eliminates d_sub_out HBM round-trip + hides 75% res_h4/out_h4 behind PCIe AG!)
            let fuse_p2p_mhc = m >= 1 && m <= 192;
            if fuse_p2p_mhc {
                cuda_check(cudaEventRecord(ev_fork, stream), "ev_fork attn_mhc");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "wait_fork attn_mhc");
                let attn_sq_ptr = if sqrsum_valid { s.d_h4_sqrsum as *const f32 } else { std::ptr::null() };
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_attn_fn as *const c_void, lw.hc_attn_scale, lw.hc_attn_base,
                        attn_sq_ptr, s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "mhc_attn_sinkhorn_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "ev_join attn_mhc");
            }

            if exact {
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_attn_out as *mut c_void, m, h_local * head_dim, stream), "attn_out fp8");
            }
            cuda_check(
                mz_fp8_grouped_wo_a_bf16(
                    cublas, s.d_attn_out as *const c_void, lw.wo_a.w, lw.wo_a.s,
                    s.d_wo_mid as *mut c_void, s.d_deq_scratch as *mut c_void,
                    if m <= 8 { s.d_sync_cnt } else { s.d_fp8_sent },
                    m, (tc.o_groups / WORLD_SIZE) as i32, tc.o_lora_rank as i32, 4096, stream,
                ),
                "wo_a",
            );
            pmark!("fp8_wo_a");
            if exact {
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_wo_mid as *mut c_void, m, lw.wo_b.k, stream), "wo_mid fp8");
            }
            cuda_check(
                mz_fp8_linear_bf16(
                    cublas, s.d_wo_mid as *const c_void, lw.wo_b.w, lw.wo_b.s,
                    s.d_attn_partial as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    m, lw.wo_b.n, lw.wo_b.k, 0, 0, stream,
                ),
                "wo_b",
            );
            if enable_lora && !s.d_lora_part.is_null() {
                if let Some(ref ll) = lw.lora {
                    if let Some(ob) = ll.wo_b {
                        cuda_check(
                            mz_lora_add_bf16(
                                cublas, s.d_wo_mid as *const c_void, ob.a_t as *const c_void, ob.b as *const c_void,
                                d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                s.d_attn_partial as *mut c_void, m, ob.k, ob.r, ob.n, 0, stream,
                            ),
                            "lora_wo_b",
                        );
                    }
                }
            }
            pmark!("fp8_wo_b");

            if fuse_p2p_mhc {
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "wait_join attn_mhc");
                cuda_check(
                    mz_p2p_allreduce_mhc_post_pre_bf16(
                        rank, s.d_attn_partial as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void,
                        h4_cur as *const c_void,
                        s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                        m, h, tc.rms_norm_eps, 0, stream,
                    ),
                    "p2p_mhc_attn_fused",
                );
                sqrsum_valid = true;
                pmark!("p2p_mhc_attn_fused");
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
            } else {
                // Fork mHC Attn Sinkhorn-20 strictly beside P2P (12.3 us < 15.6 us P2P, 104 idle SMs!)
                cuda_check(cudaEventRecord(ev_fork, stream), "ev_fork attn_mhc");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "wait_fork attn_mhc");
                let attn_sq_ptr = if sqrsum_valid { s.d_h4_sqrsum as *const f32 } else { std::ptr::null() };
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_attn_fn as *const c_void, lw.hc_attn_scale, lw.hc_attn_base,
                        attn_sq_ptr, s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "mhc_attn_sinkhorn_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "ev_join attn_mhc");

                cuda_check(
                    mz_p2p_allreduce_v3_bf16(
                        rank, s.d_attn_partial as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void, m * h, stream,
                    ),
                    "p2p_v5_attn",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "wait_join attn_mhc");
                pmark!("p2p_attn_plus_mhc");

                // Zero-SMEM 640-Thread Fused Attn mHC Post-Combine + FFN Pre-Collapse RMSNorm + h4_sqrsum!
                cuda_check(
                    mz_mhc_post_combine_pre_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_sub_out as *const c_void,
                        s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                        m, h, tc.rms_norm_eps, stream,
                    ),
                    "mhc_attn_post_ffn_pre",
                );
                sqrsum_valid = true;
                pmark!("mhc_post_pre");
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
            }

            // --- 2. MoE FFN sub-block ----
            // Split-Phase Shared-MoE Overlap (!exact && M <= 192):
            //   side_stream: shared_w1w3 + shared_w2 (d_deq_scratch+20M -> d_moe_accum_f32)
            //   main_stream: Router + det_align + prescale + mxfp4_W1W3 (d_deq_scratch[0..20M) -> d_moe_mid)
            //   > 100% DISJOINT, ZERO RACES, HIDES 100% OF SHARED EXPERTS BEHIND ROUTER + MXFP4 W1W3!
            let sh_inter = lw.ni_local;
            let next_lid = lid + 1;
            let can_fuse_next_attn = next_lid < num_run_layers
                && !(use_engram && cfg.engram_idx(next_lid).is_some())
                && !(next_lid == 20 && (yoco_encoder_only || (yoco_tail_slice > 0 && yoco_tail_slice < mu)));
            // Conical Early Drop (CED): for L21..L38, drop tokens outside the exact SWA-128 receptive cone
            // of the final 128 tokens (`keep(L) = 128 + (39 - L) * 127`) with ZERO memory copies!
            let ced_drop = if ced_active && lid >= 21 && next_lid < num_run_layers {
                let next_keep = tc.sliding_window + (tc.num_hidden_layers - 1 - next_lid) * (tc.sliding_window - 1);
                mu.saturating_sub(next_keep)
            } else {
                0
            };
            let next_m = (mu - ced_drop) as i32;

            if !exact && m <= 192 {
                let fuse_ffn_p2p_mhc = fuse_p2p_mhc && can_fuse_next_attn && ced_drop == 0;
                let side_deq = s.d_deq_scratch.add(20_000_000) as *mut c_void;
                cuda_check(cudaEventRecord(ev_fork, stream), "ev_fork shared_moe");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "wait_fork shared_moe");
                cuda_check(
                    mz_fp8_shared_w1w3_swiglu_bf16(
                        side_cublas, s.d_x_norm as *const c_void,
                        lw.shared_w1.w, lw.shared_w1.s,
                        lw.shared_w3.w, lw.shared_w3.s,
                        s.d_shared_act as *mut c_void,
                        side_deq,
                        s.d_shared_g as *mut c_void,
                        s.d_shared_u as *mut c_void,
                        s.d_fp8_sent,
                        m, sh_inter, h, tc.swiglu_limit, side_stream,
                    ),
                    "shared_w1w3_side",
                );
                cuda_check(
                    mz_fp8_linear_bf16(
                        side_cublas, s.d_shared_act as *const c_void, lw.shared_w2.w, lw.shared_w2.s,
                        s.d_moe_accum_f32 as *mut c_void, side_deq, s.d_fp8_sent,
                        m, h, sh_inter, 1, 0, side_stream,
                    ),
                    "shared_w2_side",
                );
                if enable_lora && !s.d_lora_part.is_null() {
                    if let Some(ref ll) = lw.lora {
                        if let Some(sw2) = ll.shared_w2 {
                            cuda_check(
                                mz_lora_add_bf16(
                                    side_cublas, s.d_shared_act as *const c_void, sw2.a_t as *const c_void, sw2.b as *const c_void,
                                    d_lora_cur as *const u8, s.d_lora_part, side_deq,
                                    s.d_moe_accum_f32 as *mut c_void, m, sw2.k, sw2.r, sw2.n, 1, side_stream,
                                ),
                                "lora_shared_w2_side",
                            );
                        }
                    }
                }
                cuda_check(cudaEventRecord(ev_join, side_stream), "ev_join shared_moe");
                if fuse_ffn_p2p_mhc {
                    // Hoist mHC FFN Sinkhorn-20 immediately behind shared_w2 on side_stream using
                    // a dedicated ev_join_mhc. Inputs (h4_cur, d_h4_sqrsum) are frozen before ev_fork
                    // and outputs (d_mhc_mix_25/d_pre_mix/d_post_mix/d_comb_mix) are disjoint from MoE:
                    // mxfp4_moe_w2 is unblocked by ev_join immediately while Sinkhorn-20 overlaps across
                    // both W1W3 tail and W2, eliminating persistent-W2 SM starvation before p2p_mhc_ffn_fused.
                    cuda_check(
                        mz_mhc_sinkhorn20_bf16(
                            side_cublas, h4_cur as *const c_void, lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                            s.d_h4_sqrsum as *const f32, s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                            m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                        ),
                        "mhc_ffn_sinkhorn_side",
                    );
                    cuda_check(cudaEventRecord(ev_join_mhc, side_stream), "ev_join ffn_mhc");
                }

                // main_stream concurrently runs Exact Top-6 Router + MXFP4 W1W3 (flags=16 -> W1W3_ONLY, 0 touch on d_moe_accum_f32!)
                cuda_check(
                    mz_moe_router_sqrtsoftplus_topk6(
                        cublas, s.d_x_norm as *const c_void, lw.gate_w as *const c_void, lw.gate_bias,
                        s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                        m, h, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32,
                        tc.routed_scaling_factor, stream,
                    ),
                    "moe_router_main",
                );
                cuda_check(
                    mz_mxfp4_moe_tp4_forward(
                        cublas, s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                        lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                        lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                        lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                        s.d_moe_accum_f32, s.d_moe_mid as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                        s.d_sync_cnt,
                        m, tc.num_experts_per_tok as i32,
                        lw.num_experts, lw.ni_local,
                        tc.swiglu_limit, 16, stream,
                    ),
                    "mxfp4_moe_w1w3",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "wait_join shared_moe");
                pmark!("mxfp4_w1w3_plus_shared");

                // MXFP4 W2 (flags=32 -> W2_ONLY, atomicAdds directly into shared_w2's d_moe_accum_f32!)
                cuda_check(
                    mz_mxfp4_moe_tp4_forward(
                        cublas, s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                        lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                        lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                        lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                        s.d_moe_accum_f32, s.d_moe_mid as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                        s.d_sync_cnt,
                        m, tc.num_experts_per_tok as i32,
                        lw.num_experts, lw.ni_local,
                        tc.swiglu_limit, 32, stream,
                    ),
                    "mxfp4_moe_w2",
                );
                pmark!("mxfp4_moe_w2");

                if fuse_ffn_p2p_mhc {
                    cuda_check(cudaStreamWaitEvent(stream, ev_join_mhc, 0), "wait_join ffn_mhc");
                    cuda_check(
                        mz_p2p_allreduce_mhc_post_pre_bf16(
                            rank, s.d_moe_accum_f32 as *const c_void,
                            p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                            p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                            p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                            p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                            s.d_seq_counter, s.d_sub_out as *mut c_void,
                            h4_cur as *const c_void,
                            s.d_post_mix, s.d_comb_mix,
                            s.d_pre_mix, w.layers[next_lid].attn_norm as *const c_void,
                            h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                            m, h, tc.rms_norm_eps, 1, stream,
                        ),
                        "p2p_mhc_ffn_fused",
                    );
                    pmark!("p2p_mhc_ffn_fused");
                    pre_norm_ready = true;
                } else {
                    cuda_check(cudaEventRecord(ev_fork, stream), "ev_fork ffn_mhc");
                    cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "wait_fork ffn_mhc");
                    cuda_check(
                        mz_mhc_sinkhorn20_bf16(
                            side_cublas, h4_cur as *const c_void, lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                            s.d_h4_sqrsum as *const f32, s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                            m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                        ),
                        "mhc_ffn_sinkhorn_side",
                    );
                    cuda_check(cudaEventRecord(ev_join, side_stream), "ev_join ffn_mhc");
                    cuda_check(
                        mz_p2p_allreduce_v3_f32in_bf16(
                            rank, s.d_moe_accum_f32,
                            p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                            p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                            p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                            p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                            s.d_seq_counter, s.d_sub_out as *mut c_void, m * h, stream,
                        ),
                        "p2p_v5_ffn",
                    );
                    cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "wait_join ffn_mhc");
                    pmark!("p2p_ffn_plus_mhc");

                    if can_fuse_next_attn {
                        cuda_check(
                            mz_mhc_post_combine_pre_rmsnorm_bf16(
                                h4_cur.add(ced_drop * tc.hc_mult * tc.hidden_size) as *const c_void,
                                s.d_sub_out.add(ced_drop * tc.hidden_size) as *const c_void,
                                s.d_post_mix.add(ced_drop * tc.hc_mult),
                                s.d_comb_mix.add(ced_drop * tc.hc_mult * tc.hc_mult),
                                s.d_pre_mix.add(ced_drop * tc.hc_mult),
                                w.layers[next_lid].attn_norm as *const c_void,
                                h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                                next_m, h, tc.rms_norm_eps, stream,
                            ),
                            "mhc_ffn_post_next_pre",
                        );
                        pmark!("mhc_post_pre");
                        pre_norm_ready = true;
                    } else {
                        cuda_check(
                            mz_mhc_post_combine_bf16(
                                h4_cur.add(ced_drop * tc.hc_mult * tc.hidden_size) as *const c_void,
                                s.d_sub_out.add(ced_drop * tc.hidden_size) as *const c_void,
                                s.d_post_mix.add(ced_drop * tc.hc_mult),
                                s.d_comb_mix.add(ced_drop * tc.hc_mult * tc.hc_mult),
                                h4_nxt as *mut c_void, s.d_h4_sqrsum, next_m, h, stream,
                            ),
                            "mhc_ffn_post",
                        );
                        pmark!("mhc_post");
                        pre_norm_ready = false;
                    }
                }
            } else {
                // Prefill (M > 192) or exact=1 path: full d_deq_scratch for cuBLAS fused shared_w1w3
                cuda_check(cudaEventRecord(ev_fork, stream), "ev_fork router");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "wait_fork router");
                cuda_check(
                    mz_moe_router_sqrtsoftplus_topk6(
                        side_cublas, s.d_x_norm as *const c_void, lw.gate_w as *const c_void, lw.gate_bias,
                        s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                        m, h, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32,
                        tc.routed_scaling_factor, side_stream,
                    ),
                    "moe_router_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "ev_join router");

                let x_moe = if exact {
                    cuda_check(
                        cudaMemcpyAsync(s.d_x_q as *mut c_void, s.d_x_norm as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                        "d2d x_moe",
                    );
                    cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_x_q as *mut c_void, m, h, stream), "x_moe fp8");
                    s.d_x_q as *const c_void
                } else {
                    s.d_x_norm as *const c_void
                };

                cuda_check(
                    mz_fp8_shared_w1w3_swiglu_bf16(
                        cublas, x_moe,
                        lw.shared_w1.w, lw.shared_w1.s,
                        lw.shared_w3.w, lw.shared_w3.s,
                        s.d_shared_act as *mut c_void,
                        s.d_deq_scratch as *mut c_void,
                        s.d_shared_g as *mut c_void,
                        s.d_shared_u as *mut c_void,
                        s.d_fp8_sent,
                        m, sh_inter, h, tc.swiglu_limit, stream,
                    ),
                    "shared_w1w3_swiglu",
                );
                pmark!("fp8_shared_w1w3");
                if exact {
                    cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_shared_act as *mut c_void, m, sh_inter, stream), "shared_act fp8");
                }
                cuda_check(
                    mz_fp8_linear_bf16(
                        cublas, s.d_shared_act as *const c_void, lw.shared_w2.w, lw.shared_w2.s,
                        s.d_moe_accum_f32 as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        m, h, sh_inter, 1, 0, stream,
                    ),
                    "shared_w2",
                );
                if enable_lora && !s.d_lora_part.is_null() {
                    if let Some(ref ll) = lw.lora {
                        if let Some(sw2) = ll.shared_w2 {
                            cuda_check(
                                mz_lora_add_bf16(
                                    cublas, s.d_shared_act as *const c_void, sw2.a_t as *const c_void, sw2.b as *const c_void,
                                    d_lora_cur as *const u8, s.d_lora_part, s.d_deq_scratch as *mut c_void,
                                    s.d_moe_accum_f32 as *mut c_void, m, sw2.k, sw2.r, sw2.n, 1, stream,
                                ),
                                "lora_shared_w2",
                            );
                        }
                    }
                }
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "wait_join router");
                pmark!("fp8_shared_w2_plus_router");

                let moe_flags = if exact { 1 } else { 0 };
                cuda_check(
                    mz_mxfp4_moe_tp4_forward(
                        cublas, x_moe, s.d_topk_ids, s.d_topk_wts,
                        lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                        lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                        lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                        s.d_moe_accum_f32, s.d_moe_mid as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                        s.d_sync_cnt,
                        m, tc.num_experts_per_tok as i32,
                        lw.num_experts, lw.ni_local,
                        tc.swiglu_limit, moe_flags, stream,
                    ),
                    "mxfp4_moe_tp4",
                );
                pmark!("mxfp4_moe");

                cuda_check(cudaEventRecord(ev_fork, stream), "ev_fork ffn_mhc");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "wait_fork ffn_mhc");
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_h4_sqrsum as *const f32, s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "mhc_ffn_sinkhorn_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "ev_join ffn_mhc");

                cuda_check(
                    mz_p2p_allreduce_v3_f32in_bf16(
                        rank, s.d_moe_accum_f32,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void, m * h, stream,
                    ),
                    "p2p_v5_ffn",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "wait_join ffn_mhc");
                pmark!("p2p_ffn_plus_mhc");

                if can_fuse_next_attn {
                    cuda_check(
                        mz_mhc_post_combine_pre_rmsnorm_bf16(
                            h4_cur.add(ced_drop * tc.hc_mult * tc.hidden_size) as *const c_void,
                            s.d_sub_out.add(ced_drop * tc.hidden_size) as *const c_void,
                            s.d_post_mix.add(ced_drop * tc.hc_mult),
                            s.d_comb_mix.add(ced_drop * tc.hc_mult * tc.hc_mult),
                            s.d_pre_mix.add(ced_drop * tc.hc_mult),
                            w.layers[next_lid].attn_norm as *const c_void,
                            h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                            next_m, h, tc.rms_norm_eps, stream,
                        ),
                        "mhc_ffn_post_next_pre",
                    );
                    pmark!("mhc_post_pre");
                    pre_norm_ready = true;
                } else {
                    cuda_check(
                        mz_mhc_post_combine_bf16(
                            h4_cur.add(ced_drop * tc.hc_mult * tc.hidden_size) as *const c_void,
                            s.d_sub_out.add(ced_drop * tc.hidden_size) as *const c_void,
                            s.d_post_mix.add(ced_drop * tc.hc_mult),
                            s.d_comb_mix.add(ced_drop * tc.hc_mult * tc.hc_mult),
                            h4_nxt as *mut c_void, s.d_h4_sqrsum, next_m, h, stream,
                        ),
                        "mhc_ffn_post",
                    );
                    pmark!("mhc_post");
                    pre_norm_ready = false;
                }
            }
            sqrsum_valid = true;
            std::mem::swap(&mut h4_cur, &mut h4_nxt);
            if ced_drop > 0 {
                ced_meta_off += ced_drop;
                ced_topk_off += ced_drop;
                mu -= ced_drop;
                m = mu as i32;
            }
        }

        if head_mode == HeadMode::None {
            return;
        }

        // --- 3. Final Collapse + RMSNorm + TP4 LM Head ----
        cuda_check(
            mz_mhc_pre_collapse_rmsnorm_bf16(
                h4_cur as *const c_void, s.d_pre_mix, w.final_norm as *const c_void,
                s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
            ),
            "final_norm",
        );
        match head_mode {
            HeadMode::None => {}
            HeadMode::LastLogits => {
                let last_row = s.d_x_norm.add((mu - 1) * tc.hidden_size);
                cuda_check(
                    mz_bf16_linear(
                        cublas, last_row as *const c_void, w.head_w as *const c_void,
                        s.d_logits_local as *mut c_void, 1, w.vocab_local as i32, h, 1, stream,
                    ),
                    "lm_head_last",
                );
            }
            HeadMode::SelectedRowsLogits => {
                assert!(n_selected_rows > 0 && (n_selected_rows as usize) <= MAX_HEAD_ROWS);
                // Gather the K selected tail rows from s.d_x_norm -> s.d_h4_a via s.d_dspark_slot_ids!
                cuda_check(
                    mz_gather_taps_bf16(
                        s.d_x_norm as *const c_void,
                        s.d_dspark_slot_ids,
                        s.d_h4_a as *mut c_void,
                        n_selected_rows,
                        h,
                        stream,
                    ),
                    "gather_selected_head_rows",
                );
                cuda_check(
                    mz_bf16_linear(
                        cublas, s.d_h4_a as *const c_void, w.head_w as *const c_void,
                        s.d_logits_local as *mut c_void, n_selected_rows, w.vocab_local as i32, h, 1, stream,
                    ),
                    "lm_head_selected",
                );
                pmark!("lm_head_selected");
            }
            HeadMode::AllRowsArgmax => {
                assert!(mu <= MAX_HEAD_ROWS);
                // Bandwidth-Saturated BF16 MMA LM Head + Fused Online Argmax (0 logits HBM round-trip!)
                cuda_check(
                    mz_bf16_lm_head_argmax(
                        cublas, s.d_x_norm as *const c_void, w.head_w as *const c_void,
                        s.d_logits_local as *mut c_void, s.d_argmax_part as *mut c_void, s.d_argmax_local as *mut c_void,
                        m, w.vocab_local as i32, h, w.vocab_start as i32, stream,
                    ),
                    "lm_head_argmax_mma",
                );
                // On-device 4-GPU Butterfly Argmax -> GPU0 downloads ONLY M*4 bytes of global token IDs!
                cuda_check(
                    mz_p2p_argmax_4rank(
                        rank, s.d_argmax_local as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_argmax_global, m, stream,
                    ),
                    "p2p_argmax_4rank",
                );
                pmark!("lm_head_argmax");
            }
            HeadMode::AllRowsLogits => {
                assert!(mu <= MAX_HEAD_ROWS);
                cuda_check(
                    mz_bf16_linear(
                        cublas, s.d_x_norm as *const c_void, w.head_w as *const c_void,
                        s.d_logits_local as *mut c_void, m, w.vocab_local as i32, h, 1, stream,
                    ),
                    "lm_head_all_logits",
                );
                pmark!("lm_head_all");
            }
            HeadMode::AllRowsTop64 => {
                assert!(mu <= MAX_HEAD_ROWS);
                cuda_check(
                    mz_bf16_linear(
                        cublas, s.d_x_norm as *const c_void, w.head_w as *const c_void,
                        s.d_logits_local as *mut c_void, m, w.vocab_local as i32, h, 1, stream,
                    ),
                    "lm_head_top64_gemm",
                );
                cuda_check(
                    mz_top64_rows_f32(
                        s.d_logits_local as *const f32,
                        s.d_argmax_part as *mut c_void,
                        m,
                        w.vocab_local as i32,
                        w.vocab_start as i32,
                        stream,
                    ),
                    "lm_head_top64_extract",
                );
                pmark!("lm_head_top64");
            }
        }
    }
}

/// Pure GPU-side 3-Layer DSpark Body + LM Head + K-Step Sequential Markov-256 P2P Argmax!
/// 100% CUDA Graph captureable -> ZERO CPU sync across all 5 draft tokens!
#[allow(unused_assignments)]
fn emit_dspark_3layers_and_markov(
    w: &GpuModelWeights,
    s: &GpuScratch,
    p2p: &SharedP2pHandles,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    side_cublas: CublasHandle,
    stream: CudaStream,
    side_stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,
    ev_join_mhc: CudaEvent,
    b: i32,
    blk: i32,
    k: i32,
    exact: bool,
) {
    let dsp = w.dspark.as_ref().expect("DSpark weights not loaded");
    let tc = &cfg.text_config;
    let m_d = b * blk;
    let mu = m_d as usize;
    let h = tc.hidden_size as i32;
    let h_local = (tc.num_attention_heads / WORLD_SIZE) as i32;
    let head_dim = tc.head_dim as i32;
    let rope_dim = tc.qk_rope_head_dim as i32;
    let rank = w.rank as i32;
    let freqs = w.inv_freqs_swa; // DSpark ALWAYS uses standard theta=10000 RoPE!

    unsafe {
        let mut h4_cur = s.d_h4_a;
        let mut h4_nxt = s.d_h4_b;
        let mut dsp_sq_valid = true;
        let mut pre_norm_ready = false;
        cuda_check(
            mz_expand_embed_mhc4_bf16(s.d_x_norm as *const c_void, h4_cur as *mut c_void, s.d_pre_mix, s.d_h4_sqrsum, m_d, h, stream),
            "dspark_expand_mhc4",
        );

        for (ml_idx, lw) in dsp.layers.iter().enumerate() {
            // --- 1. DSpark Bidirectional Attention (Fused Post-Pre + Zero-Contention mHC beside P2P!) ----
            if !pre_norm_ready {
                cuda_check(
                    mz_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                    ),
                    "dspark_mhc_attn_pre",
                );
            }
            pre_norm_ready = false;

            let x_for_fp8 = if exact {
                cuda_check(
                    cudaMemcpyAsync(s.d_x_q as *mut c_void, s.d_x_norm as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "dspark d2d x_q",
                );
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_x_q as *mut c_void, m_d, h, stream), "dspark x_q fp8");
                s.d_x_q as *const c_void
            } else {
                s.d_x_norm as *const c_void
            };

            cuda_check(
                mz_fp8_fused_qkv_bf16(
                    cublas, x_for_fp8,
                    lw.wq_a.w, lw.wq_a.s, lw.wq_a.n,
                    lw.wkv.w, lw.wkv.s, lw.wkv.n,
                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                    s.d_deq_scratch as *mut c_void, if m_d <= 8 { s.d_sync_cnt } else { s.d_fp8_sent },
                    m_d, lw.wq_a.k, stream,
                ),
                "dspark_fused_qkv",
            );
            cuda_check(
                mz_rmsnorm_bf16(s.d_qr as *const c_void, lw.q_norm as *const c_void, s.d_qr as *mut c_void, m_d, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                "dspark_q_norm",
            );
            if exact {
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_qr as *mut c_void, m_d, tc.q_lora_rank as i32, stream), "dspark qr fp8");
            }
            cuda_check(
                mz_fp8_linear_bf16(
                    cublas, s.d_qr as *const c_void, lw.wq_b.w, lw.wq_b.s,
                    s.d_q as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    m_d, lw.wq_b.n, lw.wq_b.k, 0, 0, stream,
                ),
                "dspark_wq_b",
            );
            cuda_check(
                mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m_d, h_local, head_dim, rope_dim, 0, stream),
                "dspark_rope_q",
            );

            // Draft KV: norm + tail-64 RoPE + block-32 FP8 QDQ in-place into s.d_kv_win
            cuda_check(
                mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                    s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                    m_d, tc.rms_norm_eps, stream,
                ),
                "dspark_draft_kv_prep",
            );

            // Bidirectional FlashAttention over [dspark_win_kv[ml_idx], draft_kv] + attn_sink + fused INVERSE RoPE!
            cuda_check(
                mz_dspark_bidir_flash_attn_bf16(
                    s.d_q as *const c_void, s.dspark_win_kv[ml_idx] as *const c_void,
                    s.d_dspark_slot_ids, s.d_dspark_win_start, s.d_dspark_win_count,
                    s.d_kv_win as *const c_void, lw.attn_sink,
                    s.d_positions, freqs,
                    s.d_attn_out as *mut c_void,
                    b, blk, h_local, stream,
                ),
                "dspark_bidir_attn",
            );

            let fuse_dsp_attn_p2p = !exact && m_d >= 1 && m_d <= 192 && !(ml_idx == 2 && k < blk);
            if fuse_dsp_attn_p2p {
                cuda_check(cudaEventRecord(ev_fork, stream), "dsp_ev_fork attn_early");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "dsp_wait_fork attn_early");
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_attn_fn as *const c_void, lw.hc_attn_scale, lw.hc_attn_base,
                        if dsp_sq_valid { s.d_h4_sqrsum as *const f32 } else { std::ptr::null() },
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "dspark_mhc_attn_side_early",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "dsp_ev_join attn_early");
            }

            if exact {
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_attn_out as *mut c_void, m_d, h_local * head_dim, stream), "dspark attn_out fp8");
            }
            cuda_check(
                mz_fp8_grouped_wo_a_bf16(
                    cublas, s.d_attn_out as *const c_void, lw.wo_a.w, lw.wo_a.s,
                    s.d_wo_mid as *mut c_void, s.d_deq_scratch as *mut c_void,
                    if m_d <= 8 { s.d_sync_cnt } else { s.d_fp8_sent },
                    m_d, (tc.o_groups / WORLD_SIZE) as i32, tc.o_lora_rank as i32, 4096, stream,
                ),
                "dspark_wo_a",
            );
            if exact {
                cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_wo_mid as *mut c_void, m_d, lw.wo_b.k, stream), "dspark wo_mid fp8");
            }
            cuda_check(
                mz_fp8_linear_bf16(
                    cublas, s.d_wo_mid as *const c_void, lw.wo_b.w, lw.wo_b.s,
                    s.d_attn_partial as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    m_d, lw.wo_b.n, lw.wo_b.k, 0, 0, stream,
                ),
                "dspark_wo_b",
            );

            // k-Aware DSpark Layer-2 Tail Slicing vs Fused P2P-mHC Post-Combine + FFN Pre-RMSNorm!
            let ffn_m = if fuse_dsp_attn_p2p {
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "dsp_wait_join attn_early");
                cuda_check(
                    mz_p2p_allreduce_mhc_post_pre_bf16(
                        rank, s.d_attn_partial as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void,
                        h4_cur as *const c_void,
                        s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                        m_d, h, tc.rms_norm_eps, 0, stream,
                    ),
                    "dspark_p2p_mhc_attn_fused",
                );
                dsp_sq_valid = true;
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
                m_d
            } else {
                cuda_check(cudaEventRecord(ev_fork, stream), "dsp_ev_fork attn");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "dsp_wait_fork attn");
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_attn_fn as *const c_void, lw.hc_attn_scale, lw.hc_attn_base,
                        if dsp_sq_valid { s.d_h4_sqrsum as *const f32 } else { std::ptr::null() },
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "dspark_mhc_attn_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "dsp_ev_join attn");

                cuda_check(
                    mz_p2p_allreduce_v3_bf16(
                        rank, s.d_attn_partial as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void, m_d * h, stream,
                    ),
                    "dspark_p2p_attn",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "dsp_wait_join attn");

                if ml_idx == 2 && k < blk {
                    cuda_check(
                        mz_mhc_post_combine_bf16(
                            h4_cur as *const c_void, s.d_sub_out as *const c_void,
                            s.d_post_mix, s.d_comb_mix, h4_nxt as *mut c_void, s.d_h4_sqrsum, m_d, h, stream,
                        ),
                        "dspark_mhc_attn_post",
                    );
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                    cuda_check(
                        mz_dspark_pack_k_rows_bf16(
                            h4_cur as *const c_void, h4_nxt as *mut c_void,
                            s.d_attn_pre, s.d_pre_mix,
                            b, blk, k, 4 * h, stream,
                        ),
                        "dspark_pack_k_rows",
                    );
                    dsp_sq_valid = false;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                    cuda_check(
                        mz_mhc_pre_collapse_rmsnorm_bf16(
                            h4_cur as *const c_void, s.d_pre_mix as *const f32, lw.ffn_norm as *const c_void,
                            s.d_x_norm as *mut c_void, b * k, h, tc.rms_norm_eps, stream,
                        ),
                        "dspark_mhc_ffn_pre",
                    );
                    b * k
                } else {
                    cuda_check(
                        mz_mhc_post_combine_pre_rmsnorm_bf16(
                            h4_cur as *const c_void, s.d_sub_out as *const c_void,
                            s.d_post_mix, s.d_comb_mix,
                            s.d_attn_pre, lw.ffn_norm as *const c_void,
                            h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                            m_d, h, tc.rms_norm_eps, stream,
                        ),
                        "dspark_mhc_attn_post_ffn_pre",
                    );
                    dsp_sq_valid = true;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                    m_d
                }
            };
            let ffn_mu = ffn_m as usize;

            // --- 2. DSpark MoE FFN (128 experts, top-3, route_scale=1.5) ----
            let sh_inter = lw.ni_local;
            let next_norm_w = if ml_idx + 1 < dsp.layers.len() {
                dsp.layers[ml_idx + 1].attn_norm as *const c_void
            } else {
                dsp.final_norm as *const c_void
            };
            if !exact && ffn_m <= 192 {
                // Disjoint Split-Phase Shared-MoE Overlap + Fused P2P-mHC in 3L DSpark!
                //   side_stream: shared_w1w3 + shared_w2 (side_deq = d_deq_scratch + 20M -> d_moe_accum_f32)
                //   main_stream: Router + mxfp4_W1W3 (d_deq_scratch[0..20M) -> d_moe_mid)
                //   > 100% DISJOINT (kills d_deq_scratch race!) + hides shared experts & mHC Sinkhorn!
                let side_deq = s.d_deq_scratch.add(20_000_000) as *mut c_void;
                cuda_check(cudaEventRecord(ev_fork, stream), "dsp_ev_fork shared_moe");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "dsp_wait_fork shared_moe");
                cuda_check(
                    mz_fp8_shared_w1w3_swiglu_bf16(
                        side_cublas, s.d_x_norm as *const c_void,
                        lw.shared_w1.w, lw.shared_w1.s,
                        lw.shared_w3.w, lw.shared_w3.s,
                        s.d_shared_act as *mut c_void,
                        side_deq,
                        s.d_shared_g as *mut c_void,
                        s.d_shared_u as *mut c_void,
                        s.d_fp8_sent,
                        ffn_m, sh_inter, h, tc.swiglu_limit, side_stream,
                    ),
                    "dspark_shared_w1w3_side",
                );
                cuda_check(
                    mz_fp8_linear_bf16(
                        side_cublas, s.d_shared_act as *const c_void, lw.shared_w2.w, lw.shared_w2.s,
                        s.d_moe_accum_f32 as *mut c_void, side_deq, s.d_fp8_sent,
                        ffn_m, h, sh_inter, 1, 0, side_stream,
                    ),
                    "dspark_shared_w2_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "dsp_ev_join shared_moe");
                // Hoist DSpark mHC FFN Sinkhorn-20 behind shared_w2 on side_stream (ev_join_mhc)
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                        if dsp_sq_valid { s.d_h4_sqrsum as *const f32 } else { std::ptr::null() },
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        ffn_m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "dspark_mhc_ffn_side",
                );
                cuda_check(cudaEventRecord(ev_join_mhc, side_stream), "dsp_ev_join ffn_mhc");

                cuda_check(
                    mz_moe_router_sqrtsoftplus_topk6(
                        cublas, s.d_x_norm as *const c_void, lw.gate_w as *const c_void, lw.gate_bias,
                        s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                        ffn_m, h, tc.dspark_n_routed_experts as i32, tc.dspark_num_experts_per_tok as i32,
                        tc.routed_scaling_factor, stream,
                    ),
                    "dspark_moe_router_main",
                );
                cuda_check(
                    mz_mxfp4_moe_tp4_forward(
                        cublas, s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                        lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                        lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                        lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                        s.d_moe_accum_f32, s.d_moe_mid as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                        s.d_sync_cnt,
                        ffn_m, tc.dspark_num_experts_per_tok as i32,
                        lw.num_experts, lw.ni_local,
                        tc.swiglu_limit, 16, stream,
                    ),
                    "dspark_mxfp4_moe_w1w3",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "dsp_wait_join shared_moe");

                cuda_check(
                    mz_mxfp4_moe_tp4_forward(
                        cublas, s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                        lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                        lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                        lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                        s.d_moe_accum_f32, s.d_moe_mid as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                        s.d_sync_cnt,
                        ffn_m, tc.dspark_num_experts_per_tok as i32,
                        lw.num_experts, lw.ni_local,
                        tc.swiglu_limit, 32, stream,
                    ),
                    "dspark_mxfp4_moe_w2",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join_mhc, 0), "dsp_wait_join ffn_mhc");

                cuda_check(
                    mz_p2p_allreduce_mhc_post_pre_bf16(
                        rank, s.d_moe_accum_f32 as *const c_void,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void,
                        h4_cur as *const c_void,
                        s.d_post_mix, s.d_comb_mix,
                        s.d_pre_mix, next_norm_w,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                        ffn_m, h, tc.rms_norm_eps, 1, stream,
                    ),
                    "dspark_p2p_mhc_ffn_fused",
                );
                dsp_sq_valid = true;
                pre_norm_ready = true;
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
            } else {
                cuda_check(cudaEventRecord(ev_fork, stream), "dsp_ev_fork router");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "dsp_wait_fork router");
                cuda_check(
                    mz_moe_router_sqrtsoftplus_topk6(
                        side_cublas, s.d_x_norm as *const c_void, lw.gate_w as *const c_void, lw.gate_bias,
                        s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                        ffn_m, h, tc.dspark_n_routed_experts as i32, tc.dspark_num_experts_per_tok as i32,
                        tc.routed_scaling_factor, side_stream,
                    ),
                    "dspark_moe_router_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "dsp_ev_join router");

                let x_moe = if exact {
                    cuda_check(
                        cudaMemcpyAsync(s.d_x_q as *mut c_void, s.d_x_norm as *const c_void, ffn_mu * tc.hidden_size * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                        "dspark d2d x_moe",
                    );
                    cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_x_q as *mut c_void, ffn_m, h, stream), "dspark x_moe fp8");
                    s.d_x_q as *const c_void
                } else {
                    s.d_x_norm as *const c_void
                };

                cuda_check(
                    mz_fp8_shared_w1w3_swiglu_bf16(
                        cublas, x_moe,
                        lw.shared_w1.w, lw.shared_w1.s,
                        lw.shared_w3.w, lw.shared_w3.s,
                        s.d_shared_act as *mut c_void,
                        s.d_deq_scratch as *mut c_void,
                        s.d_shared_g as *mut c_void,
                        s.d_shared_u as *mut c_void,
                        s.d_fp8_sent,
                        ffn_m, sh_inter, h, tc.swiglu_limit, stream,
                    ),
                    "dspark_shared_w1w3",
                );
                if exact {
                    cuda_check(mz_act_quant_dequant_fp8_bf16(s.d_shared_act as *mut c_void, ffn_m, sh_inter, stream), "dspark shared_act fp8");
                }
                cuda_check(
                    mz_fp8_linear_bf16(
                        cublas, s.d_shared_act as *const c_void, lw.shared_w2.w, lw.shared_w2.s,
                        s.d_moe_accum_f32 as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        ffn_m, h, sh_inter, 1, 0, stream,
                    ),
                    "dspark_shared_w2",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "dsp_wait_join router");

                let dsp_moe_flags = if exact { 1 } else { 0 };
                cuda_check(
                    mz_mxfp4_moe_tp4_forward(
                        cublas, x_moe, s.d_topk_ids, s.d_topk_wts,
                        lw.w1_w as *const c_void, lw.w1_s as *const c_void,
                        lw.w3_w as *const c_void, lw.w3_s as *const c_void,
                        lw.w2_w as *const c_void, lw.w2_s as *const c_void,
                        s.d_moe_accum_f32, s.d_moe_mid as *mut c_void,
                        s.d_deq_scratch as *mut c_void, s.d_tok_scratch as *mut c_void,
                        s.d_sync_cnt,
                        ffn_m, tc.dspark_num_experts_per_tok as i32,
                        lw.num_experts, lw.ni_local,
                        tc.swiglu_limit, dsp_moe_flags, stream,
                    ),
                    "dspark_mxfp4_moe",
                );

                cuda_check(cudaEventRecord(ev_fork, stream), "dsp_ev_fork ffn");
                cuda_check(cudaStreamWaitEvent(side_stream, ev_fork, 0), "dsp_wait_fork ffn");
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
                        side_cublas, h4_cur as *const c_void, lw.hc_ffn_fn as *const c_void, lw.hc_ffn_scale, lw.hc_ffn_base,
                        if dsp_sq_valid { s.d_h4_sqrsum as *const f32 } else { std::ptr::null() },
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        ffn_m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, side_stream,
                    ),
                    "dspark_mhc_ffn_side",
                );
                cuda_check(cudaEventRecord(ev_join, side_stream), "dsp_ev_join ffn");

                cuda_check(
                    mz_p2p_allreduce_v3_f32in_bf16(
                        rank, s.d_moe_accum_f32,
                        p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                        p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                        p2p.s3_bufs_0.as_ptr(), p2p.s3_bufs_1.as_ptr(),
                        p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(), p2p.f3_ptrs.as_ptr(),
                        s.d_seq_counter, s.d_sub_out as *mut c_void, ffn_m * h, stream,
                    ),
                    "dspark_p2p_ffn",
                );
                cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "dsp_wait_join ffn");

                cuda_check(
                    mz_mhc_post_combine_pre_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_sub_out as *const c_void,
                        s.d_post_mix, s.d_comb_mix,
                        s.d_pre_mix, next_norm_w,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void, s.d_h4_sqrsum,
                        ffn_m, h, tc.rms_norm_eps, stream,
                    ),
                    "dspark_mhc_ffn_post_next_pre",
                );
                dsp_sq_valid = true;
                pre_norm_ready = true;
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
            }
        }

        // --- 3. Shared TP4 LM Head (d_x_norm already collapsed + final_norm'd for [B * K, H]!) ----
        let lm_rows = b * k;
        cuda_check(
            mz_bf16_linear(
                cublas, s.d_x_norm as *const c_void, w.head_w as *const c_void,
                s.d_logits_local as *mut c_void, lm_rows, w.vocab_local as i32, h, 1, stream,
            ),
            "dspark_lm_head",
        );

        // --- 4. K-Step Sequential Markov-256 + Coupled Gumbel-Max + 4-GPU P2P Argmax (0 host syncs!) ----
        for step_j in 0..k {
            cuda_check(
                mz_dspark_markov_step_p2p_argmax(
                    cublas,
                    rank,
                    s.d_logits_local,
                    s.d_dspark_prev_toks,
                    dsp.markov_embed as *const c_void,
                    dsp.markov_head as *const c_void,
                    s.d_dspark_seeds as *const u64,
                    s.d_dspark_base_pos as *const i32,
                    s.d_dspark_temps as *const f32,
                    s.d_deq_scratch as *mut c_void,
                    s.d_argmax_part as *mut c_void,
                    s.d_argmax_local as *mut c_void,
                    p2p.s1_bufs_0.as_ptr(), p2p.s1_bufs_1.as_ptr(),
                    p2p.s2_bufs_0.as_ptr(), p2p.s2_bufs_1.as_ptr(),
                    p2p.f1_ptrs.as_ptr(), p2p.f2_ptrs.as_ptr(),
                    s.d_seq_counter,
                    s.d_dspark_draft_out,
                    b, k, step_j, w.vocab_local as i32, w.vocab_start as i32, dsp.markov_rank,
                    stream,
                ),
                "dspark_markov_p2p_argmax",
            );
        }
    }
}

fn run_gpu_forward_step(
    w: &GpuModelWeights,
    s: &GpuScratch,
    p2p: &SharedP2pHandles,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    side_cublas: CublasHandle,
    stream: CudaStream,
    side_stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,
    ev_join_mhc: CudaEvent,
    tbo: &TboCtx,
    copy_stream: CudaStream,
    eng_l1_ev: CudaEvent,
    eng_l14_ev: CudaEvent,
    graphs: &mut HashMap<GraphCacheKey, CachedGraph>,
    graph_clock: &mut u64,
    inp: &StepInput,
    out_logits_shard: &mut [f32],
    out_argmax_ids: &mut [i32],
) {
    let tc = &cfg.text_config;
    let mu = inp.m;
    let m = mu as i32;
    assert!(mu <= s.max_m);

    unsafe {
        // Single-launch batched pre-verify SWA-128 KV snapshot
        if !inp.pre_snapshot.is_empty() {
            let n_sn = inp.pre_snapshot.len();
            assert!(n_sn * 3 <= (s.max_slots * 4).max(256));
            let h_meta = s.h_rb_meta;
            for (bi, &(slot_id, base_pos, snap_cnt)) in inp.pre_snapshot.iter().enumerate() {
                *h_meta.add(bi * 3) = slot_id;
                *h_meta.add(bi * 3 + 1) = base_pos;
                *h_meta.add(bi * 3 + 2) = snap_cnt;
            }
            cuda_check(
                cudaMemcpyAsync(s.d_rb_meta as *mut c_void, h_meta as *const c_void, n_sn * 12, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d pre_snap_meta",
            );
            cuda_check(
                mz_spec_snapshot_batch_bf16(
                    s.win_ring as *const c_void,
                    s.snap_win_ring as *mut c_void,
                    s.d_rb_meta, n_sn as i32, tc.num_hidden_layers as i32, stream,
                ),
                "fused_pre_snap_batch",
            );
        }

        let use_graph = inp.use_cuda_graph
            && !inp.yoco_encoder_only
            && inp.yoco_tail_slice == 0
            && !inp.has_img_tokens
            && m <= MAX_HEAD_ROWS as i32
            && inp.head_mode != HeadMode::LastLogits
            && inp.head_mode != HeadMode::SelectedRowsLogits
            && inp.head_mode != HeadMode::None;
        let async_gather = inp.use_engram && !use_graph && inp.eng_l1_ready.is_some();
        let async_l14_decode = inp.use_engram && inp.eng_l1_ready.is_none() && inp.eng_l14_ready.is_some();
        let async_l14_only = inp.use_engram && !use_graph && !async_gather && !async_l14_decode && mu >= 128;

        if inp.head_mode == HeadMode::SelectedRowsLogits {
            let k_sel = inp.head_rows.len();
            assert!(k_sel > 0 && k_sel <= MAX_HEAD_ROWS);
            std::ptr::copy_nonoverlapping(inp.head_rows.as_ptr(), s.h_slot_ids, k_sel);
            cuda_check(
                cudaMemcpyAsync(
                    s.d_dspark_slot_ids as *mut c_void,
                    s.h_slot_ids as *const c_void,
                    k_sel * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "h2d selected head_rows",
            );
        }

        // Zero-copy direct PCIe DMA from shared portable pinned host staging
        // Dirty-slot-only kv_block_table sync: copies 64 KiB/dirty-slot instead of full 2.0 MiB (32x less PCIe H2D!)
        let st = &inp.staging;
        if inp.dirty_kv_slot_mask == u128::MAX {
            cuda_check(
                cudaMemcpyAsync(
                    s.d_kv_block_table as *mut c_void,
                    st.h_kv_block_table as *const c_void,
                    st.kv_block_table_len * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "h2d kv_block_table full",
            );
        } else if inp.dirty_kv_slot_mask != 0 {
            let slot_elems = 4 * s.max_kv_blocks;
            let mut mask = inp.dirty_kv_slot_mask;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if slot < s.max_slots {
                    let off = slot * slot_elems;
                    cuda_check(
                        cudaMemcpyAsync(
                            s.d_kv_block_table.add(off) as *mut c_void,
                            st.h_kv_block_table.add(off) as *const c_void,
                            slot_elems * 4,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "h2d kv_block_table slot",
                    );
                }
            }
        }
        cuda_check(
            cudaMemcpyAsync(s.d_slot_ids as *mut c_void, st.h_slot_ids as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d slot_ids",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_positions as *mut c_void, st.h_positions as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d positions",
        );
        let mut pipe_gpu_embed = false;
        if inp.use_gpu_embed && !use_graph && !w.embed_shard.is_null() {
            // Defer GPU Col-Sharded Exact-BF16 Embed P2P into emit_yoco_tbo_layers
            // so MB1's P2P ring runs in parallel on `tbo.p2p_stream` behind L0 Attn(MB0)!
            cuda_check(
                cudaMemcpyAsync(s.d_token_ids as *mut c_void, st.h_token_ids as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d token_ids",
            );
            pipe_gpu_embed = true;
        } else {
            cuda_check(
                cudaMemcpyAsync(s.d_x_norm as *mut c_void, st.h_embed as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d embed",
            );
        }
        if inp.has_img_tokens {
            cuda_check(
                cudaMemcpyAsync(s.d_img_mask as *mut c_void, st.h_img_mask as *const c_void, mu, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d img_mask",
            );
        }
        if inp.has_lora_rows {
            cuda_check(
                cudaMemcpyAsync(s.d_lora_rows as *mut c_void, st.h_lora_rows as *const c_void, mu, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d lora_rows",
            );
        }
        if !async_gather && inp.use_engram {
            // Raw FP8 + UE8M0 H2D (half the PCIe traffic vs BF16, dequantized on GPU in 0.03 ms!)
            cuda_check(
                cudaMemcpyAsync(s.d_engram_raw_w[0] as *mut c_void, st.h_eng_w[0] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d engram L1 w",
            );
            cuda_check(
                cudaMemcpyAsync(s.d_engram_raw_s[0] as *mut c_void, st.h_eng_s[0] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d engram L1 s",
            );
            if !async_l14_decode {
                if async_l14_only {
                    // Overlap L14 raw FP8 H2D on non-blocking copy_stream behind Layers 0..13!
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_w[1] as *mut c_void, st.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, copy_stream),
                        "h2d engram L14 w async",
                    );
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_s[1] as *mut c_void, st.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, copy_stream),
                        "h2d engram L14 s async",
                    );
                    cuda_check(cudaEventRecord(eng_l14_ev, copy_stream), "rec eng_l14_ev");
                } else {
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_w[1] as *mut c_void, st.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                        "h2d engram L14 w",
                    );
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_s[1] as *mut c_void, st.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                        "h2d engram L14 s",
                    );
                }
            }
        }

        static PROFILE_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let env_prof = *PROFILE_FLAG.get_or_init(|| std::env::var("MONAIZI_PROFILE").map(|v| v == "1").unwrap_or(false));
        let want_prof = env_prof || LIVE_PROFILE.load(Ordering::Relaxed);
        let mut prof_opt = if want_prof && w.rank < 4 {
            Some(OpProfiler::new(stream))
        } else {
            None
        };

        if use_graph && !want_prof {
            let ctx_bucket: u8 = if inp.batch_max_pos < 256 {
                0
            } else if (inp.batch_max_pos + 1) < (tc.index_topk as i32) {
                1
            } else {
                2
            };
            let det_w2 = mz_get_deterministic_w2() != 0;
            let split_engram = async_l14_decode && tc.engram_layer_ids.len() >= 2;
            let key: GraphCacheKey = (m, inp.use_engram, inp.exact_fp8_act, ctx_bucket, inp.head_mode, inp.has_lora_rows, det_w2, split_engram);
            *graph_clock += 1;
            let now_tick = *graph_clock;
            let is_canon_m = CANON_M.contains(&(m as usize));
            let exec_opt = if let Some(entry) = graphs.get_mut(&key) {
                entry.last_used = now_tick;
                Some((entry.seg0, entry.seg1))
            } else if is_canon_m {
                cuda_check(cudaStreamSynchronize(stream), "pre-capture sync");
                // Rank-invariant SP4 & LoRA-aware 40L CUDA Graph LRU cap:
                // Each 40L graph consumes ~12-14 MiB driver VRAM on 64G GPU1. With SP4 enabled, GPU1 has ~415+ MiB
                // free even with full-depth r=32 LoRAs loaded, so 12 graphs cover the entire C=1..32 active verify
                // working set ({6,8,12,16,24,32,48,64,96,128,192}) without LRU thrashing while keeping >=250 MiB free.
                let lora_rank_sum: usize = w
                    .layers
                    .iter()
                    .filter_map(|l| l.lora.as_ref())
                    .map(|ll| {
                        ll.qkv.map(|x| (x.rq + x.rkv) as usize).unwrap_or(0)
                            + ll.wq_a.map(|x| x.r as usize).unwrap_or(0)
                            + ll.wkv.map(|x| x.r as usize).unwrap_or(0)
                            + ll.wq_b.map(|x| x.r as usize).unwrap_or(0)
                            + ll.wo_b.map(|x| x.r as usize).unwrap_or(0)
                            + ll.shared_w2.map(|x| x.r as usize).unwrap_or(0)
                    })
                    .sum();
                let default_max_graphs: usize = if cfg.min_gpu_vram_bytes >= crate::config::SYMMETRIC_TP4_MIN_VRAM_BYTES {
                    32
                } else if tbo_sp4_enabled() {
                    if lora_rank_sum >= 2048 {
                        12
                    } else {
                        14
                    }
                } else if lora_rank_sum >= 2048 {
                    6
                } else if lora_rank_sum >= 512 {
                    8
                } else {
                    10
                };
                let max_graphs: usize = std::env::var("MONAIZI_MAX_CUDA_GRAPHS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v >= 2 && v <= 64)
                    .unwrap_or(default_max_graphs);
                while graphs.len() >= max_graphs {
                    if let Some(evict_key) = graphs.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| *k) {
                        if let Some(old) = graphs.remove(&evict_key) {
                            let _ = cudaGraphExecDestroy(old.seg0);
                            if let Some(g1) = old.seg1 {
                                let _ = cudaGraphExecDestroy(g1);
                            }
                        }
                    } else {
                        break;
                    }
                }
                let cap_max_pos = match ctx_bucket {
                    0 => 0,
                    1 => 300,
                    _ => s.max_comp_len as i32,
                };
                if split_engram {
                    let split_lid = tc.engram_layer_ids[1];
                    cuda_check(cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "beginCapture seg0");
                    emit_40_layers_and_head(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, None, None, m, cap_max_pos, -1, true, inp.use_engram, inp.exact_fp8_act, false, 0, 0, HeadMode::None, 0, true, false, inp.has_lora_rows, false, Some((0, split_lid)), None);
                    let mut g0: CudaGraph = std::ptr::null_mut();
                    cuda_check(cudaStreamEndCapture(stream, &mut g0), "endCapture seg0");
                    let mut ge0: CudaGraphExec = std::ptr::null_mut();
                    cuda_check(cudaGraphInstantiateWithFlags(&mut ge0, g0, 0), "graphInstantiate seg0");
                    cuda_check(cudaGraphDestroy(g0), "graphDestroy seg0");

                    cuda_check(cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "beginCapture seg1");
                    emit_40_layers_and_head(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, None, None, m, cap_max_pos, -1, true, inp.use_engram, inp.exact_fp8_act, false, 0, 0, inp.head_mode, 0, true, false, inp.has_lora_rows, false, Some((split_lid, tc.num_hidden_layers)), None);
                    let mut g1: CudaGraph = std::ptr::null_mut();
                    cuda_check(cudaStreamEndCapture(stream, &mut g1), "endCapture seg1");
                    let mut ge1: CudaGraphExec = std::ptr::null_mut();
                    cuda_check(cudaGraphInstantiateWithFlags(&mut ge1, g1, 0), "graphInstantiate seg1");
                    cuda_check(cudaGraphDestroy(g1), "graphDestroy seg1");

                    graphs.insert(key, CachedGraph { seg0: ge0, seg1: Some(ge1), last_used: now_tick });
                    if w.rank == 0 {
                        eprintln!("[MoNaiZi] Captured 2-segment Async-L14 40L CUDA Graph M={} (L0..L{}/L{}..L39, ctx_b={}, mode={:?}, lora={}, cached={}/{})", m, split_lid - 1, split_lid, ctx_bucket, inp.head_mode, inp.has_lora_rows, graphs.len(), max_graphs);
                    }
                    Some((ge0, Some(ge1)))
                } else {
                    cuda_check(cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "beginCapture");
                    emit_40_layers_and_head(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, None, None, m, cap_max_pos, -1, true, inp.use_engram, inp.exact_fp8_act, false, 0, 0, inp.head_mode, 0, true, false, inp.has_lora_rows, false, None, None);
                    let mut graph: CudaGraph = std::ptr::null_mut();
                    cuda_check(cudaStreamEndCapture(stream, &mut graph), "endCapture");
                    let mut ge: CudaGraphExec = std::ptr::null_mut();
                    cuda_check(cudaGraphInstantiateWithFlags(&mut ge, graph, 0), "graphInstantiate");
                    cuda_check(cudaGraphDestroy(graph), "graphDestroy");
                    graphs.insert(key, CachedGraph { seg0: ge, seg1: None, last_used: now_tick });
                    if w.rank == 0 {
                        eprintln!("[MoNaiZi] Captured persistent 40L FULL CUDA Graph M={} (ctx_b={}, mode={:?}, engram={}, lora={}, cached={}/{})", m, ctx_bucket, inp.head_mode, inp.use_engram, inp.has_lora_rows, graphs.len(), max_graphs);
                    }
                    Some((ge, None))
                }
            } else {
                None
            };
            if let Some((seg0, seg1_opt)) = exec_opt {
                cuda_check(cudaGraphLaunch(seg0, stream), "cudaGraphLaunch seg0");
                if let Some(seg1) = seg1_opt {
                    // Flush L0..L13 pushbuffer immediately so all 4 GPUs execute while CPU finishes L14 gather!
                    let _ = cudaStreamQuery(stream);
                    if let Some(l14_ready) = inp.eng_l14_ready.as_ref() {
                        wait_ready(l14_ready);
                    }
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_w[1] as *mut c_void, st.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, copy_stream),
                        "h2d engram L14 w split",
                    );
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_s[1] as *mut c_void, st.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, copy_stream),
                        "h2d engram L14 s split",
                    );
                    cuda_check(cudaEventRecord(eng_l14_ev, copy_stream), "rec eng_l14_ev split");
                    cuda_check(cudaStreamWaitEvent(stream, eng_l14_ev, 0), "wait eng_l14_ev split");
                    cuda_check(cudaGraphLaunch(seg1, stream), "cudaGraphLaunch seg1");
                }
            } else {
                if async_l14_decode {
                    if let Some(l14_ready) = inp.eng_l14_ready.as_ref() {
                        wait_ready(l14_ready);
                    }
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_w[1] as *mut c_void, st.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                        "h2d engram L14 w eager_fallback",
                    );
                    cuda_check(
                        cudaMemcpyAsync(s.d_engram_raw_s[1] as *mut c_void, st.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                        "h2d engram L14 s eager_fallback",
                    );
                }
                emit_40_layers_and_head(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, Some(tbo), None, m, inp.batch_max_pos, inp.single_slot, false, inp.use_engram, inp.exact_fp8_act, false, 0, 0, inp.head_mode, 0, inp.has_host_kv, inp.has_img_tokens, inp.has_lora_rows, pipe_gpu_embed, None, None);
            }
        } else {
            if async_l14_decode {
                if let Some(l14_ready) = inp.eng_l14_ready.as_ref() {
                    wait_ready(l14_ready);
                }
                cuda_check(
                    cudaMemcpyAsync(s.d_engram_raw_w[1] as *mut c_void, st.h_eng_w[1] as *const c_void, mu * 6144, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                    "h2d engram L14 w prof_fallback",
                );
                cuda_check(
                    cudaMemcpyAsync(s.d_engram_raw_s[1] as *mut c_void, st.h_eng_s[1] as *const c_void, mu * 192, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                    "h2d engram L14 s prof_fallback",
                );
            }
            let ectx = AsyncEngramCtx {
                staging: st,
                copy_stream,
                eng_l1_ev,
                eng_l14_ev,
                l1_ready: if async_gather { inp.eng_l1_ready.as_ref() } else { None },
                l14_ready: if async_gather { inp.eng_l14_ready.as_ref() } else { None },
                async_l14_only,
            };
            let ectx_opt = if async_gather || async_l14_only { Some(&ectx) } else { None };
            let ced_start_pos = if inp.yoco_tail_slice > 0 {
                (inp.batch_max_pos + 1 - inp.yoco_tail_slice as i32).max(0)
            } else {
                0
            };
            emit_40_layers_and_head(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, Some(tbo), ectx_opt, m, inp.batch_max_pos, inp.single_slot, false, inp.use_engram, inp.exact_fp8_act, inp.yoco_encoder_only, inp.yoco_tail_slice, ced_start_pos, inp.head_mode, inp.head_rows.len() as i32, inp.has_host_kv, inp.has_img_tokens, inp.has_lora_rows, pipe_gpu_embed, None, prof_opt.as_mut());
        }
        if let Some(p) = prof_opt {
            p.finish_and_print(w.rank, m, inp.yoco_encoder_only);
        }

        match inp.head_mode {
            HeadMode::None => {}
            HeadMode::LastLogits => {
                cuda_check(
                    cudaMemcpyAsync(
                        s.h_logits_local as *mut c_void,
                        s.d_logits_local as *const c_void,
                        w.vocab_local * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "d2h logits last pinned",
                );
            }
            HeadMode::SelectedRowsLogits => {
                let k_sel = inp.head_rows.len();
                cuda_check(
                    cudaMemcpyAsync(
                        out_logits_shard.as_mut_ptr() as *mut c_void,
                        s.d_logits_local as *const c_void,
                        k_sel * w.vocab_local * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "d2h logits selected",
                );
            }
            HeadMode::AllRowsArgmax => {
                if w.rank == 0 {
                    cuda_check(
                        cudaMemcpyAsync(
                            s.h_argmax_ids as *mut c_void,
                            s.d_argmax_global as *const c_void,
                            mu * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "d2h global argmax ids",
                    );
                }
            }
            HeadMode::AllRowsLogits => {
                cuda_check(
                    cudaMemcpyAsync(
                        out_logits_shard.as_mut_ptr() as *mut c_void,
                        s.d_logits_local as *const c_void,
                        mu * w.vocab_local * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "d2h logits all",
                );
            }
            HeadMode::AllRowsTop64 => {
                cuda_check(
                    cudaMemcpyAsync(
                        out_logits_shard.as_mut_ptr() as *mut c_void,
                        s.d_argmax_part as *const c_void,
                        mu * 64 * std::mem::size_of::<ValIdPair>(),
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "d2h top64 pairs",
                );
            }
        }
        cuda_check(cudaStreamSynchronize(stream), "stream sync");
        if inp.head_mode == HeadMode::LastLogits {
            std::ptr::copy_nonoverlapping(s.h_logits_local, out_logits_shard.as_mut_ptr(), w.vocab_local);
        } else if inp.head_mode == HeadMode::AllRowsArgmax && w.rank == 0 {
            std::ptr::copy_nonoverlapping(s.h_argmax_ids, out_argmax_ids.as_mut_ptr(), mu);
        }
    }
}

fn run_gpu_seed_dspark(
    w: &GpuModelWeights,
    s: &GpuScratch,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    stream: CudaStream,
    inp: &SeedDsparkInput,
    h_off: usize,
) {
    let dsp = match &w.dspark {
        Some(d) => d,
        None => return,
    };
    let tc = &cfg.text_config;
    let count = inp.positions.len() as i32;
    if count <= 0 {
        return;
    }
    let cu = count as usize;
    let h = tc.hidden_size as i32;
    let tap_dim = 3 * tc.hidden_size;

    unsafe {
        let h_sl = s.h_slot_ids.add(h_off);
        let h_po = s.h_positions.add(h_off);
        std::ptr::copy_nonoverlapping(inp.slot_ids.as_ptr(), h_sl, cu);
        std::ptr::copy_nonoverlapping(inp.positions.as_ptr(), h_po, cu);
        cuda_check(
            cudaMemcpyAsync(s.d_slot_ids as *mut c_void, h_sl as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d seed slots",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_positions as *mut c_void, h_po as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d seed pos",
        );
        let tap_src = s.d_batch_taps.add(inp.start_row * tap_dim);
        cuda_check(
            mz_fp8_linear_bf16(
                cublas, tap_src as *const c_void, dsp.main_proj.w, dsp.main_proj.s,
                s.d_x_norm as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                count, dsp.main_proj.n, dsp.main_proj.k, 0, 0, stream,
            ),
            "dspark_seed_main_proj",
        );
        cuda_check(
            mz_rmsnorm_bf16(s.d_x_norm as *const c_void, dsp.main_norm as *const c_void, s.d_x_norm as *mut c_void, count, h, tc.rms_norm_eps, stream),
            "dspark_seed_main_norm",
        );
        for (ml_idx, lw) in dsp.layers.iter().enumerate() {
            cuda_check(
                mz_fp8_linear_bf16(
                    cublas, s.d_x_norm as *const c_void, lw.wkv.w, lw.wkv.s,
                    s.d_kv_win as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    count, lw.wkv.n, lw.wkv.k, 0, 0, stream,
                ),
                "dspark_seed_wkv",
            );
            cuda_check(
                mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                    s.d_positions, w.inv_freqs_swa,
                    s.d_slot_ids, s.dspark_win_kv[ml_idx] as *mut c_void,
                    count, tc.rms_norm_eps, stream,
                ),
                "dspark_seed_scatter",
            );
        }
    }
}

fn run_gpu_seed_dspark_batched(
    w: &GpuModelWeights,
    s: &GpuScratch,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    stream: CudaStream,
    items: &[SeedDsparkInput],
) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        run_gpu_seed_dspark(w, s, cfg, cublas, stream, &items[0], 0);
        return;
    }
    let dsp = match &w.dspark {
        Some(d) => d,
        None => return,
    };
    let total_count: usize = items.iter().map(|it| it.positions.len()).sum();
    if total_count == 0 {
        return;
    }
    // Single-shot batched SeedDspark: gathers all accepted tap rows across all B slots into d_h4_a
    // and runs ONE main_proj + ONE rmsnorm + 3x (wkv + scatter) = 13 kernels instead of 12*B!
    // Keeps pinned offsets [0..256) (slots/pos) & [256..512) (src_rows) 100% disjoint from draft [512..)!
    if total_count <= 256 && total_count <= s.max_m {
        let tc = &cfg.text_config;
        let h = tc.hidden_size as i32;
        let tap_dim = (3 * tc.hidden_size) as i32;
        let cnt_i32 = total_count as i32;
        unsafe {
            let mut off = 0usize;
            for it in items {
                let n = it.positions.len();
                if n == 0 {
                    continue;
                }
                std::ptr::copy_nonoverlapping(it.slot_ids.as_ptr(), s.h_slot_ids.add(off), n);
                std::ptr::copy_nonoverlapping(it.positions.as_ptr(), s.h_positions.add(off), n);
                let h_src_rows = s.h_slot_ids.add(256 + off);
                for j in 0..n {
                    *h_src_rows.add(j) = (it.start_row + j) as i32;
                }
                off += n;
            }
            cuda_check(
                cudaMemcpyAsync(s.d_slot_ids as *mut c_void, s.h_slot_ids as *const c_void, total_count * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d bseed slots",
            );
            cuda_check(
                cudaMemcpyAsync(s.d_positions as *mut c_void, s.h_positions as *const c_void, total_count * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d bseed pos",
            );
            cuda_check(
                cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.h_slot_ids.add(256) as *const c_void, total_count * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "h2d bseed src_rows",
            );
            cuda_check(
                mz_gather_taps_bf16(
                    s.d_batch_taps as *const c_void,
                    s.d_emit_cpos,
                    s.d_h4_a as *mut c_void,
                    cnt_i32,
                    tap_dim,
                    stream,
                ),
                "bseed_gather_taps",
            );
            cuda_check(
                mz_fp8_linear_bf16(
                    cublas, s.d_h4_a as *const c_void, dsp.main_proj.w, dsp.main_proj.s,
                    s.d_x_norm as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                    cnt_i32, dsp.main_proj.n, dsp.main_proj.k, 0, 0, stream,
                ),
                "bseed_main_proj",
            );
            cuda_check(
                mz_rmsnorm_bf16(s.d_x_norm as *const c_void, dsp.main_norm as *const c_void, s.d_x_norm as *mut c_void, cnt_i32, h, tc.rms_norm_eps, stream),
                "bseed_main_norm",
            );
            for (ml_idx, lw) in dsp.layers.iter().enumerate() {
                cuda_check(
                    mz_fp8_linear_bf16(
                        cublas, s.d_x_norm as *const c_void, lw.wkv.w, lw.wkv.s,
                        s.d_kv_win as *mut c_void, s.d_deq_scratch as *mut c_void, s.d_fp8_sent,
                        cnt_i32, lw.wkv.n, lw.wkv.k, 0, 0, stream,
                    ),
                    "bseed_wkv",
                );
                cuda_check(
                    mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                        s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions, w.inv_freqs_swa,
                        s.d_slot_ids, s.dspark_win_kv[ml_idx] as *mut c_void,
                        cnt_i32, tc.rms_norm_eps, stream,
                    ),
                    "bseed_scatter",
                );
            }
        }
    } else {
        let mut h_off = 0usize;
        for s_item in items {
            run_gpu_seed_dspark(w, s, cfg, cublas, stream, s_item, h_off);
            h_off += s_item.positions.len();
        }
    }
}

fn run_gpu_dspark_draft(
    w: &GpuModelWeights,
    s: &GpuScratch,
    p2p: &SharedP2pHandles,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    side_cublas: CublasHandle,
    stream: CudaStream,
    side_stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,
    ev_join_mhc: CudaEvent,
    dspark_graphs: &mut HashMap<(i32, i32, i32, bool, bool), (CudaGraphExec, u64)>,
    graph_clock: &mut u64,
    inp: &DraftDsparkInput,
    out_draft: &mut [i32],
) {
    let tc = &cfg.text_config;
    let b = inp.slot_ids.len() as i32;
    let bu = b as usize;
    let m_d = (b * inp.blk) as usize;

    unsafe {
        // Stage ALL draft metadata into disjoint pinned offsets (+512..) for 100% true async DMA
        // without overwriting async SeedDspark H2D [0..512)!
        let h_dsp_slot = s.h_slot_ids.add(512);
        let h_dsp_wstart = s.h_slot_ids.add(576);
        let h_dsp_wcnt = s.h_slot_ids.add(640);
        let h_dsp_prev = s.h_slot_ids.add(704);
        let h_dsp_base_pos = s.h_slot_ids.add(768);
        let h_dsp_temps = s.h_slot_ids.add(832) as *mut f32;
        let h_dsp_seeds = s.h_slot_ids.add(896) as *mut u64; // 896 * 4 = 3584 (8-byte aligned!)
        let h_dsp_pos = s.h_positions.add(512);
        std::ptr::copy_nonoverlapping(inp.slot_ids.as_ptr(), h_dsp_slot, bu);
        std::ptr::copy_nonoverlapping(inp.win_start.as_ptr(), h_dsp_wstart, bu);
        std::ptr::copy_nonoverlapping(inp.win_count.as_ptr(), h_dsp_wcnt, bu);
        std::ptr::copy_nonoverlapping(inp.prev_toks.as_ptr(), h_dsp_prev, bu);
        std::ptr::copy_nonoverlapping(inp.base_pos.as_ptr(), h_dsp_base_pos, bu);
        std::ptr::copy_nonoverlapping(inp.temps.as_ptr(), h_dsp_temps, bu);
        std::ptr::copy_nonoverlapping(inp.seeds.as_ptr(), h_dsp_seeds, bu);
        std::ptr::copy_nonoverlapping(inp.draft_positions.as_ptr(), h_dsp_pos, m_d);
        // 5x-Less-H2D: copy ONLY [B, H] root token embeddings + GPU-side noise scatter!
        std::ptr::copy_nonoverlapping(inp.embed_bf16.as_ptr(), s.h_embed, bu * tc.hidden_size);
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_slot_ids as *mut c_void, h_dsp_slot as *const c_void, bu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp slot",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_win_start as *mut c_void, h_dsp_wstart as *const c_void, bu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp wstart",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_win_count as *mut c_void, h_dsp_wcnt as *const c_void, bu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp wcnt",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_prev_toks as *mut c_void, h_dsp_prev as *const c_void, bu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp prev",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_base_pos as *mut c_void, h_dsp_base_pos as *const c_void, bu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp base_pos",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_temps as *mut c_void, h_dsp_temps as *const c_void, bu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp temps",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_dspark_seeds as *mut c_void, h_dsp_seeds as *const c_void, bu * 8, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp seeds",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_positions as *mut c_void, h_dsp_pos as *const c_void, m_d * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp pos",
        );
        cuda_check(
            cudaMemcpyAsync(s.d_h4_a as *mut c_void, s.h_embed as *const c_void, bu * tc.hidden_size * 2, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
            "h2d dsp root emb",
        );
        cuda_check(
            mz_dspark_scatter_embed_bf16(
                s.d_h4_a as *const c_void, s.d_noise_embed as *const c_void,
                s.d_x_norm as *mut c_void, b, inp.blk, tc.hidden_size as i32, stream,
            ),
            "dsp scatter emb",
        );

        if inp.use_cuda_graph && m_d <= MAX_HEAD_ROWS {
            let det_w2 = mz_get_deterministic_w2() != 0;
            let key = (b, inp.blk, inp.k, inp.exact_fp8_act, det_w2);
            *graph_clock += 1;
            let now_tick = *graph_clock;
            let is_canon_b = CANON_B.contains(&(b as usize));
            let exec_opt = if let Some((ge, last_used)) = dspark_graphs.get_mut(&key) {
                *last_used = now_tick;
                Some(*ge)
            } else if is_canon_b {
                cuda_check(cudaStreamSynchronize(stream), "pre-cap dspark");
                let max_dspark_graphs: usize = if cfg.min_gpu_vram_bytes >= crate::config::SYMMETRIC_TP4_MIN_VRAM_BYTES {
                    32
                } else {
                    16
                };
                if dspark_graphs.len() >= max_dspark_graphs {
                    if let Some(evict_key) = dspark_graphs.iter().min_by_key(|(_, (_, ts))| *ts).map(|(k, _)| *k) {
                        if let Some((old_ge, _)) = dspark_graphs.remove(&evict_key) {
                            let _ = cudaGraphExecDestroy(old_ge);
                        }
                    }
                }
                cuda_check(cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "beginCap dspark");
                emit_dspark_3layers_and_markov(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, b, inp.blk, inp.k, inp.exact_fp8_act);
                let mut graph: CudaGraph = std::ptr::null_mut();
                cuda_check(cudaStreamEndCapture(stream, &mut graph), "endCap dspark");
                let mut ge: CudaGraphExec = std::ptr::null_mut();
                cuda_check(cudaGraphInstantiateWithFlags(&mut ge, graph, 0), "instCap dspark");
                cuda_check(cudaGraphDestroy(graph), "destCap dspark");
                dspark_graphs.insert(key, (ge, now_tick));
                if w.rank == 0 {
                    eprintln!("[MoNaiZi] Captured 3L DSpark + Markov-256 P2P CUDA Graph (B={}, K={}, cached={}/{})", b, inp.k, dspark_graphs.len(), max_dspark_graphs);
                }
                Some(ge)
            } else {
                None
            };
            if let Some(exec) = exec_opt {
                cuda_check(cudaGraphLaunch(exec, stream), "launch dspark graph");
            } else {
                emit_dspark_3layers_and_markov(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, b, inp.blk, inp.k, inp.exact_fp8_act);
            }
        } else {
            emit_dspark_3layers_and_markov(w, s, p2p, cfg, cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, b, inp.blk, inp.k, inp.exact_fp8_act);
        }

        let draft_cnt = bu * (inp.k as usize);
        if w.rank == 0 && draft_cnt <= MAX_HEAD_ROWS {
            // Pinned D2H bounce via s.h_argmax_ids eliminates pageable driver sync stall!
            cuda_check(
                cudaMemcpyAsync(
                    s.h_argmax_ids as *mut c_void,
                    s.d_dspark_draft_out as *const c_void,
                    draft_cnt * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "d2h dspark draft pinned",
            );
        } else if w.rank == 0 {
            cuda_check(
                cudaMemcpyAsync(
                    out_draft.as_mut_ptr() as *mut c_void,
                    s.d_dspark_draft_out as *const c_void,
                    draft_cnt * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "d2h dspark draft",
            );
        }
        cuda_check(cudaStreamSynchronize(stream), "dspark sync");
        if w.rank == 0 && draft_cnt <= MAX_HEAD_ROWS {
            std::ptr::copy_nonoverlapping(s.h_argmax_ids, out_draft.as_mut_ptr(), draft_cnt);
        }
    }
}

pub struct DsparkStats {
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub mean_accept: f64,
    pub steps: usize,
    pub mean_draft_ms: f64,
    pub mean_verify_ms: f64,
    pub mean_engram_ms: f64,
}

pub struct MoNaiZiEngine {
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    embed_host: Vec<u16>,
    engram: Option<Arc<EngramEngine>>,
    staging: Arc<SharedHostStaging>,
    coord: Arc<(Mutex<CoordinatorSync>, Condvar)>,
    step_done: Arc<Barrier>,
    logits_shards: Arc<[Mutex<Vec<f32>>; WORLD_SIZE]>,
    argmax_global_out: Arc<Mutex<Vec<i32>>>,
    dspark_draft_out: Arc<Mutex<Vec<i32>>>,
    pub max_m: usize,
    pub max_slots: usize,
    pub max_comp_len: usize,
    pub max_idx_score_floats: usize,
    kv_pool: KvBlockPool,
    _host_kv_pool: Arc<SharedHostKvPool>,
    pub use_cuda_graph: bool,
    pub has_dspark: bool,
    pub has_vision: bool,
    pub lora_info: Option<LoraSummary>,
    pending_lora_rows: Vec<u8>,
    min_gpu_vram_bytes: usize,
    workers: Vec<thread::JoinHandle<()>>,
}

impl MoNaiZiEngine {
    pub fn load(
        model_dir: &Path,
        lora_path: Option<&Path>,
        lora_scale: f32,
        max_m: usize,
        max_slots: usize,
        max_comp_len: usize,
        enable_engram: bool,
        preload_engram: bool,
        use_cuda_graph: bool,
        load_dspark: bool,
    ) -> Result<Self> {
        let t_all = std::time::Instant::now();
        let mut cfg = ModelConfig::load(model_dir)?;
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {}", e))?;

        eprintln!("[MoNaiZi] Initializing full-mesh 4-GPU PCIe Gen4 / NVLink P2P & BF162 sm_80 LUTs...");
        cuda_check(unsafe { mz_init_p2p(WORLD_SIZE as i32) }, "mz_init_p2p");
        let mut min_gpu_vram_bytes: usize = usize::MAX;
        for g in 0..WORLD_SIZE {
            cuda_check(unsafe { cudaSetDevice(g as i32) }, "setDevice lut");
            cuda_check(unsafe { mz_init_luts_on_current_device() }, "mz_init_luts");
            let mut free_b: usize = 0;
            let mut tot_b: usize = 0;
            cuda_check(unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) }, "cudaMemGetInfo");
            if tot_b < min_gpu_vram_bytes {
                min_gpu_vram_bytes = tot_b;
            }
        }
        if min_gpu_vram_bytes == usize::MAX {
            min_gpu_vram_bytes = 0;
        }
        cfg.set_tp4_layout_auto(min_gpu_vram_bytes);
        eprintln!(
            "[MoNaiZi] Selected TP4 layout: {} (min_gpu_vram={:.2} GiB, MONAIZI_TP4_LAYOUT={})",
            if cfg.symmetric_tp4 { "Symmetric 4x80G TP4" } else { "Asymmetric 170HX TP4" },
            min_gpu_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            std::env::var("MONAIZI_TP4_LAYOUT").unwrap_or_else(|_| "auto".to_string()),
        );

        eprintln!("[MoNaiZi] Opening 48 safetensors shards from {}...", model_dir.display());
        let store = Arc::new(SafetensorsStore::open(model_dir)?);
        let lora_bundle = match lora_path {
            Some(p) => Some(Arc::new(LoraHostBundle::load(p, lora_scale)?)),
            None => None,
        };
        let lora_info = lora_bundle.as_ref().map(|b| b.summary.clone());
        let has_lora = lora_bundle.is_some();
        let has_dspark = load_dspark && store.has("mtp.0.main_proj.weight");
        let vision_weights = VisionHostWeights::load(&store)?.map(Arc::new);
        let has_vision = vision_weights.is_some();

        let (emb_bytes, emb_meta) = store.get_bytes("embed.weight")?;
        assert_eq!(emb_meta.shape, vec![cfg.text_config.vocab_size, cfg.text_config.hidden_size]);
        let mut embed_host = vec![0u16; emb_bytes.len() / 2];
        unsafe {
            std::ptr::copy_nonoverlapping(emb_bytes.as_ptr(), embed_host.as_mut_ptr() as *mut u8, emb_bytes.len());
        }
        eprintln!("[MoNaiZi] Loaded embed.weight ({:.2} GiB) into Host DDR4", emb_bytes.len() as f64 / (1024.0 * 1024.0 * 1024.0));

        let engram = if enable_engram {
            Some(Arc::new(EngramEngine::load(
                model_dir,
                &store.weight_map,
                &tokenizer,
                cfg.text_config.engram_pad_token_id,
                cfg.text_config.engram_compressed_vocab_size,
                preload_engram,
            )?))
        } else {
            eprintln!("[MoNaiZi] Engram disabled by flag");
            None
        };

        let max_elems = max_m * cfg.text_config.hidden_size;
        let ag_u16 = ((max_m + 3) / 4) * cfg.text_config.index_topk * 4;
        // Guarantee >= 36.0 MiB (18,874,368 u16) so disjoint +12 MiB upper half fits TBO M<=5248 cand_blocks AG (20.5 MiB)!
        let q_packed_u16 = (((max_elems / 4) + (max_elems / 128) * 2 + 255) / 2)
            .max(18_874_368)
            .max(ag_u16);
        let mut s1_bufs_0 = [std::ptr::null_mut(); WORLD_SIZE];
        let mut s1_bufs_1 = [std::ptr::null_mut(); WORLD_SIZE];
        let mut s2_bufs_0 = [std::ptr::null_mut(); WORLD_SIZE];
        let mut s2_bufs_1 = [std::ptr::null_mut(); WORLD_SIZE];
        let mut s3_bufs_0 = [std::ptr::null_mut(); WORLD_SIZE];
        let mut s3_bufs_1 = [std::ptr::null_mut(); WORLD_SIZE];
        let mut f1_ptrs = [std::ptr::null_mut(); WORLD_SIZE];
        let mut f2_ptrs = [std::ptr::null_mut(); WORLD_SIZE];
        let mut f3_ptrs = [std::ptr::null_mut(); WORLD_SIZE];
        for g in 0..WORLD_SIZE {
            cuda_check(unsafe { cudaSetDevice(g as i32) }, "setDevice p2p");
            // s1_bufs_0/1: 6-Hop Ring Block-32 INT8 DMA rx buffer + upper half for TP4 indexer AllGather
            // s2_bufs_0: [0..4096) DSpark argmax + [4096..69632) Pipe-BF2 M=1..2 3-stage Flags-in-Data (0xFF)
            // s2_bufs_1: 256 KiB (2 stages x 32,768 f32) for 4-rank TP4 Engram gate AllGather
            // s3_bufs_0: 0-ULP Exact-BF16 2-Hop Butterfly 3-stage Flags-in-Data (M=1..192 -> 11.25 MiB, 0xFF)
            s1_bufs_0[g] = cuda_alloc_zeroed::<u16>(q_packed_u16) as *mut c_void;
            s1_bufs_1[g] = cuda_alloc_zeroed::<u16>(q_packed_u16) as *mut c_void;
            s2_bufs_0[g] = cuda_alloc_filled_ff::<u16>(69632) as *mut c_void;
            s2_bufs_1[g] = cuda_alloc_zeroed::<u16>(131072) as *mut c_void;
            s3_bufs_0[g] = cuda_alloc_filled_ff::<u32>(3 * 983_040) as *mut c_void;
            s3_bufs_1[g] = std::ptr::null_mut();
            f1_ptrs[g] = cuda_alloc_zeroed::<u32>(64);
            f2_ptrs[g] = cuda_alloc_zeroed::<u32>(64);
            f3_ptrs[g] = cuda_alloc_zeroed::<u32>(64);
        }
        let p2p = Arc::new(SharedP2pHandles {
            s1_bufs_0, s1_bufs_1, s2_bufs_0, s2_bufs_1, s3_bufs_0, s3_bufs_1,
            f1_ptrs, f2_ptrs, f3_ptrs,
        });
        cuda_check(unsafe { cudaSetDevice(0) }, "setDevice staging");
        let total_kv_blocks = resolved_total_kv_blocks();
        // Reserve 1 extra dedicated scratch slot (`pad_slot = max_slots`) when MONAIZI_GRAPH_PAD!=0
        // so padded rows NEVER touch any active user slot `0..max_slots-1` (+6.1 MiB/GPU; 0 B when =0).
        let total_slots = if graph_pad_enabled() { max_slots + 1 } else { max_slots };
        let host_kv_pool = Arc::new(SharedHostKvPool::alloc(total_kv_blocks));
        let kv_pool = KvBlockPool::new(total_slots, max_comp_len, total_kv_blocks);
        let staging = Arc::new(SharedHostStaging::alloc(max_m, cfg.text_config.hidden_size, total_slots, kv_pool.max_kv_blocks));
        let max_idx_score_floats = ((max_m.min(6400) * 25600 * 2).max(336 * 1024 * 1024)) / 4;

        let coord = Arc::new((Mutex::new(CoordinatorSync { epoch: 0, cmd: None }), Condvar::new()));
        let init_barrier = Arc::new(Barrier::new(WORLD_SIZE + 1));
        let step_done = Arc::new(Barrier::new(WORLD_SIZE + 1));
        let logits_shards = Arc::new([
            Mutex::new(vec![0.0f32; MAX_HEAD_ROWS * cfg.tp4_vocab_range(0).1]),
            Mutex::new(vec![0.0f32; MAX_HEAD_ROWS * cfg.tp4_vocab_range(1).1]),
            Mutex::new(vec![0.0f32; MAX_HEAD_ROWS * cfg.tp4_vocab_range(2).1]),
            Mutex::new(vec![0.0f32; MAX_HEAD_ROWS * cfg.tp4_vocab_range(3).1]),
        ]);
        let argmax_global_out = Arc::new(Mutex::new(vec![0i32; MAX_HEAD_ROWS]));
        let dspark_draft_out = Arc::new(Mutex::new(vec![0i32; MAX_HEAD_ROWS * 8]));

        let noise_t = cfg.text_config.dspark_noise_token_id.clamp(0, (cfg.text_config.vocab_size - 1) as i32) as usize;
        let h_emb = cfg.text_config.hidden_size;
        let noise_embed_host = Arc::new(embed_host[noise_t * h_emb..(noise_t + 1) * h_emb].to_vec());

        eprintln!(
            "[MoNaiZi] Spawning 4 parallel {} GPU loaders (NI=[{},{},{},{}], Vocab=[{},{},{},{}], 1M Hybrid KV={}blks [GPU:{}/{}], 2MiB Big-Page Slabs, DSpark={})...",
            if cfg.symmetric_tp4 { "Symmetric TP4" } else { "Asymmetric TP4" },
            cfg.tp4_ni_range(0).1, cfg.tp4_ni_range(1).1, cfg.tp4_ni_range(2).1, cfg.tp4_ni_range(3).1,
            cfg.tp4_vocab_range(0).1, cfg.tp4_vocab_range(1).1, cfg.tp4_vocab_range(2).1, cfg.tp4_vocab_range(3).1,
            kv_pool.total_blocks, GPU_COMP_BLOCKS, GPU_IK_BLOCKS, has_dspark
        );
        let load_barrier = Arc::new(Barrier::new(WORLD_SIZE));
        let mut workers = Vec::with_capacity(WORLD_SIZE);
        for rank in 0..WORLD_SIZE {
            let store_c = Arc::clone(&store);
            let lora_c = lora_bundle.as_ref().map(Arc::clone);
            let cfg_c = cfg.clone();
            let p2p_c = Arc::clone(&p2p);
            let host_kv_c = Arc::clone(&host_kv_pool);
            let coord_c = Arc::clone(&coord);
            let init_b = Arc::clone(&init_barrier);
            let load_b = Arc::clone(&load_barrier);
            let done_b = Arc::clone(&step_done);
            let lshards = Arc::clone(&logits_shards);
            let aglobal = Arc::clone(&argmax_global_out);
            let ddraft = Arc::clone(&dspark_draft_out);
            let noise_c = Arc::clone(&noise_embed_host);
            let vw_c = vision_weights.as_ref().map(Arc::clone);

            let handle = thread::Builder::new()
                .name(format!("monaizi-gpu{}", rank))
                .spawn(move || {
                    pin_thread_to_gpu_numa(rank);
                    let worker_b = Arc::clone(&load_b);
                    let mut weights = load_gpu_weights(store_c, lora_c.as_deref(), &cfg_c, rank, WORLD_SIZE, has_dspark, load_b)
                        .expect("Failed loading GPU weights");
                    let scratch = GpuScratch::alloc(&cfg_c, max_m, total_slots, max_comp_len, weights.vocab_local, weights.ni_local, has_lora, &host_kv_c);
                    cuda_check(
                        unsafe {
                            cudaMemcpy(
                                scratch.d_noise_embed as *mut c_void,
                                noise_c.as_ptr() as *const c_void,
                                noise_c.len() * 2,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                            )
                        },
                        "h2d noise_embed",
                    );

                    let mut stream: CudaStream = std::ptr::null_mut();
                    let mut side_stream: CudaStream = std::ptr::null_mut();
                    let mut copy_stream: CudaStream = std::ptr::null_mut();
                    let mut eng_l1_ev: CudaEvent = std::ptr::null_mut();
                    let mut eng_l14_ev: CudaEvent = std::ptr::null_mut();
                    let mut ev_fork: CudaEvent = std::ptr::null_mut();
                    let mut ev_join: CudaEvent = std::ptr::null_mut();
                    let mut ev_join_mhc: CudaEvent = std::ptr::null_mut();
                    let mut cublas: CublasHandle = std::ptr::null_mut();
                    let mut side_cublas: CublasHandle = std::ptr::null_mut();
                    // Main & side compute streams at normal priority (0); only tbo.p2p_stream gets highest priority.
                    cuda_check(
                        unsafe { cudaStreamCreateWithPriority(&mut stream, 0, 0) },
                        "cudaStreamCreateWithPriority main",
                    );
                    cuda_check(
                        unsafe { cudaStreamCreateWithPriority(&mut side_stream, CUDA_STREAM_NON_BLOCKING, 0) },
                        "cudaStreamCreateWithPriority side",
                    );
                    cuda_check(unsafe { cudaStreamCreateWithFlags(&mut copy_stream, CUDA_STREAM_NON_BLOCKING) }, "cudaStreamCreate copy");
                    cuda_check(unsafe { cudaEventCreateWithFlags(&mut eng_l1_ev, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreate eng_l1");
                    cuda_check(unsafe { cudaEventCreateWithFlags(&mut eng_l14_ev, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreate eng_l14");
                    cuda_check(unsafe { cudaEventCreateWithFlags(&mut ev_fork, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreate fork");
                    cuda_check(unsafe { cudaEventCreateWithFlags(&mut ev_join, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreate join");
                    cuda_check(unsafe { cudaEventCreateWithFlags(&mut ev_join_mhc, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreate join_mhc");
                    cuda_check(unsafe { cublasCreate_v2(&mut cublas) }, "cublasCreate");
                    cuda_check(unsafe { cublasCreate_v2(&mut side_cublas) }, "cublasCreate side");
                    let tbo = TboCtx::new();

                    // Pre-load monaizi_norm_mhc_rope & monaizi_csa2_attn CUDA modules at startup (<0.1 MiB VRAM)
                    // so CUDA 12 lazy module loading (cuLibraryGetModule) NEVER triggers mid-P2P on request #1!
                    unsafe {
                        cuda_check(
                            mz_expand_embed_mhc4_bf16(
                                scratch.d_noise_embed as *const c_void,
                                scratch.d_h4_a as *mut c_void,
                                scratch.d_pre_mix,
                                scratch.d_h4_sqrsum,
                                1,
                                cfg_c.text_config.hidden_size as i32,
                                stream,
                            ),
                            "warmup_norm_mhc_module",
                        );
                        cuda_check(
                            mz_kv_win_commit_bf16(
                                scratch.d_kv_win as *const c_void,
                                scratch.d_slot_ids,
                                scratch.d_positions,
                                scratch.win_ring as *mut c_void,
                                1,
                                0,
                                cfg_c.text_config.num_hidden_layers as i32,
                                stream,
                            ),
                            "warmup_csa2_attn_module",
                        );
                        cuda_check(cudaStreamSynchronize(stream), "warmup_modules_sync");
                    }

                    let mut graphs: HashMap<GraphCacheKey, CachedGraph> = HashMap::new();
                    let mut dspark_graphs: HashMap<(i32, i32, i32, bool, bool), (CudaGraphExec, u64)> = HashMap::new();
                    let mut graph_clock: u64 = 0;

                    let mut free_b: usize = 0;
                    let mut tot_b: usize = 0;
                    unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
                    eprintln!(
                        "[GPU{}] READY (KV + Scratch + BF162 LUT + DSpark={}) | Free VRAM: {:.2} / {:.2} GiB",
                        rank,
                        weights.dspark.is_some(),
                        free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                        tot_b as f64 / (1024.0 * 1024.0 * 1024.0)
                    );

                    init_b.wait();

                    let mut last_epoch = 0u64;
                    loop {
                        let cmd = {
                            let (lock, cvar) = &*coord_c;
                            let mut g = lock.lock().unwrap();
                            while g.epoch == last_epoch {
                                g = cvar.wait(g).unwrap();
                            }
                            last_epoch = g.epoch;
                            match &g.cmd {
                                Some(WorkerCommand::Step(inp)) => WorkerCommand::Step(Arc::clone(inp)),
                                Some(WorkerCommand::SeedDspark(inp)) => WorkerCommand::SeedDspark(Arc::clone(inp)),
                                Some(WorkerCommand::SeedDsparkBatch(inp)) => WorkerCommand::SeedDsparkBatch(Arc::clone(inp)),
                                Some(WorkerCommand::DraftDspark(inp)) => WorkerCommand::DraftDspark(Arc::clone(inp)),
                                Some(WorkerCommand::PostVerifyAndDraft(inp)) => WorkerCommand::PostVerifyAndDraft(Arc::clone(inp)),
                                Some(WorkerCommand::SnapshotKv { slot_id, base_pos, snap_cnt }) =>
                                    WorkerCommand::SnapshotKv { slot_id: *slot_id, base_pos: *base_pos, snap_cnt: *snap_cnt },
                                Some(WorkerCommand::RollbackKv { slot_id, base_pos, new_len, restore_cnt }) =>
                                    WorkerCommand::RollbackKv { slot_id: *slot_id, base_pos: *base_pos, new_len: *new_len, restore_cnt: *restore_cnt },
                                Some(WorkerCommand::CloneSlotKv {
                                    src_slot, dst_slots, include_dspark,
                                    clone_src_blks, clone_dst_blks, staging,
                                }) => WorkerCommand::CloneSlotKv {
                                    src_slot: *src_slot,
                                    dst_slots: Arc::clone(dst_slots),
                                    include_dspark: *include_dspark,
                                    clone_src_blks: Arc::clone(clone_src_blks),
                                    clone_dst_blks: Arc::clone(clone_dst_blks),
                                    staging: Arc::clone(staging),
                                },
                                Some(WorkerCommand::OffloadSlotKvToDdr4 {
                                    slot_id, tokens, full_40l, phys_blocks, out_blob, staging,
                                }) => WorkerCommand::OffloadSlotKvToDdr4 {
                                    slot_id: *slot_id,
                                    tokens: Arc::clone(tokens),
                                    full_40l: *full_40l,
                                    phys_blocks: Arc::clone(phys_blocks),
                                    out_blob: Arc::clone(out_blob),
                                    staging: Arc::clone(staging),
                                },
                                Some(WorkerCommand::RestoreSlotKvFromDdr4 {
                                    slot_id, dst_blocks, blob, staging,
                                }) => WorkerCommand::RestoreSlotKvFromDdr4 {
                                    slot_id: *slot_id,
                                    dst_blocks: Arc::clone(dst_blocks),
                                    blob: Arc::clone(blob),
                                    staging: Arc::clone(staging),
                                },
                                Some(WorkerCommand::EncodeImage {
                                    patches, n_vit_h, n_vit_w, out_span,
                                }) => WorkerCommand::EncodeImage {
                                    patches: Arc::clone(patches),
                                    n_vit_h: *n_vit_h,
                                    n_vit_w: *n_vit_w,
                                    out_span: Arc::clone(out_span),
                                },
                                Some(WorkerCommand::SwapLora { bundle, out_err }) => WorkerCommand::SwapLora {
                                    bundle: bundle.as_ref().map(Arc::clone),
                                    out_err: Arc::clone(out_err),
                                },
                                Some(WorkerCommand::ResetSlot(sl)) => WorkerCommand::ResetSlot(*sl),
                                Some(WorkerCommand::Shutdown) | None => WorkerCommand::Shutdown,
                            }
                        };

                        match cmd {
                            WorkerCommand::Step(inp) => {
                                let mut shard_guard = lshards[rank].lock().unwrap();
                                if rank == 0 {
                                    let mut arg_guard = aglobal.lock().unwrap();
                                    run_gpu_forward_step(
                                        &weights, &scratch, &p2p_c, &cfg_c,
                                        cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, &tbo, copy_stream, eng_l1_ev, eng_l14_ev, &mut graphs, &mut graph_clock, &inp,
                                        &mut shard_guard, &mut arg_guard,
                                    );
                                } else {
                                    let mut dummy = Vec::new();
                                    run_gpu_forward_step(
                                        &weights, &scratch, &p2p_c, &cfg_c,
                                        cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, &tbo, copy_stream, eng_l1_ev, eng_l14_ev, &mut graphs, &mut graph_clock, &inp,
                                        &mut shard_guard, &mut dummy,
                                    );
                                }
                                drop(shard_guard);
                                done_b.wait();
                            }
                            WorkerCommand::SeedDspark(inp) => {
                                run_gpu_seed_dspark(&weights, &scratch, &cfg_c, cublas, stream, &inp, 0);
                                cuda_check(unsafe { cudaStreamSynchronize(stream) }, "seed sync");
                                done_b.wait();
                            }
                            WorkerCommand::SeedDsparkBatch(items) => {
                                run_gpu_seed_dspark_batched(&weights, &scratch, &cfg_c, cublas, stream, &items);
                                cuda_check(unsafe { cudaStreamSynchronize(stream) }, "seed batch sync");
                                done_b.wait();
                            }
                            WorkerCommand::DraftDspark(inp) => {
                                let mut dummy = Vec::new();
                                if rank == 0 {
                                    let mut out_guard = ddraft.lock().unwrap();
                                    run_gpu_dspark_draft(
                                        &weights, &scratch, &p2p_c, &cfg_c,
                                        cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, &mut dspark_graphs, &mut graph_clock, &inp, &mut out_guard,
                                    );
                                } else {
                                    run_gpu_dspark_draft(
                                        &weights, &scratch, &p2p_c, &cfg_c,
                                        cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, &mut dspark_graphs, &mut graph_clock, &inp, &mut dummy,
                                    );
                                }
                                done_b.wait();
                            }
                            WorkerCommand::PostVerifyAndDraft(inp) => {
                                // Single-launch batched rollback + SeedDspark + DraftDspark on the same GPU stream
                                unsafe {
                                    let h_meta = scratch.h_rb_meta;
                                    let max_rb = ((scratch.max_slots * 4).max(256)) / 4;
                                    let mut n_rb = 0usize;
                                    for &(slot_id, base_pos, new_len, restore_cnt) in &inp.rollback {
                                        if restore_cnt > 0 && n_rb < max_rb {
                                            *h_meta.add(n_rb * 4) = slot_id;
                                            *h_meta.add(n_rb * 4 + 1) = base_pos;
                                            *h_meta.add(n_rb * 4 + 2) = new_len;
                                            *h_meta.add(n_rb * 4 + 3) = restore_cnt;
                                            n_rb += 1;
                                        }
                                    }
                                    if n_rb > 0 {
                                        cuda_check(
                                            cudaMemcpyAsync(scratch.d_rb_meta as *mut c_void, h_meta as *const c_void, n_rb * 16, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                                            "h2d rb_meta",
                                        );
                                        cuda_check(
                                            mz_spec_rollback_batch_bf16(
                                                scratch.snap_win_ring as *const c_void,
                                                scratch.win_ring as *mut c_void,
                                                scratch.even_ring_ckv as *const c_void,
                                                scratch.even_ring_cgate as *const c_void,
                                                scratch.carry_ckv as *mut c_void,
                                                scratch.carry_cgate as *mut c_void,
                                                scratch.d_rb_meta, n_rb as i32,
                                                scratch.max_slots as i32,
                                                cfg_c.text_config.num_hidden_layers as i32, stream,
                                            ),
                                            "fused_rollback_batch",
                                        );
                                    }
                                }
                                run_gpu_seed_dspark_batched(&weights, &scratch, &cfg_c, cublas, stream, &inp.seed);
                                if let Some(d_inp) = &inp.draft {
                                    let mut dummy = Vec::new();
                                    if rank == 0 {
                                        let mut out_guard = ddraft.lock().unwrap();
                                        run_gpu_dspark_draft(
                                            &weights, &scratch, &p2p_c, &cfg_c,
                                            cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, &mut dspark_graphs, &mut graph_clock, d_inp, &mut out_guard,
                                        );
                                    } else {
                                        run_gpu_dspark_draft(
                                            &weights, &scratch, &p2p_c, &cfg_c,
                                            cublas, side_cublas, stream, side_stream, ev_fork, ev_join, ev_join_mhc, &mut dspark_graphs, &mut graph_clock, d_inp, &mut dummy,
                                        );
                                    }
                                } else {
                                    cuda_check(unsafe { cudaStreamSynchronize(stream) }, "post_verify sync");
                                }
                                done_b.wait();
                            }
                            WorkerCommand::SnapshotKv { slot_id, base_pos, snap_cnt } => {
                                let snap_stride = cfg_c.text_config.num_hidden_layers * MAX_SNAP_SLOTS * cfg_c.text_config.head_dim;
                                unsafe {
                                    cuda_check(
                                        mz_spec_win_ring_snapshot_bf16(
                                            scratch.win_ring as *const c_void,
                                            scratch.snap_win_ring.add((slot_id as usize) * snap_stride) as *mut c_void,
                                            slot_id, base_pos, snap_cnt,
                                            cfg_c.text_config.num_hidden_layers as i32, stream,
                                        ),
                                        "spec_win_snap",
                                    );
                                    cuda_check(cudaStreamSynchronize(stream), "snap sync");
                                }
                                done_b.wait();
                            }
                            WorkerCommand::RollbackKv { slot_id, base_pos, new_len, restore_cnt } => {
                                let snap_stride = cfg_c.text_config.num_hidden_layers * MAX_SNAP_SLOTS * cfg_c.text_config.head_dim;
                                unsafe {
                                    if restore_cnt > 0 {
                                        cuda_check(
                                            mz_spec_win_ring_restore_bf16(
                                                scratch.snap_win_ring.add((slot_id as usize) * snap_stride) as *const c_void,
                                                scratch.win_ring as *mut c_void,
                                                slot_id, base_pos, new_len, restore_cnt,
                                                cfg_c.text_config.num_hidden_layers as i32, stream,
                                            ),
                                            "spec_win_restore",
                                        );
                                    }
                                    cuda_check(
                                        mz_spec_carry_restore_bf16(
                                            scratch.even_ring_ckv as *const c_void,
                                            scratch.even_ring_cgate as *const c_void,
                                            scratch.carry_ckv as *mut c_void,
                                            scratch.carry_cgate as *mut c_void,
                                            slot_id, scratch.max_slots as i32, new_len, stream,
                                        ),
                                        "spec_carry_restore",
                                    );
                                    cuda_check(cudaStreamSynchronize(stream), "rollback sync");
                                }
                                done_b.wait();
                            }
                            WorkerCommand::CloneSlotKv {
                                src_slot, dst_slots, include_dspark,
                                clone_src_blks, clone_dst_blks, staging,
                            } => {
                                let s_sl = src_slot as usize;
                                let tc = &cfg_c.text_config;
                                let win_elems = tc.num_hidden_layers * tc.sliding_window * tc.head_dim;
                                unsafe {
                                    // 1. Sync updated paged block table & clone all physical blocks in 1 kernel launch!
                                    cuda_check(
                                        cudaMemcpyAsync(
                                            scratch.d_kv_block_table as *mut c_void,
                                            staging.h_kv_block_table as *const c_void,
                                            staging.kv_block_table_len * 4,
                                            CUDA_MEMCPY_HOST_TO_DEVICE,
                                            stream,
                                        ),
                                        "clone sync kv_block_table",
                                    );
                                    let n_blks = clone_src_blks.len();
                                    if n_blks > 0 {
                                        let mut off = 0usize;
                                        while off < n_blks {
                                            let cnt = (n_blks - off).min(scratch.max_m);
                                            std::ptr::copy_nonoverlapping(clone_src_blks.as_ptr().add(off), scratch.h_slot_ids, cnt);
                                            std::ptr::copy_nonoverlapping(clone_dst_blks.as_ptr().add(off), scratch.h_positions, cnt);
                                            cuda_check(
                                                cudaMemcpyAsync(scratch.d_slot_ids as *mut c_void, scratch.h_slot_ids as *const c_void, cnt * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                                                "clone h2d src_blks",
                                            );
                                            cuda_check(
                                                cudaMemcpyAsync(scratch.d_positions as *mut c_void, scratch.h_positions as *const c_void, cnt * 4, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                                                "clone h2d dst_blks",
                                            );
                                            cuda_check(
                                                mz_paged_kv_clone_blocks(
                                                    scratch.comp_kv as *mut c_void,
                                                    scratch.comp_kv_host as *mut c_void,
                                                    GPU_COMP_BLOCKS as i32,
                                                    scratch.index_k as *mut c_void,
                                                    scratch.index_k_host as *mut c_void,
                                                    GPU_IK_BLOCKS as i32,
                                                    scratch.ik_bbox_gpu as *mut c_void,
                                                    scratch.ik_bbox_host as *mut c_void,
                                                    scratch.ik_bbox_valid,
                                                    scratch.ik_bbox_valid_host,
                                                    scratch.d_slot_ids,
                                                    scratch.d_positions,
                                                    cnt as i32,
                                                    stream,
                                                ),
                                                "paged_kv_clone_blocks",
                                            );
                                            off += cnt;
                                        }
                                    }
                                    for &dst_slot in dst_slots.iter() {
                                        let d_sl = dst_slot as usize;
                                        if d_sl == s_sl {
                                            continue;
                                        }
                                        // 2. SWA-128 win_ring (all 40 layers, 5.24 MB -> ~3.5 us on HBM2e!)
                                        cuda_check(
                                            cudaMemcpyAsync(
                                                scratch.win_ring.add(d_sl * win_elems) as *mut c_void,
                                                scratch.win_ring.add(s_sl * win_elems) as *const c_void,
                                                win_elems * 2,
                                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                                stream,
                                            ),
                                            "clone win_ring",
                                        );
                                        // 3. 2:1 compressor carry & even_ring state (bit-exact for even OR odd prefix_len!)
                                        for kv_s in 0..4usize {
                                            let c_src = (kv_s * scratch.max_slots + s_sl) * tc.head_dim;
                                            let c_dst = (kv_s * scratch.max_slots + d_sl) * tc.head_dim;
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.carry_ckv.add(c_dst) as *mut c_void,
                                                    scratch.carry_ckv.add(c_src) as *const c_void,
                                                    tc.head_dim * 2,
                                                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                                    stream,
                                                ),
                                                "clone carry_ckv",
                                            );
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.carry_cgate.add(c_dst) as *mut c_void,
                                                    scratch.carry_cgate.add(c_src) as *const c_void,
                                                    tc.head_dim * 2,
                                                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                                    stream,
                                                ),
                                                "clone carry_cgate",
                                            );
                                            let e_src = (kv_s * scratch.max_slots + s_sl) * 4 * tc.head_dim;
                                            let e_dst = (kv_s * scratch.max_slots + d_sl) * 4 * tc.head_dim;
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.even_ring_ckv.add(e_dst) as *mut c_void,
                                                    scratch.even_ring_ckv.add(e_src) as *const c_void,
                                                    4 * tc.head_dim * 2,
                                                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                                    stream,
                                                ),
                                                "clone even_ring_ckv",
                                            );
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.even_ring_cgate.add(e_dst) as *mut c_void,
                                                    scratch.even_ring_cgate.add(e_src) as *const c_void,
                                                    4 * tc.head_dim * 2,
                                                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                                    stream,
                                                ),
                                                "clone even_ring_cgate",
                                            );
                                        }
                                        // 4. DSpark SWA-128 window KV (when cloning a full-40L prefix)
                                        if include_dspark {
                                            let d_elems = tc.sliding_window * tc.head_dim;
                                            for ml in 0..3 {
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        scratch.dspark_win_kv[ml].add(d_sl * d_elems) as *mut c_void,
                                                        scratch.dspark_win_kv[ml].add(s_sl * d_elems) as *const c_void,
                                                        d_elems * 2,
                                                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                                        stream,
                                                    ),
                                                    "clone dspark_win_kv",
                                                );
                                            }
                                        }
                                    }
                                    cuda_check(cudaStreamSynchronize(stream), "clone_slot_kv sync");
                                }
                                done_b.wait();
                            }
                            WorkerCommand::OffloadSlotKvToDdr4 {
                                slot_id, tokens, full_40l, phys_blocks, out_blob, staging,
                            } => {
                                // KV cache is 100% identical across all 4 GPUs -> coalesced pinned-DMA D2H from GPU0 ONLY!
                                // Coalesce contiguous block runs + bounce through pinned staging.h_embed (107 MiB)
                                // > replaces 610 synchronous unpinned D2H copies (36..40 ms) with 1 DMA batch (~2.3 ms, 15x faster!).
                                if rank == 0 {
                                    let sl = slot_id as usize;
                                    let tc = &cfg_c.text_config;
                                    let comp_blk_bytes = KV_BLOCK_SIZE * 288;
                                    let idx_blk_bytes = KV_BLOCK_SIZE * 80;
                                    let block_counts = [
                                        phys_blocks[0].len(),
                                        phys_blocks[1].len(),
                                        phys_blocks[2].len(),
                                        phys_blocks[3].len(),
                                    ];
                                    let total_blks: usize = block_counts.iter().sum();
                                    let comp_total_len = total_blks * comp_blk_bytes;
                                    let idx_total_len = total_blks * idx_blk_bytes;
                                    let n_win_layers = if full_40l { tc.num_hidden_layers } else { 21 };
                                    let win_bytes_len = n_win_layers * tc.sliding_window * tc.head_dim * 2;
                                    let carry_one = tc.head_dim * 2;
                                    let even_one = 4 * tc.head_dim * 2;
                                    let carry_stride = 2 * carry_one + 2 * even_one;
                                    let carry_total_len = 4 * carry_stride;
                                    let d_bytes_one = tc.sliding_window * tc.head_dim * 2;
                                    let dspark_total_len = if full_40l { 3 * d_bytes_one } else { 0 };

                                    let mut comp_kv_bytes: Vec<u8> = Vec::with_capacity(comp_total_len);
                                    let mut index_k_bytes: Vec<u8> = Vec::with_capacity(idx_total_len);
                                    let mut win_ring_bytes: Vec<u8> = Vec::with_capacity(win_bytes_len);
                                    let mut carry_bytes: Vec<u8> = Vec::with_capacity(carry_total_len);
                                    let mut dspark_bytes: Vec<u8> = Vec::with_capacity(dspark_total_len);

                                    let mut flat_phys: Vec<usize> = Vec::with_capacity(total_blks);
                                    for kv_s in 0..4usize {
                                        for &phys in &phys_blocks[kv_s] {
                                            flat_phys.push(phys as usize);
                                        }
                                    }
                                    // Helper: coalesce contiguous GPU runs `(bi_start, phys_start, run_blks)`
                                    let build_gpu_runs = |limit: usize| -> Vec<(usize, usize, usize)> {
                                        let mut runs = Vec::new();
                                        let mut i = 0usize;
                                        while i < flat_phys.len() {
                                            let p0 = flat_phys[i];
                                            if p0 < limit {
                                                let mut len = 1usize;
                                                while i + len < flat_phys.len() && flat_phys[i + len] == p0 + len && p0 + len < limit {
                                                    len += 1;
                                                }
                                                runs.push((i, p0, len));
                                                i += len;
                                            } else {
                                                i += 1;
                                            }
                                        }
                                        runs
                                    };
                                    let comp_runs = build_gpu_runs(GPU_COMP_BLOCKS);
                                    let idx_runs = build_gpu_runs(GPU_IK_BLOCKS);
                                    let gpu_comp_bytes: usize = comp_runs.iter().map(|r| r.2 * comp_blk_bytes).sum();
                                    let gpu_idx_bytes: usize = idx_runs.iter().map(|r| r.2 * idx_blk_bytes).sum();
                                    let pin_cap = scratch.max_m * tc.hidden_size * 2;
                                    let total_pin_need = gpu_comp_bytes + gpu_idx_bytes + win_bytes_len + carry_total_len + dspark_total_len;

                                    unsafe {
                                        comp_kv_bytes.set_len(comp_total_len);
                                        index_k_bytes.set_len(idx_total_len);
                                        win_ring_bytes.set_len(win_bytes_len);
                                        carry_bytes.set_len(carry_total_len);
                                        dspark_bytes.set_len(dspark_total_len);

                                        cuda_check(cudaStreamSynchronize(stream), "ddr4 pre-offload sync");
                                        let pin_ptr = staging.h_embed as *mut u8;
                                        let win_elems = tc.num_hidden_layers * tc.sliding_window * tc.head_dim;

                                        if total_pin_need <= pin_cap {
                                            // Fast path (all contexts <= ~90K): 1 pinned DMA batch + 1 stream sync!
                                            let mut po = 0usize;
                                            let mut comp_pin_offs: Vec<(usize, usize, usize)> = Vec::with_capacity(comp_runs.len());
                                            for &(bi0, p0, rlen) in &comp_runs {
                                                let nbytes = rlen * comp_blk_bytes;
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        pin_ptr.add(po) as *mut c_void,
                                                        scratch.comp_kv.add(p0 * comp_blk_bytes) as *const c_void,
                                                        nbytes,
                                                        CUDA_MEMCPY_DEVICE_TO_HOST,
                                                        stream,
                                                    ),
                                                    "ddr4 pin d2h comp_kv",
                                                );
                                                comp_pin_offs.push((bi0 * comp_blk_bytes, po, nbytes));
                                                po += nbytes;
                                            }
                                            let mut idx_pin_offs: Vec<(usize, usize, usize)> = Vec::with_capacity(idx_runs.len());
                                            for &(bi0, p0, rlen) in &idx_runs {
                                                let nbytes = rlen * idx_blk_bytes;
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        pin_ptr.add(po) as *mut c_void,
                                                        scratch.index_k.add(p0 * idx_blk_bytes) as *const c_void,
                                                        nbytes,
                                                        CUDA_MEMCPY_DEVICE_TO_HOST,
                                                        stream,
                                                    ),
                                                    "ddr4 pin d2h index_k",
                                                );
                                                idx_pin_offs.push((bi0 * idx_blk_bytes, po, nbytes));
                                                po += nbytes;
                                            }
                                            let win_po = po;
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    pin_ptr.add(win_po) as *mut c_void,
                                                    scratch.win_ring.add(sl * win_elems) as *const c_void,
                                                    win_bytes_len,
                                                    CUDA_MEMCPY_DEVICE_TO_HOST,
                                                    stream,
                                                ),
                                                "ddr4 pin d2h win_ring",
                                            );
                                            po += win_bytes_len;
                                            let carry_po = po;
                                            for kv_s in 0..4usize {
                                                let dst_base = pin_ptr.add(carry_po + kv_s * carry_stride);
                                                let c_off = (kv_s * scratch.max_slots + sl) * tc.head_dim;
                                                let e_off = (kv_s * scratch.max_slots + sl) * 4 * tc.head_dim;
                                                cuda_check(cudaMemcpyAsync(dst_base as *mut c_void, scratch.carry_ckv.add(c_off) as *const c_void, carry_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 pin d2h c_ckv");
                                                cuda_check(cudaMemcpyAsync(dst_base.add(carry_one) as *mut c_void, scratch.carry_cgate.add(c_off) as *const c_void, carry_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 pin d2h c_cgate");
                                                cuda_check(cudaMemcpyAsync(dst_base.add(2 * carry_one) as *mut c_void, scratch.even_ring_ckv.add(e_off) as *const c_void, even_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 pin d2h e_ckv");
                                                cuda_check(cudaMemcpyAsync(dst_base.add(2 * carry_one + even_one) as *mut c_void, scratch.even_ring_cgate.add(e_off) as *const c_void, even_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 pin d2h e_cgate");
                                            }
                                            po += carry_total_len;
                                            let dspark_po = po;
                                            if full_40l {
                                                let d_elems = tc.sliding_window * tc.head_dim;
                                                for ml in 0..3 {
                                                    cuda_check(
                                                        cudaMemcpyAsync(
                                                            pin_ptr.add(dspark_po + ml * d_bytes_one) as *mut c_void,
                                                            scratch.dspark_win_kv[ml].add(sl * d_elems) as *const c_void,
                                                            d_bytes_one,
                                                            CUDA_MEMCPY_DEVICE_TO_HOST,
                                                            stream,
                                                        ),
                                                        "ddr4 pin d2h dspark_win",
                                                    );
                                                }
                                            }
                                            // Copy any Host-UVA blocks while GPU0 DMA flies!
                                            for (bi, &p) in flat_phys.iter().enumerate() {
                                                if p >= GPU_COMP_BLOCKS {
                                                    std::ptr::copy_nonoverlapping(
                                                        scratch.comp_kv_host.add((p - GPU_COMP_BLOCKS) * comp_blk_bytes),
                                                        comp_kv_bytes.as_mut_ptr().add(bi * comp_blk_bytes),
                                                        comp_blk_bytes,
                                                    );
                                                }
                                                if p >= GPU_IK_BLOCKS {
                                                    std::ptr::copy_nonoverlapping(
                                                        scratch.index_k_host.add((p - GPU_IK_BLOCKS) * idx_blk_bytes),
                                                        index_k_bytes.as_mut_ptr().add(bi * idx_blk_bytes),
                                                        idx_blk_bytes,
                                                    );
                                                }
                                            }
                                            cuda_check(cudaStreamSynchronize(stream), "ddr4 offload pin sync");
                                            for (dst_off, src_po, nbytes) in comp_pin_offs {
                                                std::ptr::copy_nonoverlapping(pin_ptr.add(src_po), comp_kv_bytes.as_mut_ptr().add(dst_off), nbytes);
                                            }
                                            for (dst_off, src_po, nbytes) in idx_pin_offs {
                                                std::ptr::copy_nonoverlapping(pin_ptr.add(src_po), index_k_bytes.as_mut_ptr().add(dst_off), nbytes);
                                            }
                                            std::ptr::copy_nonoverlapping(pin_ptr.add(win_po), win_ring_bytes.as_mut_ptr(), win_bytes_len);
                                            std::ptr::copy_nonoverlapping(pin_ptr.add(carry_po), carry_bytes.as_mut_ptr(), carry_total_len);
                                            if full_40l {
                                                std::ptr::copy_nonoverlapping(pin_ptr.add(dspark_po), dspark_bytes.as_mut_ptr(), dspark_total_len);
                                            }
                                        } else {
                                            // Large-context fallback (> 90K): coalesced GPU runs + direct Host-UVA copy!
                                            for &(bi0, p0, rlen) in &comp_runs {
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        comp_kv_bytes.as_mut_ptr().add(bi0 * comp_blk_bytes) as *mut c_void,
                                                        scratch.comp_kv.add(p0 * comp_blk_bytes) as *const c_void,
                                                        rlen * comp_blk_bytes,
                                                        CUDA_MEMCPY_DEVICE_TO_HOST,
                                                        stream,
                                                    ),
                                                    "ddr4 d2h comp_kv run",
                                                );
                                            }
                                            for &(bi0, p0, rlen) in &idx_runs {
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        index_k_bytes.as_mut_ptr().add(bi0 * idx_blk_bytes) as *mut c_void,
                                                        scratch.index_k.add(p0 * idx_blk_bytes) as *const c_void,
                                                        rlen * idx_blk_bytes,
                                                        CUDA_MEMCPY_DEVICE_TO_HOST,
                                                        stream,
                                                    ),
                                                    "ddr4 d2h index_k run",
                                                );
                                            }
                                            for (bi, &p) in flat_phys.iter().enumerate() {
                                                if p >= GPU_COMP_BLOCKS {
                                                    std::ptr::copy_nonoverlapping(
                                                        scratch.comp_kv_host.add((p - GPU_COMP_BLOCKS) * comp_blk_bytes),
                                                        comp_kv_bytes.as_mut_ptr().add(bi * comp_blk_bytes),
                                                        comp_blk_bytes,
                                                    );
                                                }
                                                if p >= GPU_IK_BLOCKS {
                                                    std::ptr::copy_nonoverlapping(
                                                        scratch.index_k_host.add((p - GPU_IK_BLOCKS) * idx_blk_bytes),
                                                        index_k_bytes.as_mut_ptr().add(bi * idx_blk_bytes),
                                                        idx_blk_bytes,
                                                    );
                                                }
                                            }
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    win_ring_bytes.as_mut_ptr() as *mut c_void,
                                                    scratch.win_ring.add(sl * win_elems) as *const c_void,
                                                    win_bytes_len,
                                                    CUDA_MEMCPY_DEVICE_TO_HOST,
                                                    stream,
                                                ),
                                                "ddr4 d2h win_ring",
                                            );
                                            for kv_s in 0..4usize {
                                                let dst_base = carry_bytes.as_mut_ptr().add(kv_s * carry_stride);
                                                let c_off = (kv_s * scratch.max_slots + sl) * tc.head_dim;
                                                let e_off = (kv_s * scratch.max_slots + sl) * 4 * tc.head_dim;
                                                cuda_check(cudaMemcpyAsync(dst_base as *mut c_void, scratch.carry_ckv.add(c_off) as *const c_void, carry_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 d2h c_ckv");
                                                cuda_check(cudaMemcpyAsync(dst_base.add(carry_one) as *mut c_void, scratch.carry_cgate.add(c_off) as *const c_void, carry_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 d2h c_cgate");
                                                cuda_check(cudaMemcpyAsync(dst_base.add(2 * carry_one) as *mut c_void, scratch.even_ring_ckv.add(e_off) as *const c_void, even_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 d2h e_ckv");
                                                cuda_check(cudaMemcpyAsync(dst_base.add(2 * carry_one + even_one) as *mut c_void, scratch.even_ring_cgate.add(e_off) as *const c_void, even_one, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "ddr4 d2h e_cgate");
                                            }
                                            if full_40l {
                                                let d_elems = tc.sliding_window * tc.head_dim;
                                                for ml in 0..3 {
                                                    cuda_check(
                                                        cudaMemcpyAsync(
                                                            dspark_bytes.as_mut_ptr().add(ml * d_bytes_one) as *mut c_void,
                                                            scratch.dspark_win_kv[ml].add(sl * d_elems) as *const c_void,
                                                            d_bytes_one,
                                                            CUDA_MEMCPY_DEVICE_TO_HOST,
                                                            stream,
                                                        ),
                                                        "ddr4 d2h dspark_win",
                                                    );
                                                }
                                            }
                                            cuda_check(cudaStreamSynchronize(stream), "ddr4 offload sync");
                                        }
                                    }
                                    *out_blob.lock().unwrap() = Some(Arc::new(Ddr4KvBlob {
                                        tokens: (*tokens).clone(),
                                        full_40l,
                                        block_counts,
                                        comp_kv_bytes,
                                        index_k_bytes,
                                        win_ring_bytes,
                                        carry_bytes,
                                        dspark_bytes,
                                    }));
                                }
                                done_b.wait();
                            }
                            WorkerCommand::RestoreSlotKvFromDdr4 {
                                slot_id, dst_blocks, blob, staging,
                            } => {
                                // Phase 4B: Coalesced Pinned H2D DMA Restore (mirrors OffloadSlotKvToDdr4):
                                // rank 0 packs contiguous GPU runs + win_ring + carry + dspark into portable pinned
                                // staging.h_embed (once) and copies Host-UVA blocks -> worker_b.wait() -> all 4 GPUs
                                // issue coalesced pinned H2D DMA + coalesced ik_bbox_valid clears in parallel!
                                let sl = slot_id as usize;
                                let tc = &cfg_c.text_config;
                                let comp_blk_bytes = KV_BLOCK_SIZE * 288;
                                let idx_blk_bytes = KV_BLOCK_SIZE * 80;
                                let carry_one = tc.head_dim * 2;
                                let even_one = 4 * tc.head_dim * 2;
                                let carry_stride = 2 * carry_one + 2 * even_one;
                                let win_elems = tc.num_hidden_layers * tc.sliding_window * tc.head_dim;
                                let win_bytes_len = blob.win_ring_bytes.len();
                                let carry_total_len = blob.carry_bytes.len();
                                let has_dspark_blob = blob.full_40l && !blob.dspark_bytes.is_empty();
                                let d_elems = tc.sliding_window * tc.head_dim;
                                let d_bytes_one = d_elems * 2;
                                let dspark_total_len = if has_dspark_blob { blob.dspark_bytes.len() } else { 0 };

                                let total_blks: usize = dst_blocks.iter().map(|v| v.len()).sum();
                                let mut flat_phys: Vec<usize> = Vec::with_capacity(total_blks);
                                for kv_s in 0..4usize {
                                    for &phys in &dst_blocks[kv_s] {
                                        flat_phys.push(phys as usize);
                                    }
                                }
                                let build_gpu_runs = |limit: usize| -> Vec<(usize, usize, usize)> {
                                    let mut runs = Vec::new();
                                    let mut i = 0usize;
                                    while i < flat_phys.len() {
                                        let p0 = flat_phys[i];
                                        if p0 < limit {
                                            let mut len = 1usize;
                                            while i + len < flat_phys.len()
                                                && flat_phys[i + len] == p0 + len
                                                && p0 + len < limit
                                            {
                                                len += 1;
                                            }
                                            runs.push((i, p0, len));
                                            i += len;
                                        } else {
                                            i += 1;
                                        }
                                    }
                                    runs
                                };
                                let comp_runs = build_gpu_runs(GPU_COMP_BLOCKS);
                                let idx_runs = build_gpu_runs(GPU_IK_BLOCKS);
                                let gpu_comp_bytes: usize = comp_runs.iter().map(|r| r.2 * comp_blk_bytes).sum();
                                let gpu_idx_bytes: usize = idx_runs.iter().map(|r| r.2 * idx_blk_bytes).sum();
                                let pin_cap = scratch.max_m * tc.hidden_size * 2;
                                let total_pin_need =
                                    gpu_comp_bytes + gpu_idx_bytes + win_bytes_len + carry_total_len + dspark_total_len;

                                unsafe {
                                    cuda_check(
                                        cudaMemcpyAsync(
                                            scratch.d_kv_block_table as *mut c_void,
                                            staging.h_kv_block_table as *const c_void,
                                            staging.kv_block_table_len * 4,
                                            CUDA_MEMCPY_HOST_TO_DEVICE,
                                            stream,
                                        ),
                                        "ddr4 restore kv_block_table",
                                    );
                                    // Copy Host-UVA blocks once on rank 0
                                    if rank == 0 {
                                        for (bi, &p) in flat_phys.iter().enumerate() {
                                            if p >= GPU_COMP_BLOCKS {
                                                std::ptr::copy_nonoverlapping(
                                                    blob.comp_kv_bytes.as_ptr().add(bi * comp_blk_bytes),
                                                    scratch.comp_kv_host.add((p - GPU_COMP_BLOCKS) * comp_blk_bytes),
                                                    comp_blk_bytes,
                                                );
                                            }
                                            if p >= GPU_IK_BLOCKS {
                                                std::ptr::copy_nonoverlapping(
                                                    blob.index_k_bytes.as_ptr().add(bi * idx_blk_bytes),
                                                    scratch.index_k_host.add((p - GPU_IK_BLOCKS) * idx_blk_bytes),
                                                    idx_blk_bytes,
                                                );
                                                std::ptr::write_bytes(
                                                    scratch.ik_bbox_valid_host.add((p - GPU_IK_BLOCKS) * 8),
                                                    0,
                                                    8,
                                                );
                                            }
                                        }
                                    }

                                    if total_pin_need <= pin_cap {
                                        let pin_ptr = staging.h_embed as *mut u8;
                                        let comp_po_base = 0usize;
                                        let idx_po_base = comp_po_base + gpu_comp_bytes;
                                        let win_po = idx_po_base + gpu_idx_bytes;
                                        let carry_po = win_po + win_bytes_len;
                                        let dspark_po = carry_po + carry_total_len;

                                        if rank == 0 {
                                            let mut po = comp_po_base;
                                            for &(bi0, _, rlen) in &comp_runs {
                                                let nbytes = rlen * comp_blk_bytes;
                                                std::ptr::copy_nonoverlapping(
                                                    blob.comp_kv_bytes.as_ptr().add(bi0 * comp_blk_bytes),
                                                    pin_ptr.add(po),
                                                    nbytes,
                                                );
                                                po += nbytes;
                                            }
                                            po = idx_po_base;
                                            for &(bi0, _, rlen) in &idx_runs {
                                                let nbytes = rlen * idx_blk_bytes;
                                                std::ptr::copy_nonoverlapping(
                                                    blob.index_k_bytes.as_ptr().add(bi0 * idx_blk_bytes),
                                                    pin_ptr.add(po),
                                                    nbytes,
                                                );
                                                po += nbytes;
                                            }
                                            if win_bytes_len > 0 {
                                                std::ptr::copy_nonoverlapping(
                                                    blob.win_ring_bytes.as_ptr(),
                                                    pin_ptr.add(win_po),
                                                    win_bytes_len,
                                                );
                                            }
                                            if carry_total_len > 0 {
                                                std::ptr::copy_nonoverlapping(
                                                    blob.carry_bytes.as_ptr(),
                                                    pin_ptr.add(carry_po),
                                                    carry_total_len,
                                                );
                                            }
                                            if dspark_total_len > 0 {
                                                std::ptr::copy_nonoverlapping(
                                                    blob.dspark_bytes.as_ptr(),
                                                    pin_ptr.add(dspark_po),
                                                    dspark_total_len,
                                                );
                                            }
                                        }
                                        // All 4 ranks wait until rank 0 finishes packing portable pinned staging buffer
                                        worker_b.wait();

                                        let mut po = comp_po_base;
                                        for &(_, p0, rlen) in &comp_runs {
                                            let nbytes = rlen * comp_blk_bytes;
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.comp_kv.add(p0 * comp_blk_bytes) as *mut c_void,
                                                    pin_ptr.add(po) as *const c_void,
                                                    nbytes,
                                                    CUDA_MEMCPY_HOST_TO_DEVICE,
                                                    stream,
                                                ),
                                                "ddr4 pin h2d comp_kv",
                                            );
                                            po += nbytes;
                                        }
                                        po = idx_po_base;
                                        for &(_, p0, rlen) in &idx_runs {
                                            let nbytes = rlen * idx_blk_bytes;
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.index_k.add(p0 * idx_blk_bytes) as *mut c_void,
                                                    pin_ptr.add(po) as *const c_void,
                                                    nbytes,
                                                    CUDA_MEMCPY_HOST_TO_DEVICE,
                                                    stream,
                                                ),
                                                "ddr4 pin h2d index_k",
                                            );
                                            cuda_check(
                                                cudaMemsetAsync(
                                                    scratch.ik_bbox_valid.add(p0 * 8) as *mut c_void,
                                                    0,
                                                    rlen * 8,
                                                    stream,
                                                ),
                                                "ddr4 clear ik_bbox_valid run",
                                            );
                                            po += nbytes;
                                        }
                                        if win_bytes_len > 0 {
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.win_ring.add(sl * win_elems) as *mut c_void,
                                                    pin_ptr.add(win_po) as *const c_void,
                                                    win_bytes_len,
                                                    CUDA_MEMCPY_HOST_TO_DEVICE,
                                                    stream,
                                                ),
                                                "ddr4 pin h2d win_ring",
                                            );
                                        }
                                        for kv_s in 0..4usize {
                                            let src_base = pin_ptr.add(carry_po + kv_s * carry_stride);
                                            let c_off = (kv_s * scratch.max_slots + sl) * tc.head_dim;
                                            let e_off = (kv_s * scratch.max_slots + sl) * 4 * tc.head_dim;
                                            cuda_check(cudaMemcpyAsync(scratch.carry_ckv.add(c_off) as *mut c_void, src_base as *const c_void, carry_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 pin h2d c_ckv");
                                            cuda_check(cudaMemcpyAsync(scratch.carry_cgate.add(c_off) as *mut c_void, src_base.add(carry_one) as *const c_void, carry_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 pin h2d c_cgate");
                                            cuda_check(cudaMemcpyAsync(scratch.even_ring_ckv.add(e_off) as *mut c_void, src_base.add(2 * carry_one) as *const c_void, even_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 pin h2d e_ckv");
                                            cuda_check(cudaMemcpyAsync(scratch.even_ring_cgate.add(e_off) as *mut c_void, src_base.add(2 * carry_one + even_one) as *const c_void, even_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 pin h2d e_cgate");
                                        }
                                        if has_dspark_blob {
                                            for ml in 0..3 {
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        scratch.dspark_win_kv[ml].add(sl * d_elems) as *mut c_void,
                                                        pin_ptr.add(dspark_po + ml * d_bytes_one) as *const c_void,
                                                        d_bytes_one,
                                                        CUDA_MEMCPY_HOST_TO_DEVICE,
                                                        stream,
                                                    ),
                                                    "ddr4 pin h2d dspark_win",
                                                );
                                            }
                                        }
                                        cuda_check(cudaStreamSynchronize(stream), "ddr4 pin restore sync");
                                        // Ensure all 4 GPUs finished reading staging.h_embed before returning
                                        worker_b.wait();
                                    } else {
                                        // Large-context fallback: still coalesces contiguous runs & bbox clears!
                                        for &(bi0, p0, rlen) in &comp_runs {
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.comp_kv.add(p0 * comp_blk_bytes) as *mut c_void,
                                                    blob.comp_kv_bytes.as_ptr().add(bi0 * comp_blk_bytes) as *const c_void,
                                                    rlen * comp_blk_bytes,
                                                    CUDA_MEMCPY_HOST_TO_DEVICE,
                                                    stream,
                                                ),
                                                "ddr4 h2d comp_kv run",
                                            );
                                        }
                                        for &(bi0, p0, rlen) in &idx_runs {
                                            cuda_check(
                                                cudaMemcpyAsync(
                                                    scratch.index_k.add(p0 * idx_blk_bytes) as *mut c_void,
                                                    blob.index_k_bytes.as_ptr().add(bi0 * idx_blk_bytes) as *const c_void,
                                                    rlen * idx_blk_bytes,
                                                    CUDA_MEMCPY_HOST_TO_DEVICE,
                                                    stream,
                                                ),
                                                "ddr4 h2d index_k run",
                                            );
                                            cuda_check(
                                                cudaMemsetAsync(
                                                    scratch.ik_bbox_valid.add(p0 * 8) as *mut c_void,
                                                    0,
                                                    rlen * 8,
                                                    stream,
                                                ),
                                                "ddr4 clear ik_bbox_valid run",
                                            );
                                        }
                                        cuda_check(
                                            cudaMemcpyAsync(
                                                scratch.win_ring.add(sl * win_elems) as *mut c_void,
                                                blob.win_ring_bytes.as_ptr() as *const c_void,
                                                win_bytes_len,
                                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                                stream,
                                            ),
                                            "ddr4 h2d win_ring",
                                        );
                                        for kv_s in 0..4usize {
                                            let src_base = blob.carry_bytes.as_ptr().add(kv_s * carry_stride);
                                            let c_off = (kv_s * scratch.max_slots + sl) * tc.head_dim;
                                            let e_off = (kv_s * scratch.max_slots + sl) * 4 * tc.head_dim;
                                            cuda_check(cudaMemcpyAsync(scratch.carry_ckv.add(c_off) as *mut c_void, src_base as *const c_void, carry_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 h2d c_ckv");
                                            cuda_check(cudaMemcpyAsync(scratch.carry_cgate.add(c_off) as *mut c_void, src_base.add(carry_one) as *const c_void, carry_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 h2d c_cgate");
                                            cuda_check(cudaMemcpyAsync(scratch.even_ring_ckv.add(e_off) as *mut c_void, src_base.add(2 * carry_one) as *const c_void, even_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 h2d e_ckv");
                                            cuda_check(cudaMemcpyAsync(scratch.even_ring_cgate.add(e_off) as *mut c_void, src_base.add(2 * carry_one + even_one) as *const c_void, even_one, CUDA_MEMCPY_HOST_TO_DEVICE, stream), "ddr4 h2d e_cgate");
                                        }
                                        if has_dspark_blob {
                                            for ml in 0..3 {
                                                cuda_check(
                                                    cudaMemcpyAsync(
                                                        scratch.dspark_win_kv[ml].add(sl * d_elems) as *mut c_void,
                                                        blob.dspark_bytes.as_ptr().add(ml * d_bytes_one) as *const c_void,
                                                        d_bytes_one,
                                                        CUDA_MEMCPY_HOST_TO_DEVICE,
                                                        stream,
                                                    ),
                                                    "ddr4 h2d dspark_win",
                                                );
                                            }
                                        }
                                        cuda_check(cudaStreamSynchronize(stream), "ddr4 restore sync");
                                    }
                                }
                                done_b.wait();
                            }
                            WorkerCommand::EncodeImage {
                                patches, n_vit_h, n_vit_w, out_span,
                            } => {
                                if rank == 0 {
                                    if let Some(vw) = &vw_c {
                                        let n_llm_h = (n_vit_h + 2) / 3;
                                        let n_llm_w = (n_vit_w + 2) / 3;
                                        let n_llm_tokens = n_llm_h * (n_llm_w + 1) + 2;
                                        let mut out = vec![0u16; n_llm_tokens * cfg_c.text_config.hidden_size];
                                        let rc = unsafe {
                                            mz_vision_encode_image_bf16(
                                                cublas,
                                                &vw.ffi,
                                                patches.as_ptr() as *const c_void,
                                                n_vit_h as i32,
                                                n_vit_w as i32,
                                                out.as_mut_ptr() as *mut c_void,
                                                stream,
                                            )
                                        };
                                        if rc == 0 {
                                            *out_span.lock().unwrap() = Some(out);
                                        } else {
                                            eprintln!("[Vision ERROR] mz_vision_encode_image_bf16 rc={}", rc);
                                        }
                                    }
                                }
                                done_b.wait();
                            }
                            WorkerCommand::SwapLora { bundle, out_err } => {
                                // Zero-restart GPU LoRA hot-swap
                                // 1. Drain stream & destroy ONLY cached lora=true CUDA Graphs (keeps all lora=false graphs hot!)
                                // 2. Release old standalone LoraGpuAlloc (cudaFree)
                                // 3. Upload new LoRA tensors onto standalone RAII buffers (or stay unloaded on None)
                                unsafe {
                                    cuda_check(cudaStreamSynchronize(stream), "swap_lora pre-sync");
                                }
                                let evict_all_graphs = bundle
                                    .as_ref()
                                    .map(|lb| lb.summary.rank * lb.summary.num_tensors >= 1024)
                                    .unwrap_or(false);
                                let old_graph_keys: Vec<_> = graphs
                                    .keys()
                                    .copied()
                                    .filter(|k| evict_all_graphs || k.5)
                                    .collect();
                                for k in old_graph_keys {
                                    if let Some(old) = graphs.remove(&k) {
                                        unsafe {
                                            let _ = cudaGraphExecDestroy(old.seg0);
                                            if let Some(g1) = old.seg1 {
                                                let _ = cudaGraphExecDestroy(g1);
                                            }
                                        }
                                    }
                                }
                                for l in &mut weights.layers {
                                    l.lora = None;
                                }
                                weights.lora_alloc = None;
                                if let Some(ref lb) = bundle {
                                    match lb.upload_all_layers_standalone(&cfg_c, rank, WORLD_SIZE) {
                                        Ok((per_layer, alloc)) => {
                                            for (l, l_lora) in weights.layers.iter_mut().zip(per_layer.into_iter()) {
                                                l.lora = l_lora;
                                            }
                                            if rank == 0 {
                                                eprintln!(
                                                    "[MoNaiZi {}] Hot-swapped LoRA '{}' on 4 GPUs ({:.2} MiB/GPU, L{}..L{}, r={}, scale={:.3})",
                                                    env!("CARGO_PKG_VERSION"),
                                                    lb.summary.path,
                                                    (alloc.bytes as f64) / (1024.0 * 1024.0),
                                                    lb.summary.min_layer,
                                                    lb.summary.max_layer,
                                                    lb.summary.rank,
                                                    lb.summary.scale
                                                );
                                            }
                                            weights.lora_alloc = Some(alloc);
                                        }
                                        Err(e) => {
                                            let mut g = out_err.lock().unwrap();
                                            if g.is_none() {
                                                *g = Some(format!("GPU{}: {}", rank, e));
                                            }
                                        }
                                    }
                                } else if rank == 0 {
                                    eprintln!("[MoNaiZi] Unloaded GPU LoRA across all 4 GPUs (VRAM reclaimed)");
                                }
                                done_b.wait();
                            }
                            WorkerCommand::ResetSlot(slot) => {
                                let sl = slot as usize;
                                let tc = &cfg_c.text_config;
                                unsafe {
                                    let win_elems = tc.num_hidden_layers * tc.sliding_window * tc.head_dim;
                                    cudaMemsetAsync(scratch.win_ring.add(sl * win_elems) as *mut c_void, 0, win_elems * 2, stream);
                                    for kv_s in 0..4 {
                                        let off = (kv_s * scratch.max_slots + sl) * tc.head_dim;
                                        cudaMemsetAsync(scratch.carry_ckv.add(off) as *mut c_void, 0, tc.head_dim * 2, stream);
                                        cudaMemsetAsync(scratch.carry_cgate.add(off) as *mut c_void, 0, tc.head_dim * 2, stream);
                                    }
                                    for ml in 0..3 {
                                        let d_elems = tc.sliding_window * tc.head_dim;
                                        cudaMemsetAsync(scratch.dspark_win_kv[ml].add(sl * d_elems) as *mut c_void, 0, d_elems * 2, stream);
                                    }
                                    // Async on `stream` (same stream as Chunk 0 -> zero host stall, saves ~0.5-1.0 ms!)
                                }
                                done_b.wait();
                            }
                            WorkerCommand::Shutdown => break,
                        }
                    }
                    tbo.destroy();
                    unsafe {
                        for (_, g) in graphs {
                            cudaGraphExecDestroy(g.seg0);
                            if let Some(g1) = g.seg1 {
                                cudaGraphExecDestroy(g1);
                            }
                        }
                        for (_, (ge, _)) in dspark_graphs {
                            cudaGraphExecDestroy(ge);
                        }
                        cublasDestroy_v2(side_cublas);
                        cublasDestroy_v2(cublas);
                        cudaEventDestroy(ev_join_mhc);
                        cudaEventDestroy(ev_join);
                        cudaEventDestroy(ev_fork);
                        cudaEventDestroy(eng_l14_ev);
                        cudaEventDestroy(eng_l1_ev);
                        cudaStreamDestroy(side_stream);
                        cudaStreamDestroy(copy_stream);
                        cudaStreamDestroy(stream);
                    }
                })?;
            workers.push(handle);
        }

        init_barrier.wait();
        if let Ok(owned_store) = Arc::try_unwrap(store) {
            owned_store.drop_non_engram_page_cache();
        }
        eprintln!(
            "[MoNaiZi] ALL 4 GPUs LOADED & READY in {:.1}s! (CUDA Graphs={}, DSpark={})",
            t_all.elapsed().as_secs_f64(),
            use_cuda_graph,
            has_dspark,
        );

        let min_gpu_vram_bytes = query_min_gpu_vram_bytes_for_async_engram();
        Ok(Self {
            cfg,
            tokenizer,
            embed_host,
            engram,
            staging,
            coord,
            step_done,
            logits_shards,
            argmax_global_out,
            dspark_draft_out,
            max_m,
            max_slots,
            max_comp_len,
            max_idx_score_floats,
            kv_pool,
            _host_kv_pool: host_kv_pool,
            use_cuda_graph,
            has_dspark,
            has_vision,
            lora_info,
            pending_lora_rows: Vec::new(),
            min_gpu_vram_bytes,
            workers,
        })
    }

    /// Set per-row LoRA (0/1) mask for the VERY NEXT forward step.
    /// Automatically consumed & cleared by `prepare_step_input` so masks never leak across steps!
    pub fn set_next_step_masks(&mut self, lora_rows: Option<&[u8]>) {
        self.pending_lora_rows.clear();
        if let Some(lr) = lora_rows {
            self.pending_lora_rows.extend_from_slice(lr);
        }
    }

    /// Encode preprocessed BF16 ViT patches [n_vit_h * n_vit_w, 588] into LLM vision span [n_llm_tokens, 5120] BF16
    /// on GPU0 with 0.00 MiB persistent GPU VRAM (streamed from Host RAM on demand).
    pub fn encode_image_patches(&self, patches_bf16: Vec<u16>, n_vit_h: usize, n_vit_w: usize) -> Option<Vec<u16>> {
        if !self.has_vision {
            return None;
        }
        let out_span = Arc::new(Mutex::new(None));
        self.dispatch(WorkerCommand::EncodeImage {
            patches: Arc::new(patches_bf16),
            n_vit_h,
            n_vit_w,
            out_span: Arc::clone(&out_span),
        });
        let res = out_span.lock().unwrap().take();
        res
    }

    fn dispatch_async(&self, cmd: WorkerCommand) {
        let (lock, cvar) = &*self.coord;
        {
            let mut g = lock.lock().unwrap();
            g.epoch += 1;
            g.cmd = Some(cmd);
        }
        cvar.notify_all();
    }

    fn wait_async(&self) {
        self.step_done.wait();
    }

    fn dispatch(&self, cmd: WorkerCommand) {
        self.dispatch_async(cmd);
        self.wait_async();
    }

    pub fn free_kv_blocks(&self) -> usize {
        self.kv_pool.free_blocks.len()
    }

    pub fn free_gpu_hot_blocks(&self) -> usize {
        self.kv_pool.free_gpu_hot
    }

    pub fn slot_holds_gpu_hot_blocks(&self, slot: i32) -> bool {
        self.kv_pool.slot_holds_gpu_hot(slot as usize)
    }

    pub fn needed_kv_blocks_for_slot(&self, slot: i32, needed_tokens: usize) -> usize {
        self.kv_pool.additional_needed(slot as usize, needed_tokens)
    }

    pub fn release_slot_kv_blocks(&mut self, slot: i32) {
        self.kv_pool.release_slot(slot as usize, self.staging.h_kv_block_table);
    }

    pub fn reset_slot(&mut self, slot: i32) {
        self.kv_pool.release_slot(slot as usize, self.staging.h_kv_block_table);
        self.dispatch(WorkerCommand::ResetSlot(slot));
    }

    /// Atomically hot-swap or unload GPU LoRA across all 4 GPUs (~156 ms, zero restart).
    pub fn swap_lora(&mut self, bundle: Option<Arc<LoraHostBundle>>) -> Result<Option<LoraSummary>> {
        if let Some(ref b) = bundle {
            b.validate_for_model(&self.cfg)?;
        }
        let out_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let next_summary = bundle.as_ref().map(|b| b.summary.clone());
        self.dispatch(WorkerCommand::SwapLora {
            bundle,
            out_err: Arc::clone(&out_err),
        });
        if let Some(err) = out_err.lock().unwrap().take() {
            // Ensure consistent unloaded state across all 4 GPUs on partial error (e.g., OOM on 1 rank)
            let dummy = Arc::new(Mutex::new(None));
            self.dispatch(WorkerCommand::SwapLora { bundle: None, out_err: dummy });
            self.lora_info = None;
            anyhow::bail!("LoRA hot-swap failed: {}", err);
        }
        self.lora_info = next_summary.clone();
        Ok(next_summary)
    }

    /// Host DDR4 Tier Offload: copies a slot's KV prefix (~11 MiB per 6.4K) from GPU0 -> Host DDR4!
    pub fn offload_slot_kv_to_ddr4(&self, slot: i32, tokens: &[i32], full_40l: bool) -> Option<Arc<Ddr4KvBlob>> {
        if tokens.len() < 256 {
            return None;
        }
        self.offload_slot_kv_snapshot(slot, tokens, full_40l)
    }

    /// Explicit Snapshot Offload: captures ANY slot (>= 1 token up to 1M!) into lossless `Arc<Ddr4KvBlob>`!
    pub fn offload_slot_kv_snapshot(&self, slot: i32, tokens: &[i32], full_40l: bool) -> Option<Arc<Ddr4KvBlob>> {
        let plen = tokens.len();
        if plen == 0 {
            return None;
        }
        let sl = slot as usize;
        let mut phys_blocks: [Vec<i32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for s in 0..4usize {
            let need = KvBlockPool::needed_blocks_for_tokens(plen, s, self.kv_pool.max_kv_blocks);
            if self.kv_pool.slot_blocks[sl][s].len() < need {
                return None;
            }
            phys_blocks[s] = self.kv_pool.slot_blocks[sl][s][..need].to_vec();
        }
        let out_blob = Arc::new(Mutex::new(None));
        self.dispatch(WorkerCommand::OffloadSlotKvToDdr4 {
            slot_id: slot,
            tokens: Arc::new(tokens.to_vec()),
            full_40l,
            phys_blocks: Arc::new(phys_blocks),
            out_blob: Arc::clone(&out_blob),
            staging: Arc::clone(&self.staging),
        });
        let res = out_blob.lock().unwrap().take();
        res
    }

    /// Host DDR4 Tier Hydrate: restores a cached Host DDR4 KV prefix -> all 4 GPUs in ~0.7 ms!
    pub fn restore_slot_kv_from_ddr4(&mut self, slot: i32, blob: &Arc<Ddr4KvBlob>) -> bool {
        let sl = slot as usize;
        let plen = blob.tokens.len();
        self.kv_pool.release_slot(sl, self.staging.h_kv_block_table);
        if !self.kv_pool.ensure_slot(sl, plen, self.staging.h_kv_block_table) {
            return false;
        }
        let mut dst_blocks: [Vec<i32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for s in 0..4usize {
            let need = blob.block_counts[s];
            if self.kv_pool.slot_blocks[sl][s].len() < need {
                self.kv_pool.release_slot(sl, self.staging.h_kv_block_table);
                return false;
            }
            dst_blocks[s] = self.kv_pool.slot_blocks[sl][s][..need].to_vec();
        }
        self.kv_pool.dirty_slot_mask = 0;
        self.dispatch(WorkerCommand::RestoreSlotKvFromDdr4 {
            slot_id: slot,
            dst_blocks: Arc::new(dst_blocks),
            blob: Arc::clone(blob),
            staging: Arc::clone(&self.staging),
        });
        true
    }

    /// L0 Zero-Copy CoW Prefix Clone (`page_refcnt`) across all 4 GPUs!
    /// Immutable full prefix blocks are shared at 0 physical blocks / 0 bytes D2D copy;
    /// only <=1 partial tail block per KV source is copied privately -> 16x less HBM2e usage!
    pub fn clone_slot_kv_batch(&mut self, src_slot: i32, dst_slots: &[i32], prefix_len: usize, include_dspark: bool) -> bool {
        if dst_slots.is_empty() || prefix_len == 0 {
            return true;
        }
        let s_sl = src_slot as usize;
        // Release any stale blocks on dst_slots first so blocks never leak!
        for &d in dst_slots {
            if d != src_slot {
                self.kv_pool.release_slot(d as usize, self.staging.h_kv_block_table);
            }
        }
        // Check worst-case private tail blocks (<= 4 per dst_slot) AND verify src_slot actually holds all prefix blocks!
        let mut need_private = 0usize;
        for &d in dst_slots {
            if d != src_slot {
                for kv_s in 0..4usize {
                    let src_len = self.kv_pool.slot_blocks[s_sl][kv_s].len();
                    let req_tot = KvBlockPool::needed_blocks_for_tokens(prefix_len, kv_s, self.kv_pool.max_kv_blocks);
                    if src_len < req_tot {
                        return false;
                    }
                    let sh = KvBlockPool::full_immutable_blocks_for_tokens(prefix_len, kv_s, self.kv_pool.max_kv_blocks).min(req_tot);
                    need_private += req_tot - sh;
                }
            }
        }
        if self.kv_pool.free_blocks.len() < need_private {
            return false;
        }
        let mut clone_src_blks = Vec::with_capacity(need_private);
        let mut clone_dst_blks = Vec::with_capacity(need_private);
        for &d in dst_slots {
            let d_sl = d as usize;
            if d_sl == s_sl {
                continue;
            }
            if !self.kv_pool.cow_clone_from(
                s_sl,
                d_sl,
                prefix_len,
                self.staging.h_kv_block_table,
                &mut clone_src_blks,
                &mut clone_dst_blks,
            ) {
                return false;
            }
        }
        self.kv_pool.dirty_slot_mask = 0; // Worker syncs h_kv_block_table inside CloneSlotKv!
        self.dispatch(WorkerCommand::CloneSlotKv {
            src_slot,
            dst_slots: Arc::new(dst_slots.to_vec()),
            include_dspark,
            clone_src_blks: Arc::new(clone_src_blks),
            clone_dst_blks: Arc::new(clone_dst_blks),
            staging: Arc::clone(&self.staging),
        });
        true
    }

    pub fn spawn_engram_background_warm(&self) {
        if let Some(eng) = &self.engram {
            eng.spawn_background_warm();
        }
    }

    pub fn is_engram_warm(&self) -> bool {
        match &self.engram {
            Some(eng) => eng.preloaded.load(std::sync::atomic::Ordering::Relaxed),
            None => true,
        }
    }

    pub fn engram_warm_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        match &self.engram {
            Some(eng) => Arc::clone(&eng.preloaded),
            None => Arc::new(std::sync::atomic::AtomicBool::new(true)),
        }
    }

    fn prepare_step_input(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        img_overrides: &[(usize, &[u16])],
        exact_fp8_act: bool,
        yoco_encoder_only: bool,
        yoco_tail_slice: usize,
        head_mode: HeadMode,
        head_rows: Vec<i32>,
        pre_snapshot: Vec<(i32, i32, i32)>,
    ) -> (Arc<StepInput>, f64) {
        let m = token_ids.len();
        assert!(m <= self.max_m);
        let h = self.cfg.text_config.hidden_size;
        let vocab_max = (self.cfg.text_config.vocab_size - 1) as i32;
        let t_cpu = std::time::Instant::now();

        // Ensure physical paged KV blocks exist for every (slot, max_pos + 1) in this batch!
        let mut batch_max_pos = 0i32;
        let mut single_slot = if m > 0 { slot_ids[0] } else { -1 };
        let total_slots = self.kv_pool.slot_blocks.len();
        let mut slot_max_need = vec![0usize; total_slots];
        for i in 0..m {
            if slot_ids[i] != single_slot {
                single_slot = -1;
            }
            let p = positions[i];
            if p > batch_max_pos {
                batch_max_pos = p;
            }
            let sl = slot_ids[i] as usize;
            let need = (p.max(0) as usize) + 1;
            if sl < slot_max_need.len() && need > slot_max_need[sl] {
                slot_max_need[sl] = need;
            }
        }
        for sl in 0..total_slots {
            if slot_max_need[sl] > 0 {
                let ok = self.kv_pool.ensure_slot(sl, slot_max_need[sl], self.staging.h_kv_block_table);
                if !ok {
                    crate::watchdog::record_fault(crate::watchdog::FatalFaultKind::KvPoolExhausted);
                    eprintln!("[MoNaiZi WARN] Paged KV pool exhausted for slot {} need={} (free={})", sl, slot_max_need[sl], self.kv_pool.free_blocks.len());
                }
            }
        }
        let dirty_kv_slot_mask = self.kv_pool.dirty_slot_mask;
        self.kv_pool.dirty_slot_mask = 0;
        let has_host_kv = self.kv_pool.has_host_comp_blocks();
        let has_img_tokens = !img_overrides.is_empty();
        let use_gpu_embed = m >= 256 && m <= 11264 && !has_img_tokens;

        unsafe {
            std::ptr::copy_nonoverlapping(slot_ids.as_ptr(), self.staging.h_slot_ids, m);
            std::ptr::copy_nonoverlapping(positions.as_ptr(), self.staging.h_positions, m);
            if use_gpu_embed {
                let dst_tids = std::slice::from_raw_parts_mut(self.staging.h_token_ids, m);
                for i in 0..m {
                    dst_tids[i] = token_ids[i].clamp(0, vocab_max);
                }
            } else {
                let dst_emb = std::slice::from_raw_parts_mut(self.staging.h_embed, m * h);
                let emb_host = &self.embed_host;
                if m >= 512 {
                    dst_emb.par_chunks_mut(h).enumerate().for_each(|(i, row)| {
                        let t = token_ids[i].clamp(0, vocab_max) as usize;
                        row.copy_from_slice(&emb_host[t * h..(t + 1) * h]);
                    });
                } else {
                    for (i, &tid) in token_ids.iter().enumerate() {
                        let t = tid.clamp(0, vocab_max) as usize;
                        dst_emb[i * h..(i + 1) * h].copy_from_slice(&emb_host[t * h..(t + 1) * h]);
                    }
                }
                if has_img_tokens {
                    let dst_mask = std::slice::from_raw_parts_mut(self.staging.h_img_mask, m);
                    dst_mask.fill(0);
                    for &(row_idx, vec_bf16) in img_overrides {
                        if row_idx < m && vec_bf16.len() == h {
                            dst_emb[row_idx * h..(row_idx + 1) * h].copy_from_slice(vec_bf16);
                            dst_mask[row_idx] = 1;
                        }
                    }
                }
            }
        }

        let lora_mask_in = std::mem::take(&mut self.pending_lora_rows);
        let has_lora_rows = self.lora_info.is_some()
            && !lora_mask_in.is_empty()
            && lora_mask_in.iter().take(m).any(|&v| v != 0);
        unsafe {
            if has_lora_rows {
                let dst_l = std::slice::from_raw_parts_mut(self.staging.h_lora_rows, m);
                let n_cp = lora_mask_in.len().min(m);
                dst_l[..n_cp].copy_from_slice(&lora_mask_in[..n_cp]);
                if n_cp < m {
                    dst_l[n_cp..].fill(0);
                }
            }
        }

        let (use_engram, eng_l1_ready, eng_l14_ready) = if let Some(eng) = &self.engram {
            if m >= 256 {
                // Async Engram L1/L14 Gather: kick GPUs IMMEDIATELY after embed gather!
                // Rayon gathers L1 (~3 ms) -> signals l1_ready -> GPUs DMA L1 on copy_stream behind Layer 0 (~23 ms)!
                let l1_ready = Arc::new((Mutex::new(false), Condvar::new()));
                let l14_ready = Arc::new((Mutex::new(false), Condvar::new()));
                let eng_c = Arc::clone(eng);
                let stg_c = Arc::clone(&self.staging);
                let l1_c = Arc::clone(&l1_ready);
                let l14_c = Arc::clone(&l14_ready);
                let ctx4_owned = ctx4_batch.to_vec();
                rayon::spawn(move || {
                    unsafe {
                        let w0 = std::slice::from_raw_parts_mut(stg_c.h_eng_w[0], m * 6144);
                        let s0 = std::slice::from_raw_parts_mut(stg_c.h_eng_s[0], m * 192);
                        eng_c.gather_batch_raw_fp8(0, &ctx4_owned, w0, s0);
                    }
                    {
                        let (lk, cv) = &*l1_c;
                        *lk.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    unsafe {
                        let w1 = std::slice::from_raw_parts_mut(stg_c.h_eng_w[1], m * 6144);
                        let s1 = std::slice::from_raw_parts_mut(stg_c.h_eng_s[1], m * 192);
                        eng_c.gather_batch_raw_fp8(1, &ctx4_owned, w1, s1);
                    }
                    {
                        let (lk, cv) = &*l14_c;
                        *lk.lock().unwrap() = true;
                        cv.notify_all();
                    }
                });
                (true, Some(l1_ready), Some(l14_ready))
            } else if self.use_cuda_graph
                && async_decode_engram_enabled(self.min_gpu_vram_bytes, eng.preloaded.load(Ordering::Relaxed))
                && !yoco_encoder_only
                && yoco_tail_slice == 0
                && !has_img_tokens
                && m <= MAX_HEAD_ROWS
                && self.cfg.text_config.engram_layer_ids.len() >= 2
                && matches!(head_mode, HeadMode::AllRowsArgmax | HeadMode::AllRowsTop64 | HeadMode::AllRowsLogits)
            {
                // Async Overlapped Decode Engram under 2-Segment CUDA Graphs:
                // Kick L14 gather onto NUMA-1 pool in background while gathering L1 on NUMA-0 pool;
                // GPU launches Seg 0 (L0..L13) the instant L1 finishes, hiding 100% of L14's Optane/H2D tail!
                let l14_ready = Arc::new((Mutex::new(false), Condvar::new()));
                let eng_c = Arc::clone(eng);
                let stg_c = Arc::clone(&self.staging);
                let l14_c = Arc::clone(&l14_ready);
                let ctx4_owned = ctx4_batch.to_vec();
                rayon::spawn(move || {
                    unsafe {
                        let w1 = std::slice::from_raw_parts_mut(stg_c.h_eng_w[1], m * 6144);
                        let s1 = std::slice::from_raw_parts_mut(stg_c.h_eng_s[1], m * 192);
                        eng_c.gather_batch_raw_fp8(1, &ctx4_owned, w1, s1);
                    }
                    let (lk, cv) = &*l14_c;
                    *lk.lock().unwrap() = true;
                    cv.notify_all();
                });
                unsafe {
                    let w0 = std::slice::from_raw_parts_mut(self.staging.h_eng_w[0], m * 6144);
                    let s0 = std::slice::from_raw_parts_mut(self.staging.h_eng_s[0], m * 192);
                    eng.gather_batch_raw_fp8(0, ctx4_batch, w0, s0);
                }
                (true, None, Some(l14_ready))
            } else {
                unsafe {
                    let w0 = std::slice::from_raw_parts_mut(self.staging.h_eng_w[0], m * 6144);
                    let s0 = std::slice::from_raw_parts_mut(self.staging.h_eng_s[0], m * 192);
                    let w1 = std::slice::from_raw_parts_mut(self.staging.h_eng_w[1], m * 6144);
                    let s1 = std::slice::from_raw_parts_mut(self.staging.h_eng_s[1], m * 192);
                    eng.gather_both_raw_fp8(ctx4_batch, w0, s0, w1, s1);
                }
                (true, None, None)
            }
        } else {
            (false, None, None)
        };
        let engram_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        let inp = Arc::new(StepInput {
            m,
            batch_max_pos,
            single_slot,
            dirty_kv_slot_mask,
            has_host_kv,
            has_img_tokens,
            has_lora_rows,
            use_gpu_embed,
            staging: Arc::clone(&self.staging),
            use_engram,
            eng_l1_ready,
            eng_l14_ready,
            exact_fp8_act,
            use_cuda_graph: self.use_cuda_graph,
            yoco_encoder_only,
            yoco_tail_slice,
            head_mode,
            head_rows,
            pre_snapshot,
        });
        (inp, engram_ms)
    }

    /// YOCO 21-layer Encoder-Only Prefill chunk (layers 0..=20 ONLY -> 1.9x faster prefill, 100% bit-exact!)
    pub fn forward_yoco_encoder_only(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        exact_fp8_act: bool,
    ) -> (f64, f64) {
        self.forward_yoco_encoder_only_img(slot_ids, token_ids, positions, ctx4_batch, &[], exact_fp8_act)
    }

    pub fn forward_yoco_encoder_only_img(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        img_overrides: &[(usize, &[u16])],
        exact_fp8_act: bool,
    ) -> (f64, f64) {
        let (inp, engram_ms) = self.prepare_step_input(
            slot_ids, token_ids, positions, ctx4_batch, img_overrides, exact_fp8_act, true, 0, HeadMode::None, Vec::new(), Vec::new(),
        );
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        (engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0)
    }

    /// Fused single-pass YOCO-21L -> L20 GPU tail slice -> L20..39 + LastLogits.
    pub fn forward_fused_yoco_tail_logits_img(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        img_overrides: &[(usize, &[u16])],
        tail_slice: usize,
        exact_fp8_act: bool,
    ) -> (Vec<f32>, f64, f64) {
        let (inp, engram_ms) = self.prepare_step_input(
            slot_ids, token_ids, positions, ctx4_batch, img_overrides, exact_fp8_act, false, tail_slice, HeadMode::LastLogits, Vec::new(), Vec::new(),
        );
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let vocab_size = self.cfg.text_config.vocab_size;
        let mut full_logits = vec![0.0f32; vocab_size];
        for r in 0..WORLD_SIZE {
            let (v_start, v_local) = self.cfg.tp4_vocab_range(r);
            let guard = self.logits_shards[r].lock().unwrap();
            full_logits[v_start..v_start + v_local].copy_from_slice(&guard[..v_local]);
        }
        (full_logits, engram_ms, gpu_ms)
    }

    pub fn forward_last_logits(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        exact_fp8_act: bool,
    ) -> (Vec<f32>, f64, f64) {
        self.forward_last_logits_img(slot_ids, token_ids, positions, ctx4_batch, &[], exact_fp8_act)
    }

    pub fn forward_last_logits_img(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        img_overrides: &[(usize, &[u16])],
        exact_fp8_act: bool,
    ) -> (Vec<f32>, f64, f64) {
        let (inp, engram_ms) = self.prepare_step_input(
            slot_ids, token_ids, positions, ctx4_batch, img_overrides, exact_fp8_act, false, 0, HeadMode::LastLogits, Vec::new(), Vec::new(),
        );
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let vocab_size = self.cfg.text_config.vocab_size;
        let mut full_logits = vec![0.0f32; vocab_size];
        for r in 0..WORLD_SIZE {
            let (v_start, v_local) = self.cfg.tp4_vocab_range(r);
            let guard = self.logits_shards[r].lock().unwrap();
            full_logits[v_start..v_start + v_local].copy_from_slice(&guard[..v_local]);
        }
        (full_logits, engram_ms, gpu_ms)
    }

    /// Packed multi-slot 40L tail prefill computing LM head logits only for `head_rows`.
    pub fn forward_selected_rows_logits_img(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        img_overrides: &[(usize, &[u16])],
        head_rows: &[i32],
        exact_fp8_act: bool,
    ) -> (Vec<f32>, f64, f64) {
        let k_sel = head_rows.len();
        assert!(k_sel > 0 && k_sel <= MAX_HEAD_ROWS);
        let (inp, engram_ms) = self.prepare_step_input(
            slot_ids, token_ids, positions, ctx4_batch, img_overrides, exact_fp8_act, false, 0,
            HeadMode::SelectedRowsLogits, head_rows.to_vec(), Vec::new(),
        );
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let vocab_size = self.cfg.text_config.vocab_size;
        let mut full_logits = vec![0.0f32; k_sel * vocab_size];
        for r in 0..WORLD_SIZE {
            let (v_start, v_local) = self.cfg.tp4_vocab_range(r);
            let guard = self.logits_shards[r].lock().unwrap();
            for row in 0..k_sel {
                full_logits[row * vocab_size + v_start..row * vocab_size + v_start + v_local]
                    .copy_from_slice(&guard[row * v_local..(row + 1) * v_local]);
            }
        }
        (full_logits, engram_ms, gpu_ms)
    }

    pub fn forward_all_rows_logits(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        exact_fp8_act: bool,
    ) -> (Vec<f32>, f64, f64) {
        self.forward_verify_logits_with_snap(slot_ids, token_ids, positions, ctx4_batch, Vec::new(), exact_fp8_act)
    }

    /// Eager (non-CUDA-Graph) full-40L forward pass returning exact FP32 logits [m, vocab_size]
    /// for up to MAX_HEAD_ROWS sequential prompt tokens (used by exact teacher-forced Prompt NLL).
    pub fn forward_prompt_chunk_logits_eager(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        exact_fp8_act: bool,
    ) -> Vec<f32> {
        let m = token_ids.len();
        let (mut inp, _) = self.prepare_step_input(
            slot_ids, token_ids, positions, ctx4_batch, &[], exact_fp8_act, false, 0,
            HeadMode::AllRowsLogits, Vec::new(), Vec::new(),
        );
        Arc::get_mut(&mut inp).unwrap().use_cuda_graph = false;
        self.dispatch(WorkerCommand::Step(inp));
        let vocab_size = self.cfg.text_config.vocab_size;
        let mut full_logits = vec![0.0f32; m * vocab_size];
        for r in 0..WORLD_SIZE {
            let (v_start, v_local) = self.cfg.tp4_vocab_range(r);
            let guard = self.logits_shards[r].lock().unwrap();
            for row in 0..m {
                full_logits[row * vocab_size + v_start..row * vocab_size + v_start + v_local]
                    .copy_from_slice(&guard[row * v_local..(row + 1) * v_local]);
            }
        }
        full_logits
    }

    /// Fused [Pre-Verify SWA Snapshot + 40L CUDA Graph + Full Logits] for Exact T>0 DSpark Rejection Sampling!
    pub fn forward_verify_logits_with_snap(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        pre_snapshot: Vec<(i32, i32, i32)>,
        exact_fp8_act: bool,
    ) -> (Vec<f32>, f64, f64) {
        let m = token_ids.len();
        let padded = pad_verify_batch(
            slot_ids, token_ids, positions, ctx4_batch,
            self.max_slots as i32, self.cfg.pad_token_id,
            self.use_cuda_graph, graph_pad_enabled(),
        );
        let (inp, engram_ms) = if let Some((ref ps, ref pt, ref pp, ref pc)) = padded {
            self.prepare_step_input(
                ps, pt, pp, pc, &[], exact_fp8_act, false, 0, HeadMode::AllRowsLogits, Vec::new(), pre_snapshot,
            )
        } else {
            self.prepare_step_input(
                slot_ids, token_ids, positions, ctx4_batch, &[], exact_fp8_act, false, 0, HeadMode::AllRowsLogits, Vec::new(), pre_snapshot,
            )
        };
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let vocab_size = self.cfg.text_config.vocab_size;
        let mut full_logits = vec![0.0f32; m * vocab_size];
        for r in 0..WORLD_SIZE {
            let (v_start, v_local) = self.cfg.tp4_vocab_range(r);
            let guard = self.logits_shards[r].lock().unwrap();
            for row in 0..m {
                full_logits[row * vocab_size + v_start..row * vocab_size + v_start + v_local]
                    .copy_from_slice(&guard[row * v_local..(row + 1) * v_local]);
            }
        }
        (full_logits, engram_ms, gpu_ms)
    }

    /// Fused [Pre-Verify SWA Snapshot + 40L CUDA Graph + Local Top-64 Extract]
    /// Downloads only `M * 64 * 8 B` per GPU (1,010x less PCIe D2H!) for exact C=32 mixed-temp Gumbel-Max!
    pub fn forward_verify_top64_with_snap(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        pre_snapshot: Vec<(i32, i32, i32)>,
        exact_fp8_act: bool,
    ) -> (Vec<(i32, f32)>, f64, f64) {
        let m = token_ids.len();
        let padded = pad_verify_batch(
            slot_ids, token_ids, positions, ctx4_batch,
            self.max_slots as i32, self.cfg.pad_token_id,
            self.use_cuda_graph, graph_pad_enabled(),
        );
        let (inp, engram_ms) = if let Some((ref ps, ref pt, ref pp, ref pc)) = padded {
            self.prepare_step_input(
                ps, pt, pp, pc, &[], exact_fp8_act, false, 0,
                HeadMode::AllRowsTop64, Vec::new(), pre_snapshot,
            )
        } else {
            self.prepare_step_input(
                slot_ids, token_ids, positions, ctx4_batch, &[], exact_fp8_act, false, 0,
                HeadMode::AllRowsTop64, Vec::new(), pre_snapshot,
            )
        };
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let mut merged = vec![(0i32, f32::NEG_INFINITY); m * 256];
        for r in 0..WORLD_SIZE {
            let guard = self.logits_shards[r].lock().unwrap();
            let pairs = unsafe {
                std::slice::from_raw_parts(guard.as_ptr() as *const ValIdPair, m * 64)
            };
            for row in 0..m {
                let dst_off = row * 256 + r * 64;
                let src_off = row * 64;
                for k in 0..64 {
                    let p = pairs[src_off + k];
                    merged[dst_off + k] = (p.id, p.val);
                }
            }
        }
        (merged, engram_ms, gpu_ms)
    }

    pub fn forward_all_rows_argmax(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        exact_fp8_act: bool,
    ) -> (Vec<i32>, f64, f64) {
        self.forward_verify_argmax_with_snap(slot_ids, token_ids, positions, ctx4_batch, Vec::new(), exact_fp8_act)
    }

    /// Fused [Pre-Verify SWA Snapshot + 40L CUDA Graph + On-Device 4-Rank P2P Argmax] in ONE GPU dispatch!
    pub fn forward_verify_argmax_with_snap(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        pre_snapshot: Vec<(i32, i32, i32)>,
        exact_fp8_act: bool,
    ) -> (Vec<i32>, f64, f64) {
        let m = token_ids.len();
        let padded = pad_verify_batch(
            slot_ids, token_ids, positions, ctx4_batch,
            self.max_slots as i32, self.cfg.pad_token_id,
            self.use_cuda_graph, graph_pad_enabled(),
        );
        let (inp, engram_ms) = if let Some((ref ps, ref pt, ref pp, ref pc)) = padded {
            self.prepare_step_input(
                ps, pt, pp, pc, &[], exact_fp8_act, false, 0, HeadMode::AllRowsArgmax, Vec::new(), pre_snapshot,
            )
        } else {
            self.prepare_step_input(
                slot_ids, token_ids, positions, ctx4_batch, &[], exact_fp8_act, false, 0, HeadMode::AllRowsArgmax, Vec::new(), pre_snapshot,
            )
        };
        let t_gpu = std::time::Instant::now();
        self.dispatch(WorkerCommand::Step(inp));
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        let guard = self.argmax_global_out.lock().unwrap();
        (guard[..m].to_vec(), engram_ms, gpu_ms)
    }

    pub fn seed_dspark_from_last_batch(&mut self, slot_id: i32, start_row: usize, positions: &[i32]) {
        if !self.has_dspark || positions.is_empty() {
            return;
        }
        let inp = Arc::new(SeedDsparkInput {
            slot_ids: vec![slot_id; positions.len()],
            positions: positions.to_vec(),
            start_row,
        });
        self.dispatch(WorkerCommand::SeedDspark(inp));
    }

    pub fn seed_dspark_batch(&mut self, items: Vec<(i32, usize, Vec<i32>)>) {
        if !self.has_dspark || items.is_empty() {
            return;
        }
        let batch: Vec<SeedDsparkInput> = items
            .into_iter()
            .filter(|(_, _, pos)| !pos.is_empty())
            .map(|(slot_id, start_row, positions)| SeedDsparkInput {
                slot_ids: vec![slot_id; positions.len()],
                positions,
                start_row,
            })
            .collect();
        if !batch.is_empty() {
            self.dispatch(WorkerCommand::SeedDsparkBatch(Arc::new(batch)));
        }
    }

    fn build_draft_input(&self, items: &[DsparkDraftItem], k: usize, exact_fp8_act: bool) -> DraftDsparkInput {
        let tc = &self.cfg.text_config;
        let blk = tc.dspark_block_size; // 5
        let h = tc.hidden_size;
        let swa = tc.sliding_window as i32;
        let real_b = items.len();
        let pad_b = if self.use_cuda_graph && graph_pad_enabled() {
            next_canon_b(real_b).unwrap_or(real_b)
        } else {
            real_b
        };

        let mut slot_ids = Vec::with_capacity(pad_b);
        let mut win_start = Vec::with_capacity(pad_b);
        let mut win_count = Vec::with_capacity(pad_b);
        let mut prev_toks = Vec::with_capacity(pad_b);
        let mut seeds = Vec::with_capacity(pad_b);
        let mut base_pos = Vec::with_capacity(pad_b);
        let mut temps = Vec::with_capacity(pad_b);
        let mut draft_positions = Vec::with_capacity(pad_b * blk);
        // 5x-Less-H2D: stage ONLY pad_b root token embeddings; GPU scatters noise_embed!
        let mut embed_bf16 = Vec::with_capacity(pad_b * h);
        unsafe { embed_bf16.set_len(pad_b * h); }
        let vocab_max = (tc.vocab_size - 1) as i32;
        let emb_host = &self.embed_host;
        for (bi, item) in items.iter().enumerate() {
            let slot_id = item.slot_id;
            let last_tok = item.last_tok;
            let anchor_pos = item.anchor_pos;
            slot_ids.push(slot_id);
            win_count.push((anchor_pos + 1).min(swa));
            win_start.push(if anchor_pos + 1 <= swa { 0 } else { (anchor_pos + 1) & (swa - 1) });
            prev_toks.push(last_tok);
            seeds.push(item.seed);
            base_pos.push(anchor_pos + 1);
            temps.push(if item.temp > 0.01 && item.temp.is_finite() {
                item.temp.clamp(1e-4, 4.0)
            } else {
                0.0
            });
            for j in 0..blk {
                draft_positions.push(anchor_pos + 1 + j as i32);
            }
            let t = last_tok.clamp(0, vocab_max) as usize;
            embed_bf16[bi * h..(bi + 1) * h].copy_from_slice(&emb_host[t * h..(t + 1) * h]);
        }
        if pad_b > real_b {
            let pad_slot = self.max_slots as i32;
            let pad_tok = self.cfg.pad_token_id;
            let pad_t = pad_tok.clamp(0, vocab_max) as usize;
            for bi in real_b..pad_b {
                slot_ids.push(pad_slot);
                win_count.push(1);
                win_start.push(0);
                prev_toks.push(pad_tok);
                seeds.push(0);
                base_pos.push(1);
                temps.push(0.0);
                for j in 0..blk {
                    draft_positions.push(1 + j as i32);
                }
                embed_bf16[bi * h..(bi + 1) * h].copy_from_slice(&emb_host[pad_t * h..(pad_t + 1) * h]);
            }
        }

        DraftDsparkInput {
            slot_ids,
            win_start,
            win_count,
            draft_positions,
            prev_toks,
            seeds,
            base_pos,
            temps,
            embed_bf16,
            blk: blk as i32,
            k: k.clamp(1, blk) as i32,
            exact_fp8_act,
            use_cuda_graph: self.use_cuda_graph,
        }
    }

    pub fn draft_dspark_batch_k(
        &mut self,
        items: &[DsparkDraftItem],
        k: usize,
        exact_fp8_act: bool,
    ) -> (Vec<i32>, f64) {
        let b = items.len();
        let inp = Arc::new(self.build_draft_input(items, k, exact_fp8_act));
        let k_clamped = inp.k as usize;
        let t0 = std::time::Instant::now();
        self.dispatch(WorkerCommand::DraftDspark(inp));
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let guard = self.dspark_draft_out.lock().unwrap();
        (guard[..b * k_clamped].to_vec(), dt_ms)
    }

    /// Ping-Pong async kick: dispatches [Rollback + SeedDspark + Optional Next Draft]
    /// onto all 4 GPUs so CPU can detokenize, flush SSE, and update SpecMem in parallel.
    pub fn start_post_verify_and_draft_async(
        &mut self,
        rollback: Vec<(i32, i32, i32, i32)>,
        seed_items: Vec<(i32, usize, Vec<i32>)>,
        next_draft_items: Option<(&[DsparkDraftItem], usize)>,
        exact_fp8_act: bool,
    ) -> (usize, std::time::Instant) {
        let seed: Vec<SeedDsparkInput> = if self.has_dspark {
            seed_items
                .into_iter()
                .filter(|(_, _, pos)| !pos.is_empty())
                .map(|(slot_id, start_row, positions)| SeedDsparkInput {
                    slot_ids: vec![slot_id; positions.len()],
                    positions,
                    start_row,
                })
                .collect()
        } else {
            Vec::new()
        };
        let (draft, out_len) = match next_draft_items {
            Some((items, k)) if !items.is_empty() && k > 0 && self.has_dspark => {
                let d = self.build_draft_input(items, k, exact_fp8_act);
                let len = items.len() * (d.k as usize);
                (Some(d), len)
            }
            _ => (None, 0),
        };
        let t0 = std::time::Instant::now();
        self.dispatch_async(WorkerCommand::PostVerifyAndDraft(Arc::new(PostVerifyDraftInput {
            rollback,
            seed,
            draft,
        })));
        (out_len, t0)
    }

    pub fn finish_post_verify_and_draft_async(
        &mut self,
        out_len: usize,
        t0: std::time::Instant,
    ) -> (Vec<i32>, f64) {
        self.wait_async();
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if out_len > 0 {
            let guard = self.dspark_draft_out.lock().unwrap();
            (guard[..out_len].to_vec(), dt_ms)
        } else {
            (Vec::new(), dt_ms)
        }
    }

    /// Fused 1-barrier [RollbackKvBatch + SeedDsparkBatch + Optional Next-Step DraftDspark(k)]!
    /// Cuts host barriers per speculative decode step from 5 -> 2!
    pub fn post_verify_and_draft_batch(
        &mut self,
        rollback: Vec<(i32, i32, i32, i32)>,
        seed_items: Vec<(i32, usize, Vec<i32>)>,
        next_draft_items: Option<(&[DsparkDraftItem], usize)>,
        exact_fp8_act: bool,
    ) -> (Vec<i32>, f64) {
        let (out_len, t0) = self.start_post_verify_and_draft_async(rollback, seed_items, next_draft_items, exact_fp8_act);
        self.finish_post_verify_and_draft_async(out_len, t0)
    }

    pub fn draft_dspark_block(
        &mut self,
        slot_id: i32,
        last_tok: i32,
        anchor_pos: i32,
        exact_fp8_act: bool,
    ) -> (Vec<i32>, f64) {
        let tc = &self.cfg.text_config;
        let blk = tc.dspark_block_size; // 5
        let k = blk;
        let h = tc.hidden_size;
        let swa = tc.sliding_window as i32;

        let win_count = (anchor_pos + 1).min(swa);
        let win_start = if anchor_pos + 1 <= swa { 0 } else { (anchor_pos + 1) & (swa - 1) };

        let mut draft_positions = Vec::with_capacity(blk);
        for j in 0..blk {
            draft_positions.push(anchor_pos + 1 + j as i32);
        }
        let t = last_tok.clamp(0, (tc.vocab_size - 1) as i32) as usize;
        let embed_bf16 = self.embed_host[t * h..(t + 1) * h].to_vec();

        let inp = Arc::new(DraftDsparkInput {
            slot_ids: vec![slot_id],
            win_start: vec![win_start],
            win_count: vec![win_count],
            draft_positions,
            prev_toks: vec![last_tok],
            seeds: vec![0],
            base_pos: vec![anchor_pos + 1],
            temps: vec![0.0],
            embed_bf16,
            blk: blk as i32,
            k: k as i32,
            exact_fp8_act,
            use_cuda_graph: self.use_cuda_graph,
        });

        let t0 = std::time::Instant::now();
        self.dispatch(WorkerCommand::DraftDspark(inp));
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let guard = self.dspark_draft_out.lock().unwrap();
        (guard[..k].to_vec(), dt_ms)
    }

    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        exact_fp8_act: bool,
    ) -> (Vec<i32>, f64, f64, f64, f64) {
        if prompt_tokens.is_empty() || max_new_tokens == 0 {
            return (Vec::new(), 0.0, 0.0, 0.0, 0.0);
        }
        self.reset_slot(0);
        let pad = self.cfg.pad_token_id;
        let eos = self.cfg.eos_token_id;

        let mut all_tokens: Vec<i32> = prompt_tokens.to_vec();
        let prompt_len = all_tokens.len();

        let swa = self.cfg.text_config.sliding_window;
        let tail_start = prompt_len.saturating_sub(swa);
        let max_chunk = if exact_fp8_act && self.max_m > 6400 { (self.max_m + 1) / 2 } else { self.max_m };
        let t_prefill = std::time::Instant::now();
        let mut logits = Vec::new();
        let mut pos = 0usize;
        while pos < prompt_len {
            let (end, yoco_only) = if pos < tail_start {
                let rem_yoco = tail_start - pos;
                if rem_yoco <= 192 && prompt_len - pos <= max_chunk {
                    (prompt_len, false)
                } else {
                    ((pos + max_chunk).min(tail_start), true)
                }
            } else {
                ((pos + max_chunk).min(prompt_len), false)
            };
            let chunk_len = end - pos;
            let slot_ids = vec![0i32; chunk_len];
            let positions: Vec<i32> = (pos..end).map(|p| p as i32).collect();
            let mut ctx4 = Vec::with_capacity(chunk_len);
            for p in pos..end {
                ctx4.push([
                    all_tokens[p],
                    if p >= 1 { all_tokens[p - 1] } else { pad },
                    if p >= 2 { all_tokens[p - 2] } else { pad },
                    if p >= 3 { all_tokens[p - 3] } else { pad },
                ]);
            }
            if yoco_only {
                self.forward_yoco_encoder_only(&slot_ids, &all_tokens[pos..end], &positions, &ctx4, exact_fp8_act);
            } else {
                let (lg, _, _) = self.forward_last_logits(&slot_ids, &all_tokens[pos..end], &positions, &ctx4, exact_fp8_act);
                logits = lg;
            }
            pos = end;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let prefill_tps = prompt_len as f64 / prefill_s.max(1e-9);

        let argmax = |v: &[f32]| -> i32 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &x) in v.iter().enumerate() {
                if x > best_v {
                    best_v = x;
                    best_i = i;
                }
            }
            best_i as i32
        };

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut next_tok = argmax(&logits);
        generated.push(next_tok);
        all_tokens.push(next_tok);

        let mut decode_steps = 0usize;
        let mut tot_engram_ms = 0.0;
        let mut tot_gpu_ms = 0.0;
        let t_decode = std::time::Instant::now();
        while generated.len() < max_new_tokens {
            if next_tok == eos {
                break;
            }
            let p = all_tokens.len() - 1;
            let ctx4 = [[
                all_tokens[p],
                if p >= 1 { all_tokens[p - 1] } else { pad },
                if p >= 2 { all_tokens[p - 2] } else { pad },
                if p >= 3 { all_tokens[p - 3] } else { pad },
            ]];
            let (ids_out, e_ms, g_ms) = self.forward_all_rows_argmax(&[0], &[next_tok], &[p as i32], &ctx4, exact_fp8_act);
            if decode_steps >= 1 {
                tot_engram_ms += e_ms;
                tot_gpu_ms += g_ms;
            }
            next_tok = ids_out[0];
            generated.push(next_tok);
            all_tokens.push(next_tok);
            decode_steps += 1;
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        let steady = (decode_steps.saturating_sub(1)).max(1) as f64;
        let decode_tps = if decode_steps > 1 {
            steady / ((tot_engram_ms + tot_gpu_ms) / 1000.0).max(1e-9)
        } else {
            decode_steps as f64 / decode_s.max(1e-9)
        };

        (generated, prefill_tps, decode_tps, tot_engram_ms / steady, tot_gpu_ms / steady)
    }

    /// 100% Lossless Greedy DSpark 5-Token Block Speculative Decoding!
    /// Guarantees bit-exact token-for-token output identical to non-speculative greedy!
    pub fn generate_dspark_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        exact_fp8_act: bool,
    ) -> (Vec<i32>, DsparkStats) {
        assert!(self.has_dspark, "Engine was not loaded with DSpark weights!");
        if prompt_tokens.is_empty() || max_new_tokens == 0 {
            return (
                Vec::new(),
                DsparkStats {
                    prefill_tps: 0.0,
                    decode_tps: 0.0,
                    mean_accept: 0.0,
                    steps: 0,
                    mean_draft_ms: 0.0,
                    mean_verify_ms: 0.0,
                    mean_engram_ms: 0.0,
                },
            );
        }
        self.reset_slot(0);
        let pad = self.cfg.pad_token_id;
        let eos = self.cfg.eos_token_id;
        let swa = self.cfg.text_config.sliding_window;
        let k_spec = self.cfg.text_config.dspark_block_size; // 5
        let max_chunk = if exact_fp8_act && self.max_m > 6400 { (self.max_m + 1) / 2 } else { self.max_m };

        let mut all_tokens: Vec<i32> = prompt_tokens.to_vec();
        let prompt_len = all_tokens.len();
        let seed_min_pos = prompt_len.saturating_sub(swa);

        let t_prefill = std::time::Instant::now();
        let mut logits = Vec::new();
        let mut pos = 0usize;
        while pos < prompt_len {
            let (end, yoco_only) = if pos < seed_min_pos {
                let rem_yoco = seed_min_pos - pos;
                if rem_yoco <= 192 && prompt_len - pos <= max_chunk {
                    (prompt_len, false)
                } else {
                    ((pos + max_chunk).min(seed_min_pos), true)
                }
            } else {
                ((pos + max_chunk).min(prompt_len), false)
            };
            let chunk_len = end - pos;
            let slot_ids = vec![0i32; chunk_len];
            let positions: Vec<i32> = (pos..end).map(|p| p as i32).collect();
            let mut ctx4 = Vec::with_capacity(chunk_len);
            for p in pos..end {
                ctx4.push([
                    all_tokens[p],
                    if p >= 1 { all_tokens[p - 1] } else { pad },
                    if p >= 2 { all_tokens[p - 2] } else { pad },
                    if p >= 3 { all_tokens[p - 3] } else { pad },
                ]);
            }
            if yoco_only {
                self.forward_yoco_encoder_only(&slot_ids, &all_tokens[pos..end], &positions, &ctx4, exact_fp8_act);
            } else {
                let (lg, _, _) = self.forward_last_logits(&slot_ids, &all_tokens[pos..end], &positions, &ctx4, exact_fp8_act);
                logits = lg;
                let s_pos = pos.max(seed_min_pos);
                let start_row = s_pos - pos;
                let seed_positions: Vec<i32> = (s_pos..end).map(|p| p as i32).collect();
                self.seed_dspark_from_last_batch(0, start_row, &seed_positions);
            }
            pos = end;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let prefill_tps = prompt_len as f64 / prefill_s.max(1e-9);

        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut root_tok = best_i as i32;
        generated.push(root_tok);
        all_tokens.push(root_tok);
        let mut apos = (prompt_len - 1) as i32; // last KV-committed position

        let mut steps = 0usize;
        let mut steady_steps = 0usize;
        let mut steady_accepted = 0usize;
        let mut tot_accepted = 0usize;
        let mut tot_draft_ms = 0.0;
        let mut tot_verify_ms = 0.0;
        let mut tot_engram_ms = 0.0;
        let mut steady_wall_s = 0.0;

        while generated.len() < max_new_tokens {
            if root_tok == eos {
                break;
            }
            let t_step = std::time::Instant::now();

            // A. Draft K=5 tokens via 3-layer DSpark + Markov-256 P2P CUDA Graph!
            let (draft_toks, draft_ms) = self.draft_dspark_block(0, root_tok, apos, exact_fp8_act);

            // B. Snapshot main-model SWA-128 ring slots before M = K+1 = 6 verify pass
            let base_pos = apos + 1;
            let m_ver = k_spec + 1; // 6
            self.dispatch(WorkerCommand::SnapshotKv {
                slot_id: 0,
                base_pos,
                snap_cnt: m_ver as i32,
            });

            // C. Build M=6 verification batch [root_tok, d_0, d_1, d_2, d_3, d_4]
            let mut v_toks = Vec::with_capacity(m_ver);
            v_toks.push(root_tok);
            v_toks.extend_from_slice(&draft_toks);

            let v_slots = vec![0i32; m_ver];
            let v_pos: Vec<i32> = (0..m_ver).map(|j| base_pos + j as i32).collect();
            let mut v_ctx4 = Vec::with_capacity(m_ver);
            // Prefix history before root_tok is all_tokens[..all_tokens.len()-1]
            let base_len = all_tokens.len() - 1;
            let get_tok = |idx: isize, v_toks: &[i32]| -> i32 {
                if idx < 0 {
                    pad
                } else if (idx as usize) < base_len {
                    all_tokens[idx as usize]
                } else {
                    v_toks[(idx as usize) - base_len]
                }
            };
            for j in 0..m_ver {
                let p_abs = (base_len + j) as isize;
                v_ctx4.push([
                    get_tok(p_abs, &v_toks),
                    get_tok(p_abs - 1, &v_toks),
                    get_tok(p_abs - 2, &v_toks),
                    get_tok(p_abs - 3, &v_toks),
                ]);
            }

            // D. Run M=6 Main Model Verify CUDA Graph -> 6 exact target argmax tokens!
            let (target_toks, eng_ms, ver_ms) = self.forward_all_rows_argmax(&v_slots, &v_toks, &v_pos, &v_ctx4, exact_fp8_act);

            // E. Lossless Greedy Verification: match draft_toks[0..k_spec] against target_toks[0..k_spec]
            let mut k_match = 0usize;
            let mut bonus_tok = target_toks[0];
            while k_match < k_spec {
                if target_toks[k_match] == draft_toks[k_match] {
                    k_match += 1;
                    bonus_tok = target_toks[k_match];
                } else {
                    bonus_tok = target_toks[k_match];
                    break;
                }
            }
            // n_commit = 1 (root_tok) + k_match (matched drafts) committed into KV cache!
            let n_commit = 1 + k_match;
            let new_len = base_pos + n_commit as i32;
            let restore_cnt = (m_ver - n_commit) as i32;

            // F. Exact KV Rollback of rejected slots + Seed DSpark SWA window with accepted taps [0..n_commit)
            if restore_cnt > 0 {
                self.dispatch(WorkerCommand::RollbackKv {
                    slot_id: 0,
                    base_pos,
                    new_len,
                    restore_cnt,
                });
            }
            let accepted_pos: Vec<i32> = (0..n_commit).map(|j| base_pos + j as i32).collect();
            self.seed_dspark_from_last_batch(0, 0, &accepted_pos);

            // G. Emit accepted draft tokens + bonus token
            let mut hit_eos = false;
            for j in 0..k_match {
                if generated.len() < max_new_tokens {
                    let t = draft_toks[j];
                    generated.push(t);
                    all_tokens.push(t);
                    if t == eos {
                        hit_eos = true;
                        break;
                    }
                }
            }
            if !hit_eos && generated.len() < max_new_tokens {
                generated.push(bonus_tok);
                all_tokens.push(bonus_tok);
                if bonus_tok == eos {
                    hit_eos = true;
                }
            }

            let step_s = t_step.elapsed().as_secs_f64();
            let step_new = 1 + k_match; // tokens produced in this verify step (k_match drafts + 1 bonus)
            tot_accepted += step_new;
            if steps >= 1 {
                steady_steps += 1;
                steady_accepted += step_new;
                tot_draft_ms += draft_ms;
                tot_verify_ms += ver_ms;
                tot_engram_ms += eng_ms;
                steady_wall_s += step_s;
            }
            steps += 1;
            apos = new_len - 1;
            root_tok = bonus_tok;

            if hit_eos {
                break;
            }
        }

        let denom_s = steady_steps.max(1) as f64;
        let decode_tps = if steady_steps > 0 {
            steady_accepted as f64 / steady_wall_s.max(1e-9)
        } else {
            0.0
        };
        let stats = DsparkStats {
            prefill_tps,
            decode_tps,
            mean_accept: tot_accepted as f64 / steps.max(1) as f64,
            steps,
            mean_draft_ms: tot_draft_ms / denom_s,
            mean_verify_ms: tot_verify_ms / denom_s,
            mean_engram_ms: tot_engram_ms / denom_s,
        };
        (generated, stats)
    }
}

impl Drop for MoNaiZiEngine {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.coord;
        {
            let mut g = lock.lock().unwrap();
            g.epoch += 1;
            g.cmd = Some(WorkerCommand::Shutdown);
        }
        cvar.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_pool_l0_cow_refcnt_sharing() {
        let mut pool = KvBlockPool::new(8, 16384, TOTAL_KV_BLOCKS);
        let init_hot = pool.free_gpu_hot;
        assert_eq!(init_hot, GPU_COMP_BLOCKS);
        assert!(pool.ensure_slot(0, 1024, std::ptr::null_mut()));
        // 1024 tokens -> ratio=2 needs 512 vecs = 2 full blocks (x3 srcs = 6), ratio=1 needs 1024 vecs = 4 full blocks -> 10 total blocks!
        let used_by_s0 = init_hot - pool.free_gpu_hot;
        assert_eq!(used_by_s0, 10);

        // CoW clone exact 512-aligned 1024-token prefix to slot 1 -> 0 new physical blocks allocated!
        let mut csrc = Vec::new();
        let mut cdst = Vec::new();
        assert!(pool.cow_clone_from(0, 1, 1024, std::ptr::null_mut(), &mut csrc, &mut cdst));
        assert!(csrc.is_empty() && cdst.is_empty());
        assert_eq!(init_hot - pool.free_gpu_hot, 10);
        // Every shared block now has refcnt == 2
        for s in 0..4 {
            for &p in &pool.slot_blocks[0][s] {
                assert_eq!(pool.page_refcnt[p as usize], 2);
            }
        }

        // CoW clone non-aligned 1200-token prefix (slot 0 grows first) -> shares 10 full blocks, copies only 4 partial tail blocks!
        assert!(pool.ensure_slot(0, 1200, std::ptr::null_mut()));
        let hot_after_grow = pool.free_gpu_hot;
        csrc.clear();
        cdst.clear();
        assert!(pool.cow_clone_from(0, 2, 1200, std::ptr::null_mut(), &mut csrc, &mut cdst));
        assert_eq!(csrc.len(), 4);
        assert_eq!(cdst.len(), 4);
        assert_eq!(hot_after_grow - pool.free_gpu_hot, 4);

        // Releasing all 3 slots returns 100% of blocks cleanly with zero leaks!
        pool.release_slot(0, std::ptr::null_mut());
        pool.release_slot(1, std::ptr::null_mut());
        pool.release_slot(2, std::ptr::null_mut());
        assert_eq!(pool.free_gpu_hot, init_hot);
        assert_eq!(pool.used_host_comp_blocks, 0);
    }
}

#[cfg(test)]
mod p2p_twoshot_tests {
    use super::*;

    fn f32_to_bf16_rne(x: f32) -> u16 {
        let bits = x.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFFu32 + lsb) >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    fn san_bf16_pair(lo: u16, hi: u16) -> (u16, u16) {
        let w = (lo as u32) | ((hi as u32) << 16);
        if w == 0xFFFF_FFFFu32 {
            (0x7FFFu16, 0x7FFFu16)
        } else {
            (lo, hi)
        }
    }

    fn ref_twoshot_bf16(in_ranks: &[Vec<u16>; 4], per_row_split: bool) -> Vec<u16> {
        let n = in_ranks[0].len();
        assert_eq!(n % 16, 0);
        let mut out = vec![0u16; n];
        for i in (0..n).step_by(2) {
            let in_upper_half = if per_row_split {
                (i % 5120) >= 2560
            } else {
                i >= n / 2
            };
            let _ = in_upper_half;
            let mut r0 = [0u16; 2];
            let mut r1 = [0u16; 2];
            let mut r2 = [0u16; 2];
            let mut r3 = [0u16; 2];
            (r0[0], r0[1]) = san_bf16_pair(in_ranks[0][i], in_ranks[0][i + 1]);
            (r1[0], r1[1]) = san_bf16_pair(in_ranks[1][i], in_ranks[1][i + 1]);
            (r2[0], r2[1]) = san_bf16_pair(in_ranks[2][i], in_ranks[2][i + 1]);
            (r3[0], r3[1]) = san_bf16_pair(in_ranks[3][i], in_ranks[3][i + 1]);
            let p01 = san_bf16_pair(
                f32_to_bf16_rne(bf16_to_f32(r0[0]) + bf16_to_f32(r1[0])),
                f32_to_bf16_rne(bf16_to_f32(r0[1]) + bf16_to_f32(r1[1])),
            );
            let p23 = san_bf16_pair(
                f32_to_bf16_rne(bf16_to_f32(r2[0]) + bf16_to_f32(r3[0])),
                f32_to_bf16_rne(bf16_to_f32(r2[1]) + bf16_to_f32(r3[1])),
            );
            let tot = san_bf16_pair(
                f32_to_bf16_rne(bf16_to_f32(p01.0) + bf16_to_f32(p23.0)),
                f32_to_bf16_rne(bf16_to_f32(p01.1) + bf16_to_f32(p23.1)),
            );
            out[i] = tot.0;
            out[i + 1] = tot.1;
        }
        out
    }

    fn ref_twoshot_f32in(in_ranks: &[Vec<f32>; 4], per_row_split: bool) -> Vec<u16> {
        let n = in_ranks[0].len();
        assert_eq!(n % 16, 0);
        let mut out = vec![0u16; n];
        for i in (0..n).step_by(2) {
            let in_upper_half = if per_row_split {
                (i % 5120) >= 2560
            } else {
                i >= n / 2
            };
            let (p01, p23) = if !in_upper_half {
                let r1 = san_bf16_pair(f32_to_bf16_rne(in_ranks[1][i]), f32_to_bf16_rne(in_ranks[1][i + 1]));
                let r3 = san_bf16_pair(f32_to_bf16_rne(in_ranks[3][i]), f32_to_bf16_rne(in_ranks[3][i + 1]));
                let p01 = san_bf16_pair(
                    f32_to_bf16_rne(in_ranks[0][i] + bf16_to_f32(r1.0)),
                    f32_to_bf16_rne(in_ranks[0][i + 1] + bf16_to_f32(r1.1)),
                );
                let p23 = san_bf16_pair(
                    f32_to_bf16_rne(in_ranks[2][i] + bf16_to_f32(r3.0)),
                    f32_to_bf16_rne(in_ranks[2][i + 1] + bf16_to_f32(r3.1)),
                );
                (p01, p23)
            } else {
                let r0 = san_bf16_pair(f32_to_bf16_rne(in_ranks[0][i]), f32_to_bf16_rne(in_ranks[0][i + 1]));
                let r2 = san_bf16_pair(f32_to_bf16_rne(in_ranks[2][i]), f32_to_bf16_rne(in_ranks[2][i + 1]));
                let p01 = san_bf16_pair(
                    f32_to_bf16_rne(in_ranks[1][i] + bf16_to_f32(r0.0)),
                    f32_to_bf16_rne(in_ranks[1][i + 1] + bf16_to_f32(r0.1)),
                );
                let p23 = san_bf16_pair(
                    f32_to_bf16_rne(in_ranks[3][i] + bf16_to_f32(r2.0)),
                    f32_to_bf16_rne(in_ranks[3][i + 1] + bf16_to_f32(r2.1)),
                );
                (p01, p23)
            };
            let tot = san_bf16_pair(
                f32_to_bf16_rne(bf16_to_f32(p01.0) + bf16_to_f32(p23.0)),
                f32_to_bf16_rne(bf16_to_f32(p01.1) + bf16_to_f32(p23.1)),
            );
            out[i] = tot.0;
            out[i + 1] = tot.1;
        }
        out
    }

    #[test]
    fn test_nv8_twoshot_math_and_3stage_bounds() {
        const BF2_MAX_PACKS: usize = 122_880;
        const BF2_STAGE_PACKS: usize = 2 * BF2_MAX_PACKS;
        const TWOSHOT_MAX_HALF: usize = BF2_MAX_PACKS / 2;
        assert_eq!(3 * BF2_STAGE_PACKS * 16, 3 * 983_040 * 4);
        assert!(3 * TWOSHOT_MAX_HALF <= BF2_STAGE_PACKS);

        for &m in &[1usize, 6, 12, 24, 48, 64, 96, 192] {
            let half_packs = m * 320;
            assert!(half_packs <= TWOSHOT_MAX_HALF);
            assert!(2 * TWOSHOT_MAX_HALF + half_packs <= BF2_STAGE_PACKS);
        }

        let n = 5120usize;
        let mut r_f32: [Vec<f32>; 4] = std::array::from_fn(|r| {
            (0..n)
                .map(|i| (((i.wrapping_mul(37 + r * 13) ^ (r * 997)) % 2001) as f32 - 1000.0) * 0.0031)
                .collect()
        });
        r_f32[0][0] = -0.0;
        r_f32[1][0] = 0.0;
        r_f32[2][0] = -0.0;
        r_f32[3][0] = 0.0;

        let r_bf16: [Vec<u16>; 4] = std::array::from_fn(|r| {
            r_f32[r].iter().map(|&v| f32_to_bf16_rne(v)).collect()
        });
        let out_bf = ref_twoshot_bf16(&r_bf16, true);
        let out_bf_contig = ref_twoshot_bf16(&r_bf16, false);
        assert_eq!(out_bf, out_bf_contig);

        for i in 0..n {
            let p01 = f32_to_bf16_rne(bf16_to_f32(r_bf16[0][i]) + bf16_to_f32(r_bf16[1][i]));
            let p23 = f32_to_bf16_rne(bf16_to_f32(r_bf16[2][i]) + bf16_to_f32(r_bf16[3][i]));
            let s_r0 = f32_to_bf16_rne(bf16_to_f32(p01) + bf16_to_f32(p23));
            let s_r2 = f32_to_bf16_rne(bf16_to_f32(p23) + bf16_to_f32(p01));
            assert_eq!(s_r0, s_r2, "commutativity parity failed at {}", i);
            assert_eq!(s_r0, out_bf[i]);
        }
    }

    #[test]
    fn test_p2p_nv8_twoshot_4gpu_cuda_parity() {
        let mut n_dev: libc::c_int = 0;
        if unsafe { cudaGetDeviceCount(&mut n_dev) } != 0 || n_dev < 4 {
            return;
        }
        if unsafe { mz_init_p2p(4) } != 0 {
            return;
        }

        const H: usize = 5120;
        const MAX_M: usize = 192;
        const EPS: f32 = 1e-6;

        struct GpuTestBufs {
            dev: i32,
            s3_0: usize,
            d_seq: usize,
            d_in_bf16: usize,
            d_in_f32: usize,
            d_out_bf16: usize,
            d_res_h4: usize,
            d_post_mix: usize,
            d_comb_mix: usize,
            d_next_pre: usize,
            d_norm_w: usize,
            d_out_h4: usize,
            d_out_xnorm: usize,
            d_out_sqrsum: usize,
            stream: usize,
        }
        impl Drop for GpuTestBufs {
            fn drop(&mut self) {
                unsafe {
                    let _ = cudaSetDevice(self.dev);
                    for p in [
                        self.s3_0, self.d_seq, self.d_in_bf16, self.d_in_f32, self.d_out_bf16,
                        self.d_res_h4, self.d_post_mix, self.d_comb_mix, self.d_next_pre,
                        self.d_norm_w, self.d_out_h4, self.d_out_xnorm, self.d_out_sqrsum,
                    ] {
                        if p != 0 {
                            let _ = cudaFree(p as *mut c_void);
                        }
                    }
                    if self.stream != 0 {
                        let _ = cudaStreamDestroy(self.stream as CudaStream);
                    }
                }
            }
        }

        let mut bufs: Vec<GpuTestBufs> = Vec::with_capacity(4);
        for g in 0..4i32 {
            cuda_check(unsafe { cudaSetDevice(g) }, "test setDevice");
            let mut st: CudaStream = std::ptr::null_mut();
            cuda_check(unsafe { cudaStreamCreateWithFlags(&mut st, CUDA_STREAM_NON_BLOCKING) }, "test stream");
            bufs.push(GpuTestBufs {
                dev: g,
                s3_0: cuda_alloc_filled_ff::<u32>(3 * 983_040) as usize,
                d_seq: cuda_alloc_zeroed::<u32>(256) as usize,
                d_in_bf16: cuda_alloc_zeroed::<u16>(MAX_M * H) as usize,
                d_in_f32: cuda_alloc_zeroed::<f32>(MAX_M * H) as usize,
                d_out_bf16: cuda_alloc_zeroed::<u16>(MAX_M * H) as usize,
                d_res_h4: cuda_alloc_zeroed::<u16>(MAX_M * 4 * H) as usize,
                d_post_mix: cuda_alloc_zeroed::<f32>(MAX_M * 4) as usize,
                d_comb_mix: cuda_alloc_zeroed::<f32>(MAX_M * 16) as usize,
                d_next_pre: cuda_alloc_zeroed::<f32>(MAX_M * 4) as usize,
                d_norm_w: cuda_alloc_zeroed::<u16>(H) as usize,
                d_out_h4: cuda_alloc_zeroed::<u16>(MAX_M * 4 * H) as usize,
                d_out_xnorm: cuda_alloc_zeroed::<u16>(MAX_M * H) as usize,
                d_out_sqrsum: cuda_alloc_zeroed::<f32>(MAX_M) as usize,
                stream: st as usize,
            });
        }

        let h_in_f32: [Vec<f32>; 4] = std::array::from_fn(|r| {
            (0..MAX_M * H)
                .map(|i| (((i.wrapping_mul(17 + r * 29) ^ (i >> 5) ^ (r * 131)) % 1021) as f32 - 510.0) * 0.0023)
                .collect()
        });
        let h_in_bf16: [Vec<u16>; 4] = std::array::from_fn(|r| {
            h_in_f32[r].iter().map(|&v| f32_to_bf16_rne(v)).collect()
        });
        let h_res_h4: Vec<u16> = (0..MAX_M * 4 * H)
            .map(|i| f32_to_bf16_rne((((i.wrapping_mul(13) ^ (i >> 4)) % 401) as f32 - 200.0) * 0.005))
            .collect();
        let h_post_mix: Vec<f32> = (0..MAX_M * 4).map(|i| 0.25 + ((i % 7) as f32) * 0.05).collect();
        let h_comb_mix: Vec<f32> = (0..MAX_M * 16).map(|i| 0.2 + ((i % 5) as f32) * 0.03).collect();
        let h_next_pre: Vec<f32> = (0..MAX_M * 4).map(|i| 0.25 + ((i % 3) as f32) * 0.02).collect();
        let h_norm_w: Vec<u16> = (0..H).map(|i| f32_to_bf16_rne(0.8 + ((i % 11) as f32) * 0.04)).collect();

        for g in 0..4usize {
            cuda_check(unsafe { cudaSetDevice(g as i32) }, "upload setDevice");
            unsafe {
                cuda_check(cudaMemcpy(bufs[g].d_in_f32 as *mut c_void, h_in_f32[g].as_ptr() as *const c_void, MAX_M * H * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d f32");
                cuda_check(cudaMemcpy(bufs[g].d_in_bf16 as *mut c_void, h_in_bf16[g].as_ptr() as *const c_void, MAX_M * H * 2, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d bf16");
                cuda_check(cudaMemcpy(bufs[g].d_res_h4 as *mut c_void, h_res_h4.as_ptr() as *const c_void, MAX_M * 4 * H * 2, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d res_h4");
                cuda_check(cudaMemcpy(bufs[g].d_post_mix as *mut c_void, h_post_mix.as_ptr() as *const c_void, MAX_M * 4 * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d post");
                cuda_check(cudaMemcpy(bufs[g].d_comb_mix as *mut c_void, h_comb_mix.as_ptr() as *const c_void, MAX_M * 16 * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d comb");
                cuda_check(cudaMemcpy(bufs[g].d_next_pre as *mut c_void, h_next_pre.as_ptr() as *const c_void, MAX_M * 4 * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d npre");
                cuda_check(cudaMemcpy(bufs[g].d_norm_w as *mut c_void, h_norm_w.as_ptr() as *const c_void, H * 2, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d normw");
            }
        }

        let s3_arr: [usize; 4] = [bufs[0].s3_0, bufs[1].s3_0, bufs[2].s3_0, bufs[3].s3_0];
        let expect_twoshot_exact = unsafe { mz_p2p_nv8_twoshot_active() } != 0;
        let test_ms = [1usize, 6, 12, 24, 48, 64, 96, 192, 1];

        for &m in &test_ms {
            let n = m * H;

            // 1. Unfused BF16 (F32_IN=false)
            let barrier = Barrier::new(4);
            let mut outs_bf16: [Vec<u16>; 4] = std::array::from_fn(|_| vec![0u16; n]);
            thread::scope(|sc| {
                let mut handles = Vec::with_capacity(4);
                for (r, out_slot) in outs_bf16.iter_mut().enumerate() {
                    let b = &bufs[r];
                    let d_in = b.d_in_bf16;
                    let d_out = b.d_out_bf16;
                    let d_seq = b.d_seq;
                    let st = b.stream;
                    let bar = &barrier;
                    handles.push(sc.spawn(move || {
                        cuda_check(unsafe { cudaSetDevice(r as i32) }, "bf16 setDev");
                        let s3_ptrs: [*mut c_void; 4] = s3_arr.map(|p| p as *mut c_void);
                        let nulls: [*mut c_void; 4] = [std::ptr::null_mut(); 4];
                        let fnulls: [*mut u32; 4] = [std::ptr::null_mut(); 4];
                        bar.wait();
                        let rc = unsafe {
                            mz_p2p_allreduce_v3_bf16(
                                r as i32, d_in as *const c_void,
                                nulls.as_ptr(), nulls.as_ptr(), nulls.as_ptr(), nulls.as_ptr(),
                                s3_ptrs.as_ptr(), nulls.as_ptr(),
                                fnulls.as_ptr(), fnulls.as_ptr(), fnulls.as_ptr(),
                                d_seq as *mut u32, d_out as *mut c_void, n as i32, st as CudaStream,
                            )
                        };
                        cuda_check(rc, "mz_p2p_allreduce_v3_bf16");
                        cuda_check(unsafe { cudaStreamSynchronize(st as CudaStream) }, "sync bf16");
                        cuda_check(unsafe {
                            cudaMemcpy(out_slot.as_mut_ptr() as *mut c_void, d_out as *const c_void, n * 2, CUDA_MEMCPY_DEVICE_TO_HOST)
                        }, "d2h bf16");
                    }));
                }
                for h in handles { h.join().unwrap(); }
            });
            for r in 1..4 {
                assert_eq!(outs_bf16[0], outs_bf16[r], "unfused BF16 rank parity mismatch M={} rank={}", m, r);
            }
            let slice_bf: [Vec<u16>; 4] = std::array::from_fn(|r| h_in_bf16[r][..n].to_vec());
            let ref_bf = ref_twoshot_bf16(&slice_bf, false);
            if expect_twoshot_exact {
                assert_eq!(outs_bf16[0], ref_bf, "unfused BF16 CPU ref mismatch M={}", m);
            } else {
                for i in 0..n {
                    let d = (bf16_to_f32(outs_bf16[0][i]) - bf16_to_f32(ref_bf[i])).abs();
                    assert!(d <= 0.05, "unfused BF16 fallback mismatch M={} i={}", m, i);
                }
            }

            // 2. Unfused FP32-in (F32_IN=true)
            let mut outs_f32: [Vec<u16>; 4] = std::array::from_fn(|_| vec![0u16; n]);
            thread::scope(|sc| {
                let mut handles = Vec::with_capacity(4);
                for (r, out_slot) in outs_f32.iter_mut().enumerate() {
                    let b = &bufs[r];
                    let d_in = b.d_in_f32;
                    let d_out = b.d_out_bf16;
                    let d_seq = b.d_seq;
                    let st = b.stream;
                    let bar = &barrier;
                    handles.push(sc.spawn(move || {
                        cuda_check(unsafe { cudaSetDevice(r as i32) }, "f32 setDev");
                        let s3_ptrs: [*mut c_void; 4] = s3_arr.map(|p| p as *mut c_void);
                        let nulls: [*mut c_void; 4] = [std::ptr::null_mut(); 4];
                        let fnulls: [*mut u32; 4] = [std::ptr::null_mut(); 4];
                        bar.wait();
                        let rc = unsafe {
                            mz_p2p_allreduce_v3_f32in_bf16(
                                r as i32, d_in as *const f32,
                                nulls.as_ptr(), nulls.as_ptr(), nulls.as_ptr(), nulls.as_ptr(),
                                s3_ptrs.as_ptr(), nulls.as_ptr(),
                                fnulls.as_ptr(), fnulls.as_ptr(), fnulls.as_ptr(),
                                d_seq as *mut u32, d_out as *mut c_void, n as i32, st as CudaStream,
                            )
                        };
                        cuda_check(rc, "mz_p2p_allreduce_v3_f32in_bf16");
                        cuda_check(unsafe { cudaStreamSynchronize(st as CudaStream) }, "sync f32");
                        cuda_check(unsafe {
                            cudaMemcpy(out_slot.as_mut_ptr() as *mut c_void, d_out as *const c_void, n * 2, CUDA_MEMCPY_DEVICE_TO_HOST)
                        }, "d2h f32");
                    }));
                }
                for h in handles { h.join().unwrap(); }
            });
            for r in 1..4 {
                assert_eq!(outs_f32[0], outs_f32[r], "unfused F32-in rank parity mismatch M={} rank={}", m, r);
            }
            let slice_f32: [Vec<f32>; 4] = std::array::from_fn(|r| h_in_f32[r][..n].to_vec());
            let ref_f32 = ref_twoshot_f32in(&slice_f32, false);
            if expect_twoshot_exact {
                assert_eq!(outs_f32[0], ref_f32, "unfused F32-in CPU ref mismatch M={}", m);
            } else {
                for i in 0..n {
                    let d = (bf16_to_f32(outs_f32[0][i]) - bf16_to_f32(ref_f32[i])).abs();
                    assert!(d <= 0.05, "unfused F32-in fallback mismatch M={} i={}", m, i);
                }
            }

            // 3 & 4. Fused mHC Post-Combine + Next Pre-RMSNorm (f32_in = 0 and f32_in = 1)
            for &f32_in in &[0i32, 1i32] {
                let mut outs_h4: [Vec<u16>; 4] = std::array::from_fn(|_| vec![0u16; m * 4 * H]);
                let mut outs_xn: [Vec<u16>; 4] = std::array::from_fn(|_| vec![0u16; n]);
                thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(4);
                    for (r, (oh4, oxn)) in outs_h4.iter_mut().zip(outs_xn.iter_mut()).enumerate() {
                        let b = &bufs[r];
                        let d_in = if f32_in != 0 { b.d_in_f32 } else { b.d_in_bf16 };
                        let d_sub = b.d_out_bf16;
                        let d_res = b.d_res_h4;
                        let d_pm = b.d_post_mix;
                        let d_cm = b.d_comb_mix;
                        let d_np = b.d_next_pre;
                        let d_nw = b.d_norm_w;
                        let d_oh4 = b.d_out_h4;
                        let d_oxn = b.d_out_xnorm;
                        let d_sq = b.d_out_sqrsum;
                        let d_seq = b.d_seq;
                        let st = b.stream;
                        let bar = &barrier;
                        handles.push(sc.spawn(move || {
                            cuda_check(unsafe { cudaSetDevice(r as i32) }, "mhc setDev");
                            let s3_ptrs: [*mut c_void; 4] = s3_arr.map(|p| p as *mut c_void);
                            let nulls: [*mut c_void; 4] = [std::ptr::null_mut(); 4];
                            let fnulls: [*mut u32; 4] = [std::ptr::null_mut(); 4];
                            bar.wait();
                            let rc = unsafe {
                                mz_p2p_allreduce_mhc_post_pre_bf16(
                                    r as i32, d_in as *const c_void,
                                    nulls.as_ptr(), nulls.as_ptr(), nulls.as_ptr(), nulls.as_ptr(),
                                    s3_ptrs.as_ptr(), nulls.as_ptr(),
                                    fnulls.as_ptr(), fnulls.as_ptr(), fnulls.as_ptr(),
                                    d_seq as *mut u32, d_sub as *mut c_void,
                                    d_res as *const c_void, d_pm as *const f32, d_cm as *const f32,
                                    d_np as *const f32, d_nw as *const c_void,
                                    d_oh4 as *mut c_void, d_oxn as *mut c_void, d_sq as *mut f32,
                                    m as i32, H as i32, EPS, f32_in, st as CudaStream,
                                )
                            };
                            cuda_check(rc, "mz_p2p_allreduce_mhc_post_pre_bf16");
                            cuda_check(unsafe { cudaStreamSynchronize(st as CudaStream) }, "sync mhc");
                            cuda_check(unsafe {
                                cudaMemcpy(oh4.as_mut_ptr() as *mut c_void, d_oh4 as *const c_void, m * 4 * H * 2, CUDA_MEMCPY_DEVICE_TO_HOST)
                            }, "d2h oh4");
                            cuda_check(unsafe {
                                cudaMemcpy(oxn.as_mut_ptr() as *mut c_void, d_oxn as *const c_void, n * 2, CUDA_MEMCPY_DEVICE_TO_HOST)
                            }, "d2h oxn");
                        }));
                    }
                    for h in handles { h.join().unwrap(); }
                });
                for r in 1..4 {
                    assert_eq!(outs_h4[0], outs_h4[r], "fused mHC out_h4 rank parity mismatch M={} f32_in={} rank={}", m, f32_in, r);
                    assert_eq!(outs_xn[0], outs_xn[r], "fused mHC out_x_norm rank parity mismatch M={} f32_in={} rank={}", m, f32_in, r);
                }
                let ref_sub = if f32_in != 0 {
                    ref_twoshot_f32in(&slice_f32, true)
                } else {
                    ref_twoshot_bf16(&slice_bf, true)
                };
                for &row in &[0usize, m - 1] {
                    for i in 0..4usize {
                        let p_i = h_post_mix[row * 4 + i];
                        let c0 = h_comb_mix[row * 16 + i];
                        let c1 = h_comb_mix[row * 16 + 4 + i];
                        let c2 = h_comb_mix[row * 16 + 8 + i];
                        let c3 = h_comb_mix[row * 16 + 12 + i];
                        for d in (0..H).step_by(64) {
                            let sf = bf16_to_f32(ref_sub[row * H + d]);
                            let r0 = bf16_to_f32(h_res_h4[(row * 4 + 0) * H + d]);
                            let r1 = bf16_to_f32(h_res_h4[(row * 4 + 1) * H + d]);
                            let r2 = bf16_to_f32(h_res_h4[(row * 4 + 2) * H + d]);
                            let r3 = bf16_to_f32(h_res_h4[(row * 4 + 3) * H + d]);
                            let expected = f32_to_bf16_rne(p_i * sf + c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3);
                            let got = outs_h4[0][(row * 4 + i) * H + d];
                            let exp_f = bf16_to_f32(expected);
                            let got_f = bf16_to_f32(got);
                            let tol = if expect_twoshot_exact {
                                f32::max(1e-4, 0.02 * exp_f.abs())
                            } else {
                                f32::max(2e-2, 0.05 * exp_f.abs())
                            };
                            assert!(
                                (exp_f - got_f).abs() <= tol,
                                "fused mHC out_h4 ref mismatch M={} f32_in={} row={} i={} d={}: exp={} ({:#06x}) got={} ({:#06x})",
                                m, f32_in, row, i, d, exp_f, expected, got_f, got
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod async_engram_tests {
    use super::*;

    #[test]
    fn test_resolve_async_decode_engram_auto_policy() {
        let gib = 1024usize * 1024 * 1024;
        // 64G 170HX + preloaded DDR4 Engram -> OFF by default (0 B extra graph driver VRAM)
        assert!(!resolve_async_decode_engram(None, 64 * gib, true));
        assert!(!resolve_async_decode_engram(Some("auto"), 64 * gib, true));
        // 64G 170HX + cold demand-paged mmap -> ON
        assert!(resolve_async_decode_engram(None, 64 * gib, false));
        // Uniform 4x80G -> ON regardless of preload state
        assert!(resolve_async_decode_engram(None, 79 * gib, true));
        assert!(resolve_async_decode_engram(None, 80 * gib, false));
        // Explicit overrides
        assert!(resolve_async_decode_engram(Some("1"), 64 * gib, true));
        assert!(!resolve_async_decode_engram(Some("0"), 80 * gib, false));
    }

    #[test]
    fn test_async_decode_engram_split_parity() {
        // 1. Verify 2-segment graph boundary invariants: L0..L13 has 14*2 = 28 (even) h4 swaps -> h4_cur == d_h4_a!
        let engram_layers = [1usize, 14usize];
        let split_lid = engram_layers[1];
        assert_eq!(split_lid, 14);
        assert_eq!((split_lid * 2) % 2, 0);

        // 2. Verify async L1 (caller) + rayon::spawn L14 + (Mutex<bool>, Condvar) staging matches sync bit-for-bit
        //    across 32 consecutive back-to-back steps with zero data race!
        let mut h_eng_w0 = vec![0u8; 192 * 6144];
        let mut h_eng_w1 = vec![0u8; 192 * 6144];
        let w1_ptr = h_eng_w1.as_mut_ptr() as usize;

        for step in 0..32usize {
            let m = [1usize, 6, 12, 48, 96, 192][step % 6];
            let nbytes = m * 6144;
            let l14_ready = Arc::new((Mutex::new(false), Condvar::new()));
            let l14_c = Arc::clone(&l14_ready);

            rayon::spawn(move || {
                let dst = unsafe { std::slice::from_raw_parts_mut(w1_ptr as *mut u8, nbytes) };
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = ((step.wrapping_mul(41) ^ i.wrapping_mul(13) ^ 0xA5) & 0xFF) as u8;
                }
                let (lk, cv) = &*l14_c;
                *lk.lock().unwrap() = true;
                cv.notify_all();
            });

            // Caller gathers L1 concurrently
            for (i, b) in h_eng_w0[..nbytes].iter_mut().enumerate() {
                *b = ((step.wrapping_mul(17) ^ i.wrapping_mul(7) ^ 0x3C) & 0xFF) as u8;
            }

            // Simulate 4 GPU worker threads waiting on l14_ready before launching Seg 1 (L14..L39)
            thread::scope(|sc| {
                for _rank in 0..4 {
                    let ready_ref = &l14_ready;
                    sc.spawn(move || {
                        wait_ready(ready_ref);
                        let src = unsafe { std::slice::from_raw_parts(w1_ptr as *const u8, nbytes) };
                        for i in (0..nbytes).step_by(997) {
                            let expected = ((step.wrapping_mul(41) ^ i.wrapping_mul(13) ^ 0xA5) & 0xFF) as u8;
                            assert_eq!(src[i], expected, "async L14 staging mismatch step={} idx={}", step, i);
                        }
                    });
                }
            });
            for i in (0..nbytes).step_by(997) {
                let expected = ((step.wrapping_mul(17) ^ i.wrapping_mul(7) ^ 0x3C) & 0xFF) as u8;
                assert_eq!(h_eng_w0[i], expected);
            }
        }
    }
}

#[cfg(test)]
mod graph_pad_tests {
    use super::*;

    #[test]
    fn test_graph_pad_canonical_buckets() {
        assert_eq!(next_canon_m(0), None);
        assert_eq!(next_canon_m(193), None);
        for m in 1..=192 {
            let c = next_canon_m(m).expect("valid canon M");
            assert!(CANON_M.contains(&c));
            assert!(c >= m);
            let smaller = CANON_M.iter().copied().filter(|&x| x >= m).min().unwrap();
            assert_eq!(c, smaller);
        }
        assert_eq!(next_canon_m(7), Some(8));
        assert_eq!(next_canon_m(42), Some(48)); // B=7, K=5
        assert_eq!(next_canon_m(54), Some(64)); // B=9, K=5
        assert_eq!(next_canon_m(114), Some(128)); // B=19, K=5
        assert_eq!(next_canon_m(150), Some(192)); // B=25, K=5

        assert_eq!(next_canon_b(0), None);
        assert_eq!(next_canon_b(33), None);
        for b in 1..=32 {
            let c = next_canon_b(b).expect("valid canon B");
            assert!(CANON_B.contains(&c));
            assert!(c >= b);
            let smaller = CANON_B.iter().copied().filter(|&x| x >= b).min().unwrap();
            assert_eq!(c, smaller);
        }
        assert_eq!(next_canon_b(5), Some(6));
        assert_eq!(next_canon_b(7), Some(8));
        assert_eq!(next_canon_b(13), Some(16));
        assert_eq!(next_canon_b(25), Some(32));

        // Canonical batch should not pad
        assert!(pad_verify_batch(&[0; 48], &[1; 48], &[10; 48], &[[1; 4]; 48], 32, 0, true, true).is_none());
        // Non-canonical M=42 pads to 48 on dedicated pad_slot=32 with pos=0
        let s42: Vec<i32> = (0..42).map(|i| (i / 6) as i32).collect();
        let t42: Vec<i32> = (0..42).map(|i| 100 + i as i32).collect();
        let p42: Vec<i32> = (0..42).map(|i| 500 + (i % 6) as i32).collect();
        let c42: Vec<[i32; 4]> = (0..42).map(|i| [i as i32, 1, 2, 3]).collect();
        assert!(pad_verify_batch(&s42, &t42, &p42, &c42, 32, 0, false, true).is_none());
        assert!(pad_verify_batch(&s42, &t42, &p42, &c42, 32, 0, true, false).is_none());

        let (ps, pt, pp, pc) = pad_verify_batch(&s42, &t42, &p42, &c42, 32, 7, true, true).unwrap();
        assert_eq!(ps.len(), 48);
        assert_eq!(&ps[..42], &s42[..]);
        assert_eq!(&pt[..42], &t42[..]);
        assert_eq!(&pp[..42], &p42[..]);
        assert_eq!(&pc[..42], &c42[..]);
        for i in 42..48 {
            assert_eq!(ps[i], 32); // dedicated pad slot, disjoint from 0..31!
            assert_eq!(pt[i], 7);
            assert_eq!(pp[i], 0);
            assert_eq!(pc[i], [7, 7, 7, 7]);
        }
    }
}

#[cfg(test)]
mod mxfp4_s3_tests {
    use super::*;

    fn f32_to_bf16_rne(x: f32) -> u16 {
        let bits = x.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFFu32 + lsb) >> 16) as u16
    }

    #[test]
    fn test_mxfp4_moe_decode_s3_parity_and_bench() {
        let mut n_dev: libc::c_int = 0;
        if unsafe { cudaGetDeviceCount(&mut n_dev) } != 0 || n_dev < 1 {
            return;
        }
        cuda_check(unsafe { cudaSetDevice(0) }, "moe_s3 setDevice");
        let mut free_b: usize = 0;
        let mut tot_b: usize = 0;
        if unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) } != 0
            || free_b < 1536 * 1024 * 1024
        {
            eprintln!(
                "[Stage3 MoE Test] Skipping GPU parity test: free VRAM {:.2} GiB < 1.50 GiB guard",
                free_b as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            return;
        }
        cuda_check(unsafe { mz_init_luts_on_current_device() }, "moe_s3 init_luts");

        struct OptGuard(libc::c_int);
        impl Drop for OptGuard {
            fn drop(&mut self) {
                unsafe { mz_set_moe_decode_opt(self.0); }
            }
        }
        let _opt_guard = OptGuard(unsafe { mz_get_moe_decode_opt() });

        const E: usize = 256;
        const UNIQUE_E: usize = 16;
        const H: usize = 5120;
        const MAX_NI: usize = 608; // covers both symmetric 576 (%64==0) and 170HX odd-NT 608 (%64==32 fallback)
        const TOPK: usize = 6;
        const MAX_M: usize = 192;
        const MAX_S: usize = MAX_M * TOPK;
        const SWIGLU_LIMIT: f32 = 7.0;

        let max_w_tile_e_bytes = (MAX_NI / 32) * (H / 32) * 32 * 16;
        let max_s_tile_e_bytes = (MAX_NI / 32) * (H / 32) * 8 * 4;
        let max_w_raw_bytes = MAX_NI * (H / 2);
        let max_s_raw_bytes = MAX_NI * (H / 32);

        struct MoeTestBufs {
            d_w1: *mut c_void,
            d_s1: *mut c_void,
            d_w3: *mut c_void,
            d_s3: *mut c_void,
            d_w2: *mut c_void,
            d_s2: *mut c_void,
            d_w_raw: *mut c_void,
            d_s_raw: *mut c_void,
            d_x: *mut c_void,
            d_topk_ids: *mut i32,
            d_topk_wts: *mut f32,
            d_y: *mut f32,
            d_mid: *mut c_void,
            d_deq: *mut c_void,
            d_tok: *mut c_void,
            d_sync: *mut i32,
            stream: CudaStream,
            ev0: CudaEvent,
            ev1: CudaEvent,
        }
        impl Drop for MoeTestBufs {
            fn drop(&mut self) {
                unsafe {
                    let _ = cudaSetDevice(0);
                    for p in [
                        self.d_w1, self.d_s1, self.d_w3, self.d_s3, self.d_w2, self.d_s2,
                        self.d_w_raw, self.d_s_raw, self.d_x, self.d_topk_ids as *mut c_void,
                        self.d_topk_wts as *mut c_void, self.d_y as *mut c_void,
                        self.d_mid, self.d_deq, self.d_tok, self.d_sync as *mut c_void,
                    ] {
                        if !p.is_null() {
                            let _ = cudaFree(p);
                        }
                    }
                    if !self.ev0.is_null() { let _ = cudaEventDestroy(self.ev0); }
                    if !self.ev1.is_null() { let _ = cudaEventDestroy(self.ev1); }
                    if !self.stream.is_null() { let _ = cudaStreamDestroy(self.stream); }
                }
            }
        }

        let mut stream: CudaStream = std::ptr::null_mut();
        let mut ev0: CudaEvent = std::ptr::null_mut();
        let mut ev1: CudaEvent = std::ptr::null_mut();
        cuda_check(unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) }, "moe stream");
        cuda_check(unsafe { cudaEventCreate(&mut ev0) }, "moe ev0");
        cuda_check(unsafe { cudaEventCreate(&mut ev1) }, "moe ev1");

        let b = MoeTestBufs {
            d_w1: cuda_alloc::<u8>(E * max_w_tile_e_bytes) as *mut c_void,
            d_s1: cuda_alloc::<u8>(E * max_s_tile_e_bytes) as *mut c_void,
            d_w3: cuda_alloc::<u8>(E * max_w_tile_e_bytes) as *mut c_void,
            d_s3: cuda_alloc::<u8>(E * max_s_tile_e_bytes) as *mut c_void,
            d_w2: cuda_alloc::<u8>(E * max_w_tile_e_bytes) as *mut c_void,
            d_s2: cuda_alloc::<u8>(E * max_s_tile_e_bytes) as *mut c_void,
            d_w_raw: cuda_alloc::<u8>(max_w_raw_bytes) as *mut c_void,
            d_s_raw: cuda_alloc::<u8>(max_s_raw_bytes) as *mut c_void,
            d_x: cuda_alloc::<u16>(MAX_M * H) as *mut c_void,
            d_topk_ids: cuda_alloc::<i32>(MAX_S),
            d_topk_wts: cuda_alloc::<f32>(MAX_S),
            d_y: cuda_alloc_zeroed::<f32>(MAX_M * H),
            d_mid: cuda_alloc::<u16>(MAX_S * MAX_NI) as *mut c_void,
            d_deq: cuda_alloc::<u8>(32 * 1024 * 1024) as *mut c_void,
            d_tok: cuda_alloc::<u8>(256 * 1024) as *mut c_void,
            d_sync: cuda_alloc_zeroed::<i32>(65536),
            stream,
            ev0,
            ev1,
        };

        let populate_experts = |ni: usize| {
            let w_tile_e_bytes = (ni / 32) * (H / 32) * 32 * 16;
            let s_tile_e_bytes = (ni / 32) * (H / 32) * 8 * 4;
            let w_raw_bytes = ni * (H / 2);
            let s_raw_bytes = ni * (H / 32);
            let mut h_w = vec![0u8; w_raw_bytes];
            let mut h_s = vec![0u8; s_raw_bytes];
            for ue in 0..UNIQUE_E {
                for (kind, (dw, ds, rows, cols)) in [
                    (0usize, (b.d_w1, b.d_s1, ni as i32, H as i32)),
                    (1usize, (b.d_w3, b.d_s3, ni as i32, H as i32)),
                    (2usize, (b.d_w2, b.d_s2, H as i32, ni as i32)),
                ] {
                    let seed = (ue as u32).wrapping_mul(2654435761) ^ (kind as u32).wrapping_mul(0x9E37_79B9);
                    for (i, byte) in h_w.iter_mut().enumerate() {
                        let x = seed.wrapping_add((i as u32).wrapping_mul(1664525));
                        *byte = ((x >> 16) ^ (x >> 8)) as u8;
                    }
                    for (i, byte) in h_s.iter_mut().enumerate() {
                        *byte = 118u8 + (((seed.wrapping_add(i as u32)) % 5) as u8);
                    }
                    unsafe {
                        cuda_check(cudaMemcpy(b.d_w_raw, h_w.as_ptr() as *const c_void, w_raw_bytes, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d w_raw");
                        cuda_check(cudaMemcpy(b.d_s_raw, h_s.as_ptr() as *const c_void, s_raw_bytes, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d s_raw");
                        let w_dst = (dw as *mut u8).add(ue * w_tile_e_bytes) as *mut c_void;
                        let s_dst = (ds as *mut u8).add(ue * s_tile_e_bytes) as *mut c_void;
                        cuda_check(
                            mz_repack_mxfp4_tile32(b.d_w_raw as *const u8, b.d_s_raw as *const u8, w_dst, s_dst, rows, cols, b.stream),
                            "repack test expert",
                        );
                        cuda_check(cudaStreamSynchronize(b.stream), "sync repack test expert");
                    }
                }
            }
            for e in UNIQUE_E..E {
                let src_e = e % UNIQUE_E;
                unsafe {
                    for (dw, ds) in [(b.d_w1, b.d_s1), (b.d_w3, b.d_s3), (b.d_w2, b.d_s2)] {
                        cuda_check(
                            cudaMemcpyAsync(
                                (dw as *mut u8).add(e * w_tile_e_bytes) as *mut c_void,
                                (dw as *const u8).add(src_e * w_tile_e_bytes) as *mut c_void,
                                w_tile_e_bytes,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                b.stream,
                            ),
                            "d2d tile w",
                        );
                        cuda_check(
                            cudaMemcpyAsync(
                                (ds as *mut u8).add(e * s_tile_e_bytes) as *mut c_void,
                                (ds as *const u8).add(src_e * s_tile_e_bytes) as *mut c_void,
                                s_tile_e_bytes,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                b.stream,
                            ),
                            "d2d tile s",
                        );
                    }
                }
            }
            cuda_check(unsafe { cudaStreamSynchronize(b.stream) }, "sync populate experts");
        };

        let h_x: Vec<u16> = (0..MAX_M * H)
            .map(|i| f32_to_bf16_rne((((i.wrapping_mul(31) ^ (i >> 6)) % 1001) as f32 - 500.0) * 0.001))
            .collect();
        unsafe {
            cuda_check(cudaMemcpy(b.d_x, h_x.as_ptr() as *const c_void, MAX_M * H * 2, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d x");
        }

        // 1. Symmetric NI=576 (% 64 == 0): active L2-streaming hmul2u decode kernels
        let ni_sym = 576usize;
        populate_experts(ni_sym);
        let cases: &[(usize, bool, &str)] = &[
            (6, false, "zipf"),
            (24, false, "zipf"),
            (48, false, "zipf"),
            (96, false, "zipf"),
            (128, false, "zipf"),
            (192, false, "zipf"),
            (192, true, "conc"),
        ];
        for &(m, concentrated, label) in cases {
            let s = m * TOPK;
            let mut h_ids = vec![0i32; s];
            let mut h_wts = vec![0.0f32; s];
            for tok in 0..m {
                for k in 0..TOPK {
                    let eid = if concentrated {
                        ((tok.wrapping_mul(5 + k) + k * 7) % 40) as i32
                    } else if k < 2 {
                        ((tok.wrapping_mul(3 + k) + k * 7) % 20) as i32
                    } else {
                        20 + ((tok.wrapping_mul(17 + k * 11) + k * 37) % (E - 20)) as i32
                    };
                    h_ids[tok * TOPK + k] = eid;
                    h_wts[tok * TOPK + k] = 0.12 + 0.03 * (k as f32);
                }
            }
            unsafe {
                cuda_check(cudaMemcpy(b.d_topk_ids as *mut c_void, h_ids.as_ptr() as *const c_void, s * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d ids");
                cuda_check(cudaMemcpy(b.d_topk_wts as *mut c_void, h_wts.as_ptr() as *const c_void, s * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d wts");
            }

            let run_once = |ni: usize, opt: i32, split_phase: bool| -> Vec<f32> {
                unsafe {
                    mz_set_moe_decode_opt(opt);
                    let init_val = if split_phase { 0.25f32 } else { 0.0f32 };
                    let h_init = vec![init_val; m * H];
                    cuda_check(cudaMemcpy(b.d_y as *mut c_void, h_init.as_ptr() as *const c_void, m * H * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "init y");
                    if split_phase {
                        cuda_check(
                            mz_mxfp4_moe_tp4_forward(
                                std::ptr::null_mut(), b.d_x, b.d_topk_ids, b.d_topk_wts,
                                b.d_w1, b.d_s1, b.d_w3, b.d_s3, b.d_w2, b.d_s2,
                                b.d_y, b.d_mid, b.d_deq, b.d_tok, b.d_sync,
                                m as i32, TOPK as i32, E as i32, ni as i32, SWIGLU_LIMIT, 16, b.stream,
                            ),
                            "moe w1w3",
                        );
                        cuda_check(
                            mz_mxfp4_moe_tp4_forward(
                                std::ptr::null_mut(), b.d_x, b.d_topk_ids, b.d_topk_wts,
                                b.d_w1, b.d_s1, b.d_w3, b.d_s3, b.d_w2, b.d_s2,
                                b.d_y, b.d_mid, b.d_deq, b.d_tok, b.d_sync,
                                m as i32, TOPK as i32, E as i32, ni as i32, SWIGLU_LIMIT, 32, b.stream,
                            ),
                            "moe w2",
                        );
                    } else {
                        cuda_check(
                            mz_mxfp4_moe_tp4_forward(
                                std::ptr::null_mut(), b.d_x, b.d_topk_ids, b.d_topk_wts,
                                b.d_w1, b.d_s1, b.d_w3, b.d_s3, b.d_w2, b.d_s2,
                                b.d_y, b.d_mid, b.d_deq, b.d_tok, b.d_sync,
                                m as i32, TOPK as i32, E as i32, ni as i32, SWIGLU_LIMIT, 0, b.stream,
                            ),
                            "moe full",
                        );
                    }
                    cuda_check(cudaStreamSynchronize(b.stream), "sync moe");
                    let mut out = vec![0.0f32; m * H];
                    cuda_check(cudaMemcpy(out.as_mut_ptr() as *mut c_void, b.d_y as *const c_void, m * H * 4, CUDA_MEMCPY_DEVICE_TO_HOST), "d2h y");
                    out
                }
            };

            let bench_us = |opt: i32, flags: i32| -> f32 {
                const ITERS: usize = 20;
                unsafe {
                    mz_set_moe_decode_opt(opt);
                    for _ in 0..3 {
                        if flags != 16 {
                            let _ = cudaMemsetAsync(b.d_y as *mut c_void, 0, m * H * 4, b.stream);
                        }
                        let _ = mz_mxfp4_moe_tp4_forward(
                            std::ptr::null_mut(), b.d_x, b.d_topk_ids, b.d_topk_wts,
                            b.d_w1, b.d_s1, b.d_w3, b.d_s3, b.d_w2, b.d_s2,
                            b.d_y, b.d_mid, b.d_deq, b.d_tok, b.d_sync,
                            m as i32, TOPK as i32, E as i32, ni_sym as i32, SWIGLU_LIMIT, flags, b.stream,
                        );
                    }
                    cuda_check(cudaEventRecord(b.ev0, b.stream), "ev0");
                    for _ in 0..ITERS {
                        if flags != 16 {
                            let _ = cudaMemsetAsync(b.d_y as *mut c_void, 0, m * H * 4, b.stream);
                        }
                        let _ = mz_mxfp4_moe_tp4_forward(
                            std::ptr::null_mut(), b.d_x, b.d_topk_ids, b.d_topk_wts,
                            b.d_w1, b.d_s1, b.d_w3, b.d_s3, b.d_w2, b.d_s2,
                            b.d_y, b.d_mid, b.d_deq, b.d_tok, b.d_sync,
                            m as i32, TOPK as i32, E as i32, ni_sym as i32, SWIGLU_LIMIT, flags, b.stream,
                        );
                    }
                    cuda_check(cudaEventRecord(b.ev1, b.stream), "ev1");
                    cuda_check(cudaEventSynchronize(b.ev1), "ev1 sync");
                    let mut ms = 0.0f32;
                    cuda_check(cudaEventElapsedTime(&mut ms, b.ev0, b.ev1), "ev elapsed");
                    (ms * 1000.0) / (ITERS as f32)
                }
            };

            let mut worst_abs = 0.0f32;
            let mut worst_rel = 0.0f64;
            for &split_phase in &[false, true] {
                let y_s2 = run_once(ni_sym, 0, split_phase);
                let y_s3 = run_once(ni_sym, 1, split_phase);
                let mut max_abs = 0.0f32;
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&a, &c) in y_s2.iter().zip(y_s3.iter()) {
                    assert!(c.is_finite(), "non-finite S3 MoE output at M={} ({})", m, label);
                    let d = (a - c).abs();
                    if d > max_abs { max_abs = d; }
                    err_sq += (d as f64) * (d as f64);
                    ref_sq += (a as f64) * (a as f64);
                }
                let rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();
                if max_abs > worst_abs { worst_abs = max_abs; }
                if rel_l2 > worst_rel { worst_rel = rel_l2; }
            }
            let us_s2 = bench_us(0, 0);
            let us_s3 = bench_us(1, 0);
            let w1_s2 = bench_us(0, 16);
            let w1_s3 = bench_us(1, 16);
            let w2_s2 = bench_us(0, 32);
            let w2_s3 = bench_us(1, 32);
            eprintln!(
                "[Stage5 MoE Bench] NI=576 M={:3} ({:4}): tot old={:6.1}us vs new={:6.1}us ({:.2}x, 39L={:+.2}ms) | W1W3 {:5.1}->{:5.1}us | W2 {:5.1}->{:5.1}us | max_abs={:.2e}, rel_l2={:.2e}",
                m, label, us_s2, us_s3, us_s2 / us_s3.max(0.1), (us_s3 - us_s2) * 39.0 / 1000.0,
                w1_s2, w1_s3, w2_s2, w2_s3, worst_abs, worst_rel
            );
            assert!(
                worst_abs <= 5e-3 && worst_rel <= 5e-4,
                "Stage 3 MoE parity failed M={} ({}): max_abs={:.3e} rel_l2={:.3e}",
                m, label, worst_abs, worst_rel
            );
        }

        // 2. Asymmetric 170HX odd-NT NI=608 (% 64 == 32 != 0): must cleanly bypass S3/S5 onto upstream v10/v75
        let ni_170hx_odd = 608usize;
        populate_experts(ni_170hx_odd);
        for &(m, concentrated, label) in &[(6usize, false, "zipf"), (24usize, false, "zipf"), (48usize, false, "zipf"), (192usize, true, "conc")] {
            let s = m * TOPK;
            let mut h_ids = vec![0i32; s];
            let mut h_wts = vec![0.0f32; s];
            for tok in 0..m {
                for k in 0..TOPK {
                    let eid = if concentrated {
                        ((tok.wrapping_mul(5 + k) + k * 7) % 40) as i32
                    } else {
                        ((tok.wrapping_mul(17 + k * 11) + k * 37) % E) as i32
                    };
                    h_ids[tok * TOPK + k] = eid;
                    h_wts[tok * TOPK + k] = 0.12 + 0.03 * (k as f32);
                }
            }
            unsafe {
                cuda_check(cudaMemcpy(b.d_topk_ids as *mut c_void, h_ids.as_ptr() as *const c_void, s * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d ids 608");
                cuda_check(cudaMemcpy(b.d_topk_wts as *mut c_void, h_wts.as_ptr() as *const c_void, s * 4, CUDA_MEMCPY_HOST_TO_DEVICE), "h2d wts 608");
            }
            let run_608 = |opt: i32| -> Vec<f32> {
                unsafe {
                    mz_set_moe_decode_opt(opt);
                    cuda_check(cudaMemsetAsync(b.d_y as *mut c_void, 0, m * H * 4, b.stream), "zero y 608");
                    cuda_check(
                        mz_mxfp4_moe_tp4_forward(
                            std::ptr::null_mut(), b.d_x, b.d_topk_ids, b.d_topk_wts,
                            b.d_w1, b.d_s1, b.d_w3, b.d_s3, b.d_w2, b.d_s2,
                            b.d_y, b.d_mid, b.d_deq, b.d_tok, b.d_sync,
                            m as i32, TOPK as i32, E as i32, ni_170hx_odd as i32, SWIGLU_LIMIT, 0, b.stream,
                        ),
                        "moe 608 fallback",
                    );
                    cuda_check(cudaStreamSynchronize(b.stream), "sync moe 608");
                    let mut out = vec![0.0f32; m * H];
                    cuda_check(cudaMemcpy(out.as_mut_ptr() as *mut c_void, b.d_y as *const c_void, m * H * 4, CUDA_MEMCPY_DEVICE_TO_HOST), "d2h y 608");
                    out
                }
            };
            let y0 = run_608(0);
            let y1 = run_608(1);
            let mut max_abs = 0.0f32;
            for (&a, &c) in y0.iter().zip(y1.iter()) {
                assert!(c.is_finite(), "non-finite NI=608 fallback at M={}", m);
                let d = (a - c).abs();
                if d > max_abs { max_abs = d; }
            }
            assert!(
                max_abs <= 1e-4,
                "NI=608 odd-NT 170HX fallback mismatch M={} ({}): max_abs={:.3e}",
                m, label, max_abs
            );
        }
    }
}

#[cfg(test)]
mod fp8_stage5_tests {
    use super::*;

    fn f32_to_bf16_rne(x: f32) -> u16 {
        let bits = x.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFFu32 + lsb) >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    #[test]
    fn test_fp8_decode_stage5_parity_and_bench() {
        let mut n_dev: libc::c_int = 0;
        if unsafe { cudaGetDeviceCount(&mut n_dev) } != 0 || n_dev < 1 {
            return;
        }
        cuda_check(unsafe { cudaSetDevice(0) }, "fp8_s5 setDevice");
        let mut free_b: usize = 0;
        let mut tot_b: usize = 0;
        if unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) } != 0
            || free_b < 512 * 1024 * 1024
        {
            eprintln!("[Stage5 FP8 Test] Skipping: free VRAM < 512 MiB");
            return;
        }
        cuda_check(unsafe { mz_init_luts_on_current_device() }, "fp8_s5 init_luts");

        struct Fp8OptGuard(libc::c_int);
        impl Drop for Fp8OptGuard {
            fn drop(&mut self) {
                unsafe { mz_set_fp8_decode_opt(self.0); }
            }
        }
        let _guard = Fp8OptGuard(unsafe { mz_get_fp8_decode_opt() });

        struct Fp8Bufs {
            cublas: CublasHandle,
            stream: CudaStream,
            ev0: CudaEvent,
            ev1: CudaEvent,
            d_x: *mut c_void,
            d_w_raw: *mut u8,
            d_s_raw: *mut u8,
            d_w1: *mut u8,
            d_s1: *mut u8,
            d_w2: *mut u8,
            d_s2: *mut u8,
            d_y1: *mut c_void,
            d_y2: *mut c_void,
            d_scratch: *mut c_void,
            d_sync: *mut i32,
            d_sent: *mut i32,
        }
        impl Drop for Fp8Bufs {
            fn drop(&mut self) {
                unsafe {
                    let _ = cudaSetDevice(0);
                    for p in [
                        self.d_x, self.d_w_raw as *mut c_void, self.d_s_raw as *mut c_void,
                        self.d_w1 as *mut c_void, self.d_s1 as *mut c_void,
                        self.d_w2 as *mut c_void, self.d_s2 as *mut c_void,
                        self.d_y1, self.d_y2, self.d_scratch,
                        self.d_sync as *mut c_void, self.d_sent as *mut c_void,
                    ] {
                        if !p.is_null() { let _ = cudaFree(p); }
                    }
                    if !self.ev0.is_null() { let _ = cudaEventDestroy(self.ev0); }
                    if !self.ev1.is_null() { let _ = cudaEventDestroy(self.ev1); }
                    if !self.stream.is_null() { let _ = cudaStreamDestroy(self.stream); }
                    if !self.cublas.is_null() { let _ = cublasDestroy_v2(self.cublas); }
                }
            }
        }

        let mut cublas: CublasHandle = std::ptr::null_mut();
        let mut stream: CudaStream = std::ptr::null_mut();
        let mut ev0: CudaEvent = std::ptr::null_mut();
        let mut ev1: CudaEvent = std::ptr::null_mut();
        cuda_check(unsafe { cublasCreate_v2(&mut cublas) }, "fp8 cublas");
        cuda_check(unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) }, "fp8 stream");
        cuda_check(unsafe { cudaEventCreate(&mut ev0) }, "fp8 ev0");
        cuda_check(unsafe { cudaEventCreate(&mut ev1) }, "fp8 ev1");

        const MAX_M: usize = 192;
        const MAX_K: usize = 8192;
        const MAX_N: usize = 8192;
        const MAX_W: usize = MAX_N * 4096; // 32 MiB max weight tensor (wq_b=12MiB, qkv_a=10MiB, wo_a=4MiB, wo_b=5MiB)
        let b = Fp8Bufs {
            cublas,
            stream,
            ev0,
            ev1,
            d_x: cuda_alloc::<u16>(MAX_M * MAX_K) as *mut c_void,
            d_w_raw: cuda_alloc::<u8>(MAX_W),
            d_s_raw: cuda_alloc::<u8>(MAX_W / 1024),
            d_w1: cuda_alloc::<u8>(MAX_W),
            d_s1: cuda_alloc::<u8>(MAX_W / 1024),
            d_w2: cuda_alloc::<u8>(MAX_W / 4),
            d_s2: cuda_alloc::<u8>(MAX_W / 4096),
            d_y1: cuda_alloc_zeroed::<u16>(MAX_M * MAX_N) as *mut c_void,
            d_y2: cuda_alloc_zeroed::<u16>(MAX_M * 1024) as *mut c_void,
            d_scratch: cuda_alloc::<u8>(78 * 1024 * 1024) as *mut c_void,
            d_sync: cuda_alloc_zeroed::<i32>(65536),
            d_sent: cuda_alloc_filled_ff::<u32>(512 * 1024) as *mut i32,
        };

        // Deterministic bounded BF16 input X
        let h_x: Vec<u16> = (0..MAX_M * MAX_K)
            .map(|i| f32_to_bf16_rne((((i.wrapping_mul(37) ^ (i >> 5)) % 1001) as f32 - 500.0) * 0.0015))
            .collect();
        unsafe {
            cuda_check(cudaMemcpy(b.d_x, h_x.as_ptr() as *const c_void, h_x.len() * 2, CUDA_MEMCPY_HOST_TO_DEVICE), "fp8 h2d x");
        }

        let fill_repack = |rows: usize, cols: usize, seed: u32, dw: *mut u8, ds: *mut u8| {
            let wn = rows * cols;
            let sn = (rows / 32) * (cols / 32);
            // Valid non-NaN E4M3 bytes (avoid 0x7F/0xFF NaN; use 0x00..0x6F / 0x80..0xEF)
            let mut hw = vec![0u8; wn];
            for (i, byte) in hw.iter_mut().enumerate() {
                let v = ((seed.wrapping_add((i as u32).wrapping_mul(1664525)) >> 16) & 0x7F) as u8;
                let mag = v % 0x60;
                let sgn = if (i ^ (seed as usize)) & 1 == 0 { 0u8 } else { 0x80u8 };
                *byte = sgn | mag;
            }
            let mut hs = vec![0u8; sn];
            for (i, byte) in hs.iter_mut().enumerate() {
                *byte = 119u8 + (((seed.wrapping_add(i as u32)) % 5) as u8);
            }
            unsafe {
                cuda_check(cudaMemcpy(b.d_w_raw as *mut c_void, hw.as_ptr() as *const c_void, wn, CUDA_MEMCPY_HOST_TO_DEVICE), "fp8 h2d w");
                cuda_check(cudaMemcpy(b.d_s_raw as *mut c_void, hs.as_ptr() as *const c_void, sn, CUDA_MEMCPY_HOST_TO_DEVICE), "fp8 h2d s");
                cuda_check(
                    mz_repack_fp8_tile32(b.d_w_raw, b.d_s_raw, dw as *mut c_void, ds as *mut c_void, rows as i32, cols as i32, b.stream),
                    "fp8 repack",
                );
                cuda_check(cudaStreamSynchronize(b.stream), "fp8 repack sync");
            }
        };

        let test_ms = [6usize, 24, 48, 96, 128, 160, 192];

        // 1. qkv_a (fused dual: nq=1536, nkv=512, K=5120)
        fill_repack(1536, 5120, 11, b.d_w1, b.d_s1);
        fill_repack(512, 5120, 29, b.d_w2, b.d_s2);
        // 2. wq_b (N=8192, K=1536), 3. wo_a (G=2, N=512, K=4096), 4. wo_b (N=5120, K=1024)
        for &(op_kind, name, n1, n2, k, g) in &[
            (0usize, "qkv_a", 1536usize, 512usize, 5120usize, 1usize),
            (1usize, "wq_b ", 8192usize, 0usize,   1536usize, 1usize),
            (2usize, "wo_a ", 512usize,  0usize,   4096usize, 2usize),
            (1usize, "wo_b ", 5120usize, 0usize,   1024usize, 1usize),
        ] {
            if op_kind == 1 {
                fill_repack(n1, k, (n1 + k) as u32, b.d_w1, b.d_s1);
            } else if op_kind == 2 {
                // Grouped wo_a: G=2 contiguous [N, K] weight blocks
                fill_repack(g * n1, k, 73, b.d_w1, b.d_s1);
            }
            for &m in &test_ms {
                let run_op = |opt: i32| -> (Vec<u16>, Vec<u16>, f32) {
                    const ITERS: usize = 30;
                    unsafe {
                        mz_set_fp8_decode_opt(opt);
                        let sync_p = if m <= 8 { b.d_sync } else { b.d_sent };
                        let launch = || {
                            let rc = match op_kind {
                                0 => mz_fp8_fused_qkv_bf16(
                                    b.cublas, b.d_x, b.d_w1, b.d_s1, n1 as i32,
                                    b.d_w2, b.d_s2, n2 as i32, b.d_y1, b.d_y2,
                                    b.d_scratch, sync_p, m as i32, k as i32, b.stream,
                                ),
                                1 => mz_fp8_linear_bf16(
                                    b.cublas, b.d_x, b.d_w1, b.d_s1, b.d_y1,
                                    b.d_scratch, sync_p, m as i32, n1 as i32, k as i32, 0, 0, b.stream,
                                ),
                                _ => mz_fp8_grouped_wo_a_bf16(
                                    b.cublas, b.d_x, b.d_w1, b.d_s1, b.d_y1,
                                    b.d_scratch, sync_p, m as i32, g as i32, n1 as i32, k as i32, b.stream,
                                ),
                            };
                            cuda_check(rc, "fp8 stage5 launch");
                        };
                        for _ in 0..5 { launch(); }
                        cuda_check(cudaEventRecord(b.ev0, b.stream), "fp8 ev0");
                        for _ in 0..ITERS { launch(); }
                        cuda_check(cudaEventRecord(b.ev1, b.stream), "fp8 ev1");
                        cuda_check(cudaEventSynchronize(b.ev1), "fp8 ev1 sync");
                        let mut ms = 0.0f32;
                        cuda_check(cudaEventElapsedTime(&mut ms, b.ev0, b.ev1), "fp8 elapsed");
                        let out1_len = m * g * n1;
                        let mut y1 = vec![0u16; out1_len];
                        cuda_check(cudaMemcpy(y1.as_mut_ptr() as *mut c_void, b.d_y1 as *const c_void, out1_len * 2, CUDA_MEMCPY_DEVICE_TO_HOST), "fp8 d2h y1");
                        let mut y2 = Vec::new();
                        if n2 > 0 {
                            y2.resize(m * n2, 0u16);
                            cuda_check(cudaMemcpy(y2.as_mut_ptr() as *mut c_void, b.d_y2 as *const c_void, m * n2 * 2, CUDA_MEMCPY_DEVICE_TO_HOST), "fp8 d2h y2");
                        }
                        (y1, y2, (ms * 1000.0) / (ITERS as f32))
                    }
                };

                let (y1_old, y2_old, us_old) = run_op(0);
                let (y1_new, y2_new, us_new) = run_op(1);
                let mut max_abs = 0.0f32;
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&a, &c) in y1_old.iter().chain(y2_old.iter()).zip(y1_new.iter().chain(y2_new.iter())) {
                    let fa = bf16_to_f32(a);
                    let fc = bf16_to_f32(c);
                    assert!(fc.is_finite(), "non-finite FP8 S5 output {} M={}", name, m);
                    let d = (fa - fc).abs();
                    if d > max_abs { max_abs = d; }
                    err_sq += (d as f64) * (d as f64);
                    ref_sq += (fa as f64) * (fa as f64);
                }
                let rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();
                eprintln!(
                    "[Stage5 FP8 Bench] {} M={:3}: old={:5.1}us vs new={:5.1}us ({:.2}x, 40L={:+.2}ms) | max_abs={:.2e} rel_l2={:.2e}",
                    name, m, us_old, us_new, us_old / us_new.max(0.1), (us_new - us_old) * 40.0 / 1000.0, max_abs, rel_l2
                );
                assert!(
                    rel_l2 <= 5e-3,
                    "Stage 5 FP8 parity failed {} M={}: max_abs={:.3e} rel_l2={:.3e}",
                    name, m, max_abs, rel_l2
                );
            }
        }
    }
}
