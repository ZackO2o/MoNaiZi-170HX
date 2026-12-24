use anyhow::{bail, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use std::alloc::{alloc_zeroed, Layout};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{NormalizerWrapper, Replace, Sequence, Strip, StripAccents, Lowercase, NFKC, NFD};
use tokenizers::{Normalizer, Tokenizer};

/// Frozen DeepSeek-V4.1-Flash-1214 Engram n-gram hash constants.
const MULTIPLIERS: [[u64; 4]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

const PRIMES: [[u64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
        16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
        16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
        16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];

/// Parse the first contiguous range of a Linux sysfs cpulist (physical cores, excluding SMT siblings).
/// Examples:
///   "0-31,64-95"    -> [0..=31]
///   "0-63,128-191"  -> [0..=63]
///   "64-127,192-255" -> [64..=127]
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_first_cpulist_range(raw: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    if let Some(first_seg) = raw.trim().split(',').next() {
        let mut parts = first_seg.split('-');
        if let (Some(a), Some(b)) = (
            parts.next().and_then(|s| s.trim().parse::<usize>().ok()),
            parts.next().and_then(|s| s.trim().parse::<usize>().ok()),
        ) {
            if a <= b {
                cpus.extend(a..=b);
            }
        } else if let Some(a) = first_seg.trim().parse::<usize>().ok() {
            cpus.push(a);
        }
    }
    cpus
}

/// Query Linux sysfs for the physical (first contiguous range) CPUs belonging to `node`.
/// Returns [0..32] / [32..64] on 32c/socket systems (identical to upstream) and fixes 64c/socket EPYC
/// ([0..64] / [64..128]) so L14 never collides on NUMA Node 0.
#[cfg(target_os = "linux")]
fn numa_node_physical_cpus(node: usize) -> Vec<usize> {
    let path = format!("/sys/devices/system/node/node{}/cpulist", node);
    if let Ok(raw) = std::fs::read_to_string(&path) {
        let cpus = parse_first_cpulist_range(&raw);
        if !cpus.is_empty() {
            return cpus;
        }
    }
    let base = node * 32;
    (base..base + 32).collect()
}

pub struct EngramTable {
    mmap: Arc<Mmap>,
    w_ptr: *const u8,
    s_ptr: *const u8,
    pub num_rows: usize,
    pub head_dim: usize,
    pub scale_cols: usize,
}

unsafe impl Send for EngramTable {}
unsafe impl Sync for EngramTable {}

const ENGRAM_CACHE_HEAD_DIM: usize = 256;
const ENGRAM_CACHE_SCALE_COLS: usize = 8;

/// Single 64B-aligned cache slot (exact 5 x 64B cache lines = 320 B):
/// - CL0 [0..64):  seq (seqlock version), row_id tag, 8B UE8M0 scale, padding
/// - CL1..4 [64..320): 256B FP8 E4M3FN row weights as 32 x AtomicU64
///
/// Using AtomicU64 with Relaxed payload accesses + Acquire/Release seqlock fences
/// makes concurrent lock-free reads/writes 100% data-race-free under the Rust memory
/// model while compiling to plain mov loads/stores on x86_64.
#[repr(C, align(64))]
struct EngramCacheSlot {
    seq: AtomicU64,
    row_id: AtomicU64,
    s: AtomicU64,
    _pad: [u8; 40],
    w: [AtomicU64; 32],
}

const _: () = assert!(std::mem::size_of::<EngramCacheSlot>() == 320);
const _: () = assert!(std::mem::align_of::<EngramCacheSlot>() == 64);

fn parse_engram_cache_gib_str(raw: Option<&str>) -> f64 {
    match raw.and_then(|s| s.trim().parse::<f64>().ok()) {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => 0.0,
    }
}

fn engram_cache_slots_per_layer(total_gib: f64) -> usize {
    if !total_gib.is_finite() || total_gib <= 0.0 {
        return 0;
    }
    let bytes_per_layer = (total_gib * (1024.0 * 1024.0 * 1024.0) / 2.0) as usize;
    bytes_per_layer / std::mem::size_of::<EngramCacheSlot>()
}

/// Bounded, lock-free, NUMA-local user-space hot-row cache for demand-paged Engram tables.
/// Opt-in via `MONAIZI_ENGRAM_CACHE_GIB` (default 0 -> disabled, 0 B allocated).
struct EngramHotCache {
    slots: Box<[EngramCacheSlot]>,
    hits: AtomicU64,
    misses: AtomicU64,
    calls: AtomicU64,
}

impl EngramHotCache {
    fn allocate_numa(n_slots: usize, pool: &rayon::ThreadPool) -> Result<Self> {
        if n_slots == 0 {
            bail!("EngramHotCache n_slots must be > 0");
        }
        let layout = Layout::array::<EngramCacheSlot>(n_slots)
            .map_err(|e| anyhow::anyhow!("Invalid EngramHotCache layout for {} slots: {}", n_slots, e))?;
        let raw = unsafe { alloc_zeroed(layout) } as *mut EngramCacheSlot;
        if raw.is_null() {
            bail!(
                "Failed to allocate EngramHotCache ({} slots, {:.2} GiB)",
                n_slots,
                layout.size() as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        let slots: Box<[EngramCacheSlot]> =
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, n_slots)) };
        // Parallel NUMA-local first-touch inside this layer's socket-pinned Rayon pool:
        // 12 * 320 B = 3840 B < 4096 B, faulting every 4 KiB OS page onto the local NUMA node.
        pool.install(|| {
            slots.par_chunks(12).for_each(|chunk| {
                chunk[0].seq.store(0, Ordering::Relaxed);
                chunk[chunk.len() - 1].seq.store(0, Ordering::Relaxed);
            });
        });
        Ok(Self {
            slots,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        })
    }

    #[inline]
    fn slot_index(&self, row_id: usize) -> usize {
        // SplitMix64 dispersion + Lemire fast-range mapping across all slots (0 integer division).
        let mut x = (row_id as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (((x as u128) * (self.slots.len() as u128)) >> 64) as usize
    }

    #[inline]
    fn prefetch_slot(&self, row_id: usize) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let p = self.slots.as_ptr().add(self.slot_index(row_id)) as *const i8;
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p);
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.add(64));
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.add(128));
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.add(192));
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.add(256));
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = row_id;
    }

    #[inline]
    fn try_get(&self, row_id: usize, dst_w: &mut [u8], dst_s: &mut [u8]) -> bool {
        let slot = &self.slots[self.slot_index(row_id)];
        let v0 = slot.seq.load(Ordering::Acquire);
        if v0 == 0 || (v0 & 1) != 0 {
            return false;
        }
        if slot.row_id.load(Ordering::Relaxed) != row_id as u64 {
            return false;
        }
        let s_word = slot.s.load(Ordering::Relaxed);
        for (dst_chunk, src_atom) in dst_w.chunks_exact_mut(8).zip(slot.w.iter()) {
            dst_chunk.copy_from_slice(&src_atom.load(Ordering::Relaxed).to_ne_bytes());
        }
        std::sync::atomic::fence(Ordering::Acquire);
        if slot.seq.load(Ordering::Relaxed) != v0 {
            return false;
        }
        dst_s.copy_from_slice(&s_word.to_ne_bytes());
        true
    }

    #[inline]
    fn try_insert(&self, row_id: usize, src_w: &[u8], src_s: &[u8]) {
        let slot = &self.slots[self.slot_index(row_id)];
        let v0 = slot.seq.load(Ordering::Relaxed);
        if (v0 & 1) != 0 {
            return;
        }
        if v0 != 0 && slot.row_id.load(Ordering::Relaxed) == row_id as u64 {
            return;
        }
        if slot
            .seq
            .compare_exchange(v0, v0.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        // Boehm-2012 seqlock release fence before writing payload bytes.
        std::sync::atomic::fence(Ordering::Release);
        slot.row_id.store(row_id as u64, Ordering::Relaxed);
        let s_bytes: [u8; 8] = match src_s.try_into() {
            Ok(b) => b,
            Err(_) => {
                slot.seq.store(v0, Ordering::Release);
                return;
            }
        };
        slot.s.store(u64::from_ne_bytes(s_bytes), Ordering::Relaxed);
        for (dst_atom, src_chunk) in slot.w.iter().zip(src_w.chunks_exact(8)) {
            let w_bytes: [u8; 8] = src_chunk.try_into().unwrap();
            dst_atom.store(u64::from_ne_bytes(w_bytes), Ordering::Relaxed);
        }
        let next_seq = v0.wrapping_add(2);
        slot.seq
            .store(if next_seq == 0 { 2 } else { next_seq }, Ordering::Release);
    }

    #[inline]
    fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

pub struct EngramEngine {
    token_map: Vec<u32>,
    pad_compressed: u32,
    offsets: [[u64; 24]; 2],
    tables: [EngramTable; 2], // [0] = layer 1 (NUMA 0), [1] = layer 14 (NUMA 1)
    pool_numa: [rayon::ThreadPool; 2],
    hot_cache: [Option<EngramHotCache>; 2],
    warming: AtomicBool,
    pub preloaded: Arc<AtomicBool>,
}

fn open_engram_table(model_dir: &Path, shard_name: &str, layer_id: usize, preload: bool) -> Result<EngramTable> {
    let path = model_dir.join(shard_name);
    let file = File::open(&path)?;
    let mmap = unsafe { Mmap::map(&file)? };

    if mmap.len() < 8 {
        bail!("Truncated safetensors shard: {}", path.display());
    }
    let hdr_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
    let base = 8usize
        .checked_add(hdr_len)
        .filter(|&b| b <= mmap.len())
        .ok_or_else(|| anyhow::anyhow!("Invalid safetensors header length in {}", path.display()))?;
    let hdr_json: serde_json::Value = serde_json::from_slice(&mmap[8..base])?;

    let w_key = format!("layers.{}.engram.embed.weight", layer_id);
    let s_key = format!("layers.{}.engram.embed.scale", layer_id);

    let w_meta = &hdr_json[&w_key];
    let s_meta = &hdr_json[&s_key];
    let num_rows = w_meta["shape"][0]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing {}.shape[0]", w_key))? as usize;
    let head_dim = w_meta["shape"][1]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing {}.shape[1]", w_key))? as usize;
    let scale_cols = s_meta["shape"][1]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing {}.shape[1]", s_key))? as usize;
    let w_off = base + w_meta["data_offsets"][0]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing {}.data_offsets[0]", w_key))? as usize;
    let s_off = base + s_meta["data_offsets"][0]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing {}.data_offsets[0]", s_key))? as usize;
    let w_end = w_off
        .checked_add(num_rows.saturating_mul(head_dim))
        .ok_or_else(|| anyhow::anyhow!("Weight span overflow in {}", path.display()))?;
    let s_end = s_off
        .checked_add(num_rows.saturating_mul(scale_cols))
        .ok_or_else(|| anyhow::anyhow!("Scale span overflow in {}", path.display()))?;
    if w_end > mmap.len() || s_end > mmap.len() {
        bail!("Engram tensor data exceeds shard length in {}", path.display());
    }

    let w_ptr = unsafe { mmap.as_ptr().add(w_off) };
    let s_ptr = unsafe { mmap.as_ptr().add(s_off) };

    if preload {
        eprintln!(
            "[Engram] Preloading L{} table ({:.2} GiB) into Host DDR4...",
            layer_id,
            mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        unsafe {
            libc::madvise(mmap.as_ptr() as *mut libc::c_void, mmap.len(), libc::MADV_WILLNEED);
        }
        // Touch every 4 KiB page across rayon threads to guarantee DDR4 residency.
        let step = 4096 * 16;
        let n_chunks = (mmap.len() + step - 1) / step;
        let ptr_addr = mmap.as_ptr() as usize;
        let total_len = mmap.len();
        let _checksum: u64 = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let off = c * step;
                let end = (off + step).min(total_len);
                let mut acc = 0u64;
                let mut p = off;
                while p < end {
                    acc = acc.wrapping_add(unsafe { *((ptr_addr + p) as *const u8) } as u64);
                    p += 4096;
                }
                acc
            })
            .sum();
    } else {
        unsafe {
            libc::madvise(mmap.as_ptr() as *mut libc::c_void, mmap.len(), libc::MADV_RANDOM);
        }
    }

    Ok(EngramTable {
        mmap: Arc::new(mmap),
        w_ptr,
        s_ptr,
        num_rows,
        head_dim,
        scale_cols,
    })
}

impl EngramEngine {
    pub fn load(
        model_dir: &Path,
        weight_map: &HashMap<String, String>,
        tokenizer: &Tokenizer,
        pad_token_id: usize,
        expected_compressed_vocab: usize,
        preload_ddr4: bool,
    ) -> Result<Self> {
        let vocab_n = tokenizer.get_vocab_size(true);
        let sentinel = "\u{e000}";
        let normalizer = Sequence::new(vec![
            NormalizerWrapper::NFKC(NFKC),
            NormalizerWrapper::NFD(NFD),
            NormalizerWrapper::StripAccents(StripAccents),
            NormalizerWrapper::Lowercase(Lowercase),
            NormalizerWrapper::Replace(Replace::new(ReplacePattern::Regex("[ \t\r\n]+".to_string()), " ").map_err(|e| anyhow::anyhow!("{}", e))?),
            NormalizerWrapper::Replace(Replace::new(ReplacePattern::Regex("^ $".to_string()), sentinel).map_err(|e| anyhow::anyhow!("{}", e))?),
            NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
            NormalizerWrapper::Replace(Replace::new(ReplacePattern::String(sentinel.to_string()), " ").map_err(|e| anyhow::anyhow!("{}", e))?),
        ]);

        let mut key_to_new: HashMap<String, u32> = HashMap::with_capacity(expected_compressed_vocab);
        let mut token_map = vec![0u32; vocab_n];
        for tid in 0..vocab_n {
            let text = tokenizer.decode(&[tid as u32], false).unwrap_or_default();
            let key = if text.contains('\u{fffd}') {
                tokenizer.id_to_token(tid as u32).unwrap_or(text)
            } else {
                let mut ns = tokenizers::NormalizedString::from(text.as_str());
                let _ = normalizer.normalize(&mut ns);
                let normed = ns.get().to_string();
                if normed.is_empty() { text } else { normed }
            };
            let nid = match key_to_new.get(&key) {
                Some(&id) => id,
                None => {
                    let id = key_to_new.len() as u32;
                    key_to_new.insert(key, id);
                    id
                }
            };
            token_map[tid] = nid;
        }
        if key_to_new.len() != expected_compressed_vocab {
            bail!(
                "Engram compressed vocab mismatch: got {}, expected {}",
                key_to_new.len(),
                expected_compressed_vocab
            );
        }
        if pad_token_id >= token_map.len() {
            bail!("pad_token_id {} out of vocab range {}", pad_token_id, token_map.len());
        }
        let pad_compressed = token_map[pad_token_id];

        let mut offsets = [[0u64; 24]; 2];
        for l in 0..2 {
            let mut acc = 0u64;
            for h in 0..24 {
                offsets[l][h] = acc;
                acc += PRIMES[l][h];
            }
        }

        let s1 = weight_map
            .get("layers.1.engram.embed.weight")
            .ok_or_else(|| anyhow::anyhow!("Missing layers.1.engram.embed.weight in index"))?;
        let s14 = weight_map
            .get("layers.14.engram.embed.weight")
            .ok_or_else(|| anyhow::anyhow!("Missing layers.14.engram.embed.weight in index"))?;

        let t1 = open_engram_table(model_dir, s1, 1, preload_ddr4)?;
        let t14 = open_engram_table(model_dir, s14, 14, preload_ddr4)?;

        eprintln!(
            "[Engram] Ready! Compressed vocab = {} (pad_mapped = {}) | L1 rows={} | L14 rows={} | DDR4 preloaded={}",
            key_to_new.len(),
            pad_compressed,
            t1.num_rows,
            t14.num_rows,
            preload_ddr4
        );

        let build_numa_pool = |node: usize, n_threads: usize| -> Result<rayon::ThreadPool> {
            #[cfg(target_os = "linux")]
            let node_cpus = Arc::new(numa_node_physical_cpus(node));
            #[cfg(target_os = "linux")]
            let actual_threads = n_threads.min(node_cpus.len()).max(1);
            #[cfg(not(target_os = "linux"))]
            let actual_threads = n_threads;

            rayon::ThreadPoolBuilder::new()
                .num_threads(actual_threads)
                .thread_name(move |i| format!("engram-n{}-{}", node, i))
                .start_handler(move |i| {
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let mut set: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_ZERO(&mut set);
                        // Pin L1 pool to NUMA Node 0 physical cores, L14 pool to NUMA Node 1 physical cores
                        let cpu = node_cpus[i % node_cpus.len()];
                        libc::CPU_SET(cpu, &mut set);
                        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = (node, i);
                })
                .build()
                .map_err(|e| anyhow::anyhow!("Failed creating NUMA-{} Engram thread pool: {}", node, e))
        };
        let pool_numa = [build_numa_pool(0, 32)?, build_numa_pool(1, 32)?];

        let cache_gib = parse_engram_cache_gib_str(std::env::var("MONAIZI_ENGRAM_CACHE_GIB").ok().as_deref());
        let hot_cache = if cache_gib > 0.0 && preload_ddr4 {
            eprintln!(
                "[Engram] MONAIZI_ENGRAM_CACHE_GIB={:.2} ignored because --preload-engram already keeps full 189 GiB in DDR4",
                cache_gib
            );
            [None, None]
        } else if cache_gib > 0.0
            && t1.head_dim == ENGRAM_CACHE_HEAD_DIM
            && t1.scale_cols == ENGRAM_CACHE_SCALE_COLS
            && t14.head_dim == ENGRAM_CACHE_HEAD_DIM
            && t14.scale_cols == ENGRAM_CACHE_SCALE_COLS
        {
            let n_slots = engram_cache_slots_per_layer(cache_gib);
            if n_slots > 0 {
                let t_alloc = std::time::Instant::now();
                let (c0, c1) = std::thread::scope(|sc| {
                    let h1 = sc.spawn(|| EngramHotCache::allocate_numa(n_slots, &pool_numa[1]));
                    let r0 = EngramHotCache::allocate_numa(n_slots, &pool_numa[0]);
                    let r1 = h1.join().unwrap_or_else(|_| Err(anyhow::anyhow!("L14 hot cache thread panicked")));
                    (r0, r1)
                });
                let c0 = c0?;
                let c1 = c1?;
                let layer_gib = (n_slots * std::mem::size_of::<EngramCacheSlot>()) as f64 / (1024.0 * 1024.0 * 1024.0);
                eprintln!(
                    "[Engram] Hot-row cache enabled: MONAIZI_ENGRAM_CACHE_GIB={:.2} -> {:.2} GiB/layer ({} slots/layer, {} total rows, NUMA-local L1=N0 L14=N1, init {:.0} ms)",
                    cache_gib,
                    layer_gib,
                    n_slots,
                    n_slots * 2,
                    t_alloc.elapsed().as_secs_f64() * 1000.0
                );
                [Some(c0), Some(c1)]
            } else {
                [None, None]
            }
        } else {
            [None, None]
        };

        Ok(Self {
            token_map,
            pad_compressed,
            offsets,
            tables: [t1, t14],
            pool_numa,
            hot_cache,
            warming: AtomicBool::new(preload_ddr4),
            preloaded: Arc::new(AtomicBool::new(preload_ddr4)),
        })
    }

    /// Spawn a background thread holding `Arc<Mmap>` handles to stream the 189 GiB Engram shards into
    /// Host DDR4 RAM (using MADV_NORMAL + 32 MiB MADV_WILLNEED stripes, then restoring MADV_RANDOM)
    /// so the HTTP server answers /health immediately while warming Engram to <0.1 ms latency.
    pub fn spawn_background_warm(&self) {
        if self.preloaded.load(Ordering::Relaxed)
            || self.warming.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let regions = [
            (Arc::clone(&self.tables[0].mmap), 1usize),
            (Arc::clone(&self.tables[1].mmap), 14usize),
        ];
        let flag = Arc::clone(&self.preloaded);
        std::thread::Builder::new()
            .name("engram-ddr4-warmer".to_string())
            .spawn(move || {
                let t0 = std::time::Instant::now();
                eprintln!("[Engram] Background DDR4 warmer started (streaming 189 GiB into Host RAM at full NVMe sequential BW)...");
                let n_workers = 4usize;
                let window = 32 * 1024 * 1024;
                let mut total_acc = 0u64;
                for (mmap, lid) in regions {
                    let ptr = mmap.as_ptr() as usize;
                    let len = mmap.len();
                    let t_shard = std::time::Instant::now();
                    // Keep MADV_NORMAL (NOT MADV_SEQUENTIAL, which hints Linux MGLRU to evict
                    // L1 pages immediately while L14 streams!) + 32 MiB MADV_WILLNEED readahead.
                    unsafe {
                        libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_NORMAL);
                    }
                    let stripe = ((len / n_workers) + 4095) & !4095;
                    let shard_acc: u64 = std::thread::scope(|sc| {
                        let mut handles = Vec::with_capacity(n_workers);
                        for w in 0..n_workers {
                            let start = w * stripe;
                            let end = if w + 1 == n_workers { len } else { (start + stripe).min(len) };
                            handles.push(sc.spawn(move || {
                                // Pin L1 to NUMA Node 0 physical cores and L14 to NUMA Node 1 physical cores
                                // (dynamically queried from sysfs for dual-socket EPYC).
                                #[cfg(target_os = "linux")]
                                unsafe {
                                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                                    libc::CPU_ZERO(&mut set);
                                    let node = if lid == 1 { 0 } else { 1 };
                                    let cpus = numa_node_physical_cpus(node);
                                    for &cpu in cpus.iter().take(32) {
                                        libc::CPU_SET(cpu, &mut set);
                                    }
                                    let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                                }
                                let mut acc = 0u64;
                                let mut pos = start;
                                while pos < end {
                                    let chunk_end = (pos + window).min(end);
                                    unsafe {
                                        libc::madvise(
                                            (ptr + pos) as *mut libc::c_void,
                                            chunk_end - pos,
                                            libc::MADV_WILLNEED,
                                        );
                                    }
                                    let mut p = pos;
                                    while p < chunk_end {
                                        acc = acc.wrapping_add(unsafe { *((ptr + p) as *const u8) } as u64);
                                        p += 4096;
                                    }
                                    pos = chunk_end;
                                }
                                acc
                            }));
                        }
                        handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
                    });
                    total_acc = total_acc.wrapping_add(shard_acc);
                    unsafe {
                        libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_RANDOM);
                    }
                    let gib = len as f64 / (1024.0 * 1024.0 * 1024.0);
                    let dt = t_shard.elapsed().as_secs_f64();
                    eprintln!(
                        "[Engram] Background warmed L{} ({:.2} GiB) in {:.1}s ({:.2} GiB/s)",
                        lid, gib, dt, gib / dt.max(0.01)
                    );
                }
                std::hint::black_box(total_acc);
                flag.store(true, Ordering::Release);
                eprintln!(
                    "[Engram] 100% DDR4 WARM READY in {:.1}s! (Lookup latency < 0.1 ms)",
                    t0.elapsed().as_secs_f64()
                );
            })
            .ok();
    }

    /// Compute exact 24 row IDs for one token given its 4-token context [tok_t, tok_{t-1}, tok_{t-2}, tok_{t-3}]
    /// (missing earlier tokens passed as raw pad_token_id = 2)
    #[inline]
    pub fn hash_4gram(&self, engram_idx: usize, ctx4: [i32; 4]) -> [usize; 24] {
        let mut rolling = 0u64;
        let mut out = [0usize; 24];
        for shift in 0..4 {
            let raw = ctx4[shift];
            let comp = if raw >= 0 && (raw as usize) < self.token_map.len() {
                self.token_map[raw as usize] as u64
            } else {
                self.pad_compressed as u64
            };
            rolling ^= comp.wrapping_mul(MULTIPLIERS[engram_idx][shift]);
            if shift > 0 {
                let start = 8 * (shift - 1);
                for h in start..start + 8 {
                    out[h] = ((rolling % PRIMES[engram_idx][h]) + self.offsets[engram_idx][h]) as usize;
                }
            }
        }
        out
    }

    /// Zero-math raw FP8 E4M3FN + UE8M0 gather directly into portable pinned host staging!
    /// Eliminates 25M scalar CPU bf16::from_f32 conversions and halves PCIe Gen4 H2D traffic (dequant on GPU in 0.03 ms).
    pub fn gather_batch_raw_fp8(&self, engram_idx: usize, ctx4_batch: &[[i32; 4]], out_w: &mut [u8], out_s: &mut [u8]) {
        let tbl = &self.tables[engram_idx];
        let cache = self.hot_cache[engram_idx].as_ref();
        gather_raw_fp8_parallel(
            &self.pool_numa[engram_idx],
            tbl.w_ptr as usize,
            tbl.s_ptr as usize,
            tbl.num_rows,
            tbl.head_dim,
            tbl.scale_cols,
            cache,
            ctx4_batch.len(),
            |m| self.hash_4gram(engram_idx, ctx4_batch[m]),
            out_w,
            out_s,
        );
        if engram_idx == 0 {
            if let Some(c0) = &self.hot_cache[0] {
                let n = c0.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 100 || (n % 500 == 0) {
                    let (h0, m0) = c0.stats();
                    let (h1, m1) = self.hot_cache[1].as_ref().map(|c| c.stats()).unwrap_or((0, 0));
                    let hits = h0 + h1;
                    let misses = m0 + m1;
                    let tot = hits + misses;
                    let rate = if tot > 0 { (hits as f64 * 100.0) / tot as f64 } else { 0.0 };
                    eprintln!(
                        "[Engram Cache] gathers={} | hits={} misses={} (hit_rate={:.1}%)",
                        n, hits, misses, rate
                    );
                }
            }
        }
    }

    /// Dual-Socket Concurrent L1 (NUMA 0) + L14 (NUMA 1) Gather with ZERO cross-NUMA traffic!
    /// Always runs L1 (Node 0) and L14 (Node 1) concurrently for ALL batch sizes (M >= 1) so
    /// demand-paged Optane/NVMe decode (C=1..8) achieves high parallel QD instead of serializing L1->L14.
    pub fn gather_both_raw_fp8(
        &self,
        ctx4_batch: &[[i32; 4]],
        w0: &mut [u8], s0: &mut [u8],
        w1: &mut [u8], s1: &mut [u8],
    ) {
        if ctx4_batch.is_empty() {
            return;
        }
        std::thread::scope(|sc| {
            sc.spawn(|| self.gather_batch_raw_fp8(1, ctx4_batch, w1, s1));
            self.gather_batch_raw_fp8(0, ctx4_batch, w0, s0);
        });
    }
}

#[inline]
fn prefetch_engram_row(w_base: usize, s_base: usize, r_pf: usize, num_rows: usize, head_dim: usize, sc_cols: usize) {
    #[cfg(target_arch = "x86_64")]
    if r_pf < num_rows {
        unsafe {
            let wp = (w_base + r_pf * head_dim) as *const i8;
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(wp);
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(wp.add(64));
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(wp.add(128));
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(wp.add(192));
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>((s_base + r_pf * sc_cols) as *const i8);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (w_base, s_base, r_pf, num_rows, head_dim, sc_cols);
}

/// Socket-local parallel raw FP8 + UE8M0 gather.
/// - For small decode batches (`m_len < 16`, e.g. C=1 M=6, C=2 M=12): splits each token into 3 cache-line-aligned
///   8-head chunks (`8 * 256 B = 2048 B` in `out_w`, `8 * 8 B = 64 B` exact cache line in `out_s` -> ZERO false
///   sharing!) giving `M * 3` parallel tasks per socket (`36` concurrent readers at C=1 M=6 across L1+L14).
/// - For `m_len >= 16`: parallelizes across tokens (`24` heads = `6144 B` / `192 B` = 3 cache lines per task).
fn gather_raw_fp8_parallel<F>(
    pool: &rayon::ThreadPool,
    w_base: usize,
    s_base: usize,
    num_rows: usize,
    head_dim: usize,
    sc_cols: usize,
    cache: Option<&EngramHotCache>,
    m_len: usize,
    row_ids_fn: F,
    out_w: &mut [u8],
    out_s: &mut [u8],
) where
    F: Fn(usize) -> [usize; 24] + Sync,
{
    if m_len == 0 {
        return;
    }
    let w_row_stride = 24 * head_dim; // 6144
    let s_row_stride = 24 * sc_cols;  // 192
    debug_assert_eq!(out_w.len(), m_len * w_row_stride);
    debug_assert_eq!(out_s.len(), m_len * s_row_stride);

    let active_cache = cache.filter(|_| head_dim == ENGRAM_CACHE_HEAD_DIM && sc_cols == ENGRAM_CACHE_SCALE_COLS);

    if m_len < 16 {
        const GROUP_HEADS: usize = 8;
        const GROUPS_PER_TOK: usize = 24 / GROUP_HEADS; // 3 exact 64B cache-line groups in out_s
        let all_row_ids: Vec<[usize; 24]> = (0..m_len).map(&row_ids_fn).collect();
        let w_grp_stride = GROUP_HEADS * head_dim; // 2048 B
        let s_grp_stride = GROUP_HEADS * sc_cols;  // 64 B (exact x86 cache line)

        pool.install(|| {
            out_w
                .par_chunks_mut(w_grp_stride)
                .zip(out_s.par_chunks_mut(s_grp_stride))
                .enumerate()
                .for_each(|(chunk_idx, (dst_w, dst_s))| {
                    let m = chunk_idx / GROUPS_PER_TOK;
                    let h0 = (chunk_idx % GROUPS_PER_TOK) * GROUP_HEADS;
                    let row_ids = &all_row_ids[m][h0..h0 + GROUP_HEADS];
                    if let Some(hc) = active_cache {
                        let mut local_hits = 0u64;
                        let mut local_misses = 0u64;
                        for pf in 0..4usize {
                            if row_ids[pf] < num_rows {
                                hc.prefetch_slot(row_ids[pf]);
                            }
                        }
                        for lh in 0..GROUP_HEADS {
                            if lh + 4 < GROUP_HEADS && row_ids[lh + 4] < num_rows {
                                hc.prefetch_slot(row_ids[lh + 4]);
                            }
                            let r = row_ids[lh];
                            let dw = &mut dst_w[lh * head_dim..(lh + 1) * head_dim];
                            let ds = &mut dst_s[lh * sc_cols..(lh + 1) * sc_cols];
                            if r >= num_rows {
                                dw.fill(0);
                                ds.fill(0);
                                continue;
                            }
                            if hc.try_get(r, dw, ds) {
                                local_hits += 1;
                            } else {
                                local_misses += 1;
                                unsafe {
                                    std::ptr::copy_nonoverlapping((w_base + r * head_dim) as *const u8, dw.as_mut_ptr(), head_dim);
                                    std::ptr::copy_nonoverlapping((s_base + r * sc_cols) as *const u8, ds.as_mut_ptr(), sc_cols);
                                }
                                hc.try_insert(r, dw, ds);
                            }
                        }
                        if local_hits > 0 {
                            hc.hits.fetch_add(local_hits, Ordering::Relaxed);
                        }
                        if local_misses > 0 {
                            hc.misses.fetch_add(local_misses, Ordering::Relaxed);
                        }
                    } else {
                        for pf in 0..4usize {
                            prefetch_engram_row(w_base, s_base, row_ids[pf], num_rows, head_dim, sc_cols);
                        }
                        for lh in 0..GROUP_HEADS {
                            if lh + 4 < GROUP_HEADS {
                                prefetch_engram_row(w_base, s_base, row_ids[lh + 4], num_rows, head_dim, sc_cols);
                            }
                            let r = row_ids[lh];
                            let dw = &mut dst_w[lh * head_dim..(lh + 1) * head_dim];
                            let ds = &mut dst_s[lh * sc_cols..(lh + 1) * sc_cols];
                            if r >= num_rows {
                                dw.fill(0);
                                ds.fill(0);
                                continue;
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping((w_base + r * head_dim) as *const u8, dw.as_mut_ptr(), head_dim);
                                std::ptr::copy_nonoverlapping((s_base + r * sc_cols) as *const u8, ds.as_mut_ptr(), sc_cols);
                            }
                        }
                    }
                });
        });
    } else {
        // Strictly socket-local NUMA pool (L1->Node0, L14->Node1 -> ZERO xGMI cross-NUMA reads!)
        pool.install(|| {
            out_w
                .par_chunks_mut(w_row_stride)
                .zip(out_s.par_chunks_mut(s_row_stride))
                .enumerate()
                .for_each(|(m, (dst_w, dst_s))| {
                    let row_ids = row_ids_fn(m);
                    if let Some(hc) = active_cache {
                        let mut local_hits = 0u64;
                        let mut local_misses = 0u64;
                        for pf in 0..6usize {
                            if row_ids[pf] < num_rows {
                                hc.prefetch_slot(row_ids[pf]);
                            }
                        }
                        for h in 0..24 {
                            if h + 6 < 24 && row_ids[h + 6] < num_rows {
                                hc.prefetch_slot(row_ids[h + 6]);
                            }
                            let r = row_ids[h];
                            let dw = &mut dst_w[h * head_dim..(h + 1) * head_dim];
                            let ds = &mut dst_s[h * sc_cols..(h + 1) * sc_cols];
                            if r >= num_rows {
                                dw.fill(0);
                                ds.fill(0);
                                continue;
                            }
                            if hc.try_get(r, dw, ds) {
                                local_hits += 1;
                            } else {
                                local_misses += 1;
                                unsafe {
                                    std::ptr::copy_nonoverlapping((w_base + r * head_dim) as *const u8, dw.as_mut_ptr(), head_dim);
                                    std::ptr::copy_nonoverlapping((s_base + r * sc_cols) as *const u8, ds.as_mut_ptr(), sc_cols);
                                }
                                hc.try_insert(r, dw, ds);
                            }
                        }
                        if local_hits > 0 {
                            hc.hits.fetch_add(local_hits, Ordering::Relaxed);
                        }
                        if local_misses > 0 {
                            hc.misses.fetch_add(local_misses, Ordering::Relaxed);
                        }
                    } else {
                        for pf in 0..6usize {
                            prefetch_engram_row(w_base, s_base, row_ids[pf], num_rows, head_dim, sc_cols);
                        }
                        for h in 0..24 {
                            if h + 6 < 24 {
                                prefetch_engram_row(w_base, s_base, row_ids[h + 6], num_rows, head_dim, sc_cols);
                            }
                            let r = row_ids[h];
                            let dw = &mut dst_w[h * head_dim..(h + 1) * head_dim];
                            let ds = &mut dst_s[h * sc_cols..(h + 1) * sc_cols];
                            if r >= num_rows {
                                dw.fill(0);
                                ds.fill(0);
                                continue;
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping((w_base + r * head_dim) as *const u8, dw.as_mut_ptr(), head_dim);
                                std::ptr::copy_nonoverlapping((s_base + r * sc_cols) as *const u8, ds.as_mut_ptr(), sc_cols);
                            }
                        }
                    }
                });
        });
    }
}

#[cfg(test)]
mod parallel_tests {
    use super::*;

    #[test]
    fn test_gather_raw_fp8_parallel_matches_sequential() {
        let num_rows = 256usize;
        let head_dim = 256usize;
        let sc_cols = 8usize;
        let mut table_w = vec![0u8; num_rows * head_dim];
        let mut table_s = vec![0u8; num_rows * sc_cols];
        for (i, b) in table_w.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        for (i, b) in table_s.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ 0x5A) & 0xFF) as u8;
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("test thread pool");

        for &m_len in &[1usize, 6, 12, 48] {
            let row_ids_fn = |m: usize| -> [usize; 24] {
                let mut ids = [0usize; 24];
                for h in 0..24 {
                    if (m + h) % 19 == 0 {
                        ids[h] = num_rows + (h % 5);
                    } else {
                        ids[h] = (m * 29 + h * 17 + 3) % num_rows;
                    }
                }
                ids
            };

            let w_len = m_len * 24 * head_dim;
            let s_len = m_len * 24 * sc_cols;
            let mut out_w_par = vec![0xAAu8; w_len];
            let mut out_s_par = vec![0x55u8; s_len];
            gather_raw_fp8_parallel(
                &pool,
                table_w.as_ptr() as usize,
                table_s.as_ptr() as usize,
                num_rows,
                head_dim,
                sc_cols,
                None,
                m_len,
                row_ids_fn,
                &mut out_w_par,
                &mut out_s_par,
            );

            let mut out_w_seq = vec![0xAAu8; w_len];
            let mut out_s_seq = vec![0x55u8; s_len];
            for m in 0..m_len {
                let ids = row_ids_fn(m);
                for h in 0..24 {
                    let r = ids[h];
                    let w_off = (m * 24 + h) * head_dim;
                    let s_off = (m * 24 + h) * sc_cols;
                    if r >= num_rows {
                        out_w_seq[w_off..w_off + head_dim].fill(0);
                        out_s_seq[s_off..s_off + sc_cols].fill(0);
                    } else {
                        out_w_seq[w_off..w_off + head_dim]
                            .copy_from_slice(&table_w[r * head_dim..(r + 1) * head_dim]);
                        out_s_seq[s_off..s_off + sc_cols]
                            .copy_from_slice(&table_s[r * sc_cols..(r + 1) * sc_cols]);
                    }
                }
            }

            assert_eq!(out_w_par, out_w_seq, "weight mismatch for M={}", m_len);
            assert_eq!(out_s_par, out_s_seq, "scale mismatch for M={}", m_len);
        }
    }
}

#[cfg(test)]
mod numa_tests {
    use super::parse_first_cpulist_range;

    #[test]
    fn test_parse_first_cpulist_range() {
        assert_eq!(parse_first_cpulist_range("0-31,64-95\n"), (0..=31).collect::<Vec<_>>());
        assert_eq!(parse_first_cpulist_range("0-63,128-191"), (0..=63).collect::<Vec<_>>());
        assert_eq!(parse_first_cpulist_range("64-127,192-255"), (64..=127).collect::<Vec<_>>());
        assert_eq!(parse_first_cpulist_range("7"), vec![7]);
        assert!(parse_first_cpulist_range("").is_empty());
    }
}

#[cfg(test)]
mod hot_cache_tests {
    use super::*;

    fn synthetic_row(row_id: usize) -> ([u8; ENGRAM_CACHE_HEAD_DIM], [u8; ENGRAM_CACHE_SCALE_COLS]) {
        let mut w = [0u8; ENGRAM_CACHE_HEAD_DIM];
        let mut s = [0u8; ENGRAM_CACHE_SCALE_COLS];
        let seed = (row_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_F00D_CAFE;
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((seed.wrapping_add((i as u64).wrapping_mul(131)) >> ((i & 7) * 4)) & 0xFF) as u8;
        }
        for (i, b) in s.iter_mut().enumerate() {
            *b = ((seed.wrapping_mul(37).wrapping_add(i as u64 * 17) >> 16) & 0xFF) as u8;
        }
        (w, s)
    }

    #[test]
    fn test_parse_engram_cache_gib_and_slots() {
        assert_eq!(parse_engram_cache_gib_str(None), 0.0);
        assert_eq!(parse_engram_cache_gib_str(Some("")), 0.0);
        assert_eq!(parse_engram_cache_gib_str(Some("0")), 0.0);
        assert_eq!(parse_engram_cache_gib_str(Some("-4")), 0.0);
        assert_eq!(parse_engram_cache_gib_str(Some("not-a-number")), 0.0);
        assert_eq!(parse_engram_cache_gib_str(Some("NaN")), 0.0);
        assert_eq!(parse_engram_cache_gib_str(Some("8")), 8.0);
        assert_eq!(parse_engram_cache_gib_str(Some("0.5")), 0.5);

        assert_eq!(engram_cache_slots_per_layer(0.0), 0);
        assert_eq!(engram_cache_slots_per_layer(-1.0), 0);
        assert_eq!(engram_cache_slots_per_layer(8.0), (4usize * 1024 * 1024 * 1024) / 320);
    }

    #[test]
    fn test_gather_with_hot_cache_exact_parity_and_hits() {
        let num_rows = 512usize;
        let head_dim = ENGRAM_CACHE_HEAD_DIM;
        let sc_cols = ENGRAM_CACHE_SCALE_COLS;
        let mut table_w = vec![0u8; num_rows * head_dim];
        let mut table_s = vec![0u8; num_rows * sc_cols];
        for r in 0..num_rows {
            let (w, s) = synthetic_row(r);
            table_w[r * head_dim..(r + 1) * head_dim].copy_from_slice(&w);
            table_s[r * sc_cols..(r + 1) * sc_cols].copy_from_slice(&s);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("test thread pool");
        // Large enough table (16384 slots) so working set has negligible collisions.
        let cache = EngramHotCache::allocate_numa(16384, &pool).expect("alloc hot cache");

        for &m_len in &[1usize, 6, 12, 48] {
            let row_ids_fn = |m: usize| -> [usize; 24] {
                let mut ids = [0usize; 24];
                for h in 0..24 {
                    if (m + h) % 23 == 0 {
                        ids[h] = num_rows + (h % 3); // out-of-range -> must zero-fill
                    } else {
                        ids[h] = (m * 13 + h * 7 + 5) % num_rows;
                    }
                }
                ids
            };

            let w_len = m_len * 24 * head_dim;
            let s_len = m_len * 24 * sc_cols;
            let mut out_w_ref = vec![0xAAu8; w_len];
            let mut out_s_ref = vec![0x55u8; s_len];
            gather_raw_fp8_parallel(
                &pool,
                table_w.as_ptr() as usize,
                table_s.as_ptr() as usize,
                num_rows,
                head_dim,
                sc_cols,
                None,
                m_len,
                row_ids_fn,
                &mut out_w_ref,
                &mut out_s_ref,
            );

            // Pass 1 (cold/warming) + Pass 2 (hot) must both match reference byte-for-byte.
            let mut out_w_c1 = vec![0xEEu8; w_len];
            let mut out_s_c1 = vec![0x77u8; s_len];
            gather_raw_fp8_parallel(
                &pool,
                table_w.as_ptr() as usize,
                table_s.as_ptr() as usize,
                num_rows,
                head_dim,
                sc_cols,
                Some(&cache),
                m_len,
                row_ids_fn,
                &mut out_w_c1,
                &mut out_s_c1,
            );
            assert_eq!(out_w_c1, out_w_ref, "cold cache weight mismatch M={}", m_len);
            assert_eq!(out_s_c1, out_s_ref, "cold cache scale mismatch M={}", m_len);

            let (hits_before, _) = cache.stats();
            let mut out_w_c2 = vec![0xCCu8; w_len];
            let mut out_s_c2 = vec![0x33u8; s_len];
            gather_raw_fp8_parallel(
                &pool,
                table_w.as_ptr() as usize,
                table_s.as_ptr() as usize,
                num_rows,
                head_dim,
                sc_cols,
                Some(&cache),
                m_len,
                row_ids_fn,
                &mut out_w_c2,
                &mut out_s_c2,
            );
            assert_eq!(out_w_c2, out_w_ref, "warm cache weight mismatch M={}", m_len);
            assert_eq!(out_s_c2, out_s_ref, "warm cache scale mismatch M={}", m_len);
            let (hits_after, _) = cache.stats();
            assert!(
                hits_after > hits_before,
                "expected cache hits on warm pass M={}, before={} after={}",
                m_len,
                hits_before,
                hits_after
            );
        }
    }

    #[test]
    fn test_hot_cache_concurrent_seqlock_stress_zero_torn_reads() {
        let num_rows = 256usize;
        let rows: Vec<([u8; ENGRAM_CACHE_HEAD_DIM], [u8; ENGRAM_CACHE_SCALE_COLS])> =
            (0..num_rows).map(synthetic_row).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("test pool");
        // Deliberately tiny 32-slot cache for 256 rows -> heavy concurrent evictions & collisions!
        let cache = Arc::new(EngramHotCache::allocate_numa(32, &pool).expect("alloc tiny cache"));
        let rows = Arc::new(rows);

        let n_threads = 8usize;
        let iters_per_thread = 20_000usize;
        let total_hits = Arc::new(AtomicU64::new(0));

        std::thread::scope(|sc| {
            for tid in 0..n_threads {
                let c = Arc::clone(&cache);
                let rs = Arc::clone(&rows);
                let th = Arc::clone(&total_hits);
                sc.spawn(move || {
                    let mut state = (tid as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
                    let mut dw = [0u8; ENGRAM_CACHE_HEAD_DIM];
                    let mut ds = [0u8; ENGRAM_CACHE_SCALE_COLS];
                    let mut hits = 0u64;
                    for _ in 0..iters_per_thread {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let r = ((state >> 33) as usize) % num_rows;
                        if c.try_get(r, &mut dw, &mut ds) {
                            assert_eq!(&dw[..], &rs[r].0[..], "torn weight read for row {}", r);
                            assert_eq!(&ds[..], &rs[r].1[..], "torn scale read for row {}", r);
                            hits += 1;
                        } else {
                            c.try_insert(r, &rs[r].0, &rs[r].1);
                        }
                    }
                    th.fetch_add(hits, Ordering::Relaxed);
                });
            }
        });

        assert!(
            total_hits.load(Ordering::Relaxed) > 0,
            "expected concurrent hits under stress"
        );
    }
}
