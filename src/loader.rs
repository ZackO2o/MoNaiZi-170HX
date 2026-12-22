use crate::config::ModelConfig;
use crate::ffi::*;
use anyhow::{bail, Result};
use libc::c_void;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafetensorsStore {
    model_dir: PathBuf,
    overlay_path: Option<PathBuf>,
    pub overlay_tensors: usize,
    pub weight_map: HashMap<String, String>,
    shards: HashMap<String, (Mmap, usize, HashMap<String, TensorMeta>)>,
}

unsafe impl Send for SafetensorsStore {}
unsafe impl Sync for SafetensorsStore {}

impl SafetensorsStore {
    pub fn open(model_dir: &Path, overlay_path: Option<&Path>) -> Result<Self> {
        let idx_str = fs::read_to_string(model_dir.join("model.safetensors.index.json"))?;
        let mut idx: IndexJson = serde_json::from_str(&idx_str)?;

        // Open all non-engram shards (46 shards, skip 00047/00048 which EngramEngine opens directly)
        let mut unique_shards: Vec<String> = idx.weight_map.values().cloned().collect();
        unique_shards.sort();
        unique_shards.dedup();

        let mut shards = HashMap::new();
        for sname in unique_shards {
            let path = model_dir.join(&sname);
            if !path.exists() {
                bail!("Missing shard {}", path.display());
            }
            let file = File::open(&path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
            let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..8 + hdr_len])?;
            let mut meta_map = HashMap::new();
            if let Some(obj) = raw_hdr.as_object() {
                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    if let Ok(tm) = serde_json::from_value::<TensorMeta>(v.clone()) {
                        meta_map.insert(k.clone(), tm);
                    }
                }
            }
            shards.insert(sname, (mmap, 8 + hdr_len, meta_map));
        }

        // MoNaiZi v12.9: Optional zero-copy tensor-level safetensors overlay (e.g. Unbound v2 uncensored patch)
        // Leaves official base weights 100% untouched on disk with 0.00 GiB extra VRAM and 0.00 ms runtime overhead.
        let mut overlay_tensors = 0usize;
        let overlay_path_buf = overlay_path.map(|p| p.to_path_buf());
        if let Some(ov_path) = overlay_path {
            if !ov_path.exists() {
                bail!("Overlay safetensors file not found: {}", ov_path.display());
            }
            let file = File::open(ov_path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let ov_bytes = mmap.len();
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
            let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..8 + hdr_len])?;
            let mut ov_meta = HashMap::new();
            if let Some(obj) = raw_hdr.as_object() {
                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    if let Ok(tm) = serde_json::from_value::<TensorMeta>(v.clone()) {
                        let base_shard = idx
                            .weight_map
                            .get(k)
                            .ok_or_else(|| anyhow::anyhow!("Overlay tensor '{}' does not exist in base model", k))?;
                        let base_tm = shards[base_shard]
                            .2
                            .get(k)
                            .ok_or_else(|| anyhow::anyhow!("Base meta missing for overlay tensor '{}'", k))?;
                        if tm.dtype != base_tm.dtype || tm.shape != base_tm.shape {
                            bail!(
                                "Overlay tensor '{}' mismatch: overlay=({}, {:?}) vs base=({}, {:?})",
                                k,
                                tm.dtype,
                                tm.shape,
                                base_tm.dtype,
                                base_tm.shape
                            );
                        }
                        ov_meta.insert(k.clone(), tm);
                    }
                }
            }
            for k in ov_meta.keys() {
                idx.weight_map.insert(k.clone(), "__overlay__".to_string());
                overlay_tensors += 1;
            }
            shards.insert("__overlay__".to_string(), (mmap, 8 + hdr_len, ov_meta));
            eprintln!(
                "[Loader] Applied safetensors overlay {} ({} tensors overridden, {:.2} MiB, base checkpoint 100% untouched!)",
                ov_path.display(),
                overlay_tensors,
                ov_bytes as f64 / (1024.0 * 1024.0)
            );
        }

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            overlay_path: overlay_path_buf,
            overlay_tensors,
            weight_map: idx.weight_map,
            shards,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta)> {
        let sname = self
            .weight_map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found: {}", name))?;
        let (mmap, base, metas) = &self.shards[sname];
        let meta = metas
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor meta missing in {}: {}", sname, name))?;
        let start = base + meta.data_offsets[0];
        let end = base + meta.data_offsets[1];
        Ok((&mmap[start..end], meta))
    }

    /// Release OS page cache for all non-engram shards after copying weights to HBM2e,
    /// keeping the full 247 GiB Host DDR4 clean for the 189 GiB Engram tables!
    /// Unmaps all non-engram mmaps FIRST (dropping PTEs), then calls posix_fadvise(POSIX_FADV_DONTNEED)
    /// so Linux immediately evicts the file-backed page cache before Engram warming starts.
    pub fn drop_non_engram_page_cache(mut self) {
        let mut to_evict = Vec::new();
        for (sname, (mmap, _, metas)) in &self.shards {
            let is_engram = metas.keys().any(|k| k.contains(".engram.embed."))
                || sname.starts_with("model-00047-")
                || sname.starts_with("model-00048-");
            if !is_engram {
                unsafe {
                    libc::madvise(mmap.as_ptr() as *mut c_void, mmap.len(), libc::MADV_DONTNEED);
                }
                to_evict.push(sname.clone());
            }
        }
        // Unmap all 46 GPU-weight shards before posix_fadvise so Linux evicts 100% of their pages.
        self.shards.clear();
        let mut evicted = 0usize;
        for sname in to_evict {
            let fpath = if sname == "__overlay__" {
                match self.overlay_path.as_ref() {
                    Some(p) => p.clone(),
                    None => continue,
                }
            } else {
                self.model_dir.join(&sname)
            };
            if let Ok(f) = File::open(&fpath) {
                unsafe {
                    libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
                evicted += 1;
            }
        }
        eprintln!("[Loader] Unmapped & evicted {} non-Engram GPU weight shards from Host page cache (POSIX_FADV_DONTNEED).", evicted);
    }
}

pub struct Fp8Weight {
    pub w: *mut u8,
    pub s: *mut u8,
    pub n: i32,
    pub k: i32,
}

pub struct CompressorWeights {
    pub wkv: *mut u16,            // BF16 [512, 5120]
    pub wgate: *mut u16,          // BF16 [512, 5120] (null if ratio==1)
    pub norm: *mut u16,           // BF16 [512]
}

pub struct IndexerWeights {
    pub wq_b: Fp8Weight,          // F8 [4096, 1280]
    pub weights_proj: *mut u16,   // BF16 [32, 5120]
    pub wk: *mut u16,             // BF16 [128, 512] (null if not kv_src)
    pub k_norm: *mut u16,         // BF16 [128] (null if not kv_src)
}

pub struct EngramGpuWeights {
    pub wkv: Fp8Weight,           // MoNaiZi v12.7 TP4 Key-Stream Sharded F8 [10240, 6144] = [K_rank (5120); V (5120)]
    pub q_weight: *mut u16,       // BF16 [4, 5120]
    pub k_weight: *mut u16,       // BF16 [4, 5120]
}

#[derive(Debug, Clone)]
pub struct LoraSummary {
    pub path: String,
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    pub num_layers: usize,
    pub num_tensors: usize,
    pub min_layer: usize,
    pub max_layer: usize,
}

#[derive(Clone, Copy)]
pub struct LoraPairGpu {
    pub a_t: *mut u16, // BF16 [R, K] row-major (100% coalesced float4 loads)
    pub b: *mut u16,   // BF16 [R, N] row-major (pre-multiplied by lora_scale in FP32)
    pub r: i32,
    pub k: i32,
    pub n: i32,
}

#[derive(Clone, Copy)]
pub struct LoraQkvGpu {
    pub a_qkv_t: *mut u16, // BF16 [Rq + Rkv, K] row-major
    pub b_q: *mut u16,     // BF16 [Rq, Nq] row-major (pre-scaled)
    pub b_kv: *mut u16,    // BF16 [Rkv, Nkv] row-major (pre-scaled)
    pub rq: i32,
    pub rkv: i32,
    pub k: i32,
    pub nq: i32,
    pub nkv: i32,
}

pub struct LayerLoraGpuWeights {
    pub qkv: Option<LoraQkvGpu>,
    pub wq_a: Option<LoraPairGpu>,
    pub wkv: Option<LoraPairGpu>,
    pub wq_b: Option<LoraPairGpu>,
    pub wo_b: Option<LoraPairGpu>,
    pub shared_w2: Option<LoraPairGpu>,
}

/// Host-side parsed LoRA pair: A_T is [R, K] f32, B is [R, N] f32 (pre-scaled by lora_scale).
#[derive(Clone)]
struct HostLoraPair {
    a_t: Vec<f32>,
    b: Vec<f32>,
    r: usize,
    k: usize,
    n: usize,
}

#[derive(Default, Clone)]
struct HostLayerLora {
    wq_a: Option<HostLoraPair>,
    wkv: Option<HostLoraPair>,
    wq_b: Option<HostLoraPair>,
    wo_b: Option<HostLoraPair>,
    shared_w2: Option<HostLoraPair>,
}

/// Standalone RAII owner for hot-swappable LoRA GPU buffers (freed cleanly via cudaFree on Drop!).
pub struct LoraGpuAlloc {
    ptrs: Vec<*mut c_void>,
    pub bytes: usize,
}

unsafe impl Send for LoraGpuAlloc {}
unsafe impl Sync for LoraGpuAlloc {}

impl LoraGpuAlloc {
    fn new() -> Self {
        Self { ptrs: Vec::new(), bytes: 0 }
    }

    fn alloc_bf16(&mut self, vals: &[f32]) -> Result<*mut u16> {
        let bf: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let nbytes = bf.len() * 2;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { cudaMalloc(&mut ptr, nbytes.max(256)) };
        if rc != 0 || ptr.is_null() {
            bail!("cudaMalloc failed for LoRA tensor ({} bytes, rc={})", nbytes, rc);
        }
        self.ptrs.push(ptr);
        self.bytes += nbytes;
        cuda_copy_h2d(ptr as *mut u16, &bf);
        Ok(ptr as *mut u16)
    }
}

impl Drop for LoraGpuAlloc {
    fn drop(&mut self) {
        for ptr in self.ptrs.drain(..) {
            if !ptr.is_null() {
                unsafe { let _ = cudaFree(ptr); }
            }
        }
    }
}

pub struct LoraHostBundle {
    pub summary: LoraSummary,
    layers: HashMap<usize, HostLayerLora>,
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        return ((bits >> 16) as u16) | if (bits & 0x7F_FFFF) != 0 { 0x0040 } else { 0 };
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn decode_tensor_f32(bytes: &[u8], meta: &TensorMeta) -> Result<Vec<f32>> {
    let numel: usize = meta.shape.iter().product();
    let mut out = Vec::with_capacity(numel);
    match meta.dtype.as_str() {
        "F32" => {
            if bytes.len() != numel * 4 {
                bail!("F32 byte len mismatch: {} vs {}", bytes.len(), numel * 4);
            }
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        "BF16" => {
            if bytes.len() != numel * 2 {
                bail!("BF16 byte len mismatch: {} vs {}", bytes.len(), numel * 2);
            }
            for c in bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        "F16" => {
            if bytes.len() != numel * 2 {
                bail!("F16 byte len mismatch: {} vs {}", bytes.len(), numel * 2);
            }
            for c in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        other => bail!("Unsupported LoRA tensor dtype: {}", other),
    }
    if out.iter().any(|v| !v.is_finite()) {
        bail!("LoRA tensor contains NaN or Inf");
    }
    Ok(out)
}

fn parse_lora_key(key: &str) -> Option<(usize, &'static str, char)> {
    let mut s = key;
    for pref in ["base_model.model.", "language_model.", "model."] {
        if let Some(rest) = s.strip_prefix(pref) {
            s = rest;
        }
    }
    let after_blk = s.strip_prefix("blocks.").or_else(|| s.strip_prefix("layers."))?;
    let dot = after_blk.find('.')?;
    let lid: usize = after_blk[..dot].parse().ok()?;
    let rest = &after_blk[dot + 1..];

    let (mod_path, side) = if let Some(p) = rest.strip_suffix(".lora_a") {
        (p, 'A')
    } else if let Some(p) = rest.strip_suffix(".lora_b") {
        (p, 'B')
    } else if let Some(p) = rest.strip_suffix(".lora_A.weight") {
        (p, 'A')
    } else if let Some(p) = rest.strip_suffix(".lora_B.weight") {
        (p, 'B')
    } else if let Some(p) = rest.strip_suffix(".lora_A.default.weight") {
        (p, 'A')
    } else if let Some(p) = rest.strip_suffix(".lora_B.default.weight") {
        (p, 'B')
    } else {
        return None;
    };

    let target = match mod_path {
        "attn.linears.wq_a" | "attn.wq_a" | "self_attn.q_a_proj" | "self_attn.wq_a" | "wq_a" | "q_a_proj" => "wq_a",
        "attn.linears.wkv" | "attn.wkv" | "self_attn.kv_a_proj_with_mqa" | "self_attn.wkv" | "wkv" | "kv_a_proj_with_mqa" => "wkv",
        "attn.linears.wq_b" | "attn.wq_b" | "self_attn.q_b_proj" | "self_attn.wq_b" | "wq_b" | "q_b_proj" => "wq_b",
        "attn.linears.wo_b" | "attn.wo_b" | "self_attn.o_b_proj" | "self_attn.o_proj" | "self_attn.wo_b" | "wo_b" | "o_b_proj" | "o_proj" => "wo_b",
        "ffn.shared_experts.w2" | "mlp.shared_experts.down_proj" | "ffn.shared_experts.down_proj" | "ffn.shexp_w2" | "shared_experts.down_proj" | "shexp_w2" => "shared_w2",
        _ => return None,
    };
    Some((lid, target, side))
}

impl LoraHostBundle {
    pub fn load(lora_dir: &Path, scale_mult: f32) -> Result<Self> {
        if !lora_dir.is_dir() {
            bail!("LoRA directory not found: {}", lora_dir.display());
        }
        let cfg_path = lora_dir.join("adapter_config.json");
        if !cfg_path.is_file() {
            bail!("Missing adapter_config.json in {}", lora_dir.display());
        }
        let st_path = if lora_dir.join("adapter_model.safetensors").is_file() {
            lora_dir.join("adapter_model.safetensors")
        } else if lora_dir.join("adapter.safetensors").is_file() {
            lora_dir.join("adapter.safetensors")
        } else {
            bail!("Missing adapter_model.safetensors in {}", lora_dir.display());
        };

        let cfg_v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
        let rank = cfg_v
            .get("r")
            .or_else(|| cfg_v.get("rank"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow::anyhow!("Missing valid 'r'/'rank' in {}", cfg_path.display()))? as usize;
        if rank == 0 || rank > 32 {
            bail!("LoRA rank {} out of supported range 1..=32 (fused qkv uses 2*r<=64)", rank);
        }
        let (alpha, base_scale) = if let Some(a) = cfg_v.get("lora_alpha").and_then(|v| v.as_f64()) {
            (a as f32, (a / (rank as f64)) as f32)
        } else if let Some(sc) = cfg_v.get("lora_scale").and_then(|v| v.as_f64()) {
            ((sc * (rank as f64)) as f32, sc as f32)
        } else {
            (rank as f32, 1.0f32)
        };
        let eff_scale = base_scale * scale_mult;

        let file = File::open(&st_path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
        let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..8 + hdr_len])?;
        let data_base = 8 + hdr_len;

        let mut raw_pairs: HashMap<(usize, &'static str), (Option<(Vec<f32>, Vec<usize>)>, Option<(Vec<f32>, Vec<usize>)>)> = HashMap::new();
        let mut num_tensors = 0usize;
        if let Some(obj) = raw_hdr.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let tm: TensorMeta = serde_json::from_value(v.clone())?;
                let (lid, target, side) = parse_lora_key(k)
                    .ok_or_else(|| anyhow::anyhow!("Unsupported LoRA tensor key '{}' in {}", k, st_path.display()))?;
                let slice = &mmap[data_base + tm.data_offsets[0]..data_base + tm.data_offsets[1]];
                let vals = decode_tensor_f32(slice, &tm)?;
                let ent = raw_pairs.entry((lid, target)).or_insert((None, None));
                if side == 'A' {
                    ent.0 = Some((vals, tm.shape));
                } else {
                    ent.1 = Some((vals, tm.shape));
                }
                num_tensors += 1;
            }
        }
        if raw_pairs.is_empty() {
            bail!("No LoRA tensors found in {}", st_path.display());
        }

        let mut layers: HashMap<usize, HostLayerLora> = HashMap::new();
        for ((lid, target), (opt_a, opt_b)) in raw_pairs {
            let (a_vals, a_sh) = opt_a.ok_or_else(|| anyhow::anyhow!("Missing lora_A for L{}.{}", lid, target))?;
            let (b_vals, b_sh) = opt_b.ok_or_else(|| anyhow::anyhow!("Missing lora_B for L{}.{}", lid, target))?;
            if a_sh.len() != 2 || b_sh.len() != 2 {
                bail!("Expected 2D LoRA tensors for L{}.{}, got {:?} / {:?}", lid, target, a_sh, b_sh);
            }
            let (a_t, k_dim) = if a_sh[0] == rank {
                (a_vals, a_sh[1])
            } else if a_sh[1] == rank {
                let k = a_sh[0];
                let mut at = vec![0.0f32; rank * k];
                for ki in 0..k {
                    for ri in 0..rank {
                        at[ri * k + ki] = a_vals[ki * rank + ri];
                    }
                }
                (at, k)
            } else {
                bail!("L{}.{} lora_A shape {:?} incompatible with r={}", lid, target, a_sh, rank);
            };
            let (b_scaled, n_dim) = if b_sh[0] == rank {
                let n = b_sh[1];
                let bs: Vec<f32> = b_vals.into_iter().map(|v| v * eff_scale).collect();
                (bs, n)
            } else if b_sh[1] == rank {
                let n = b_sh[0];
                let mut bs = vec![0.0f32; rank * n];
                for ni in 0..n {
                    for ri in 0..rank {
                        bs[ri * n + ni] = b_vals[ni * rank + ri] * eff_scale;
                    }
                }
                (bs, n)
            } else {
                bail!("L{}.{} lora_B shape {:?} incompatible with r={}", lid, target, b_sh, rank);
            };
            let pair = HostLoraPair { a_t, b: b_scaled, r: rank, k: k_dim, n: n_dim };
            let ll = layers.entry(lid).or_default();
            match target {
                "wq_a" => ll.wq_a = Some(pair),
                "wkv" => ll.wkv = Some(pair),
                "wq_b" => ll.wq_b = Some(pair),
                "wo_b" => ll.wo_b = Some(pair),
                "shared_w2" => ll.shared_w2 = Some(pair),
                _ => {}
            }
        }

        let min_layer = *layers.keys().min().unwrap_or(&0);
        let max_layer = *layers.keys().max().unwrap_or(&0);
        let summary = LoraSummary {
            path: lora_dir.display().to_string(),
            rank,
            alpha,
            scale: eff_scale,
            num_layers: layers.len(),
            num_tensors,
            min_layer,
            max_layer,
        };
        eprintln!(
            "[Loader] Loaded LoRA bundle {} (r={}, alpha={:.1}, scale={:.3}, L{}..L{} [{} layers, {} tensors])",
            summary.path, summary.rank, summary.alpha, summary.scale,
            summary.min_layer, summary.max_layer, summary.num_layers, summary.num_tensors
        );
        Ok(Self { summary, layers })
    }

    /// Strict architectural shape validation BEFORE touching any GPU memory!
    /// Prevents mismatched/wrong-model LoRAs from ever causing CUDA illegal memory access.
    pub fn validate_for_model(&self, cfg: &ModelConfig) -> Result<()> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let q_rank = tc.q_lora_rank;
        let q_out = tc.num_attention_heads * tc.head_dim;
        let o_in = tc.o_groups * tc.o_lora_rank;
        let moe_ni = tc.moe_intermediate_size;
        for (&lid, ll) in &self.layers {
            if lid >= tc.num_hidden_layers {
                bail!("LoRA layer {} out of range (model has {} layers)", lid, tc.num_hidden_layers);
            }
            if let Some(p) = &ll.wq_a {
                if p.k != h || p.n != q_rank {
                    bail!("L{}.wq_a LoRA shape ({}->{}) mismatches model ({}->{})", lid, p.k, p.n, h, q_rank);
                }
            }
            if let Some(p) = &ll.wkv {
                if p.k != h || p.n != tc.head_dim {
                    bail!("L{}.wkv LoRA shape ({}->{}) mismatches model ({}->{})", lid, p.k, p.n, h, tc.head_dim);
                }
            }
            if let Some(p) = &ll.wq_b {
                if p.k != q_rank || p.n != q_out {
                    bail!("L{}.wq_b LoRA shape ({}->{}) mismatches model ({}->{})", lid, p.k, p.n, q_rank, q_out);
                }
            }
            if let Some(p) = &ll.wo_b {
                if p.k != o_in || p.n != h {
                    bail!("L{}.wo_b LoRA shape ({}->{}) mismatches model ({}->{})", lid, p.k, p.n, o_in, h);
                }
            }
            if let Some(p) = &ll.shared_w2 {
                if p.k != moe_ni || p.n != h {
                    bail!("L{}.shared_w2 LoRA shape ({}->{}) mismatches model ({}->{})", lid, p.k, p.n, moe_ni, h);
                }
            }
        }
        Ok(())
    }

    /// Upload all layers of this LoRA onto standalone RAII `LoraGpuAlloc` buffers for `rank`.
    /// Used identically at startup AND during zero-restart `/v1/lora/load` hot-swaps!
    pub fn upload_all_layers_standalone(
        &self,
        cfg: &ModelConfig,
        rank: usize,
        world_size: usize,
    ) -> Result<(Vec<Option<LayerLoraGpuWeights>>, LoraGpuAlloc)> {
        self.validate_for_model(cfg)?;
        let n_layers = cfg.text_config.num_hidden_layers;
        let mut alloc = LoraGpuAlloc::new();
        let mut out: Vec<Option<LayerLoraGpuWeights>> = Vec::with_capacity(n_layers);

        let slice_b_cols = |p: &HostLoraPair, col_start: usize, col_cnt: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; p.r * col_cnt];
            for r in 0..p.r {
                v[r * col_cnt..(r + 1) * col_cnt]
                    .copy_from_slice(&p.b[r * p.n + col_start..r * p.n + col_start + col_cnt]);
            }
            v
        };
        let slice_at_cols = |p: &HostLoraPair, col_start: usize, col_cnt: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; p.r * col_cnt];
            for r in 0..p.r {
                v[r * col_cnt..(r + 1) * col_cnt]
                    .copy_from_slice(&p.a_t[r * p.k + col_start..r * p.k + col_start + col_cnt]);
            }
            v
        };

        for lid in 0..n_layers {
            let Some(ll) = self.layers.get(&lid) else {
                out.push(None);
                continue;
            };
            let (ni_start, ni_local) = cfg.tp4_ni_range_for_layer(lid, rank);

            let (qkv, wq_a, wkv) = match (&ll.wq_a, &ll.wkv) {
                (Some(pq), Some(pkv)) => {
                    let mut a_cat = Vec::with_capacity(pq.a_t.len() + pkv.a_t.len());
                    a_cat.extend_from_slice(&pq.a_t);
                    a_cat.extend_from_slice(&pkv.a_t);
                    (
                        Some(LoraQkvGpu {
                            a_qkv_t: alloc.alloc_bf16(&a_cat)?,
                            b_q: alloc.alloc_bf16(&pq.b)?,
                            b_kv: alloc.alloc_bf16(&pkv.b)?,
                            rq: pq.r as i32,
                            rkv: pkv.r as i32,
                            k: pq.k as i32,
                            nq: pq.n as i32,
                            nkv: pkv.n as i32,
                        }),
                        None,
                        None,
                    )
                }
                (qa, kv) => (
                    None,
                    match qa {
                        Some(p) => Some(LoraPairGpu {
                            a_t: alloc.alloc_bf16(&p.a_t)?,
                            b: alloc.alloc_bf16(&p.b)?,
                            r: p.r as i32,
                            k: p.k as i32,
                            n: p.n as i32,
                        }),
                        None => None,
                    },
                    match kv {
                        Some(p) => Some(LoraPairGpu {
                            a_t: alloc.alloc_bf16(&p.a_t)?,
                            b: alloc.alloc_bf16(&p.b)?,
                            r: p.r as i32,
                            k: p.k as i32,
                            n: p.n as i32,
                        }),
                        None => None,
                    },
                ),
            };

            let wq_b = match &ll.wq_b {
                Some(p) => {
                    let n_local = p.n / world_size;
                    let b_slice = slice_b_cols(p, rank * n_local, n_local);
                    Some(LoraPairGpu {
                        a_t: alloc.alloc_bf16(&p.a_t)?,
                        b: alloc.alloc_bf16(&b_slice)?,
                        r: p.r as i32,
                        k: p.k as i32,
                        n: n_local as i32,
                    })
                }
                None => None,
            };

            let wo_b = match &ll.wo_b {
                Some(p) => {
                    let k_local = p.k / world_size;
                    let at_slice = slice_at_cols(p, rank * k_local, k_local);
                    Some(LoraPairGpu {
                        a_t: alloc.alloc_bf16(&at_slice)?,
                        b: alloc.alloc_bf16(&p.b)?,
                        r: p.r as i32,
                        k: k_local as i32,
                        n: p.n as i32,
                    })
                }
                None => None,
            };

            let shared_w2 = match &ll.shared_w2 {
                Some(p) => {
                    let at_slice = slice_at_cols(p, ni_start, ni_local);
                    Some(LoraPairGpu {
                        a_t: alloc.alloc_bf16(&at_slice)?,
                        b: alloc.alloc_bf16(&p.b)?,
                        r: p.r as i32,
                        k: ni_local as i32,
                        n: p.n as i32,
                    })
                }
                None => None,
            };

            out.push(Some(LayerLoraGpuWeights {
                qkv,
                wq_a,
                wkv,
                wq_b,
                wo_b,
                shared_w2,
            }));
        }
        Ok((out, alloc))
    }
}

pub struct LayerGpuWeights {
    pub attn_norm: *mut u16,      // BF16 [5120]
    pub ffn_norm: *mut u16,       // BF16 [5120]
    pub hc_attn_fn: *mut u16,     // BF16 [24, 20480] (2x faster & -85 MiB VRAM!)
    pub hc_attn_scale: *mut f32,  // F32 [3]
    pub hc_attn_base: *mut f32,   // F32 [24]
    pub hc_ffn_fn: *mut u16,      // BF16 [24, 20480]
    pub hc_ffn_scale: *mut f32,   // F32 [3]
    pub hc_ffn_base: *mut f32,    // F32 [24]

    // Attention (Symmetric TP=4)
    pub wq_a: Fp8Weight,          // [1280, 5120] replicated
    pub q_norm: *mut u16,         // [1280] replicated
    pub wq_b: Fp8Weight,          // [8192, 1280] row-sharded (16 heads/GPU)
    pub wkv: Fp8Weight,           // [512, 5120] replicated
    pub kv_norm: *mut u16,        // [512] replicated
    pub attn_sink: *mut f32,      // [16] sliced
    pub wo_a: Fp8Weight,          // [2048, 4096] row-sharded (2 o_groups/GPU)
    pub wo_b: Fp8Weight,          // [5120, 2048] col-sharded
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub engram: Option<EngramGpuWeights>,

    // MoE Router + Shared Expert (Symmetric TP=4)
    pub gate_w: *mut u16,         // BF16 [384, 5120] replicated
    pub gate_bias: *mut f32,      // F32 [384] replicated
    pub shared_w1: Fp8Weight,     // [576, 5120] row-sharded
    pub shared_w3: Fp8Weight,     // [576, 5120] row-sharded
    pub shared_w2: Fp8Weight,     // [5120, 576] col-sharded

    // Bandwidth-Matched Asymmetric Pure TP4 (EP=1) Routed Experts (ALL 384 experts, sliced along NI!)
    pub num_experts: i32,
    pub ni_local: i32,
    pub w1_w: *mut u8,            // Repacked tile32 [384, KG=160, NT=ni_local/32, 32] int4
    pub w1_s: *mut u8,            // Repacked tile32 [384, KG=160, NT=ni_local/32, 8]  u32
    pub w3_w: *mut u8,            // Repacked tile32 [384, KG=160, NT=ni_local/32, 32] int4
    pub w3_s: *mut u8,            // Repacked tile32 [384, KG=160, NT=ni_local/32, 8]  u32
    pub w2_w: *mut u8,            // Repacked tile32 [384, KG=ni_local/32, NT=160, 32] int4
    pub w2_s: *mut u8,            // Repacked tile32 [384, KG=ni_local/32, NT=160, 8]  u32

    // MoNaiZi v14.0 Optional Row-Masked BF16 LoRA Weights (e.g. TinyERC2 on L30..37)
    pub lora: Option<LayerLoraGpuWeights>,
}

pub struct DsparkLayerGpuWeights {
    pub attn_norm: *mut u16,
    pub ffn_norm: *mut u16,
    pub hc_attn_fn: *mut u16,
    pub hc_attn_scale: *mut f32,
    pub hc_attn_base: *mut f32,
    pub hc_ffn_fn: *mut u16,
    pub hc_ffn_scale: *mut f32,
    pub hc_ffn_base: *mut f32,

    pub wq_a: Fp8Weight,
    pub q_norm: *mut u16,
    pub wq_b: Fp8Weight,
    pub wkv: Fp8Weight,
    pub kv_norm: *mut u16,
    pub attn_sink: *mut f32,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,

    pub gate_w: *mut u16,
    pub gate_bias: *mut f32,
    pub shared_w1: Fp8Weight,
    pub shared_w3: Fp8Weight,
    pub shared_w2: Fp8Weight,

    pub num_experts: i32,
    pub ni_local: i32,
    pub w1_w: *mut u8,
    pub w1_s: *mut u8,
    pub w3_w: *mut u8,
    pub w3_s: *mut u8,
    pub w2_w: *mut u8,
    pub w2_s: *mut u8,
}

pub struct DsparkGpuWeights {
    pub main_proj: Fp8Weight,     // [5120, 15360]
    pub main_norm: *mut u16,      // [5120]
    pub layers: Vec<DsparkLayerGpuWeights>, // 3 layers (mtp.0..2)
    pub final_norm: *mut u16,     // mtp.2.norm.weight [5120]
    pub markov_embed: *mut u16,   // mtp.2.markov_head.embed.weight [129280, 256]
    pub markov_head: *mut u16,    // mtp.2.markov_head.head.weight [vocab_local, 256] (TP4 row-sharded!)
    pub markov_rank: i32,         // 256
}

#[allow(dead_code)]
pub struct GpuModelWeights {
    pub rank: usize,
    pub world_size: usize,
    pub ni_start: usize,
    pub ni_local: usize,
    pub layers: Vec<LayerGpuWeights>,
    pub dspark: Option<DsparkGpuWeights>,
    pub final_norm: *mut u16,     // BF16 [5120]
    pub head_w: *mut u16,         // BF16 [vocab_local, 5120] bandwidth-matched asymmetric TP4!
    pub vocab_start: usize,
    pub vocab_local: usize,
    pub embed_shard: *mut u16,    // MoNaiZi v17.2: BF16 [vocab_size, embed_col_len] VRAM-matched col-sharded!
    pub embed_col_start: usize,
    pub embed_col_len: usize,
    pub inv_freqs_swa: *mut f32,  // [32]
    pub inv_freqs_comp: *mut f32, // [32]
    pub lora_alloc: Option<LoraGpuAlloc>, // Standalone RAII owner for hot-swappable LoRA VRAM!
    pub _arena: VramSlabArena,    // Owns 2 MiB GPU MMU big-page slabs for ALL base model weights!
}

unsafe impl Send for GpuModelWeights {}
unsafe impl Sync for GpuModelWeights {}

fn upload_full_bytes(store: &SafetensorsStore, arena: &mut VramSlabArena, name: &str) -> Result<*mut c_void> {
    let (bytes, _) = store.get_bytes(name)?;
    let ptr = arena.alloc_bytes(bytes.len(), 256) as *mut c_void;
    cuda_copy_h2d_bytes(ptr, bytes);
    Ok(ptr)
}

fn upload_f32_as_bf16(store: &SafetensorsStore, arena: &mut VramSlabArena, name: &str) -> Result<*mut u16> {
    let (bytes, _) = store.get_bytes(name)?;
    let n = bytes.len() / 4;
    let mut bf = Vec::with_capacity(n);
    for c in bytes.chunks_exact(4) {
        let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        bf.push(half::bf16::from_f32(f).to_bits());
    }
    let ptr = arena.alloc::<u16>(n);
    let bf_bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, n * 2) };
    cuda_copy_h2d_bytes(ptr as *mut c_void, bf_bytes);
    Ok(ptr)
}

fn upload_row_slice_arena(store: &SafetensorsStore, arena: &mut VramSlabArena, name: &str, row_start: usize, row_count: usize, elem_bytes: usize) -> Result<*mut c_void> {
    let (bytes, meta) = store.get_bytes(name)?;
    let cols = if meta.shape.len() == 2 { meta.shape[1] } else { 1 };
    let row_bytes = cols * elem_bytes;
    let off = row_start * row_bytes;
    let len = row_count * row_bytes;
    let ptr = arena.alloc_bytes(len, 256) as *mut c_void;
    cuda_copy_h2d_bytes(ptr, &bytes[off..off + len]);
    Ok(ptr)
}

fn upload_row_slice(store: &SafetensorsStore, name: &str, row_start: usize, row_count: usize, elem_bytes: usize) -> Result<*mut c_void> {
    let (bytes, meta) = store.get_bytes(name)?;
    let cols = if meta.shape.len() == 2 { meta.shape[1] } else { 1 };
    let row_bytes = cols * elem_bytes;
    let off = row_start * row_bytes;
    let len = row_count * row_bytes;
    let ptr = cuda_alloc::<u8>(len) as *mut c_void;
    cuda_copy_h2d_bytes(ptr, &bytes[off..off + len]);
    Ok(ptr)
}

fn upload_col_slice(store: &SafetensorsStore, name: &str, col_start: usize, col_count: usize, elem_bytes: usize) -> Result<*mut c_void> {
    let (bytes, meta) = store.get_bytes(name)?;
    let rows = meta.shape[0];
    let cols = meta.shape[1];
    let row_bytes = cols * elem_bytes;
    let slice_row_bytes = col_count * elem_bytes;
    let col_off = col_start * elem_bytes;
    let mut tmp = vec![0u8; rows * slice_row_bytes];
    for r in 0..rows {
        let src = &bytes[r * row_bytes + col_off..r * row_bytes + col_off + slice_row_bytes];
        tmp[r * slice_row_bytes..(r + 1) * slice_row_bytes].copy_from_slice(src);
    }
    let ptr = cuda_alloc::<u8>(tmp.len()) as *mut c_void;
    cuda_copy_h2d_bytes(ptr, &tmp);
    Ok(ptr)
}

fn repack_fp8_in_place(arena: &mut VramSlabArena, w_raw: *mut u8, s_raw: *mut u8, n: usize, k: usize) -> (/*w_tile*/ *mut u8, /*s_tile*/ *mut u8) {
    let w_tile = arena.alloc::<u8>(n * k);
    let s_tile = arena.alloc::<u8>((n / 32) * (k / 32));
    unsafe {
        cuda_check(
            mz_repack_fp8_tile32(w_raw, s_raw, w_tile as *mut c_void, s_tile as *mut c_void, n as i32, k as i32, std::ptr::null_mut()),
            "repack_fp8_tile32",
        );
        cuda_check(cudaDeviceSynchronize(), "repack_fp8 sync");
        cuda_check(cudaFree(w_raw as *mut c_void), "free w_raw");
        cuda_check(cudaFree(s_raw as *mut c_void), "free s_raw");
    }
    (w_tile, s_tile)
}

fn upload_fp8_full(store: &SafetensorsStore, arena: &mut VramSlabArena, prefix: &str) -> Result<Fp8Weight> {
    let (wb, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let (sb, _) = store.get_bytes(&format!("{}.scale", prefix))?;
    let n = wm.shape[0];
    let k = wm.shape[1];
    let wr = cuda_alloc::<u8>(wb.len());
    let sr = cuda_alloc::<u8>(sb.len());
    cuda_copy_h2d_bytes(wr as *mut c_void, wb);
    cuda_copy_h2d_bytes(sr as *mut c_void, sb);
    let (w, s) = repack_fp8_in_place(arena, wr, sr, n, k);
    Ok(Fp8Weight { w, s, n: n as i32, k: k as i32 })
}

fn upload_fp8_row_sharded(store: &SafetensorsStore, arena: &mut VramSlabArena, prefix: &str, rank: usize, world_size: usize) -> Result<Fp8Weight> {
    let (_, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n_total = wm.shape[0];
    let k_total = wm.shape[1];
    assert_eq!(n_total % (world_size * 32), 0);
    let n_local = n_total / world_size;
    let wr = upload_row_slice(store, &format!("{}.weight", prefix), rank * n_local, n_local, 1)? as *mut u8;
    let sr = upload_row_slice(store, &format!("{}.scale", prefix), rank * (n_local / 32), n_local / 32, 1)? as *mut u8;
    let (w, s) = repack_fp8_in_place(arena, wr, sr, n_local, k_total);
    Ok(Fp8Weight { w, s, n: n_local as i32, k: k_total as i32 })
}

/// For grouped wo_a [G_local * N_per_g, K]: repacks each group independently as [N_per_g, K] tile32!
fn upload_fp8_grouped_row_sharded(
    store: &SafetensorsStore,
    arena: &mut VramSlabArena,
    prefix: &str,
    rank: usize,
    world_size: usize,
    g_local: usize,
    n_per_g: usize,
) -> Result<Fp8Weight> {
    let (_, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n_total = wm.shape[0];
    let k_total = wm.shape[1];
    let n_local = n_total / world_size;
    assert_eq!(n_local, g_local * n_per_g);
    let wr = upload_row_slice(store, &format!("{}.weight", prefix), rank * n_local, n_local, 1)? as *mut u8;
    let sr = upload_row_slice(store, &format!("{}.scale", prefix), rank * (n_local / 32), n_local / 32, 1)? as *mut u8;
    let w_tile = arena.alloc::<u8>(n_local * k_total);
    let s_tile = arena.alloc::<u8>((n_local / 32) * (k_total / 32));
    let gw_bytes = n_per_g * k_total;
    let gs_bytes = (n_per_g / 32) * (k_total / 32);
    unsafe {
        for g in 0..g_local {
            cuda_check(
                mz_repack_fp8_tile32(
                    wr.add(g * gw_bytes),
                    sr.add(g * gs_bytes),
                    w_tile.add(g * gw_bytes) as *mut c_void,
                    s_tile.add(g * gs_bytes) as *mut c_void,
                    n_per_g as i32,
                    k_total as i32,
                    std::ptr::null_mut(),
                ),
                "repack_fp8_grouped",
            );
        }
        cuda_check(cudaDeviceSynchronize(), "repack_fp8_grouped sync");
        cuda_check(cudaFree(wr as *mut c_void), "free wo_a wr");
        cuda_check(cudaFree(sr as *mut c_void), "free wo_a sr");
    }
    Ok(Fp8Weight { w: w_tile, s: s_tile, n: n_local as i32, k: k_total as i32 })
}

fn upload_fp8_row_range(store: &SafetensorsStore, arena: &mut VramSlabArena, prefix: &str, row_start: usize, row_count: usize) -> Result<Fp8Weight> {
    let (_, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let k_total = wm.shape[1];
    assert_eq!(row_start % 32, 0);
    assert_eq!(row_count % 32, 0);
    let wr = upload_row_slice(store, &format!("{}.weight", prefix), row_start, row_count, 1)? as *mut u8;
    let sr = upload_row_slice(store, &format!("{}.scale", prefix), row_start / 32, row_count / 32, 1)? as *mut u8;
    let (w, s) = repack_fp8_in_place(arena, wr, sr, row_count, k_total);
    Ok(Fp8Weight { w, s, n: row_count as i32, k: k_total as i32 })
}

fn upload_fp8_col_range(store: &SafetensorsStore, arena: &mut VramSlabArena, prefix: &str, col_start: usize, col_count: usize) -> Result<Fp8Weight> {
    let (_, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n_total = wm.shape[0];
    assert_eq!(col_start % 32, 0);
    assert_eq!(col_count % 32, 0);
    let wr = upload_col_slice(store, &format!("{}.weight", prefix), col_start, col_count, 1)? as *mut u8;
    let sr = upload_col_slice(store, &format!("{}.scale", prefix), col_start / 32, col_count / 32, 1)? as *mut u8;
    let (w, s) = repack_fp8_in_place(arena, wr, sr, n_total, col_count);
    Ok(Fp8Weight { w, s, n: n_total as i32, k: col_count as i32 })
}

fn upload_fp8_col_sharded(store: &SafetensorsStore, arena: &mut VramSlabArena, prefix: &str, rank: usize, world_size: usize) -> Result<Fp8Weight> {
    let (_, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n_total = wm.shape[0];
    let k_total = wm.shape[1];
    assert_eq!(k_total % (world_size * 32), 0);
    let k_local = k_total / world_size;
    let wr = upload_col_slice(store, &format!("{}.weight", prefix), rank * k_local, k_local, 1)? as *mut u8;
    let sr = upload_col_slice(store, &format!("{}.scale", prefix), rank * (k_local / 32), k_local / 32, 1)? as *mut u8;
    let (w, s) = repack_fp8_in_place(arena, wr, sr, n_total, k_local);
    Ok(Fp8Weight { w, s, n: n_total as i32, k: k_local as i32 })
}

/// MoNaiZi v12.7 OPT-5: TP4 Key-Stream Sharded Engram WKV [25600, 6144] -> [10240, 6144]:
///   Rows [0..H)   = K_rank = original rows [rank*H .. (rank+1)*H)
///   Rows [H..2*H) = V      = original rows [4*H .. 5*H)
/// Cuts Engram GEMM 2.5x and frees 94 MiB/GPU VRAM with 0-ULP bit-exactness!
fn upload_fp8_engram_tp4_kv(
    store: &SafetensorsStore,
    arena: &mut VramSlabArena,
    prefix: &str,
    rank: usize,
    h: usize,
) -> Result<Fp8Weight> {
    let (wb, wm) = store.get_bytes(&format!("{}.weight", prefix))?;
    let (sb, sm) = store.get_bytes(&format!("{}.scale", prefix))?;
    assert_eq!(wm.shape[0], 5 * h);
    let k_total = wm.shape[1];
    let s_cols = sm.shape[1];
    assert_eq!(h % 32, 0);
    let n_local = 2 * h;
    let s_rows_h = h / 32;

    let mut w_cat = vec![0u8; n_local * k_total];
    let w_row_b = k_total;
    let k_off_w = rank * h * w_row_b;
    let v_off_w = 4 * h * w_row_b;
    w_cat[..h * w_row_b].copy_from_slice(&wb[k_off_w..k_off_w + h * w_row_b]);
    w_cat[h * w_row_b..].copy_from_slice(&wb[v_off_w..v_off_w + h * w_row_b]);

    let mut s_cat = vec![0u8; (2 * s_rows_h) * s_cols];
    let k_off_s = rank * s_rows_h * s_cols;
    let v_off_s = 4 * s_rows_h * s_cols;
    s_cat[..s_rows_h * s_cols].copy_from_slice(&sb[k_off_s..k_off_s + s_rows_h * s_cols]);
    s_cat[s_rows_h * s_cols..].copy_from_slice(&sb[v_off_s..v_off_s + s_rows_h * s_cols]);

    let wr = cuda_alloc::<u8>(w_cat.len());
    let sr = cuda_alloc::<u8>(s_cat.len());
    cuda_copy_h2d_bytes(wr as *mut c_void, &w_cat);
    cuda_copy_h2d_bytes(sr as *mut c_void, &s_cat);
    let (w, s) = repack_fp8_in_place(arena, wr, sr, n_local, k_total);
    Ok(Fp8Weight { w, s, n: n_local as i32, k: k_total as i32 })
}

/// Pack all 6 routed expert arrays (w1_w, w1_s, w3_w, w3_s, w2_w, w2_s) of one layer into
/// ONE contiguous 2 MiB-aligned GPU MMU big-page slab (saves ~80-120 MiB + 100% 2 MiB TLB leaves!).
fn alloc_layer_experts_2m_slab(
    arena: &mut VramSlabArena,
    n_exp: usize,
    w1_w_stride: usize,
    w1_s_stride: usize,
    w2_w_stride: usize,
    w2_s_stride: usize,
) -> (*mut u8, *mut u8, *mut u8, *mut u8, *mut u8, *mut u8) {
    let sz_w1w = align_up(n_exp * w1_w_stride, 256);
    let sz_w1s = align_up(n_exp * w1_s_stride, 256);
    let sz_w3w = align_up(n_exp * w1_w_stride, 256);
    let sz_w3s = align_up(n_exp * w1_s_stride, 256);
    let sz_w2w = align_up(n_exp * w2_w_stride, 256);
    let sz_w2s = align_up(n_exp * w2_s_stride, 256);
    let total = sz_w1w + sz_w1s + sz_w3w + sz_w3s + sz_w2w + sz_w2s;
    let base = arena.alloc_bytes(total, GPU_BIG_PAGE);
    unsafe {
        let p_w1w = base;
        let p_w1s = p_w1w.add(sz_w1w);
        let p_w3w = p_w1s.add(sz_w1s);
        let p_w3s = p_w3w.add(sz_w3w);
        let p_w2w = p_w3s.add(sz_w3s);
        let p_w2s = p_w2w.add(sz_w2w);
        (p_w1w, p_w1s, p_w3w, p_w3s, p_w2w, p_w2s)
    }
}

pub fn load_gpu_weights(
    store: Arc<SafetensorsStore>,
    lora: Option<&LoraHostBundle>,
    cfg: &ModelConfig,
    rank: usize,
    world_size: usize,
    load_dspark: bool,
) -> Result<GpuModelWeights> {
    cuda_check(unsafe { cudaSetDevice(rank as i32) }, "cudaSetDevice");
    let tc = &cfg.text_config;
    let (dsp_ni_start, dsp_ni_local) = cfg.tp4_ni_range(rank);
    let max_ni_local = cfg.tp4_max_ni_local(rank);
    let t0 = std::time::Instant::now();

    let mut arena = VramSlabArena::new(64 * 1024 * 1024); // 64 MiB (= 32 x 2 MiB GPU MMU big-page leaves!)
    let mut layers = Vec::with_capacity(tc.num_hidden_layers);

    // Reusable 1-expert temporary GPU staging buffers sized for max_ni_local (freed at end of load -> 0 B persistent VRAM!)
    let h = tc.hidden_size; // 5120
    let w1_row_bytes = h / 2;   // 2560
    let w1_sc_row_bytes = h / 32; // 160
    let w2_full_row_bytes = tc.moe_intermediate_size / 2;    // 1152
    let w2_full_sc_row_bytes = tc.moe_intermediate_size / 32; // 72

    let tmp_w1_w = cuda_alloc::<u8>(max_ni_local * w1_row_bytes);
    let tmp_w1_s = cuda_alloc::<u8>(max_ni_local * w1_sc_row_bytes);
    let tmp_w2_w = cuda_alloc::<u8>(h * (max_ni_local / 2));
    let tmp_w2_s = cuda_alloc::<u8>(h * (max_ni_local / 32));
    let mut host_w2_w = vec![0u8; h * (max_ni_local / 2)];
    let mut host_w2_s = vec![0u8; h * (max_ni_local / 32)];

    let g_local = tc.o_groups / world_size;
    let o_rank = tc.o_lora_rank;

    for lid in 0..tc.num_hidden_layers {
        let (ni_start, ni_local) = cfg.tp4_ni_range_for_layer(lid, rank);
        let w1_w_stride = ni_local * w1_row_bytes;
        let w1_s_stride = ni_local * w1_sc_row_bytes;
        let w2_slice_row_bytes = ni_local / 2;
        let w2_slice_sc_row_bytes = ni_local / 32;
        let w2_col_off = ni_start / 2;
        let w2_sc_col_off = ni_start / 32;
        let w2_w_stride = h * w2_slice_row_bytes;
        let w2_s_stride = h * w2_slice_sc_row_bytes;
        let p = format!("layers.{}", lid);

        let attn_norm = upload_full_bytes(&store, &mut arena, &format!("{}.attn_norm.weight", p))? as *mut u16;
        let ffn_norm = upload_full_bytes(&store, &mut arena, &format!("{}.ffn_norm.weight", p))? as *mut u16;
        let hc_attn_fn = upload_f32_as_bf16(&store, &mut arena, &format!("{}.hc_attn_fn", p))?;
        let hc_attn_scale = upload_full_bytes(&store, &mut arena, &format!("{}.hc_attn_scale", p))? as *mut f32;
        let hc_attn_base = upload_full_bytes(&store, &mut arena, &format!("{}.hc_attn_base", p))? as *mut f32;
        let hc_ffn_fn = upload_f32_as_bf16(&store, &mut arena, &format!("{}.hc_ffn_fn", p))?;
        let hc_ffn_scale = upload_full_bytes(&store, &mut arena, &format!("{}.hc_ffn_scale", p))? as *mut f32;
        let hc_ffn_base = upload_full_bytes(&store, &mut arena, &format!("{}.hc_ffn_base", p))? as *mut f32;

        let wq_a = upload_fp8_full(&store, &mut arena, &format!("{}.attn.wq_a", p))?;
        let q_norm = upload_full_bytes(&store, &mut arena, &format!("{}.attn.q_norm.weight", p))? as *mut u16;
        let wq_b = upload_fp8_row_sharded(&store, &mut arena, &format!("{}.attn.wq_b", p), rank, world_size)?;
        let wkv = upload_fp8_full(&store, &mut arena, &format!("{}.attn.wkv", p))?;
        let kv_norm = upload_full_bytes(&store, &mut arena, &format!("{}.attn.kv_norm.weight", p))? as *mut u16;
        let h_local = tc.num_attention_heads / world_size;
        let attn_sink = upload_row_slice_arena(&store, &mut arena, &format!("{}.attn.attn_sink", p), rank * h_local, h_local, 4)? as *mut f32;
        let wo_a = upload_fp8_grouped_row_sharded(&store, &mut arena, &format!("{}.attn.wo_a", p), rank, world_size, g_local, o_rank)?;
        let wo_b = upload_fp8_col_sharded(&store, &mut arena, &format!("{}.attn.wo_b", p), rank, world_size)?;

        let compressor = if cfg.is_kv_src(lid) {
            let wkv_c = upload_full_bytes(&store, &mut arena, &format!("{}.attn.compressor.wkv.weight", p))? as *mut u16;
            let wgate_k = format!("{}.attn.compressor.wgate.weight", p);
            let wgate_c = if store.has(&wgate_k) {
                upload_full_bytes(&store, &mut arena, &wgate_k)? as *mut u16
            } else {
                std::ptr::null_mut()
            };
            let norm_c = upload_full_bytes(&store, &mut arena, &format!("{}.attn.compressor.norm.weight", p))? as *mut u16;
            Some(CompressorWeights { wkv: wkv_c, wgate: wgate_c, norm: norm_c })
        } else {
            None
        };

        let indexer = if cfg.is_index_src(lid) {
            let i_wqb = upload_fp8_full(&store, &mut arena, &format!("{}.attn.indexer.wq_b", p))?;
            let i_wp = upload_full_bytes(&store, &mut arena, &format!("{}.attn.indexer.weights_proj.weight", p))? as *mut u16;
            let wk_k = format!("{}.attn.indexer.wk.weight", p);
            let (i_wk, i_kn) = if store.has(&wk_k) {
                (
                    upload_full_bytes(&store, &mut arena, &wk_k)? as *mut u16,
                    upload_full_bytes(&store, &mut arena, &format!("{}.attn.indexer.k_norm.weight", p))? as *mut u16,
                )
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            Some(IndexerWeights { wq_b: i_wqb, weights_proj: i_wp, wk: i_wk, k_norm: i_kn })
        } else {
            None
        };

        let engram = if cfg.engram_idx(lid).is_some() {
            let e_wkv = upload_fp8_engram_tp4_kv(&store, &mut arena, &format!("{}.engram.wkv", p), rank, h)?;
            let e_qw = upload_full_bytes(&store, &mut arena, &format!("{}.engram.q_weight", p))? as *mut u16;
            let e_kw = upload_full_bytes(&store, &mut arena, &format!("{}.engram.k_weight", p))? as *mut u16;
            Some(EngramGpuWeights { wkv: e_wkv, q_weight: e_qw, k_weight: e_kw })
        } else {
            None
        };

        let gate_w = upload_full_bytes(&store, &mut arena, &format!("{}.ffn.gate.weight", p))? as *mut u16;
        let gate_bias = upload_full_bytes(&store, &mut arena, &format!("{}.ffn.gate.bias", p))? as *mut f32;
        let shared_w1 = upload_fp8_row_range(&store, &mut arena, &format!("{}.ffn.shared_experts.w1", p), ni_start, ni_local)?;
        let shared_w3 = upload_fp8_row_range(&store, &mut arena, &format!("{}.ffn.shared_experts.w3", p), ni_start, ni_local)?;
        let shared_w2 = upload_fp8_col_range(&store, &mut arena, &format!("{}.ffn.shared_experts.w2", p), ni_start, ni_local)?;

        // Contiguous 2 MiB-aligned GPU MMU big-page slab for ALL 384 routed experts (w1/w3/w2 + scales)!
        let n_exp = tc.n_routed_experts;
        let (w1_w, w1_s, w3_w, w3_s, w2_w, w2_s) = alloc_layer_experts_2m_slab(
            &mut arena, n_exp, w1_w_stride, w1_s_stride, w2_w_stride, w2_s_stride,
        );

        let w1_off = ni_start * w1_row_bytes;
        let w1_soff = ni_start * w1_sc_row_bytes;

        for e in 0..n_exp {
            let ep = format!("{}.ffn.experts.{}", p, e);
            let (b_w1w, _) = store.get_bytes(&format!("{}.w1.weight", ep))?;
            let (b_w1s, _) = store.get_bytes(&format!("{}.w1.scale", ep))?;
            let (b_w3w, _) = store.get_bytes(&format!("{}.w3.weight", ep))?;
            let (b_w3s, _) = store.get_bytes(&format!("{}.w3.scale", ep))?;
            let (b_w2w, _) = store.get_bytes(&format!("{}.w2.weight", ep))?;
            let (b_w2s, _) = store.get_bytes(&format!("{}.w2.scale", ep))?;

            // W1 row slice -> GPU repack tile32
            cuda_copy_h2d_bytes(tmp_w1_w as *mut c_void, &b_w1w[w1_off..w1_off + w1_w_stride]);
            cuda_copy_h2d_bytes(tmp_w1_s as *mut c_void, &b_w1s[w1_soff..w1_soff + w1_s_stride]);
            unsafe {
                cuda_check(
                    mz_repack_mxfp4_tile32(
                        tmp_w1_w, tmp_w1_s,
                        w1_w.add(e * w1_w_stride) as *mut c_void,
                        w1_s.add(e * w1_s_stride) as *mut c_void,
                        ni_local as i32, h as i32, std::ptr::null_mut(),
                    ),
                    "repack w1",
                );
            }

            // W3 row slice -> GPU repack tile32
            cuda_copy_h2d_bytes(tmp_w1_w as *mut c_void, &b_w3w[w1_off..w1_off + w1_w_stride]);
            cuda_copy_h2d_bytes(tmp_w1_s as *mut c_void, &b_w3s[w1_soff..w1_soff + w1_s_stride]);
            unsafe {
                cuda_check(
                    mz_repack_mxfp4_tile32(
                        tmp_w1_w, tmp_w1_s,
                        w3_w.add(e * w1_w_stride) as *mut c_void,
                        w3_s.add(e * w1_s_stride) as *mut c_void,
                        ni_local as i32, h as i32, std::ptr::null_mut(),
                    ),
                    "repack w3",
                );
            }

            // W2 col slice -> GPU repack tile32
            for r in 0..h {
                let s_w = r * w2_full_row_bytes + w2_col_off;
                host_w2_w[r * w2_slice_row_bytes..(r + 1) * w2_slice_row_bytes]
                    .copy_from_slice(&b_w2w[s_w..s_w + w2_slice_row_bytes]);
                let s_s = r * w2_full_sc_row_bytes + w2_sc_col_off;
                host_w2_s[r * w2_slice_sc_row_bytes..(r + 1) * w2_slice_sc_row_bytes]
                    .copy_from_slice(&b_w2s[s_s..s_s + w2_slice_sc_row_bytes]);
            }
            cuda_copy_h2d_bytes(tmp_w2_w as *mut c_void, &host_w2_w[..w2_w_stride]);
            cuda_copy_h2d_bytes(tmp_w2_s as *mut c_void, &host_w2_s[..w2_s_stride]);
            unsafe {
                cuda_check(
                    mz_repack_mxfp4_tile32(
                        tmp_w2_w, tmp_w2_s,
                        w2_w.add(e * w2_w_stride) as *mut c_void,
                        w2_s.add(e * w2_s_stride) as *mut c_void,
                        h as i32, ni_local as i32, std::ptr::null_mut(),
                    ),
                    "repack w2",
                );
            }
        }
        cuda_check(unsafe { cudaDeviceSynchronize() }, "layer repack sync");

        layers.push(LayerGpuWeights {
            attn_norm, ffn_norm,
            hc_attn_fn, hc_attn_scale, hc_attn_base,
            hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            wq_a, q_norm, wq_b, wkv, kv_norm, attn_sink, wo_a, wo_b,
            compressor, indexer, engram,
            gate_w, gate_bias, shared_w1, shared_w3, shared_w2,
            num_experts: n_exp as i32,
            ni_local: ni_local as i32,
            w1_w, w1_s, w3_w, w3_s, w2_w, w2_s,
            lora: None,
        });

        if (lid + 1) % 10 == 0 || lid == tc.num_hidden_layers - 1 {
            let mut free_b: usize = 0;
            let mut tot_b: usize = 0;
            unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
            eprintln!(
                "[GPU{}] Loaded L{:02}/40 (Asymmetric TP4 NI={} [{}..{}), tile32 repacked) | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB) | {:.1}s",
                rank,
                lid + 1,
                ni_local,
                ni_start,
                ni_start + ni_local,
                (tot_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0),
                tot_b as f64 / (1024.0 * 1024.0 * 1024.0),
                free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let final_norm = upload_full_bytes(&store, &mut arena, "norm.weight")? as *mut u16;
    let (vocab_start, vocab_local) = cfg.tp4_vocab_range(rank);
    let head_w = upload_row_slice_arena(&store, &mut arena, "head.weight", vocab_start, vocab_local, 2)? as *mut u16;

    // Optional native DSpark 3-layer drafter (`mtp.0..2`, Asymmetric Pure TP4 NI=[608,480,608,608] + Asymmetric Vocab!)
    let dspark = if load_dspark && store.has("mtp.0.main_proj.weight") {
        let (ni_start, ni_local) = (dsp_ni_start, dsp_ni_local);
        let w1_w_stride = ni_local * w1_row_bytes;
        let w1_s_stride = ni_local * w1_sc_row_bytes;
        let w2_slice_row_bytes = ni_local / 2;
        let w2_slice_sc_row_bytes = ni_local / 32;
        let w2_col_off = ni_start / 2;
        let w2_sc_col_off = ni_start / 32;
        let w2_w_stride = h * w2_slice_row_bytes;
        let w2_s_stride = h * w2_slice_sc_row_bytes;
        let d_n_exp = tc.dspark_n_routed_experts;
        let main_proj = upload_fp8_full(&store, &mut arena, "mtp.0.main_proj")?;
        let main_norm = upload_full_bytes(&store, &mut arena, "mtp.0.main_norm.weight")? as *mut u16;
        let mut d_layers = Vec::with_capacity(tc.num_nextn_predict_layers);
        let h_local = tc.num_attention_heads / world_size;

        let w1_off = ni_start * w1_row_bytes;
        let w1_soff = ni_start * w1_sc_row_bytes;

        for m in 0..tc.num_nextn_predict_layers {
            let p = format!("mtp.{}", m);
            let attn_norm = upload_full_bytes(&store, &mut arena, &format!("{}.attn_norm.weight", p))? as *mut u16;
            let ffn_norm = upload_full_bytes(&store, &mut arena, &format!("{}.ffn_norm.weight", p))? as *mut u16;
            let hc_attn_fn = upload_f32_as_bf16(&store, &mut arena, &format!("{}.hc_attn_fn", p))?;
            let hc_attn_scale = upload_full_bytes(&store, &mut arena, &format!("{}.hc_attn_scale", p))? as *mut f32;
            let hc_attn_base = upload_full_bytes(&store, &mut arena, &format!("{}.hc_attn_base", p))? as *mut f32;
            let hc_ffn_fn = upload_f32_as_bf16(&store, &mut arena, &format!("{}.hc_ffn_fn", p))?;
            let hc_ffn_scale = upload_full_bytes(&store, &mut arena, &format!("{}.hc_ffn_scale", p))? as *mut f32;
            let hc_ffn_base = upload_full_bytes(&store, &mut arena, &format!("{}.hc_ffn_base", p))? as *mut f32;

            let wq_a = upload_fp8_full(&store, &mut arena, &format!("{}.attn.wq_a", p))?;
            let q_norm = upload_full_bytes(&store, &mut arena, &format!("{}.attn.q_norm.weight", p))? as *mut u16;
            let wq_b = upload_fp8_row_sharded(&store, &mut arena, &format!("{}.attn.wq_b", p), rank, world_size)?;
            let wkv = upload_fp8_full(&store, &mut arena, &format!("{}.attn.wkv", p))?;
            let kv_norm = upload_full_bytes(&store, &mut arena, &format!("{}.attn.kv_norm.weight", p))? as *mut u16;
            let attn_sink = upload_row_slice_arena(&store, &mut arena, &format!("{}.attn.attn_sink", p), rank * h_local, h_local, 4)? as *mut f32;
            let wo_a = upload_fp8_grouped_row_sharded(&store, &mut arena, &format!("{}.attn.wo_a", p), rank, world_size, g_local, o_rank)?;
            let wo_b = upload_fp8_col_sharded(&store, &mut arena, &format!("{}.attn.wo_b", p), rank, world_size)?;

            let gate_w = upload_full_bytes(&store, &mut arena, &format!("{}.ffn.gate.weight", p))? as *mut u16;
            let gate_bias = upload_full_bytes(&store, &mut arena, &format!("{}.ffn.gate.bias", p))? as *mut f32;
            let shared_w1 = upload_fp8_row_range(&store, &mut arena, &format!("{}.ffn.shared_experts.w1", p), ni_start, ni_local)?;
            let shared_w3 = upload_fp8_row_range(&store, &mut arena, &format!("{}.ffn.shared_experts.w3", p), ni_start, ni_local)?;
            let shared_w2 = upload_fp8_col_range(&store, &mut arena, &format!("{}.ffn.shared_experts.w2", p), ni_start, ni_local)?;

            let (w1_w, w1_s, w3_w, w3_s, w2_w, w2_s) = alloc_layer_experts_2m_slab(
                &mut arena, d_n_exp, w1_w_stride, w1_s_stride, w2_w_stride, w2_s_stride,
            );

            for e in 0..d_n_exp {
                let ep = format!("{}.ffn.experts.{}", p, e);
                let (b_w1w, _) = store.get_bytes(&format!("{}.w1.weight", ep))?;
                let (b_w1s, _) = store.get_bytes(&format!("{}.w1.scale", ep))?;
                let (b_w3w, _) = store.get_bytes(&format!("{}.w3.weight", ep))?;
                let (b_w3s, _) = store.get_bytes(&format!("{}.w3.scale", ep))?;
                let (b_w2w, _) = store.get_bytes(&format!("{}.w2.weight", ep))?;
                let (b_w2s, _) = store.get_bytes(&format!("{}.w2.scale", ep))?;

                cuda_copy_h2d_bytes(tmp_w1_w as *mut c_void, &b_w1w[w1_off..w1_off + w1_w_stride]);
                cuda_copy_h2d_bytes(tmp_w1_s as *mut c_void, &b_w1s[w1_soff..w1_soff + w1_s_stride]);
                unsafe {
                    cuda_check(
                        mz_repack_mxfp4_tile32(
                            tmp_w1_w, tmp_w1_s,
                            w1_w.add(e * w1_w_stride) as *mut c_void,
                            w1_s.add(e * w1_s_stride) as *mut c_void,
                            ni_local as i32, h as i32, std::ptr::null_mut(),
                        ),
                        "repack dsp w1",
                    );
                }

                cuda_copy_h2d_bytes(tmp_w1_w as *mut c_void, &b_w3w[w1_off..w1_off + w1_w_stride]);
                cuda_copy_h2d_bytes(tmp_w1_s as *mut c_void, &b_w3s[w1_soff..w1_soff + w1_s_stride]);
                unsafe {
                    cuda_check(
                        mz_repack_mxfp4_tile32(
                            tmp_w1_w, tmp_w1_s,
                            w3_w.add(e * w1_w_stride) as *mut c_void,
                            w3_s.add(e * w1_s_stride) as *mut c_void,
                            ni_local as i32, h as i32, std::ptr::null_mut(),
                        ),
                        "repack dsp w3",
                    );
                }

                for r in 0..h {
                    let s_w = r * w2_full_row_bytes + w2_col_off;
                    host_w2_w[r * w2_slice_row_bytes..(r + 1) * w2_slice_row_bytes]
                        .copy_from_slice(&b_w2w[s_w..s_w + w2_slice_row_bytes]);
                    let s_s = r * w2_full_sc_row_bytes + w2_sc_col_off;
                    host_w2_s[r * w2_slice_sc_row_bytes..(r + 1) * w2_slice_sc_row_bytes]
                        .copy_from_slice(&b_w2s[s_s..s_s + w2_slice_sc_row_bytes]);
                }
                cuda_copy_h2d_bytes(tmp_w2_w as *mut c_void, &host_w2_w[..w2_w_stride]);
                cuda_copy_h2d_bytes(tmp_w2_s as *mut c_void, &host_w2_s[..w2_s_stride]);
                unsafe {
                    cuda_check(
                        mz_repack_mxfp4_tile32(
                            tmp_w2_w, tmp_w2_s,
                            w2_w.add(e * w2_w_stride) as *mut c_void,
                            w2_s.add(e * w2_s_stride) as *mut c_void,
                            h as i32, ni_local as i32, std::ptr::null_mut(),
                        ),
                        "repack dsp w2",
                    );
                }
            }
            cuda_check(unsafe { cudaDeviceSynchronize() }, "dspark repack sync");

            d_layers.push(DsparkLayerGpuWeights {
                attn_norm, ffn_norm,
                hc_attn_fn, hc_attn_scale, hc_attn_base,
                hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                wq_a, q_norm, wq_b, wkv, kv_norm, attn_sink, wo_a, wo_b,
                gate_w, gate_bias, shared_w1, shared_w3, shared_w2,
                num_experts: d_n_exp as i32,
                ni_local: ni_local as i32,
                w1_w, w1_s, w3_w, w3_s, w2_w, w2_s,
            });
        }

        let last_m = tc.num_nextn_predict_layers - 1;
        let d_final_norm = upload_full_bytes(&store, &mut arena, &format!("mtp.{}.norm.weight", last_m))? as *mut u16;
        let markov_embed = upload_full_bytes(&store, &mut arena, &format!("mtp.{}.markov_head.embed.weight", last_m))? as *mut u16;
        let markov_head = upload_row_slice_arena(&store, &mut arena, &format!("mtp.{}.markov_head.head.weight", last_m), vocab_start, vocab_local, 2)? as *mut u16;

        let mut free_b: usize = 0;
        let mut tot_b: usize = 0;
        unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
        eprintln!(
            "[GPU{}] Loaded DSpark mtp.0..2 (NI={}, V={} [{}..{}), 2MiB Slabs={}/{} allocs) | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            rank,
            ni_local,
            vocab_local,
            vocab_start,
            vocab_start + vocab_local,
            arena.slab_count(),
            arena.alloc_count,
            (tot_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0),
            tot_b as f64 / (1024.0 * 1024.0 * 1024.0),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Some(DsparkGpuWeights {
            main_proj,
            main_norm,
            layers: d_layers,
            final_norm: d_final_norm,
            markov_embed,
            markov_head,
            markov_rank: tc.dspark_markov_rank as i32,
        })
    } else {
        None
    };

    unsafe {
        cuda_check(cudaFree(tmp_w1_w as *mut c_void), "free tmp_w1_w");
        cuda_check(cudaFree(tmp_w1_s as *mut c_void), "free tmp_w1_s");
        cuda_check(cudaFree(tmp_w2_w as *mut c_void), "free tmp_w2_w");
        cuda_check(cudaFree(tmp_w2_s as *mut c_void), "free tmp_w2_s");
    }

    let freqs_swa = cfg.compute_rope_inv_freqs(false);
    let freqs_comp = cfg.compute_rope_inv_freqs(true);
    let inv_freqs_swa = arena.alloc::<f32>(freqs_swa.len());
    let inv_freqs_comp = arena.alloc::<f32>(freqs_comp.len());
    cuda_copy_h2d(inv_freqs_swa, &freqs_swa);
    cuda_copy_h2d(inv_freqs_comp, &freqs_comp);

    // MoNaiZi v17.2: Upload VRAM-matched column-sharded exact-BF16 embed.weight [vocab_size, embed_col_len]
    let (embed_col_start, embed_col_len) = cfg.tp4_embed_col_range(rank);
    let (emb_bytes, emb_meta) = store.get_bytes("embed.weight")?;
    assert_eq!(emb_meta.shape, vec![tc.vocab_size, h]);
    let mut emb_shard_host = vec![0u8; tc.vocab_size * embed_col_len * 2];
    let row_b = h * 2;
    let col_off_b = embed_col_start * 2;
    let col_len_b = embed_col_len * 2;
    for v in 0..tc.vocab_size {
        let src_off = v * row_b + col_off_b;
        let dst_off = v * col_len_b;
        emb_shard_host[dst_off..dst_off + col_len_b].copy_from_slice(&emb_bytes[src_off..src_off + col_len_b]);
    }
    let embed_shard = arena.alloc::<u16>(tc.vocab_size * embed_col_len);
    cuda_copy_h2d_bytes(embed_shard as *mut c_void, &emb_shard_host);
    drop(emb_shard_host);

    // Upload initial LoRA bundle onto standalone RAII buffers (supports zero-restart hot-swap!)
    let lora_alloc = if let Some(lb) = lora {
        let (per_layer, alloc) = lb.upload_all_layers_standalone(cfg, rank, world_size)?;
        for (l, l_lora) in layers.iter_mut().zip(per_layer.into_iter()) {
            l.lora = l_lora;
        }
        Some(alloc)
    } else {
        None
    };

    Ok(GpuModelWeights {
        rank,
        world_size,
        ni_start: dsp_ni_start,
        ni_local: max_ni_local,
        layers,
        dspark,
        final_norm,
        head_w,
        vocab_start,
        vocab_local,
        embed_shard,
        embed_col_start,
        embed_col_len,
        inv_freqs_swa,
        inv_freqs_comp,
        lora_alloc,
        _arena: arena,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_lora_keys_tinyerc2_and_peft() {
        assert_eq!(parse_lora_key("blocks.30.attn.linears.wq_a.lora_a"), Some((30, "wq_a", 'A')));
        assert_eq!(parse_lora_key("blocks.37.attn.linears.wkv.lora_b"), Some((37, "wkv", 'B')));
        assert_eq!(parse_lora_key("blocks.32.attn.linears.wq_b.lora_a"), Some((32, "wq_b", 'A')));
        assert_eq!(parse_lora_key("blocks.35.attn.linears.wo_b.lora_b"), Some((35, "wo_b", 'B')));
        assert_eq!(parse_lora_key("blocks.34.ffn.shared_experts.w2.lora_a"), Some((34, "shared_w2", 'A')));
        assert_eq!(
            parse_lora_key("base_model.model.layers.31.self_attn.q_a_proj.lora_A.weight"),
            Some((31, "wq_a", 'A'))
        );
        assert_eq!(
            parse_lora_key("model.layers.36.mlp.shared_experts.down_proj.lora_B.weight"),
            Some((36, "shared_w2", 'B'))
        );
        assert_eq!(parse_lora_key("blocks.30.ffn.experts.0.w1.lora_a"), None);
    }

    #[test]
    fn test_bf16_roundtrip() {
        for &v in &[0.0f32, 1.0, -2.5, 0.0386, -123.5] {
            let b = f32_to_bf16_rne(v);
            let r = bf16_to_f32(b);
            assert!((r - v).abs() <= v.abs() * 0.01 + 1e-4, "v={} r={}", v, r);
        }
    }
}
