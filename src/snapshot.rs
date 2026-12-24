//! MoNaiZi 1.0.0 — Persistent NVMe CoW KV Snapshot Store + Sub-Millisecond `/v1/state/fork`
//!
//! Architecture for DeepSeek-V4.1-Flash NVFP4 CSA2 1M KV:
//! In-memory CoW entries hold refcounted `Arc<Ddr4KvBlob>` so `/v1/state/fork` clones only
//!   lightweight metadata (< 0.1 ms, zero KV byte copy!).
//! Bounded LRU memory eviction (`MAX_MEM_ENTRIES`, `MAX_MEM_BYTES`) prevents unbounded Host RAM growth.
//! `/v1/state/{id}/save` persists a 4 KiB-aligned `kv_pages.spill` file (`MZKV128\0` magic)
//!   plus a BLAKE3-verified `manifest.json` under `<root_dir>/<id>/`.
//! `/v1/state/load` strictly validates `state_id` (zero path traversal), enforces section-size caps,
//!   and verifies the BLAKE3 digest bit-for-bit before hydrating into memory.

use crate::engine::Ddr4KvBlob;
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed(_file: &File) {}

const SPILL_MAGIC: &[u8; 8] = b"MZKV128\0";
const ALIGN_4K: usize = 4096;
const DEFAULT_MAX_MEM_ENTRIES: usize = 128;
const DEFAULT_MAX_MEM_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB unique CoW blobs
const MAX_SNAPSHOT_TOKENS: usize = 1_048_576;
const MAX_SNAPSHOT_SPILL_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB hard load cap

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotManifest {
    pub state_id: String,
    pub parent_id: Option<String>,
    pub model: String,
    pub created_at: u64,
    pub num_tokens: usize,
    pub full_40l: bool,
    pub block_counts: [usize; 4],
    pub section_lens: [usize; 6], // [tokens_bytes, comp_kv, index_k, win_ring, carry, dspark]
    pub spill_bytes: usize,
    pub blake3: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SnapshotMeta {
    pub state_id: String,
    pub parent_id: Option<String>,
    pub model: String,
    pub created_at: u64,
    pub num_tokens: usize,
    pub bytes: usize,
    pub saved: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blake3: Option<String>,
}

pub struct KvSnapshotEntry {
    pub state_id: String,
    pub parent_id: Option<String>,
    pub model: String,
    pub created_at: u64,
    pub last_used: AtomicU64,
    pub blob: Arc<Ddr4KvBlob>,
    pub saved_path: Option<PathBuf>,
    pub blake3: Option<String>,
}

impl KvSnapshotEntry {
    pub fn meta(&self) -> SnapshotMeta {
        SnapshotMeta {
            state_id: self.state_id.clone(),
            parent_id: self.parent_id.clone(),
            model: self.model.clone(),
            created_at: self.created_at,
            num_tokens: self.blob.tokens.len(),
            bytes: self.blob.byte_len(),
            saved: self.saved_path.is_some(),
            blake3: self.blake3.clone(),
        }
    }
}

pub struct KvSnapshotStore {
    root_dir: PathBuf,
    entries: RwLock<HashMap<String, Arc<KvSnapshotEntry>>>,
    seq: AtomicU64,
    touch_clock: AtomicU64,
    max_mem_entries: usize,
    max_mem_bytes: usize,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

pub fn validate_state_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 128 {
        return Err(anyhow!("invalid state_id length (must be 1..=128)"));
    }
    if id == "." || id == ".." || id.contains("..") {
        return Err(anyhow!("state_id contains disallowed path sequence"));
    }
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(anyhow!("state_id contains disallowed characters (allowed: [A-Za-z0-9_-])"));
    }
    Ok(())
}

#[inline]
fn pad_4k(n: usize) -> usize {
    (ALIGN_4K - (n % ALIGN_4K)) % ALIGN_4K
}

/// Compute unique underlying `Ddr4KvBlob` bytes (CoW forks sharing the same Arc count once).
fn unique_blob_bytes(map: &HashMap<String, Arc<KvSnapshotEntry>>) -> usize {
    let mut seen: HashSet<usize> = HashSet::with_capacity(map.len());
    let mut total = 0usize;
    for e in map.values() {
        let ptr = Arc::as_ptr(&e.blob) as usize;
        if seen.insert(ptr) {
            total = total.saturating_add(e.blob.byte_len());
        }
    }
    total
}

impl KvSnapshotStore {
    pub fn new(root_dir: PathBuf) -> Self {
        Self::with_limits(root_dir, DEFAULT_MAX_MEM_ENTRIES, DEFAULT_MAX_MEM_BYTES)
    }

    pub fn with_limits(root_dir: PathBuf, max_mem_entries: usize, max_mem_bytes: usize) -> Self {
        Self {
            root_dir,
            entries: RwLock::new(HashMap::new()),
            seq: AtomicU64::new(1),
            touch_clock: AtomicU64::new(1),
            max_mem_entries: max_mem_entries.max(1),
            max_mem_bytes: max_mem_bytes.max(1),
        }
    }

    pub fn next_id(&self) -> String {
        let s = self.seq.fetch_add(1, Ordering::Relaxed);
        format!("st_{}_{}", now_unix_ms(), s)
    }

    fn next_touch(&self) -> u64 {
        self.touch_clock.fetch_add(1, Ordering::Relaxed)
    }

    fn evict_lru_locked(&self, map: &mut HashMap<String, Arc<KvSnapshotEntry>>, keep_id: &str) {
        while map.len() > self.max_mem_entries
            || (map.len() > 1 && unique_blob_bytes(map) > self.max_mem_bytes)
        {
            let victim = map
                .iter()
                .filter(|(k, _)| k.as_str() != keep_id)
                .min_by_key(|(_, e)| e.last_used.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            match victim {
                Some(k) => {
                    map.remove(&k);
                }
                None => break,
            }
        }
    }

    pub fn insert_memory(
        &self,
        blob: Arc<Ddr4KvBlob>,
        model: String,
        parent_id: Option<String>,
        custom_id: Option<String>,
    ) -> SnapshotMeta {
        let state_id = match custom_id {
            Some(cid) if validate_state_id(&cid).is_ok() => cid,
            _ => self.next_id(),
        };
        let entry = Arc::new(KvSnapshotEntry {
            state_id: state_id.clone(),
            parent_id,
            model,
            created_at: now_unix_secs(),
            last_used: AtomicU64::new(self.next_touch()),
            blob,
            saved_path: None,
            blake3: None,
        });
        let meta = entry.meta();
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        map.insert(state_id.clone(), entry);
        self.evict_lru_locked(&mut map, &state_id);
        meta
    }

    pub fn get(&self, state_id: &str) -> Option<Arc<KvSnapshotEntry>> {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let entry = map.get(state_id).cloned()?;
        entry.last_used.store(self.next_touch(), Ordering::Relaxed);
        Some(entry)
    }

    /// Remove a snapshot from memory (and optionally delete its persisted NVMe directory).
    pub fn delete(&self, state_id: &str, remove_disk: bool) -> Result<bool> {
        validate_state_id(state_id)?;
        let removed_mem = {
            let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
            map.remove(state_id).is_some()
        };
        let mut removed_disk = false;
        if remove_disk {
            let snap_dir = self.root_dir.join(state_id);
            if snap_dir.is_dir() {
                fs::remove_dir_all(&snap_dir)
                    .with_context(|| format!("remove snapshot dir {}", snap_dir.display()))?;
                removed_disk = true;
            }
        }
        Ok(removed_mem || removed_disk)
    }

    /// O(1) Copy-on-Write refcounted fork (< 0.1 ms, zero KV byte copy!).
    pub fn fork(&self, parent_id: &str) -> Result<SnapshotMeta> {
        let parent = self
            .get(parent_id)
            .ok_or_else(|| anyhow!("state_id '{}' not found", parent_id))?;
        Ok(self.insert_memory(
            Arc::clone(&parent.blob),
            parent.model.clone(),
            Some(parent.state_id.clone()),
            None,
        ))
    }

    /// Persist a live snapshot to 4 KiB-aligned NVMe `kv_pages.spill` + BLAKE3 `manifest.json`.
    pub fn save_to_nvme(&self, state_id: &str) -> Result<SnapshotManifest> {
        validate_state_id(state_id)?;
        let entry = self
            .get(state_id)
            .ok_or_else(|| anyhow!("state_id '{}' not found in memory", state_id))?;

        let snap_dir = self.root_dir.join(state_id);
        fs::create_dir_all(&snap_dir)
            .with_context(|| format!("create snapshot dir {}", snap_dir.display()))?;

        let tmp_seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let spill_path = snap_dir.join("kv_pages.spill");
        let tmp_spill = snap_dir.join(format!("kv_pages.spill.tmp.{}", tmp_seq));
        let blob = &entry.blob;

        let tok_bytes_len = blob.tokens.len() * 4;
        let section_lens = [
            tok_bytes_len,
            blob.comp_kv_bytes.len(),
            blob.index_k_bytes.len(),
            blob.win_ring_bytes.len(),
            blob.carry_bytes.len(),
            blob.dspark_bytes.len(),
        ];

        let mut hasher = blake3::Hasher::new();
        let mut total_written = 0usize;
        {
            let file = File::create(&tmp_spill)
                .with_context(|| format!("create {}", tmp_spill.display()))?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
            let zeros = [0u8; ALIGN_4K];

            let mut write_chunk = |bytes: &[u8]| -> Result<()> {
                w.write_all(bytes)?;
                hasher.update(bytes);
                total_written += bytes.len();
                Ok(())
            };

            write_chunk(SPILL_MAGIC)?;
            let hp = pad_4k(SPILL_MAGIC.len());
            if hp > 0 {
                write_chunk(&zeros[..hp])?;
            }

            let mut tok_buf = Vec::with_capacity(tok_bytes_len);
            for &t in &blob.tokens {
                tok_buf.extend_from_slice(&t.to_le_bytes());
            }
            let sections: [&[u8]; 6] = [
                &tok_buf,
                &blob.comp_kv_bytes,
                &blob.index_k_bytes,
                &blob.win_ring_bytes,
                &blob.carry_bytes,
                &blob.dspark_bytes,
            ];
            for sec in sections {
                if !sec.is_empty() {
                    write_chunk(sec)?;
                }
                let p = pad_4k(sec.len());
                if p > 0 {
                    write_chunk(&zeros[..p])?;
                }
            }
            w.flush()?;
            let file = w.into_inner().map_err(|e| anyhow!("flush spill: {}", e))?;
            let _ = file.sync_data();
            fadvise_dontneed(&file);
        }
        fs::rename(&tmp_spill, &spill_path)?;
        let digest = hasher.finalize().to_hex().to_string();

        let manifest = SnapshotManifest {
            state_id: entry.state_id.clone(),
            parent_id: entry.parent_id.clone(),
            model: entry.model.clone(),
            created_at: entry.created_at,
            num_tokens: blob.tokens.len(),
            full_40l: blob.full_40l,
            block_counts: blob.block_counts,
            section_lens,
            spill_bytes: total_written,
            blake3: digest.clone(),
        };

        let manifest_path = snap_dir.join("manifest.json");
        let tmp_manifest = snap_dir.join(format!("manifest.json.tmp.{}", tmp_seq));
        fs::write(&tmp_manifest, serde_json::to_vec_pretty(&manifest)?)?;
        fs::rename(&tmp_manifest, &manifest_path)?;

        let updated = Arc::new(KvSnapshotEntry {
            state_id: entry.state_id.clone(),
            parent_id: entry.parent_id.clone(),
            model: entry.model.clone(),
            created_at: entry.created_at,
            last_used: AtomicU64::new(self.next_touch()),
            blob: Arc::clone(&entry.blob),
            saved_path: Some(snap_dir),
            blake3: Some(digest),
        });
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&entry.state_id) {
            map.insert(entry.state_id.clone(), updated);
        }

        Ok(manifest)
    }

    /// Cold-reload a persisted NVMe snapshot strictly under `root_dir`, verifying bounds & BLAKE3 bit-for-bit.
    pub fn load_from_nvme(&self, state_id: &str) -> Result<(SnapshotManifest, Arc<Ddr4KvBlob>)> {
        validate_state_id(state_id)?;
        let snap_dir = self.root_dir.join(state_id);
        let manifest_path = snap_dir.join("manifest.json");
        let spill_path = snap_dir.join("kv_pages.spill");
        let raw_manifest = fs::read(&manifest_path)
            .with_context(|| format!("read {}", manifest_path.display()))?;
        let manifest: SnapshotManifest = serde_json::from_slice(&raw_manifest)
            .with_context(|| "parse snapshot manifest.json")?;

        validate_state_id(&manifest.state_id)?;
        if manifest.state_id != state_id {
            return Err(anyhow!(
                "manifest state_id '{}' does not match requested '{}'",
                manifest.state_id,
                state_id
            ));
        }
        if manifest.num_tokens > MAX_SNAPSHOT_TOKENS {
            return Err(anyhow!(
                "snapshot num_tokens {} exceeds cap {}",
                manifest.num_tokens,
                MAX_SNAPSHOT_TOKENS
            ));
        }
        if manifest.section_lens[0] != manifest.num_tokens.saturating_mul(4) {
            return Err(anyhow!("manifest token section length mismatch"));
        }
        let tot_blks: usize = manifest
            .block_counts
            .iter()
            .try_fold(0usize, |acc, &x| acc.checked_add(x))
            .ok_or_else(|| anyhow!("manifest block_counts overflow"))?;
        let exp_comp = tot_blks
            .checked_mul(256 * 288)
            .ok_or_else(|| anyhow!("manifest comp_kv size overflow"))?;
        let exp_idx = tot_blks
            .checked_mul(256 * 80)
            .ok_or_else(|| anyhow!("manifest index_k size overflow"))?;
        if manifest.section_lens[1] != exp_comp || manifest.section_lens[2] != exp_idx {
            return Err(anyhow!(
                "manifest KV section length mismatch: comp={} (exp {}), idx={} (exp {})",
                manifest.section_lens[1],
                exp_comp,
                manifest.section_lens[2],
                exp_idx
            ));
        }
        let exp_win = if manifest.full_40l { 40usize } else { 21usize } * 128 * 512 * 2;
        let exp_carry = 4usize * (2 * 512 * 2 + 2 * 4 * 512 * 2); // 40960 B (4 KV srcs x (carry_ckv+cgate + 4-row even_ring))
        if manifest.section_lens[3] != exp_win || manifest.section_lens[4] != exp_carry {
            return Err(anyhow!(
                "manifest ring/carry section length mismatch: win={} (exp {}), carry={} (exp {})",
                manifest.section_lens[3],
                exp_win,
                manifest.section_lens[4],
                exp_carry
            ));
        }
        if manifest.section_lens[5] != 0 && manifest.section_lens[5] != 3 * 128 * 512 * 2 {
            return Err(anyhow!(
                "manifest dspark section length mismatch: {}",
                manifest.section_lens[5]
            ));
        }
        let sum_sections: usize = manifest
            .section_lens
            .iter()
            .try_fold(0usize, |acc, &x| acc.checked_add(x))
            .ok_or_else(|| anyhow!("manifest section_lens overflow"))?;
        if sum_sections > MAX_SNAPSHOT_SPILL_BYTES {
            return Err(anyhow!(
                "snapshot payload {} bytes exceeds safety cap {} bytes",
                sum_sections,
                MAX_SNAPSHOT_SPILL_BYTES
            ));
        }

        let file = File::open(&spill_path)
            .with_context(|| format!("open {}", spill_path.display()))?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut hasher = blake3::Hasher::new();
        let mut pad_buf = [0u8; ALIGN_4K];

        let mut read_checked = |dst: &mut [u8]| -> Result<()> {
            r.read_exact(dst)?;
            hasher.update(dst);
            Ok(())
        };

        let mut magic = [0u8; 8];
        read_checked(&mut magic)?;
        if &magic != SPILL_MAGIC {
            return Err(anyhow!("invalid kv_pages.spill magic header"));
        }
        let hp = pad_4k(SPILL_MAGIC.len());
        if hp > 0 {
            read_checked(&mut pad_buf[..hp])?;
        }

        let mut read_section = |len: usize| -> Result<Vec<u8>> {
            let mut buf = vec![0u8; len];
            if len > 0 {
                read_checked(&mut buf)?;
            }
            let p = pad_4k(len);
            if p > 0 {
                read_checked(&mut pad_buf[..p])?;
            }
            Ok(buf)
        };

        let tok_raw = read_section(manifest.section_lens[0])?;
        let comp_kv_bytes = read_section(manifest.section_lens[1])?;
        let index_k_bytes = read_section(manifest.section_lens[2])?;
        let win_ring_bytes = read_section(manifest.section_lens[3])?;
        let carry_bytes = read_section(manifest.section_lens[4])?;
        let dspark_bytes = read_section(manifest.section_lens[5])?;
        fadvise_dontneed(r.get_ref());

        let computed = hasher.finalize().to_hex().to_string();
        if computed != manifest.blake3 {
            return Err(anyhow!(
                "BLAKE3 checksum mismatch for {}: expected {}, got {}",
                manifest.state_id,
                manifest.blake3,
                computed
            ));
        }

        let mut tokens = Vec::with_capacity(manifest.num_tokens);
        for chunk in tok_raw.chunks_exact(4) {
            tokens.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let blob = Arc::new(Ddr4KvBlob {
            tokens,
            full_40l: manifest.full_40l,
            block_counts: manifest.block_counts,
            comp_kv_bytes,
            index_k_bytes,
            win_ring_bytes,
            carry_bytes,
            dspark_bytes,
        });

        let entry = Arc::new(KvSnapshotEntry {
            state_id: manifest.state_id.clone(),
            parent_id: manifest.parent_id.clone(),
            model: manifest.model.clone(),
            created_at: manifest.created_at,
            last_used: AtomicU64::new(self.next_touch()),
            blob: Arc::clone(&blob),
            saved_path: Some(snap_dir),
            blake3: Some(manifest.blake3.clone()),
        });
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        map.insert(manifest.state_id.clone(), entry);
        self.evict_lru_locked(&mut map, &manifest.state_id);

        Ok((manifest, blob))
    }

    pub fn list_memory(&self) -> Vec<SnapshotMeta> {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<SnapshotMeta> = map.values().map(|e| e.meta()).collect();
        out.sort_by_key(|m| m.created_at);
        out
    }

    pub fn list_disk(&self) -> Vec<SnapshotManifest> {
        let mut out = Vec::new();
        if !Path::new(&self.root_dir).exists() {
            return out;
        }
        if let Ok(rd) = fs::read_dir(&self.root_dir) {
            for ent in rd.flatten() {
                let mp = ent.path().join("manifest.json");
                if let Ok(raw) = fs::read(&mp) {
                    if let Ok(m) = serde_json::from_slice::<SnapshotManifest>(&raw) {
                        out.push(m);
                    }
                }
            }
        }
        out.sort_by_key(|m| m.created_at);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_blob(toks: &[i32], fill_bytes: usize) -> Arc<Ddr4KvBlob> {
        Arc::new(Ddr4KvBlob {
            tokens: toks.to_vec(),
            full_40l: true,
            block_counts: [1, 1, 1, 1],
            comp_kv_bytes: vec![0xAB; fill_bytes],
            index_k_bytes: vec![0xCD; 64],
            win_ring_bytes: vec![0xEF; 32],
            carry_bytes: vec![1; 16],
            dspark_bytes: vec![2; 16],
        })
    }

    #[test]
    fn test_validate_state_id_blocks_traversal() {
        assert!(validate_state_id("st_12345_1").is_ok());
        assert!(validate_state_id("agent-session_09").is_ok());
        assert!(validate_state_id("").is_err());
        assert!(validate_state_id("..").is_err());
        assert!(validate_state_id("../etc/passwd").is_err());
        assert!(validate_state_id("/etc/passwd").is_err());
        assert!(validate_state_id("a/b").is_err());
        assert!(validate_state_id("st..bad").is_err());
    }

    #[test]
    fn test_cow_fork_and_lru_eviction() {
        let tmp = std::env::temp_dir().join(format!("mz_snap_lru_{}", now_unix_ms()));
        let store = KvSnapshotStore::with_limits(tmp.clone(), 3, 1024 * 1024);
        let m1 = store.insert_memory(dummy_blob(&[1, 2, 3], 100), "m".into(), None, Some("s1".into()));
        let m2 = store.fork(&m1.state_id).unwrap();
        assert_eq!(m2.parent_id.as_deref(), Some("s1"));
        // Touch s1 so s2 becomes LRU victim when s3 and s4 are inserted
        let _ = store.get("s1");
        let _ = store.insert_memory(dummy_blob(&[4], 100), "m".into(), None, Some("s3".into()));
        let _ = store.insert_memory(dummy_blob(&[5], 100), "m".into(), None, Some("s4".into()));
        assert_eq!(store.list_memory().len(), 3);
        assert!(store.get(&m2.state_id).is_none());
        assert!(store.get("s1").is_some());
        let _ = fs::remove_dir_all(&tmp);
    }

    fn valid_blob(toks: &[i32]) -> Arc<Ddr4KvBlob> {
        Arc::new(Ddr4KvBlob {
            tokens: toks.to_vec(),
            full_40l: true,
            block_counts: [1, 1, 1, 1],
            comp_kv_bytes: vec![0xAB; 4 * 256 * 288],
            index_k_bytes: vec![0xCD; 4 * 256 * 80],
            win_ring_bytes: vec![0xEF; 40 * 128 * 512 * 2],
            carry_bytes: vec![1; 4 * (2 * 512 * 2 + 2 * 4 * 512 * 2)],
            dspark_bytes: vec![2; 3 * 128 * 512 * 2],
        })
    }

    #[test]
    fn test_nvme_save_load_blake3_and_tamper_detect() {
        let tmp = std::env::temp_dir().join(format!("mz_snap_io_{}", now_unix_ms()));
        let store = KvSnapshotStore::new(tmp.clone());
        store.insert_memory(valid_blob(&[10, 20, 30, 40]), "m".into(), None, Some("snap_ok".into()));
        let mf = store.save_to_nvme("snap_ok").unwrap();
        assert_eq!(mf.num_tokens, 4);
        assert!(store.delete("snap_ok", false).unwrap());
        assert!(store.get("snap_ok").is_none());

        // Path traversal must fail closed
        assert!(store.load_from_nvme("../snap_ok").is_err());
        assert!(store.load_from_nvme("/etc/passwd").is_err());

        // Valid cold reload succeeds and verifies BLAKE3
        let (mf2, blob2) = store.load_from_nvme("snap_ok").unwrap();
        assert_eq!(mf2.blake3, mf.blake3);
        assert_eq!(blob2.tokens, vec![10, 20, 30, 40]);

        // Flip 1 byte in spill file -> BLAKE3 must reject
        let spill = tmp.join("snap_ok").join("kv_pages.spill");
        let mut raw = fs::read(&spill).unwrap();
        raw[4096] ^= 0x01;
        fs::write(&spill, &raw).unwrap();
        assert!(store.load_from_nvme("snap_ok").is_err());

        assert!(store.delete("snap_ok", true).unwrap());
        let _ = fs::remove_dir_all(&tmp);
    }
}
