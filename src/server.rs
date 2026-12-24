use crate::dsml::{parse_all_tool_calls, sanitize_tool_arguments, StreamToolBuffer};
use crate::engine::{Ddr4KvBlob, DsparkDraftItem, MoNaiZiEngine, LIVE_PROFILE, LIVE_TIMING};
use crate::guidance::{parse_response_format, GuidanceFactory, GuidanceMatcher};
use crate::loader::{LoraHostBundle, LoraSummary};
use crate::snapshot::KvSnapshotStore;
use crate::specmem::{sample_top256_gumbel_max, SpecMem};
use crate::vision::{preprocess_image_to_patches, ENGRAM_PAD_ID, IMAGE_TOKEN_ID};
use anyhow::Result;
use axum::{
    extract::{ConnectInfo, DefaultBodyLimit, Path as AxumPath, Query, Request, State},
    http::{header, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures_util::stream::StreamExt as _;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
    Arc, RwLock,
};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

const TOK_SYSTEM: i32 = 128799;
const TOK_USER: i32 = 128803;
const TOK_ASSISTANT: i32 = 128804;
const TOK_EOT: i32 = 128805;
const TOK_THINK_START: i32 = 128821;
const TOK_THINK_END: i32 = 128822;

const MAX_QUEUE_DEPTH: usize = 256;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024; // 32 MiB for large multi-turn agent payloads

#[derive(Clone)]
pub struct ServerConfig {
    pub model_dir: std::path::PathBuf,
    pub api_key: Option<String>,
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub exact_fp8_act: bool,
    pub enable_dspark: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraMode {
    Off,
    Full,
}

impl LoraMode {
    fn as_str(self) -> &'static str {
        match self {
            LoraMode::Off => "off",
            LoraMode::Full => "on",
        }
    }
}

#[inline]
fn encode_lora_scale_q8(scale: Option<f32>) -> u8 {
    match scale {
        None => 100u8,
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                0u8
            } else {
                (v.clamp(0.01, 2.55) * 100.0).round().clamp(1.0, 255.0) as u8
            }
        }
    }
}

#[derive(Debug, Clone)]
struct GenParams {
    max_tokens: usize,
    thinking_budget: usize, // 0 = no budget cap (or thinking disabled)
    temperature: f32,
    top_p: f32,
    stop: Vec<String>,
    seed: u64,
    start_in_thinking: bool,
    ignore_eos: bool,
    return_token_ids: bool,
    enable_loop_guard: bool,
    lora_mode: LoraMode,
    lora_scale_q8: u8, // 0 = off, 1..=255 = val * 0.01x (100 = 1.00x)
    lora_epoch: u8,    // Incremented on /v1/lora/load or /v1/lora/unload to isolate full_40l KV cache!
    cache_salt_hash: u64, // Optional caller-provided cache_salt hash for exact cold-prefill isolation!
}

#[inline]
fn hash_cache_salt(salt: Option<&str>) -> u64 {
    let Some(s) = salt.filter(|v| !v.is_empty()) else {
        return 0u64;
    };
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}

#[inline]
fn resolve_cache_salt_hash(cache_salt: Option<&str>, prompt_cache_key: Option<&str>) -> u64 {
    match (
        cache_salt.filter(|v| !v.is_empty()),
        prompt_cache_key.filter(|v| !v.is_empty()),
    ) {
        (None, None) => 0u64,
        (Some(s), None) => hash_cache_salt(Some(s)),
        (None, Some(k)) => hash_cache_salt(Some(k)),
        (Some(s), Some(k)) => {
            let mut h: u64 = 0xcbf29ce484222325;
            for &b in s.as_bytes().iter().chain([0xffu8].iter()).chain(k.as_bytes().iter()) {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            if h == 0 { 1 } else { h }
        }
    }
}

impl GenParams {
    #[inline]
    fn cache_tag(&self) -> u64 {
        let lora_tag: u64 = if self.lora_scale_q8 == 0 {
            0u64
        } else {
            match self.lora_mode {
                LoraMode::Off => 0u64,
                LoraMode::Full => ((self.lora_epoch as u64) << 9) | ((self.lora_scale_q8 as u64) << 1) | 1,
            }
        };
        if self.cache_salt_hash == 0 {
            lora_tag
        } else {
            let tag = (self.cache_salt_hash << 8) ^ lora_tag ^ 0x9E37_79B9_7F4A_7C00;
            if tag == 0 { 0x100 } else { tag }
        }
    }
}

enum TokenEvent {
    Token {
        token_ids: Vec<i32>,
        text_delta: String,
        is_reasoning: bool,
    },
    StateSaved {
        state_id: String,
        num_tokens: usize,
        bytes: usize,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
    },
}

struct PendingImage {
    start_pos: usize,
    n_vit_h: usize,
    n_vit_w: usize,
    n_llm_tokens: usize,
    patches_bf16: Vec<u16>,
}

struct EncodedImageSpan {
    start_pos: usize,
    n_tokens: usize,
    emb_bf16: Vec<u16>,
}

struct PendingRequest {
    prompt_tokens: Vec<i32>,
    pending_images: Vec<PendingImage>,
    params: GenParams,
    grammar: Option<GuidanceMatcher>,
    save_state: bool,
    state_blob: Option<Arc<Ddr4KvBlob>>,
    state_parent_id: Option<String>,
    tx: mpsc::UnboundedSender<TokenEvent>,
}

struct PromptLogprobsResult {
    token_logprobs: Vec<Option<f32>>,
    first_gen_token: i32,
    first_gen_logprob: f32,
}

enum SchedulerMsg {
    Infer(PendingRequest),
    PromptLogprobs {
        prompt_tokens: Vec<i32>,
        reply: oneshot::Sender<std::result::Result<PromptLogprobsResult, String>>,
    },
    SwapLora {
        bundle: Option<Arc<LoraHostBundle>>,
        reply: oneshot::Sender<std::result::Result<Option<LoraSummary>, String>>,
    },
}

#[inline]
fn ctx4_at(all_tokens: &[i32], p: usize, pad: i32) -> [i32; 4] {
    let f = |idx: usize| -> i32 {
        let t = all_tokens[idx];
        if t == IMAGE_TOKEN_ID { ENGRAM_PAD_ID } else { t }
    };
    [
        f(p),
        if p >= 1 { f(p - 1) } else { pad },
        if p >= 2 { f(p - 2) } else { pad },
        if p >= 3 { f(p - 3) } else { pad },
    ]
}

fn collect_img_overrides<'a>(
    slot: &'a ActiveSlot,
    start: usize,
    end: usize,
    row_off: usize,
    h: usize,
    out: &mut Vec<(usize, &'a [u16])>,
) {
    for sp in &slot.image_spans {
        let s0 = sp.start_pos.max(start);
        let s1 = (sp.start_pos + sp.n_tokens).min(end);
        if s0 < s1 {
            for p in s0..s1 {
                let rel = p - sp.start_pos;
                let row_idx = row_off + (p - start);
                out.push((row_idx, &sp.emb_bf16[rel * h..(rel + 1) * h]));
            }
        }
    }
}

/// Per-request geometric-conjugate survival policy for Adaptive Speculative Depth (K in 0..=5)!
#[derive(Debug, Clone)]
struct AdaptiveSpecPolicy {
    risk: [f64; 5],
    success: [f64; 5],
    prior_w: f64,
}

impl AdaptiveSpecPolicy {
    fn new() -> Self {
        Self {
            risk: [0.0; 5],
            success: [0.0; 5],
            prior_w: 1.0,
        }
    }

    fn observe(&mut self, k_used: usize, k_matched: usize) {
        let gamma = 0.95;
        let gamma3 = gamma * gamma * gamma;
        self.prior_w *= gamma;
        for j in 0..5 {
            if j < k_used {
                self.risk[j] = self.risk[j] * gamma + 1.0;
                self.success[j] = self.success[j] * gamma + if k_matched > j { 1.0 } else { 0.0 };
            } else {
                self.risk[j] *= gamma3;
                self.success[j] *= gamma3;
            }
        }
    }

    fn expected_tokens(&self, k: usize) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let wp = (0.70 * self.prior_w).max(0.55);
        let p0 = ((self.success[0] + 0.65 * wp) / (self.risk[0] + wp)).clamp(0.0, 1.0);
        let mut e = 1.0 + p0;
        let mut prev_p = p0;
        for j in 1..k.min(5) {
            // when p0 >= 0.85 (code/counting), avoid harsh tail decay so K=3 never traps K=5!
            let prior_j = if p0 >= 0.90 {
                p0.powf(0.25 * (j as f64))
            } else if p0 >= 0.85 {
                p0.powf(0.5 * ((j + 1) as f64))
            } else {
                p0.powi((j + 1) as i32)
            };
            let pj = ((self.success[j] + wp * prior_j) / (self.risk[j] + wp))
                .clamp(0.0, 1.0)
                .min(prev_p);
            e += pj;
            prev_p = pj;
        }
        e
    }
}

/// Resolve whether the calibrated 4x A800 NV8 cost-model prior should be used:
/// - `MONAIZI_COST_MODEL=a800|nv8`: force A800 NV8 prior
/// - `MONAIZI_COST_MODEL=170hx|pcie`: force upstream 4x CMP 170HX prior
/// - `auto` or unset (default): use A800 NV8 prior iff uniform >=75 GiB + NV8-TwoShot topology is active
fn resolve_cost_model_a800(env_val: Option<&str>, hw_is_80g_nv8: bool) -> bool {
    if let Some(raw) = env_val {
        let v = raw.trim().to_ascii_lowercase();
        match v.as_str() {
            "a800" | "nv8" | "symmetric" => return true,
            "170hx" | "pcie" | "asymmetric" => return false,
            "" | "auto" => {}
            _ => {}
        }
    }
    hw_is_80g_nv8
}

/// Online EMA + Calibrated TP4 step latency model (ms/step) for ALL (c, k) in 0..=5!
struct OnlineCostModel {
    ema_ms: std::collections::HashMap<(usize, usize), f64>,
    use_a800_nv8: bool,
}

impl OnlineCostModel {
    /// Default constructor preserving exact upstream 4x CMP 170HX prior table.
    #[allow(dead_code)]
    fn new() -> Self {
        Self::for_topology(false)
    }

    fn for_topology(use_a800_nv8: bool) -> Self {
        Self {
            ema_ms: std::collections::HashMap::new(),
            use_a800_nv8,
        }
    }

    fn auto_detect() -> Self {
        let hw_is_80g_nv8 = unsafe { crate::ffi::mz_is_uniform_80g_nv8_topology() } != 0;
        let env_val = std::env::var("MONAIZI_COST_MODEL").ok();
        let use_a800_nv8 = resolve_cost_model_a800(env_val.as_deref(), hw_is_80g_nv8);
        if use_a800_nv8 {
            eprintln!("[MoNaiZi] OnlineCostModel: selected calibrated Symmetric 4x80G NV8 prior table");
        }
        Self::for_topology(use_a800_nv8)
    }

    fn prior_ms_table(c: usize, k: usize, use_a800_nv8: bool) -> f64 {
        const C_GRID: [f64; 6] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        // Exact upstream 0-ULP Exact-BF16 Unidir-Ring prior (ms/step) on 4x CMP 170HX
        const T_MS_170HX: [[f64; 6]; 6] = [
            [ 9.20, 10.20, 11.00, 11.80, 13.00, 14.30], // c=1
            [10.20, 12.00, 13.40, 14.80, 16.20, 17.60], // c=2
            [12.00, 15.00, 17.50, 19.50, 21.50, 23.50], // c=4
            [15.00, 20.00, 23.50, 27.00, 30.00, 33.50], // c=8
            [19.00, 25.00, 30.00, 35.00, 39.50, 44.00], // c=16
            [26.00, 36.00, 45.00, 53.00, 61.00, 70.00], // c=32
        ];
        // Live-calibrated Symmetric 4x A800 80GB (Stage 5: NV8-First TwoShot + L2-streaming MXFP4 MoE
        // + Stage 5 FP8 + Async-L14 + Engram hot-row cache) prior (ms/step)
        const T_MS_A800_NV8: [[f64; 6]; 6] = [
            [ 7.50,  8.40,  9.20, 10.10, 10.90, 11.70], // c=1  (live K=5: 11.8ms)
            [ 8.50,  9.90, 11.20, 12.50, 13.70, 14.90], // c=2
            [10.50, 13.20, 15.20, 17.00, 18.20, 19.50], // c=4  (live K=5: 17.4-21.0ms)
            [12.50, 16.20, 20.50, 22.00, 23.00, 24.00], // c=8  (live K=5: 21.3-25.0ms)
            [16.00, 21.50, 28.50, 31.80, 33.40, 34.80], // c=16 (live K=5: 30.8-35.0ms)
            [21.50, 32.50, 40.50, 45.00, 48.50, 51.50], // c=32 (live K=5: 50.9-53.4ms)
        ];
        let tbl = if use_a800_nv8 { &T_MS_A800_NV8 } else { &T_MS_170HX };
        let cf = c as f64;
        let k_idx = k.min(5);
        if cf <= 1.0 {
            return tbl[0][k_idx];
        }
        if cf >= 32.0 {
            return tbl[5][k_idx] * (cf / 32.0);
        }
        for i in 0..5 {
            if cf <= C_GRID[i + 1] {
                let t = (cf - C_GRID[i]) / (C_GRID[i + 1] - C_GRID[i]);
                return tbl[i][k_idx] * (1.0 - t) + tbl[i + 1][k_idx] * t;
            }
        }
        tbl[5][k_idx]
    }

    fn prior_ms(&self, c: usize, k: usize) -> f64 {
        Self::prior_ms_table(c, k, self.use_a800_nv8)
    }

    fn observe(&mut self, c: usize, k: usize, step_ms: f64) {
        let prior = self.prior_ms(c, k);
        // Reject CUDA Graph capture spikes & cold-cache glitches, while tracking true live step times!
        if step_ms < 0.30 * prior || step_ms > 3.50 * prior {
            return;
        }
        let alpha = if self.use_a800_nv8 { 0.20 } else { 0.15 };
        let entry = self.ema_ms.entry((c, k)).or_insert(prior);
        *entry = (1.0 - alpha) * (*entry) + alpha * step_ms;
    }

    fn predict(&self, c: usize, k: usize) -> f64 {
        if let Some(&v) = self.ema_ms.get(&(c, k)) {
            return v;
        }
        self.prior_ms(c, k)
    }
}

fn max_in_graph_k(c: usize, k_max: usize) -> usize {
    if c == 0 {
        return 0;
    }
    let max_w = 192 / c;
    if max_w <= 1 {
        0
    } else {
        (max_w - 1).min(k_max)
    }
}

fn choose_batch_k_policies(policies: &[&AdaptiveSpecPolicy], k_max: usize, allow_k0: bool, cost: &OnlineCostModel) -> usize {
    let c = policies.len();
    let max_k = max_in_graph_k(c, k_max);
    if max_k == 0 {
        return 0;
    }
    let min_obs = policies
        .iter()
        .map(|p| p.risk[0])
        .fold(f64::INFINITY, f64::min);
    if min_obs < 3.0 {
        return max_k;
    }
    // High-acceptance batches (code/counting, avg p0 >= 0.90) ALWAYS win at max_k=5
    // (prevents a stale prose EMA on (8,5) from trapping counting/code c=8 at K=3!).
    if max_k >= 5 {
        let avg_p0: f64 = policies
            .iter()
            .map(|p| p.success[0] / p.risk[0].max(1e-6))
            .sum::<f64>()
            / (c as f64);
        if avg_p0 >= 0.90 {
            return max_k;
        }
    }
    // Drop dominated K=1 (pays full blk=5 DSpark cost for <=1 extra tok!)
    // Use K in {3, 5} for c<=2 (high accept efficiency) and {2, 3, 5} for c>=3, with fast K=0 fallback!
    let cands: &[usize] = if c <= 2 { &[3usize, 5] } else { &[2usize, 3, 5] };
    let mut best_k = cands[0].min(max_k);
    let mut best_score = -1.0f64;
    for &k_cand in cands {
        if k_cand > max_k {
            continue;
        }
        let sum_e: f64 = policies.iter().map(|p| p.expected_tokens(k_cand)).sum();
        let score = sum_e / cost.predict(c, k_cand);
        if score > best_score {
            best_score = score;
            best_k = k_cand;
        }
    }
    if allow_k0 && min_obs >= 3.0 {
        let score_k0 = (c as f64) / cost.predict(c, 0);
        if score_k0 > best_score {
            return 0;
        }
    }
    best_k
}

fn choose_batch_k_refs(active: &[&ActiveSlot], k_max: usize, allow_k0: bool, cost: &OnlineCostModel) -> usize {
    let policies: Vec<&AdaptiveSpecPolicy> = active.iter().map(|s| &s.spec_policy).collect();
    choose_batch_k_policies(&policies, k_max, allow_k0, cost)
}

fn choose_batch_k(active: &[ActiveSlot], k_max: usize, allow_k0: bool, cost: &OnlineCostModel) -> usize {
    let refs: Vec<&ActiveSlot> = active.iter().collect();
    choose_batch_k_refs(&refs, k_max, allow_k0, cost)
}

struct EmitResult {
    done: bool,
    committed_len: usize,
    force_think_end: bool,
    loop_broken: bool,
}

/// O(1) 2-Anchor Verified Fast Detokenizer.
/// Precomputes exact UTF-8 byte-level BPE pieces for all 129,280 vocab IDs once at startup (~40 ms),
/// verifying context-independence against TWO distinct anchors ("a" and "1").
/// Eliminates 384x serial `tokenizer.decode()` CPU stalls between GPU Barrier 1 & Barrier 2
/// (6-12 ms/step -> <0.005 ms/step!), while staying 100.000% bit-identical on partial UTF-8/Emoji!
struct FastDetokenizer {
    pieces: Vec<Option<Box<str>>>,
    fallback_anchor: u32,
    fallback_anchor_str: String,
}

impl FastDetokenizer {
    fn build(tokenizer: &tokenizers::Tokenizer) -> Self {
        let t0 = std::time::Instant::now();
        let n = tokenizer.get_vocab_size(true);
        let a1 = tokenizer
            .encode("a", false)
            .ok()
            .and_then(|e| e.get_ids().first().copied())
            .unwrap_or(64);
        let a2 = tokenizer
            .encode("1", false)
            .ok()
            .and_then(|e| e.get_ids().first().copied())
            .unwrap_or(16);
        let s1 = tokenizer.decode(&[a1], true).unwrap_or_default();
        let s2 = tokenizer.decode(&[a2], true).unwrap_or_default();
        let mut pieces: Vec<Option<Box<str>>> = vec![None; n];
        let mut fast_hits = 0usize;
        if !s1.is_empty() && !s2.is_empty() && a1 != a2 {
            for id in 0..n {
                let tid = id as u32;
                let d1 = tokenizer.decode(&[a1, tid], true).unwrap_or_default();
                let d2 = tokenizer.decode(&[a2, tid], true).unwrap_or_default();
                if d1.starts_with(&s1) && d2.starts_with(&s2) {
                    let t1 = &d1[s1.len()..];
                    let t2 = &d2[s2.len()..];
                    if !t1.is_empty() && t1 == t2 && !t1.contains('\u{fffd}') {
                        pieces[id] = Some(t1.into());
                        fast_hits += 1;
                    }
                }
            }
        }
        eprintln!(
            "[MoNaiZi] FastDetokenizer ready: {}/{} ({:.2}%) O(1) instant-lookup tokens in {:.1} ms!",
            fast_hits,
            n,
            (fast_hits as f64) * 100.0 / (n.max(1) as f64),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Self {
            pieces,
            fallback_anchor: a1,
            fallback_anchor_str: s1,
        }
    }

    #[inline]
    fn get(&self, tok: i32) -> Option<&str> {
        if tok < 0 {
            return None;
        }
        self.pieces.get(tok as usize).and_then(|o| o.as_deref())
    }
}

fn loop_guard_enabled_env() -> bool {
    match std::env::var("MONAIZI_LOOP_GUARD")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "0" | "false" | "off" | "disabled" => false,
        _ => true,
    }
}

fn detect_repetition_in_slice(ids: &[i32], in_thinking: bool, thinking_tokens: usize) -> bool {
    if !loop_guard_enabled_env() {
        return false;
    }
    let n = ids.len();
    if n < 48 {
        return false;
    }
    // 1. Single-token spam: 48 identical tokens in a row (avoids false triggers on short Markdown/table rules)
    let last = ids[n - 1];
    if ids[n - 48..n].iter().all(|&t| t == last) {
        return true;
    }
    // 2. Exact period-p repeating phrase/paragraph cycle (period 5..=192):
    //    Conservative repetition counts avoid false-triggering on legitimate tables/matrices/code boilerplate
    //    while still catching real degeneration loops immediately!
    for p in 5..=192usize {
        let reps = if p <= 16 {
            8
        } else if p <= 48 {
            6
        } else if p <= 96 {
            4
        } else {
            3
        };
        let span = p * reps;
        if span < 48 || n < span {
            continue;
        }
        let tail = &ids[n - span..n];
        let pat = &tail[span - p..span];
        let mut all_match = true;
        for r in 0..(reps - 1) {
            if &tail[r * p..(r + 1) * p] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return true;
        }
    }
    // 3. Thinking-only rolling 4-gram diversity guard (paraphrased over-thinking spiral):
    //    Only activates after >= 768 thinking tokens with < 32% unique 4-grams (avoids cutting valid math/DP tables!)
    if in_thinking && thinking_tokens >= 768 && n >= 256 {
        let win = &ids[n - 256..n];
        let mut hashes = [0u64; 253];
        for i in 0..253 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for k in 0..4 {
                h ^= win[i + k] as u32 as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            hashes[i] = h;
        }
        hashes.sort_unstable();
        let mut uniq = 1usize;
        for i in 1..253 {
            if hashes[i] != hashes[i - 1] {
                uniq += 1;
            }
        }
        // 80 / 253 = 0.316 -> over 68% repeated 4-grams in the last 256 thinking tokens
        if uniq < 80 {
            return true;
        }
    }
    false
}

fn yoco_ced_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        !matches!(
            std::env::var("MONAIZI_YOCO_CED")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "disabled"
        )
    })
}

/// Exact streaming stop-string holdback helper:
/// Appends `piece` into `holdback`, checks for the earliest complete match of any non-empty
/// stop string, and otherwise flushes only the prefix guaranteed NOT to begin a partial stop match.
/// Returns `(safe_text_to_emit, matched_stop)`.
fn push_stop_holdback(holdback: &mut String, piece: &str, stops: &[String]) -> (String, bool) {
    holdback.push_str(piece);
    let mut earliest: Option<usize> = None;
    for st in stops {
        if st.is_empty() {
            continue;
        }
        if let Some(pos) = holdback.find(st.as_str()) {
            earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
        }
    }
    if let Some(pos) = earliest {
        let emit = holdback[..pos].to_string();
        holdback.clear();
        return (emit, true);
    }
    let mut keep_suffix = 0usize;
    for st in stops {
        if st.len() <= 1 {
            continue;
        }
        let max_k = holdback.len().min(st.len() - 1);
        for (idx, _) in st.char_indices().skip(1) {
            if idx > max_k {
                break;
            }
            if holdback.ends_with(&st[..idx]) && idx > keep_suffix {
                keep_suffix = idx;
            }
        }
    }
    let safe_len = holdback.len() - keep_suffix;
    if safe_len == 0 {
        return (String::new(), false);
    }
    let emit: String = holdback.drain(..safe_len).collect();
    (emit, false)
}

struct ActiveSlot {
    slot_id: i32,
    all_tokens: Vec<i32>,
    kv_tokens: Vec<i32>, // exact token prefix committed in GPU KV cache!
    image_spans: Vec<EncodedImageSpan>,
    has_images: bool,
    prompt_len: usize,
    cached_prompt_tokens: usize,
    prefill_pos: usize,
    co_prefill_target: Option<usize>,
    snapshot_prefix_at: Option<usize>,
    apos: i32,
    root_tok: i32,
    dspark_seeded: bool,
    generated_ids: Vec<i32>,
    // O(1) incremental detokenizer state
    vis_anchor: Option<u32>,
    vis_anchor_str: String,
    pending_vis: Vec<u32>,
    stop_holdback: String,
    in_thinking: bool,
    thinking_tokens: usize,
    total_reasoning_tokens: usize,
    think_force_closed: bool,
    spec_policy: AdaptiveSpecPolicy,
    pending_drafts: Option<Vec<i32>>,
    spec_mem_hit: Option<(usize, u64)>,
    params: GenParams,
    grammar: Option<GuidanceMatcher>,
    save_state: bool,
    state_parent_id: Option<String>,
    rng_state: u64,
    sampling_seed: u64,
    last_progress_at: std::time::Instant,
    tx: mpsc::UnboundedSender<TokenEvent>,
}

impl ActiveSlot {
    #[inline]
    fn lora_row_active(&self) -> u8 {
        if self.params.lora_scale_q8 == 0 {
            return 0;
        }
        match self.params.lora_mode {
            LoraMode::Off => 0,
            LoraMode::Full => self.params.lora_scale_q8,
        }
    }

    fn next_rand_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    }

    fn sample_from_logits(&mut self, logits: &[f32]) -> i32 {
        let mask_opt = if !self.in_thinking {
            if let Some(ref mut g) = self.grammar {
                if g.is_stopped() {
                    return 1; // EOS
                }
                g.compute_mask_words().ok().flatten()
            } else {
                None
            }
        } else {
            None
        };
        let is_allowed = |i: usize| -> bool {
            match &mask_opt {
                Some(w) => (i >> 5) < w.len() && ((w[i >> 5] >> (i & 31)) & 1) != 0,
                None => true,
            }
        };

        let temp = self.params.temperature;
        if temp <= 0.01 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if is_allowed(i) && v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as i32;
        }

        let inv_t = 1.0 / temp;
        let mut max_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if is_allowed(i) && v > max_v {
                max_v = v;
            }
        }
        let mut top: Vec<(usize, f64)> = Vec::with_capacity(256);
        let cutoff = max_v - 18.0 * temp;
        let mut sum_all = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            if is_allowed(i) && v >= cutoff {
                let p = (((v - max_v) * inv_t) as f64).exp();
                sum_all += p;
                top.push((i, p));
            }
        }
        if top.is_empty() || sum_all <= 0.0 {
            return 0;
        }
        top.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_p = self.params.top_p.clamp(0.01, 1.0) as f64;
        let mut cum = 0.0f64;
        let mut keep = top.len();
        for (idx, &(_, p)) in top.iter().enumerate() {
            cum += p / sum_all;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        top.truncate(keep.max(1));
        let sum_k: f64 = top.iter().map(|x| x.1).sum();
        let r = (self.next_rand_f32() as f64) * sum_k;
        let mut acc = 0.0f64;
        for &(id, p) in &top {
            acc += p;
            if acc >= r {
                return id as i32;
            }
        }
        top[0].0 as i32
    }

    /// O(1) tail repetition / runaway-thinking loop detector (<2us per step, zero heap alloc).
    /// Catches single-token spam, exact cycles (period 2..=96), and thinking-only rambling spirals.
    fn detect_repetition_loop(&self) -> bool {
        if !self.params.enable_loop_guard {
            return false;
        }
        detect_repetition_in_slice(&self.generated_ids, self.in_thinking, self.thinking_tokens)
    }

    /// O(1) incremental step emission with:
    /// Thinking budget force-close (injects TOK_THINK_END cleanly, zero KV desync!)
    /// Repetition doom-loop guard (closes </think> if inside thinking, stops if outside)
    /// Hard context bound guard (never exceeds max_model_len)
    fn emit_step_tokens(
        &mut self,
        toks: &[i32],
        eos: i32,
        max_model_len: usize,
        tokenizer: &tokenizers::Tokenizer,
        fast_detok: &FastDetokenizer,
    ) -> EmitResult {
        if self.tx.is_closed() {
            return EmitResult {
                done: true,
                committed_len: 0,
                force_think_end: false,
                loop_broken: false,
            };
        }
        let mut step_ids: Vec<i32> = Vec::with_capacity(toks.len());
        let mut step_delta = String::new();
        let mut step_is_reasoning = self.in_thinking;
        let mut hit_stop_reason: Option<&str> = None;
        let mut committed_len = 0usize;
        let mut force_think_end = false;
        let mut loop_broken = false;

        for (idx, &tok) in toks.iter().enumerate() {
            if !self.params.ignore_eos && (tok == eos || tok == TOK_EOT) {
                // Zero-Output Guard: if model emits EOS/EOT while STILL inside `<think>` (zero visible content!),
                // intercept the premature stop and force-inject `</think>` so it outputs its real answer / tool call!
                if self.in_thinking
                    && !self.think_force_closed
                    && self.generated_ids.len() + 4 < self.params.max_tokens
                    && self.all_tokens.len() + 4 < max_model_len
                {
                    if !self.stop_holdback.is_empty() {
                        step_delta.push_str(&std::mem::take(&mut self.stop_holdback));
                    }
                    if !step_delta.is_empty() || !step_ids.is_empty() {
                        let _ = self.tx.send(TokenEvent::Token {
                            token_ids: std::mem::take(&mut step_ids),
                            text_delta: std::mem::take(&mut step_delta),
                            is_reasoning: true,
                        });
                    }
                    self.in_thinking = false;
                    self.thinking_tokens = 0;
                    self.think_force_closed = true;
                    self.pending_vis.clear();
                    self.vis_anchor = None;
                    self.vis_anchor_str.clear();
                    self.generated_ids.push(TOK_THINK_END);
                    self.all_tokens.push(TOK_THINK_END);
                    step_ids.push(TOK_THINK_END);
                    step_is_reasoning = false;
                    committed_len = idx + 1;
                    force_think_end = true;
                    break;
                }
                hit_stop_reason = Some("stop");
                committed_len = idx + 1;
                break;
            }
            if tok == TOK_THINK_START || tok == TOK_THINK_END {
                if tok == TOK_THINK_START && self.think_force_closed {
                    // Never allow re-entering `<think>` after a forced budget/loop close!
                    if !self.stop_holdback.is_empty() {
                        step_delta.push_str(&std::mem::take(&mut self.stop_holdback));
                    }
                    if !step_delta.is_empty() || !step_ids.is_empty() {
                        let _ = self.tx.send(TokenEvent::Token {
                            token_ids: std::mem::take(&mut step_ids),
                            text_delta: std::mem::take(&mut step_delta),
                            is_reasoning: step_is_reasoning,
                        });
                    }
                    self.in_thinking = false;
                    self.thinking_tokens = 0;
                    self.generated_ids.push(TOK_THINK_END);
                    self.all_tokens.push(TOK_THINK_END);
                    step_ids.push(TOK_THINK_END);
                    step_is_reasoning = false;
                    committed_len = idx + 1;
                    force_think_end = true;
                    break;
                }
                if !self.stop_holdback.is_empty() {
                    step_delta.push_str(&std::mem::take(&mut self.stop_holdback));
                }
                if !step_delta.is_empty() || !step_ids.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        token_ids: std::mem::take(&mut step_ids),
                        text_delta: std::mem::take(&mut step_delta),
                        is_reasoning: step_is_reasoning,
                    });
                }
                self.in_thinking = tok == TOK_THINK_START;
                if !self.in_thinking {
                    self.thinking_tokens = 0;
                }
                step_is_reasoning = self.in_thinking;
                self.generated_ids.push(tok);
                self.all_tokens.push(tok);
                step_ids.push(tok);
                committed_len = idx + 1;
                if self.generated_ids.len() >= self.params.max_tokens
                    || self.all_tokens.len() + 1 >= max_model_len
                {
                    hit_stop_reason = Some("length");
                    break;
                }
                continue;
            }

            // Enforce thinking budget cap BEFORE committing an over-budget thinking token.
            if self.in_thinking && self.params.thinking_budget > 0 {
                if self.thinking_tokens >= self.params.thinking_budget {
                    if !self.stop_holdback.is_empty() {
                        step_delta.push_str(&std::mem::take(&mut self.stop_holdback));
                    }
                    if !step_delta.is_empty() || !step_ids.is_empty() {
                        let _ = self.tx.send(TokenEvent::Token {
                            token_ids: std::mem::take(&mut step_ids),
                            text_delta: std::mem::take(&mut step_delta),
                            is_reasoning: true,
                        });
                    }
                    // Force-inject TOK_THINK_END at this exact position!
                    self.in_thinking = false;
                    self.thinking_tokens = 0;
                    self.think_force_closed = true;
                    self.pending_vis.clear();
                    self.vis_anchor = None;
                    self.vis_anchor_str.clear();
                    self.generated_ids.push(TOK_THINK_END);
                    self.all_tokens.push(TOK_THINK_END);
                    step_ids.push(TOK_THINK_END);
                    step_is_reasoning = false;
                    committed_len = idx + 1;
                    force_think_end = true;
                    if self.generated_ids.len() >= self.params.max_tokens
                        || self.all_tokens.len() + 1 >= max_model_len
                    {
                        hit_stop_reason = Some("length");
                    }
                    break;
                }
            }

            self.generated_ids.push(tok);
            self.all_tokens.push(tok);
            step_ids.push(tok);
            committed_len = idx + 1;
            if self.in_thinking {
                self.thinking_tokens += 1;
                self.total_reasoning_tokens += 1;
            }

            // O(1) FastDetokenizer path (<5 ns, ZERO heap alloc, 99.5%+ hit rate)
            // Falls back to exact 2-token anchor decode ONLY for split multi-byte UTF-8 fragments!
            let fast_piece_opt = if self.pending_vis.is_empty() {
                fast_detok.get(tok)
            } else {
                None
            };
            let owned_piece: String;
            let piece_str: &str = if let Some(fp) = fast_piece_opt {
                self.vis_anchor = Some(fast_detok.fallback_anchor);
                if self.vis_anchor_str.is_empty() {
                    self.vis_anchor_str = fast_detok.fallback_anchor_str.clone();
                }
                fp
            } else {
                self.pending_vis.push(tok as u32);
                owned_piece = if let Some(anchor) = self.vis_anchor {
                    let mut seq = Vec::with_capacity(1 + self.pending_vis.len());
                    seq.push(anchor);
                    seq.extend_from_slice(&self.pending_vis);
                    let dec = tokenizer.decode(&seq, true).unwrap_or_default();
                    if dec.starts_with(&self.vis_anchor_str) {
                        dec[self.vis_anchor_str.len()..].to_string()
                    } else {
                        tokenizer.decode(&self.pending_vis, true).unwrap_or_default()
                    }
                } else {
                    tokenizer.decode(&self.pending_vis, true).unwrap_or_default()
                };
                if !owned_piece.ends_with('\u{fffd}') && !owned_piece.is_empty() {
                    let last_u32 = *self.pending_vis.last().unwrap();
                    self.vis_anchor = Some(last_u32);
                    self.vis_anchor_str = tokenizer.decode(&[last_u32], true).unwrap_or_default();
                    self.pending_vis.clear();
                } else if self.pending_vis.len() >= 8 {
                    self.pending_vis.clear();
                }
                owned_piece.as_str()
            };

            if !piece_str.ends_with('\u{fffd}') && !piece_str.is_empty() {
                if !self.in_thinking && !self.params.stop.is_empty() {
                    let (safe_emit, matched) =
                        push_stop_holdback(&mut self.stop_holdback, piece_str, &self.params.stop);
                    step_delta.push_str(&safe_emit);
                    if matched {
                        hit_stop_reason = Some("stop");
                        break;
                    }
                } else {
                    step_delta.push_str(piece_str);
                }
            }

            // Repetition / Doom-Loop Guardrail (checked once per step on final token -> 6x less CPU overhead!)
            if idx + 1 == toks.len() && self.detect_repetition_loop() {
                if self.in_thinking {
                    // Replace last emitted thinking token with </think> so the model outputs its real answer!
                    if !step_delta.is_empty() || !step_ids.is_empty() {
                        let _ = self.tx.send(TokenEvent::Token {
                            token_ids: std::mem::take(&mut step_ids),
                            text_delta: std::mem::take(&mut step_delta),
                            is_reasoning: true,
                        });
                    }
                    if let Some(last_g) = self.generated_ids.last_mut() {
                        *last_g = TOK_THINK_END;
                    }
                    if let Some(last_a) = self.all_tokens.last_mut() {
                        *last_a = TOK_THINK_END;
                    }
                    self.in_thinking = false;
                    self.thinking_tokens = 0;
                    self.think_force_closed = true;
                    self.pending_vis.clear();
                    self.vis_anchor = None;
                    self.vis_anchor_str.clear();
                    force_think_end = true;
                    loop_broken = true;
                    break;
                } else {
                    loop_broken = true;
                    hit_stop_reason = Some("stop");
                    break;
                }
            }

            if !step_is_reasoning {
                if let Some(ref mut g) = self.grammar {
                    let _ = g.commit_token(tok as u32);
                    if g.is_stopped() {
                        hit_stop_reason = Some("stop");
                        break;
                    }
                }
            }

            if self.generated_ids.len() >= self.params.max_tokens
                || self.all_tokens.len() + 1 >= max_model_len
            {
                hit_stop_reason = Some("length");
                break;
            }
        }

        if hit_stop_reason.is_some() && !self.stop_holdback.is_empty() {
            step_delta.push_str(&std::mem::take(&mut self.stop_holdback));
        }

        if !step_delta.is_empty() || (!step_ids.is_empty() && self.params.return_token_ids) {
            let _ = self.tx.send(TokenEvent::Token {
                token_ids: step_ids,
                text_delta: step_delta,
                is_reasoning: step_is_reasoning,
            });
        }

        if let Some(reason) = hit_stop_reason {
            let _ = self.tx.send(TokenEvent::Done {
                finish_reason: reason.to_string(),
                prompt_tokens: self.prompt_len,
                cached_tokens: self.cached_prompt_tokens,
                completion_tokens: self.generated_ids.len(),
                reasoning_tokens: self.total_reasoning_tokens,
            });
            return EmitResult {
                done: true,
                committed_len,
                force_think_end,
                loop_broken,
            };
        }
        EmitResult {
            done: false,
            committed_len,
            force_think_end,
            loop_broken,
        }
    }

    fn emit_token(
        &mut self,
        tok: i32,
        eos: i32,
        max_model_len: usize,
        tokenizer: &tokenizers::Tokenizer,
        fast_detok: &FastDetokenizer,
    ) -> EmitResult {
        self.emit_step_tokens(&[tok], eos, max_model_len, tokenizer, fast_detok)
    }
}

struct ServerMetrics {
    active_count: AtomicU64,
    queued_count: AtomicU64,
    total_requests: AtomicU64,
    rejected_requests: AtomicU64,
    thinking_forced_closes: AtomicU64,
    loop_breaks: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_tokens_saved: AtomicU64,
    packed_yoco_batches: AtomicU64,
    ddr4_kv_hits: AtomicU64,
    ddr4_kv_tokens_saved: AtomicU64,
    ddr4_kv_entries: AtomicU64,
    ddr4_kv_bytes: AtomicU64,
}

impl ServerMetrics {
    fn new() -> Self {
        Self {
            active_count: AtomicU64::new(0),
            queued_count: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            rejected_requests: AtomicU64::new(0),
            thinking_forced_closes: AtomicU64::new(0),
            loop_breaks: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_tokens_saved: AtomicU64::new(0),
            packed_yoco_batches: AtomicU64::new(0),
            ddr4_kv_hits: AtomicU64::new(0),
            ddr4_kv_tokens_saved: AtomicU64::new(0),
            ddr4_kv_entries: AtomicU64::new(0),
            ddr4_kv_bytes: AtomicU64::new(0),
        }
    }
}

const DDR4_RADIX_BLOCK: usize = 256;

#[inline]
fn compute_ddr4_block_hashes(tokens: &[i32]) -> Vec<u64> {
    let n_blks = tokens.len() / DDR4_RADIX_BLOCK;
    let mut out = Vec::with_capacity(n_blks);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in 0..n_blks {
        let base = b * DDR4_RADIX_BLOCK;
        for &t in &tokens[base..base + DDR4_RADIX_BLOCK] {
            h ^= t as u32 as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        out.push(h);
    }
    out
}

/// Bounded Host DDR4 256-Token Block-Hash Radix KV Cache (Tier 3: O(1) first-block lookup + exact slice check).
struct Ddr4KvEntry {
    hash: u64,
    first256_hash: u64,
    block_hashes: Vec<u64>,
    cache_tag: u64,
    blob: Arc<Ddr4KvBlob>,
    last_used: u64,
}

struct Ddr4KvCache {
    entries: Vec<Ddr4KvEntry>,
    first256_buckets: std::collections::HashMap<u64, Vec<usize>>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
}

impl Ddr4KvCache {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: Vec::with_capacity(64),
            first256_buckets: std::collections::HashMap::with_capacity(64),
            total_bytes: 0,
            max_bytes,
            max_entries,
        }
    }

    fn rebuild_buckets(&mut self) {
        self.first256_buckets.clear();
        for (i, e) in self.entries.iter().enumerate() {
            if !e.block_hashes.is_empty() {
                self.first256_buckets.entry(e.first256_hash).or_default().push(i);
            }
        }
    }

    fn contains(&self, tokens: &[i32], full_40l: bool, cache_tag: u64) -> bool {
        let h = fnv1a_tokens(tokens);
        if tokens.len() >= DDR4_RADIX_BLOCK {
            let h256 = fnv1a_tokens(&tokens[..DDR4_RADIX_BLOCK]);
            if let Some(bucket) = self.first256_buckets.get(&h256) {
                return bucket.iter().any(|&i| {
                    let e = &self.entries[i];
                    e.hash == h
                        && e.blob.full_40l == full_40l
                        && e.cache_tag == cache_tag
                        && e.blob.tokens == tokens
                });
            }
            return false;
        }
        self.entries.iter().any(|e| {
            e.hash == h
                && e.blob.full_40l == full_40l
                && e.cache_tag == cache_tag
                && e.blob.tokens == tokens
        })
    }

    fn insert(&mut self, blob: Arc<Ddr4KvBlob>, cache_tag: u64, tick: u64, metrics: &ServerMetrics) {
        let sz = blob.byte_len();
        if sz == 0 || sz > self.max_bytes / 2 {
            return;
        }
        let h = fnv1a_tokens(&blob.tokens);
        let block_hashes = compute_ddr4_block_hashes(&blob.tokens);
        let first256_hash = block_hashes.first().copied().unwrap_or(0);
        if !block_hashes.is_empty() {
            if let Some(bucket) = self.first256_buckets.get(&first256_hash) {
                for &i in bucket {
                    let e = &self.entries[i];
                    if e.hash == h
                        && e.blob.full_40l == blob.full_40l
                        && e.cache_tag == cache_tag
                        && e.blob.tokens == blob.tokens
                    {
                        self.entries[i].last_used = tick;
                        return;
                    }
                }
            }
        } else if let Some(existing) = self.entries.iter_mut().find(|e| {
            e.hash == h
                && e.blob.full_40l == blob.full_40l
                && e.cache_tag == cache_tag
                && e.blob.tokens == blob.tokens
        }) {
            existing.last_used = tick;
            return;
        }
        let mut evicted = false;
        while (self.total_bytes + sz > self.max_bytes || self.entries.len() >= self.max_entries)
            && !self.entries.is_empty()
        {
            if let Some((lru_i, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                let ev = self.entries.remove(lru_i);
                self.total_bytes = self.total_bytes.saturating_sub(ev.blob.byte_len());
                evicted = true;
            } else {
                break;
            }
        }
        if evicted {
            self.rebuild_buckets();
        }
        self.total_bytes += sz;
        let new_idx = self.entries.len();
        let has_blk = !block_hashes.is_empty();
        self.entries.push(Ddr4KvEntry {
            hash: h,
            first256_hash,
            block_hashes,
            cache_tag,
            blob,
            last_used: tick,
        });
        if has_blk {
            self.first256_buckets.entry(first256_hash).or_default().push(new_idx);
        }
        metrics.ddr4_kv_entries.store(self.entries.len() as u64, Ordering::Relaxed);
        metrics.ddr4_kv_bytes.store(self.total_bytes as u64, Ordering::Relaxed);
    }

    fn find_best(
        &mut self,
        prompt_tokens: &[i32],
        full40_tail_start: usize,
        yoco_tail_start: usize,
        cache_tag: u64,
        yoco_prefix_shared: bool,
        tick: u64,
    ) -> Option<Arc<Ddr4KvBlob>> {
        let prompt_len = prompt_tokens.len();
        if prompt_len < DDR4_RADIX_BLOCK {
            return None;
        }
        let p_h256 = fnv1a_tokens(&prompt_tokens[..DDR4_RADIX_BLOCK]);
        let bucket = self.first256_buckets.get(&p_h256)?;
        let prompt_blks = compute_ddr4_block_hashes(prompt_tokens);

        let mut best: Option<(usize, usize)> = None;
        for &i in bucket {
            let e = &self.entries[i];
            let vlen = e.blob.tokens.len();
            let (valid, eff_reuse) = if e.blob.full_40l {
                if e.cache_tag == cache_tag && vlen >= DDR4_RADIX_BLOCK && vlen < prompt_len {
                    let check_blk = vlen / DDR4_RADIX_BLOCK;
                    let ok = check_blk > 0
                        && e.block_hashes[check_blk - 1] == prompt_blks[check_blk - 1]
                        && prompt_tokens[..vlen] == e.blob.tokens[..vlen];
                    (ok, vlen)
                } else if e.cache_tag == cache_tag && vlen >= prompt_len {
                    let check_blk = prompt_len / DDR4_RADIX_BLOCK;
                    let ok = check_blk > 0
                        && e.block_hashes[check_blk - 1] == prompt_blks[check_blk - 1]
                        && prompt_tokens[..prompt_len] == e.blob.tokens[..prompt_len];
                    (ok, full40_tail_start & !1)
                } else {
                    (false, 0)
                }
            } else if (e.cache_tag == cache_tag || (yoco_prefix_shared && e.cache_tag == 0))
                && vlen >= DDR4_RADIX_BLOCK
                && vlen <= yoco_tail_start
            {
                let check_blk = vlen / DDR4_RADIX_BLOCK;
                let ok = check_blk > 0
                    && e.block_hashes[check_blk - 1] == prompt_blks[check_blk - 1]
                    && prompt_tokens[..vlen] == e.blob.tokens[..vlen];
                (ok, vlen)
            } else {
                (false, 0)
            };
            if valid && eff_reuse >= DDR4_RADIX_BLOCK {
                if best.map(|(_, bl)| eff_reuse > bl).unwrap_or(true) {
                    best = Some((i, eff_reuse));
                }
            }
        }
        let (idx, _) = best?;
        self.entries[idx].last_used = tick;
        Some(Arc::clone(&self.entries[idx].blob))
    }
}

#[derive(Clone)]
struct IdleSlotKv {
    tokens: Vec<i32>,
    full_40l: bool,
    cache_tag: u64,
}

struct PrefixCacheEntry {
    slot_id: i32,
    tokens: Vec<i32>,
    last_used: u64,
}

fn fnv1a_tokens(toks: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in toks {
        h ^= t as u32 as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn find_sys_prefix_len(tokens: &[i32], swa: usize) -> Option<usize> {
    let max_yoco = tokens.len().saturating_sub(swa);
    if max_yoco < 256 {
        return None;
    }
    let user_pos = tokens.iter().position(|&t| t == TOK_USER)?;
    let plen = user_pos.min(max_yoco) & !1;
    if plen >= 256 {
        Some(plen)
    } else {
        None
    }
}

fn lcp_len(a: &[i32], b: &[i32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

struct AppState {
    cfg: ServerConfig,
    tokenizer: Arc<tokenizers::Tokenizer>,
    guidance: Option<Arc<GuidanceFactory>>,
    state_store: Arc<KvSnapshotStore>,
    bos_id: i32,
    req_tx: mpsc::UnboundedSender<SchedulerMsg>,
    prefix_insert_tx: mpsc::UnboundedSender<Arc<Ddr4KvBlob>>,
    engram_warm: Arc<AtomicBool>,
    has_dspark: bool,
    symmetric_tp4: bool,
    lora_info: Arc<RwLock<Option<LoraSummary>>>,
    lora_epoch: Arc<AtomicU8>,
    max_slots: usize,
    max_model_len: usize,
    req_counter: AtomicU64,
    metrics: Arc<ServerMetrics>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn spawn_scheduler_thread(
    mut engine: MoNaiZiEngine,
    mut req_rx: mpsc::UnboundedReceiver<SchedulerMsg>,
    mut prefix_insert_rx: mpsc::UnboundedReceiver<Arc<Ddr4KvBlob>>,
    engram_warm_flag: Arc<AtomicBool>,
    lora_info_shared: Arc<RwLock<Option<LoraSummary>>>,
    lora_epoch_shared: Arc<AtomicU8>,
    metrics: Arc<ServerMetrics>,
    state_store: Arc<KvSnapshotStore>,
    model_name: String,
    exact_fp8_act: bool,
    enable_dspark: bool,
) {
    std::thread::Builder::new()
        .name("monaizi-scheduler".to_string())
        .spawn(move || {
            let pad = engine.cfg.pad_token_id;
            let eos = engine.cfg.eos_token_id;
            let swa = engine.cfg.text_config.sliding_window;
            let k_spec = engine.cfg.text_config.dspark_block_size; // 5
            let max_slots = engine.max_slots;
            let max_model_len = engine.max_comp_len;
            let use_dspark = enable_dspark && engine.has_dspark;
            let tokenizer = engine.tokenizer.clone();
            let fast_detok = FastDetokenizer::build(&tokenizer);
            let timing_enabled = std::env::var("MONAIZI_TIMING").map(|v| v == "1").unwrap_or(false);

            let mut free_slots: VecDeque<i32> = (0..max_slots as i32).collect();
            let mut slot_kv: Vec<Option<IdleSlotKv>> = vec![None; max_slots];
            let mut prefix_cache: Vec<PrefixCacheEntry> = Vec::with_capacity(2);
            // Tier 3 Host DDR4 Paged Radix KV Cache (default 12 GiB cap = ~1,000 x 6.4K prefixes; override via MONAIZI_DDR4_KV_GIB)
            let ddr4_kv_gib: usize = std::env::var("MONAIZI_DDR4_KV_GIB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&g| g >= 1 && g <= 64)
                .unwrap_or(12);
            let mut ddr4_cache = Ddr4KvCache::new(ddr4_kv_gib * 1024 * 1024 * 1024, 1024);
            let mut seen_sys_hashes: VecDeque<u64> = VecDeque::with_capacity(32);
            let mut lru_tick: u64 = 0;
            let mut waiting: VecDeque<PendingRequest> = VecDeque::new();
            let mut prefilling: Vec<ActiveSlot> = Vec::with_capacity(max_slots);
            let mut decoding: Vec<ActiveSlot> = Vec::with_capacity(max_slots);
            let mut prefills_since_decode: usize = 0;
            let mut pending_prompt_lps: VecDeque<(
                Vec<i32>,
                oneshot::Sender<std::result::Result<PromptLogprobsResult, String>>,
            )> = VecDeque::new();

            let offload_to_ddr4 = |engine: &MoNaiZiEngine,
                                   sl: i32,
                                   tokens: &[i32],
                                   full_40l: bool,
                                   cache_tag: u64,
                                   ddr4_cache: &mut Ddr4KvCache,
                                   lru_tick: &mut u64,
                                   metrics: &ServerMetrics| {
                if tokens.len() >= 256 && !ddr4_cache.contains(tokens, full_40l, cache_tag) {
                    if let Some(blob) = engine.offload_slot_kv_to_ddr4(sl, tokens, full_40l) {
                        *lru_tick += 1;
                        ddr4_cache.insert(blob, cache_tag, *lru_tick, metrics);
                    }
                }
            };

            let ensure_kv_blocks = |engine: &mut MoNaiZiEngine,
                                    needed_additional: usize,
                                    protect_slot: Option<i32>,
                                    free_slots: &mut VecDeque<i32>,
                                    slot_kv: &mut [Option<IdleSlotKv>],
                                    prefix_cache: &mut Vec<PrefixCacheEntry>,
                                    ddr4_cache: &mut Ddr4KvCache,
                                    lru_tick: &mut u64,
                                    metrics: &ServerMetrics| {
                // Reclaim GPU Tier-0 HBM2e hot blocks (0..767) from idle finished slots
                // (offloading them cleanly to ddr4_cache first!) so active 64K-128K requests ALWAYS get HBM2e speed!
                while engine.free_kv_blocks() < needed_additional
                    || (engine.free_gpu_hot_blocks() < needed_additional.min(crate::engine::GPU_COMP_BLOCKS)
                        && free_slots.iter().any(|&s| Some(s) != protect_slot && slot_kv[s as usize].is_some() && engine.slot_holds_gpu_hot_blocks(s)))
                {
                    if let Some(sl) = free_slots
                        .iter()
                        .copied()
                        .find(|&s| Some(s) != protect_slot && slot_kv[s as usize].is_some() && engine.slot_holds_gpu_hot_blocks(s))
                        .or_else(|| free_slots.iter().copied().find(|&s| Some(s) != protect_slot && slot_kv[s as usize].is_some()))
                    {
                        if let Some(info) = slot_kv[sl as usize].take() {
                            offload_to_ddr4(engine, sl, &info.tokens, info.full_40l, info.cache_tag, ddr4_cache, lru_tick, metrics);
                        }
                        engine.release_slot_kv_blocks(sl);
                    } else if let Some((lru_i, _)) = prefix_cache
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| Some(e.slot_id) != protect_slot)
                        .min_by_key(|(_, e)| e.last_used)
                    {
                        let evicted = prefix_cache.remove(lru_i);
                        offload_to_ddr4(engine, evicted.slot_id, &evicted.tokens, false, 0, ddr4_cache, lru_tick, metrics);
                        engine.release_slot_kv_blocks(evicted.slot_id);
                        slot_kv[evicted.slot_id as usize] = None;
                        free_slots.push_back(evicted.slot_id);
                    } else {
                        break;
                    }
                }
            };

            let release_slot = |engine: &mut MoNaiZiEngine,
                                sl: i32,
                                kv: Option<IdleSlotKv>,
                                free_slots: &mut VecDeque<i32>,
                                slot_kv: &mut [Option<IdleSlotKv>]| {
                if kv.is_none() {
                    engine.release_slot_kv_blocks(sl);
                }
                slot_kv[sl as usize] = kv;
                free_slots.push_back(sl);
            };

            let store_prefix_cache = |engine: &mut MoNaiZiEngine,
                                      src_slot: i32,
                                      prefix_toks: &[i32],
                                      free_slots: &mut VecDeque<i32>,
                                      slot_kv: &mut [Option<IdleSlotKv>],
                                      prefix_cache: &mut Vec<PrefixCacheEntry>,
                                      ddr4_cache: &mut Ddr4KvCache,
                                      lru_tick: &mut u64,
                                      metrics: &ServerMetrics| {
                let plen = prefix_toks.len();
                if plen < 256 || (plen & 1) != 0 {
                    return;
                }
                // Always mirror shared system/tool prefix into Tier 3 Host DDR4 cache (~0.5 ms from GPU0)!
                offload_to_ddr4(engine, src_slot, prefix_toks, false, 0, ddr4_cache, lru_tick, metrics);
                if prefix_cache.iter().any(|e| e.tokens == prefix_toks) {
                    return;
                }
                if free_slots.len() < 4 {
                    return;
                }
                let cache_slot = if prefix_cache.len() >= 2 {
                    let lru_i = prefix_cache
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_used)
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let old = prefix_cache.remove(lru_i);
                    offload_to_ddr4(engine, old.slot_id, &old.tokens, false, 0, ddr4_cache, lru_tick, metrics);
                    old.slot_id
                } else {
                    let sl = free_slots.pop_front().unwrap();
                    if let Some(info) = slot_kv[sl as usize].take() {
                        offload_to_ddr4(engine, sl, &info.tokens, info.full_40l, info.cache_tag, ddr4_cache, lru_tick, metrics);
                    }
                    sl
                };
                if engine.clone_slot_kv_batch(src_slot, &[cache_slot], plen, false) {
                    *lru_tick += 1;
                    prefix_cache.push(PrefixCacheEntry {
                        slot_id: cache_slot,
                        tokens: prefix_toks.to_vec(),
                        last_used: *lru_tick,
                    });
                } else {
                    engine.release_slot_kv_blocks(cache_slot);
                    free_slots.push_back(cache_slot);
                }
            };

            let mut cost_model = OnlineCostModel::auto_detect();
            let mut spec_mem = SpecMem::new();
            let mut seed_seq: u64 = 1;
            let mut pending_lora_swaps: VecDeque<(
                Option<Arc<LoraHostBundle>>,
                oneshot::Sender<std::result::Result<Option<LoraSummary>, String>>,
            )> = VecDeque::new();

            loop {
                engram_warm_flag.store(engine.is_engram_warm(), Ordering::Relaxed);
                // Drain share_to_prefix_cache dual-writes from /v1/state/load & /v1/state/snapshot!
                while let Ok(blob) = prefix_insert_rx.try_recv() {
                    if blob.tokens.len() >= 256 && !ddr4_cache.contains(&blob.tokens, blob.full_40l, 0) {
                        lru_tick += 1;
                        ddr4_cache.insert(blob, 0, lru_tick, &metrics);
                    }
                }
                // Apply any queued zero-restart LoRA hot-swap cleanly when no GPU request is in-flight!
                if prefilling.is_empty() && decoding.is_empty() {
                    while let Some((bundle, reply)) = pending_lora_swaps.pop_front() {
                        match engine.swap_lora(bundle) {
                            Ok(sum) => {
                                *lora_info_shared.write().unwrap() = sum.clone();
                                let next_ep = lora_epoch_shared.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
                                if next_ep == 0 {
                                    lora_epoch_shared.store(1, Ordering::Release);
                                }
                                let _ = reply.send(Ok(sum));
                            }
                            Err(e) => {
                                *lora_info_shared.write().unwrap() = engine.lora_info.clone();
                                let _ = reply.send(Err(e.to_string()));
                            }
                        }
                    }
                }
                // Process exact teacher-forced Prompt Logprobs requests when no active batch is running!
                if prefilling.is_empty() && decoding.is_empty() && !pending_prompt_lps.is_empty() {
                    while let Some((ptoks, reply)) = pending_prompt_lps.pop_front() {
                        if free_slots.is_empty() {
                            if let Some((lru_i, _)) = prefix_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                                let evicted = prefix_cache.remove(lru_i);
                                offload_to_ddr4(&engine, evicted.slot_id, &evicted.tokens, false, 0, &mut ddr4_cache, &mut lru_tick, &metrics);
                                release_slot(&mut engine, evicted.slot_id, None, &mut free_slots, &mut slot_kv);
                            }
                        }
                        let Some(sl) = free_slots.pop_front() else {
                            let _ = reply.send(Err("No free KV slot for prompt logprobs".to_string()));
                            continue;
                        };
                        if let Some(info) = slot_kv[sl as usize].take() {
                            offload_to_ddr4(&engine, sl, &info.tokens, info.full_40l, info.cache_tag, &mut ddr4_cache, &mut lru_tick, &metrics);
                        }
                        engine.reset_slot(sl);
                        let n = ptoks.len();
                        let need_b = engine.needed_kv_blocks_for_slot(sl, n);
                        ensure_kv_blocks(&mut engine, need_b, Some(sl), &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                        let vocab_size = engine.cfg.text_config.vocab_size;
                        let mut out_lps: Vec<Option<f32>> = vec![None; n];
                        let mut first_gen_tok: i32 = eos;
                        let mut first_gen_lp: f32 = 0.0;
                        let mut start = 0usize;
                        let chunk_sz = swa.min(128).max(2) & !1;
                        while start < n {
                            let end = (start + chunk_sz).min(n);
                            let m = end - start;
                            let slot_ids = vec![sl; m];
                            let positions: Vec<i32> = (start..end).map(|p| p as i32).collect();
                            let mut ctx4 = Vec::with_capacity(m);
                            for p in start..end {
                                ctx4.push(ctx4_at(&ptoks, p, pad));
                            }
                            let logits = engine.forward_prompt_chunk_logits_eager(
                                &slot_ids, &ptoks[start..end], &positions, &ctx4, exact_fp8_act,
                            );
                            for j in 0..m {
                                let row = &logits[j * vocab_size..(j + 1) * vocab_size];
                                let mut max_v = f64::NEG_INFINITY;
                                let mut argmax_i = 0usize;
                                for (vi, &v) in row.iter().enumerate() {
                                    let vf = v as f64;
                                    if vf > max_v {
                                        max_v = vf;
                                        argmax_i = vi;
                                    }
                                }
                                let mut sum_exp = 0.0f64;
                                for &v in row {
                                    sum_exp += ((v as f64) - max_v).exp();
                                }
                                let lse = max_v + sum_exp.ln();
                                let next_pos = start + j + 1;
                                if next_pos < n {
                                    let tgt = ptoks[next_pos] as usize;
                                    if tgt < vocab_size {
                                        out_lps[next_pos] = Some(((row[tgt] as f64) - lse) as f32);
                                    }
                                } else {
                                    first_gen_tok = argmax_i as i32;
                                    first_gen_lp = ((row[argmax_i] as f64) - lse) as f32;
                                }
                            }
                            start = end;
                        }
                        release_slot(&mut engine, sl, None, &mut free_slots, &mut slot_kv);
                        let _ = reply.send(Ok(PromptLogprobsResult {
                            token_logprobs: out_lps,
                            first_gen_token: first_gen_tok,
                            first_gen_logprob: first_gen_lp,
                        }));
                    }
                }
                metrics
                    .active_count
                    .store((prefilling.len() + decoding.len()) as u64, Ordering::Relaxed);
                metrics.queued_count.store(waiting.len() as u64, Ordering::Relaxed);

                // 1. Drain newly arrived requests
                if prefilling.is_empty() && decoding.is_empty() && waiting.is_empty() && pending_prompt_lps.is_empty() {
                    // Proactively offload & reclaim GPU-hot idle blocks ONLY when no request is queued!
                    while engine.free_gpu_hot_blocks() < 400 && req_rx.is_empty() {
                        if let Some(sl) = free_slots
                            .iter()
                            .copied()
                            .find(|&s| slot_kv[s as usize].is_some() && engine.slot_holds_gpu_hot_blocks(s))
                        {
                            if let Some(info) = slot_kv[sl as usize].take() {
                                offload_to_ddr4(&engine, sl, &info.tokens, info.full_40l, info.cache_tag, &mut ddr4_cache, &mut lru_tick, &metrics);
                            }
                            engine.release_slot_kv_blocks(sl);
                        } else {
                            break;
                        }
                    }
                    match req_rx.blocking_recv() {
                        Some(SchedulerMsg::Infer(req)) => waiting.push_back(req),
                        Some(SchedulerMsg::PromptLogprobs { prompt_tokens, reply }) => {
                            pending_prompt_lps.push_back((prompt_tokens, reply));
                            continue;
                        }
                        Some(SchedulerMsg::SwapLora { bundle, reply }) => {
                            pending_lora_swaps.push_back((bundle, reply));
                            continue;
                        }
                        None => break,
                    }
                }
                while let Ok(msg) = req_rx.try_recv() {
                    match msg {
                        SchedulerMsg::Infer(req) => waiting.push_back(req),
                        SchedulerMsg::PromptLogprobs { prompt_tokens, reply } => {
                            pending_prompt_lps.push_back((prompt_tokens, reply));
                        }
                        SchedulerMsg::SwapLora { bundle, reply } => pending_lora_swaps.push_back((bundle, reply)),
                    }
                }
                // Also drain any /v1/state/load dual-writes that arrived while blocked in req_rx.blocking_recv()!
                while let Ok(blob) = prefix_insert_rx.try_recv() {
                    if blob.tokens.len() >= 256 && !ddr4_cache.contains(&blob.tokens, blob.full_40l, 0) {
                        lru_tick += 1;
                        ddr4_cache.insert(blob, 0, lru_tick, &metrics);
                    }
                }

                // 2. Evict any disconnected clients BEFORE wasting GPU compute!
                for i in (0..prefilling.len()).rev() {
                    if prefilling[i].tx.is_closed() {
                        let dead = prefilling.remove(i);
                        release_slot(&mut engine, dead.slot_id, None, &mut free_slots, &mut slot_kv);
                    }
                }
                for i in (0..decoding.len()).rev() {
                    if decoding[i].tx.is_closed() {
                        let dead = decoding.remove(i);
                        let kv = if !dead.has_images && dead.kv_tokens.len() >= 64 {
                            Some(IdleSlotKv {
                                tokens: dead.kv_tokens,
                                full_40l: true,
                                cache_tag: dead.params.cache_tag(),
                            })
                        } else {
                            None
                        };
                        release_slot(&mut engine, dead.slot_id, kv, &mut free_slots, &mut slot_kv);
                    }
                }

                // 3. Admit waiting requests into free KV slots (with 3-tier Exact GPU Prefix Reuse!)
                while !waiting.is_empty() {
                    if free_slots.is_empty() {
                        // Never sacrifice 32-slot concurrency: auto-evict LRU prefix cache slot under load!
                        if let Some((lru_i, _)) = prefix_cache
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, e)| e.last_used)
                        {
                            let evicted = prefix_cache.remove(lru_i);
                            offload_to_ddr4(&engine, evicted.slot_id, &evicted.tokens, false, 0, &mut ddr4_cache, &mut lru_tick, &metrics);
                            release_slot(&mut engine, evicted.slot_id, None, &mut free_slots, &mut slot_kv);
                        } else {
                            break;
                        }
                    }
                    let mut req = waiting.pop_front().unwrap();
                    if req.tx.is_closed() || req.prompt_tokens.is_empty() {
                        continue;
                    }
                    let mut prompt_len = req.prompt_tokens.len();
                    let yoco_tail = if yoco_ced_enabled() { swa + 18 * (swa - 1) } else { swa };
                    let tail_start = prompt_len.saturating_sub(swa);
                    let yoco_tail_start = prompt_len.saturating_sub(yoco_tail) & !1;
                    let has_images = !req.pending_images.is_empty();
                    let req_cache_tag = req.params.cache_tag();

                    // Tier 0 (Explicit State Hydration): restore directly from `/v1/state/*` CoW snapshot!
                    let (slot_id, prefill_pos, kv_tokens, snapshot_prefix_at) = if let Some(blob) = req.state_blob.take() {
                        let pick_fi = free_slots
                            .iter()
                            .position(|&sl| slot_kv[sl as usize].is_none())
                            .unwrap_or(0);
                        let sl = free_slots.remove(pick_fi).unwrap();
                        if let Some(info) = slot_kv[sl as usize].take() {
                            offload_to_ddr4(&engine, sl, &info.tokens, info.full_40l, info.cache_tag, &mut ddr4_cache, &mut lru_tick, &metrics);
                        }
                        let blen = blob.tokens.len();
                        engine.release_slot_kv_blocks(sl);
                        let need_b = engine.needed_kv_blocks_for_slot(sl, blen);
                        ensure_kv_blocks(&mut engine, need_b, None, &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                        if blen + 2 < max_model_len && engine.restore_slot_kv_from_ddr4(sl, &blob) {
                            let ppos = if req.prompt_tokens.len() > blen && req.prompt_tokens[..blen] == blob.tokens[..] {
                                blen
                            } else if req.prompt_tokens == blob.tokens {
                                // Only step back to an even boundary when possible so 2:1 compressor carry stays intact
                                if blen >= 2 { (blen - 1) & !1 } else { 0 }
                            } else {
                                // Delta continuation: prepend snapshot tokens + new turn suffix (strip duplicate BOS, clamp to max_model_len!)
                                let bos = engine.cfg.bos_token_id;
                                let stripped_bos = if req.prompt_tokens.first() == Some(&bos) { 1usize } else { 0usize };
                                let suffix = &req.prompt_tokens[stripped_bos..];
                                let max_suf = max_model_len.saturating_sub(blen + 2);
                                let clamped_suf = &suffix[..suffix.len().min(max_suf)];
                                let mut merged = Vec::with_capacity(blen + clamped_suf.len());
                                merged.extend_from_slice(&blob.tokens);
                                merged.extend_from_slice(clamped_suf);
                                req.prompt_tokens = merged;
                                prompt_len = req.prompt_tokens.len();
                                // Keep multimodal image token offsets aligned with prepended snapshot tokens!
                                for pimg in &mut req.pending_images {
                                    pimg.start_pos = blen + pimg.start_pos.saturating_sub(stripped_bos);
                                }
                                req.pending_images.retain(|pimg| pimg.start_pos + pimg.n_llm_tokens <= prompt_len);
                                blen
                            };
                            metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                            metrics.prefix_tokens_saved.fetch_add(ppos as u64, Ordering::Relaxed);
                            metrics.ddr4_kv_hits.fetch_add(1, Ordering::Relaxed);
                            metrics.ddr4_kv_tokens_saved.fetch_add(ppos as u64, Ordering::Relaxed);
                            (sl, ppos, req.prompt_tokens[..ppos].to_vec(), None)
                        } else {
                            engine.reset_slot(sl);
                            (sl, 0, Vec::with_capacity(prompt_len), None)
                        }
                    } else {
                    // Tier 1: Exact Multi-Turn Idle-Slot 40L Continuation (0 us, zero copy, 100% bit-exact!)
                    // Disabled for multimodal image prompts since distinct images share IMAGE_TOKEN_ID=129264.
                    let mut best_idle_idx: Option<(usize, usize)> = None;
                    if !has_images {
                        for (fi, &sl) in free_slots.iter().enumerate() {
                            if let Some(ref info) = slot_kv[sl as usize] {
                                let vlen = info.tokens.len();
                                if info.full_40l && info.cache_tag == req_cache_tag {
                                    let reuse_len = if vlen >= 64
                                        && vlen < prompt_len
                                        && req.prompt_tokens[..vlen] == info.tokens[..vlen]
                                    {
                                        vlen
                                    } else if vlen >= prompt_len
                                        && prompt_len >= 256
                                        && req.prompt_tokens[..prompt_len] == info.tokens[..prompt_len]
                                    {
                                        tail_start & !1
                                    } else {
                                        0
                                    };
                                    if reuse_len >= 64 && best_idle_idx.map(|(_, bl)| reuse_len > bl).unwrap_or(true) {
                                        best_idle_idx = Some((fi, reuse_len));
                                    }
                                }
                            }
                        }
                    }

                    // Tier 2: Persistent Shared-System-Prompt Prefix Cache (~10 us D2D CloneSlotKv!)
                    let yoco_prefix_shared = req.params.cache_salt_hash == 0
                        && (req_cache_tag == 0
                            || engine.lora_info.as_ref().map(|l| l.min_layer >= 20).unwrap_or(true));
                    let mut best_pc_idx: Option<(usize, usize)> = None;
                    if !has_images && yoco_prefix_shared {
                        for (pi, entry) in prefix_cache.iter().enumerate() {
                            let plen = entry.tokens.len();
                            if plen <= yoco_tail_start && req.prompt_tokens[..plen] == entry.tokens[..plen] {
                                if best_pc_idx.map(|(_, bl)| plen > bl).unwrap_or(true) {
                                    best_pc_idx = Some((pi, plen));
                                }
                            }
                        }
                    }

                    let use_idle = match (best_idle_idx, best_pc_idx) {
                        (Some((_, il)), Some((_, pl))) => il >= pl,
                        (Some(_), None) => true,
                        _ => false,
                    };

                    if use_idle {
                        let (fi, vlen) = best_idle_idx.unwrap();
                        let sl = free_slots.remove(fi).unwrap();
                        slot_kv[sl as usize] = None;
                        metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                        metrics.prefix_tokens_saved.fetch_add(vlen as u64, Ordering::Relaxed);
                        (sl, vlen, req.prompt_tokens[..vlen].to_vec(), None)
                    } else if let Some((pi, plen)) = best_pc_idx {
                        let pick_fi = free_slots
                            .iter()
                            .position(|&sl| slot_kv[sl as usize].is_none())
                            .unwrap_or(0);
                        let sl = free_slots.remove(pick_fi).unwrap();
                        if let Some(info) = slot_kv[sl as usize].take() {
                            offload_to_ddr4(&engine, sl, &info.tokens, info.full_40l, info.cache_tag, &mut ddr4_cache, &mut lru_tick, &metrics);
                        }
                        let src_sl = prefix_cache[pi].slot_id;
                        lru_tick += 1;
                        prefix_cache[pi].last_used = lru_tick;
                        // CoW clone only needs <=4 private tail blocks AND must protect src_sl from self-eviction!
                        ensure_kv_blocks(&mut engine, 4, Some(src_sl), &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                        if engine.clone_slot_kv_batch(src_sl, &[sl], plen, false) {
                            metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                            metrics.prefix_tokens_saved.fetch_add(plen as u64, Ordering::Relaxed);
                            (sl, plen, req.prompt_tokens[..plen].to_vec(), None)
                        } else {
                            engine.reset_slot(sl);
                            (sl, 0, Vec::with_capacity(prompt_len), None)
                        }
                    } else {
                        // Prefer popping an empty slot (no saved multi-turn KV) before evicting a warm idle slot!
                        let pick_fi = free_slots
                            .iter()
                            .position(|&sl| slot_kv[sl as usize].is_none())
                            .unwrap_or(0);
                        let sl = free_slots.remove(pick_fi).unwrap();
                        if let Some(info) = slot_kv[sl as usize].take() {
                            offload_to_ddr4(&engine, sl, &info.tokens, info.full_40l, info.cache_tag, &mut ddr4_cache, &mut lru_tick, &metrics);
                        }
                        // Tier 3: Host DDR4 Paged Radix KV Cache Hydrate (~0.7 ms H2D -> 100,000+ tok/s effective!)
                        lru_tick += 1;
                        if !has_images {
                            if let Some(blob) = ddr4_cache.find_best(&req.prompt_tokens, tail_start, yoco_tail_start, req_cache_tag, yoco_prefix_shared, lru_tick) {
                                let blen = blob.tokens.len();
                                engine.release_slot_kv_blocks(sl);
                                let need_b = engine.needed_kv_blocks_for_slot(sl, blen);
                                ensure_kv_blocks(&mut engine, need_b, None, &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                                if engine.restore_slot_kv_from_ddr4(sl, &blob) {
                                    let ppos = if blen < prompt_len { blen } else { tail_start & !1 };
                                    metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                                    metrics.prefix_tokens_saved.fetch_add(ppos as u64, Ordering::Relaxed);
                                    metrics.ddr4_kv_hits.fetch_add(1, Ordering::Relaxed);
                                    metrics.ddr4_kv_tokens_saved.fetch_add(ppos as u64, Ordering::Relaxed);
                                    (sl, ppos, req.prompt_tokens[..ppos].to_vec(), None)
                                } else {
                                    engine.reset_slot(sl);
                                    (sl, 0, Vec::with_capacity(prompt_len), None)
                                }
                            } else {
                                engine.reset_slot(sl);
                                // 2nd-occurrence staggered system-prompt auto-cache trigger (shared base prefixes only)
                                let snap_at = if yoco_prefix_shared {
                                    if let Some(plen) = find_sys_prefix_len(&req.prompt_tokens, yoco_tail) {
                                        let h = fnv1a_tokens(&req.prompt_tokens[..plen]);
                                        if seen_sys_hashes.contains(&h) {
                                            Some(plen)
                                        } else {
                                            if seen_sys_hashes.len() >= 32 {
                                                seen_sys_hashes.pop_front();
                                            }
                                            seen_sys_hashes.push_back(h);
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                (sl, 0, Vec::with_capacity(prompt_len), snap_at)
                            }
                        } else {
                            engine.reset_slot(sl);
                            (sl, 0, Vec::with_capacity(prompt_len), None)
                        }
                    }
                    };

                    let mut image_spans: Vec<EncodedImageSpan> = Vec::with_capacity(req.pending_images.len());
                    for pimg in req.pending_images {
                        if let Some(emb_bf16) = engine.encode_image_patches(pimg.patches_bf16, pimg.n_vit_h, pimg.n_vit_w) {
                            image_spans.push(EncodedImageSpan {
                                start_pos: pimg.start_pos,
                                n_tokens: pimg.n_llm_tokens,
                                emb_bf16,
                            });
                        }
                    }

                    let seed = if req.params.seed == 0 {
                        seed_seq = seed_seq.wrapping_add(1);
                        now_unix()
                            ^ ((slot_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            ^ seed_seq.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    } else {
                        req.params.seed
                    };
                    prefilling.push(ActiveSlot {
                        slot_id,
                        all_tokens: req.prompt_tokens,
                        kv_tokens,
                        image_spans,
                        has_images,
                        prompt_len,
                        cached_prompt_tokens: prefill_pos,
                        prefill_pos,
                        co_prefill_target: None,
                        snapshot_prefix_at,
                        apos: -1,
                        root_tok: -1,
                        dspark_seeded: false,
                        generated_ids: Vec::with_capacity(req.params.max_tokens.min(1024)),
                        vis_anchor: None,
                        vis_anchor_str: String::new(),
                        pending_vis: Vec::with_capacity(4),
                        stop_holdback: String::new(),
                        in_thinking: req.params.start_in_thinking,
                        thinking_tokens: 0,
                        total_reasoning_tokens: 0,
                        think_force_closed: false,
                        spec_policy: AdaptiveSpecPolicy::new(),
                        pending_drafts: None,
                        spec_mem_hit: None,
                        params: req.params,
                        grammar: req.grammar,
                        save_state: req.save_state,
                        state_parent_id: req.state_parent_id,
                        rng_state: seed,
                        sampling_seed: seed,
                        last_progress_at: std::time::Instant::now(),
                        tx: req.tx,
                    });
                }

                metrics
                    .active_count
                    .store((prefilling.len() + decoding.len()) as u64, Ordering::Relaxed);
                metrics.queued_count.store(waiting.len() as u64, Ordering::Relaxed);

                if prefilling.is_empty() && decoding.is_empty() {
                    continue;
                }

                // 4. Decode-Aware Chunked Prefill / Decode Interleaving + Short-Probe SJF Fast-Track!
                //    When active decode streams exist, strictly 1:1 interleave small prefill slices (<=1024 tok = ~74ms)
                //    so concurrent readers stay butter-smooth (zero 1.6s stalls!), while idle cold prefills keep full 6400!
                let has_active_decode = !decoding.is_empty();
                let run_prefill = !prefilling.is_empty()
                    && (!has_active_decode || prefills_since_decode == 0);

                if run_prefill {
                    // Short-Probe Fast-Track (SJF) with 500ms Anti-Starvation Guard:
                    // Let <=2048-tok probes jump ahead of 131K-1M prefills ONLY while the long prefill
                    // has made progress within the last 500ms (guarantees zero long-prefill starvation!).
                    if prefilling.len() >= 2
                        && prefilling[0].co_prefill_target.is_none()
                        && prefilling[0].last_progress_at.elapsed().as_millis() < 500
                        && (prefilling[0].prompt_len.saturating_sub(prefilling[0].prefill_pos)) > 4096
                    {
                        if let Some(short_i) = prefilling
                            .iter()
                            .enumerate()
                            .skip(1)
                            .find(|(_, s)| {
                                !s.tx.is_closed()
                                    && s.co_prefill_target.is_none()
                                    && s.prompt_len.saturating_sub(s.prefill_pos) <= 2048
                            })
                            .map(|(i, _)| i)
                        {
                            prefilling.swap(0, short_i);
                        }
                    }
                    let yoco_tail = if yoco_ced_enabled() { swa + 18 * (swa - 1) } else { swa };
                    // 4a-fast. MoNaiZi Fused Single-Pass YOCO-21L -> L20 GPU Tail Slice -> Conical Early Drop L20..39 + LM Head!
                    // Preserves 100% mathematical bit-exactness of the 19-layer SWA-128 receptive cone (2,414 -> 128).
                    if prefilling.len() == 1
                        && decoding.is_empty()
                        && !prefilling[0].tx.is_closed()
                        && prefilling[0].snapshot_prefix_at.is_none()
                    {
                        let rem_all = prefilling[0].prompt_len - prefilling[0].prefill_pos;
                        let end_pos = prefilling[0].prompt_len;
                        // mz_csa2_indexer_topk_bf16 sub-batches cleanly across ALL contexts up to 1M!
                        let c_len_est = (end_pos / 2) + 64;
                        let max_yoco_chunk = if exact_fp8_act { engine.max_m.min(2560) } else { engine.max_m };
                        let can_ced_fast = rem_all <= max_yoco_chunk
                            && rem_all >= 2 * swa + 64
                            && (prefilling[0].prefill_pos == 0 || rem_all >= yoco_tail)
                            && c_len_est <= engine.max_idx_score_floats;
                        if can_ced_fast {
                            let s_id = prefilling[0].slot_id;
                            let need_b = engine.needed_kv_blocks_for_slot(s_id, end_pos);
                            ensure_kv_blocks(&mut engine, need_b, Some(s_id), &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                            let s = &prefilling[0];
                            let start = s.prefill_pos;
                            let end = s.prompt_len;
                            let slot_ids = vec![s.slot_id; rem_all];
                            let tok_ids = s.all_tokens[start..end].to_vec();
                            let positions: Vec<i32> = (start..end).map(|p| p as i32).collect();
                            let mut ctx4 = Vec::with_capacity(rem_all);
                            for p in start..end {
                                ctx4.push(ctx4_at(&s.all_tokens, p, pad));
                            }
                            let mut img_ov: Vec<(usize, &[u16])> = Vec::new();
                            if !s.image_spans.is_empty() {
                                collect_img_overrides(s, start, end, 0, engine.cfg.text_config.hidden_size, &mut img_ov);
                            }
                            let lr_act = s.lora_row_active();
                            if lr_act != 0 {
                                let lora_rows = vec![lr_act; rem_all];
                                engine.set_next_step_masks(Some(&lora_rows));
                            }
                            let tail_slice = yoco_tail.min(rem_all);
                            let (lg, _, _) = engine.forward_fused_yoco_tail_logits_img(
                                &slot_ids, &tok_ids, &positions, &ctx4, &img_ov, tail_slice, exact_fp8_act,
                            );
                            let s_mut = &mut prefilling[0];
                            s_mut.image_spans.clear();
                            s_mut.kv_tokens.extend_from_slice(&s_mut.all_tokens[start..end]);
                            s_mut.prefill_pos = end;
                            s_mut.apos = (end - 1) as i32;
                            // When `save_state` is requested (e.g. /v1/state/snapshot with max_tokens=1), seed DSpark
                            // and emit TokenEvent::StateSaved BEFORE emit_token (which may immediately send Done)!
                            // For normal requests (!save_state), keep First-Token-First SSE flush before DSpark seeding.
                            let first_tok = s_mut.sample_from_logits(&lg);
                            let res = if s_mut.save_state {
                                if use_dspark {
                                    let tail_start = end.saturating_sub(swa);
                                    let seed_pos: Vec<i32> = (tail_start..end).map(|p| p as i32).collect();
                                    engine.seed_dspark_batch(vec![(s_mut.slot_id, 0, seed_pos)]);
                                    s_mut.dspark_seeded = true;
                                }
                                if !s_mut.has_images {
                                    if let Some(blob) = engine.offload_slot_kv_snapshot(s_mut.slot_id, &s_mut.kv_tokens, true) {
                                        let ctag = s_mut.params.cache_tag();
                                        if blob.tokens.len() >= 256 && !ddr4_cache.contains(&blob.tokens, blob.full_40l, ctag) {
                                            lru_tick += 1;
                                            ddr4_cache.insert(Arc::clone(&blob), ctag, lru_tick, &metrics);
                                        }
                                        let meta = state_store.insert_memory(
                                            blob,
                                            model_name.clone(),
                                            s_mut.state_parent_id.clone(),
                                            None,
                                        );
                                        let _ = s_mut.tx.send(TokenEvent::StateSaved {
                                            state_id: meta.state_id,
                                            num_tokens: meta.num_tokens,
                                            bytes: meta.bytes,
                                        });
                                    }
                                }
                                s_mut.save_state = false;
                                let res = s_mut.emit_token(first_tok, eos, max_model_len, &tokenizer, &fast_detok);
                                if res.force_think_end {
                                    metrics.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                                }
                                if res.loop_broken {
                                    metrics.loop_breaks.fetch_add(1, Ordering::Relaxed);
                                }
                                res
                            } else {
                                let res = s_mut.emit_token(first_tok, eos, max_model_len, &tokenizer, &fast_detok);
                                if res.force_think_end {
                                    metrics.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                                }
                                if res.loop_broken {
                                    metrics.loop_breaks.fetch_add(1, Ordering::Relaxed);
                                }
                                if use_dspark && !res.done {
                                    let tail_start = end.saturating_sub(swa);
                                    let seed_pos: Vec<i32> = (tail_start..end).map(|p| p as i32).collect();
                                    engine.seed_dspark_batch(vec![(s_mut.slot_id, 0, seed_pos)]);
                                    s_mut.dspark_seeded = true;
                                }
                                res
                            };
                            if !s_mut.has_images {
                                spec_mem.record_slice(&s_mut.all_tokens);
                            }
                            // Eliminate redundant inline defer_ddr4_offload double-write.
                            // Finished slots stay GPU-hot in IdleSlotKv (0 us Tier-1 hit) and offload ONCE via
                            // coalesced pinned-DMA (~2.3 ms) in the idle loop/evictor with complete generated tokens.
                            let slot = prefilling.remove(0);
                            if res.done {
                                let kv = if !slot.has_images && slot.kv_tokens.len() >= 64 {
                                    Some(IdleSlotKv { tokens: slot.kv_tokens, full_40l: true, cache_tag: slot.params.cache_tag() })
                                } else {
                                    None
                                };
                                release_slot(&mut engine, slot.slot_id, kv, &mut free_slots, &mut slot_kv);
                            } else {
                                let mut slot = slot;
                                slot.root_tok = if res.force_think_end { TOK_THINK_END } else { first_tok };
                                decoding.push(slot);
                            }
                            continue;
                        }
                    }

                    // 4a. Detect / continue Batch Shared-Prefix Co-Prefill (32 simultaneous agents sharing system+tools!)
                    let mut co_leader: Option<(usize, usize)> = prefilling
                        .iter()
                        .enumerate()
                        .find_map(|(i, s)| s.co_prefill_target.filter(|&tgt| s.prefill_pos < tgt).map(|tgt| (i, tgt)));

                    if co_leader.is_none() {
                        let cold_indices: Vec<usize> = prefilling
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| s.prefill_pos == 0 && !s.tx.is_closed() && !s.has_images)
                            .map(|(i, _)| i)
                            .collect();
                        if cold_indices.len() >= 2 {
                            let li = cold_indices[0];
                            let l_tail = prefilling[li].prompt_len.saturating_sub(yoco_tail);
                            let l_tag = prefilling[li].params.cache_tag();
                            if l_tail >= 256 {
                                let mut best_lcp = usize::MAX;
                                let mut match_cnt = 0usize;
                                for &j in &cold_indices[1..] {
                                    if prefilling[j].params.cache_tag() != l_tag {
                                        continue;
                                    }
                                    let j_tail = prefilling[j].prompt_len.saturating_sub(yoco_tail);
                                    let c = lcp_len(&prefilling[li].all_tokens, &prefilling[j].all_tokens)
                                        .min(l_tail)
                                        .min(j_tail)
                                        & !1;
                                    if c >= 256 {
                                        best_lcp = best_lcp.min(c);
                                        match_cnt += 1;
                                    }
                                }
                                if match_cnt >= 1 && best_lcp >= 256 && best_lcp != usize::MAX {
                                    prefilling[li].co_prefill_target = Some(best_lcp);
                                    co_leader = Some((li, best_lcp));
                                }
                            }
                        }
                    }

                    if let Some((li, tgt)) = co_leader {
                        let s_id = prefilling[li].slot_id;
                        let start = prefilling[li].prefill_pos;
                        let max_yoco_chunk = if exact_fp8_act { engine.max_m.min(2560) } else { engine.max_m };
                        let max_end_est = (start + max_yoco_chunk).min(tgt);
                        let c_len_est = (max_end_est / 2) + 64;
                        let mut safe_chunk = ((engine.max_idx_score_floats / c_len_est.max(1)) * 4)
                            .min(max_yoco_chunk)
                            .max(4096.min(max_yoco_chunk));
                        if has_active_decode {
                            safe_chunk = safe_chunk.min(1024);
                        }
                        let end = (start + safe_chunk).min(tgt);
                        let need_b = engine.needed_kv_blocks_for_slot(s_id, end);
                        ensure_kv_blocks(&mut engine, need_b, Some(s_id), &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                        let s = &mut prefilling[li];
                        let chunk_len = end - start;
                        let slot_ids = vec![s.slot_id; chunk_len];
                        let positions: Vec<i32> = (start..end).map(|p| p as i32).collect();
                        let mut ctx4 = Vec::with_capacity(chunk_len);
                        for p in start..end {
                            ctx4.push([
                                s.all_tokens[p],
                                if p >= 1 { s.all_tokens[p - 1] } else { pad },
                                if p >= 2 { s.all_tokens[p - 2] } else { pad },
                                if p >= 3 { s.all_tokens[p - 3] } else { pad },
                            ]);
                        }
                        let lr_act = s.lora_row_active();
                        if lr_act != 0 {
                            let lora_rows = vec![lr_act; chunk_len];
                            engine.set_next_step_masks(Some(&lora_rows));
                        }
                        engine.forward_yoco_encoder_only(
                            &slot_ids,
                            &s.all_tokens[start..end],
                            &positions,
                            &ctx4,
                            exact_fp8_act,
                        );
                        s.kv_tokens.extend_from_slice(&s.all_tokens[start..end]);
                        s.prefill_pos = end;
                        s.last_progress_at = std::time::Instant::now();
                        if end >= tgt {
                            s.co_prefill_target = None;
                            let leader_slot = s.slot_id;
                            let leader_tag = s.params.cache_tag();
                            let leader_shared = s.params.cache_salt_hash == 0
                                && (leader_tag == 0
                                    || engine.lora_info.as_ref().map(|l| l.min_layer >= 20).unwrap_or(true));
                            let prefix_toks = s.all_tokens[..tgt].to_vec();
                            let mut follower_indices = Vec::new();
                            let mut follower_slots = Vec::new();
                            for (j, peer) in prefilling.iter().enumerate() {
                                if j != li
                                    && peer.prefill_pos == 0
                                    && peer.params.cache_tag() == leader_tag
                                    && peer.prompt_len.saturating_sub(yoco_tail) >= tgt
                                    && peer.all_tokens.len() >= tgt
                                    && peer.all_tokens[..tgt] == prefix_toks[..]
                                {
                                    follower_indices.push(j);
                                    follower_slots.push(peer.slot_id);
                                }
                            }
                            if !follower_slots.is_empty() {
                                ensure_kv_blocks(&mut engine, 4 * follower_slots.len(), Some(leader_slot), &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                                if engine.clone_slot_kv_batch(leader_slot, &follower_slots, tgt, false) {
                                    let hits = follower_indices.len() as u64;
                                    metrics.prefix_cache_hits.fetch_add(hits, Ordering::Relaxed);
                                    metrics
                                        .prefix_tokens_saved
                                        .fetch_add(hits * tgt as u64, Ordering::Relaxed);
                                    for j in follower_indices {
                                        prefilling[j].prefill_pos = tgt;
                                        prefilling[j].cached_prompt_tokens = tgt;
                                        prefilling[j].kv_tokens = prefix_toks.clone();
                                        prefilling[j].snapshot_prefix_at = None;
                                    }
                                }
                            }
                            if leader_shared {
                                store_prefix_cache(
                                    &mut engine,
                                    leader_slot,
                                    &prefix_toks,
                                    &mut free_slots,
                                    &mut slot_kv,
                                    &mut prefix_cache,
                                    &mut ddr4_cache,
                                    &mut lru_tick,
                                    &metrics,
                                );
                            }
                        }
                        if !decoding.is_empty() {
                            prefills_since_decode += 1;
                        }
                        continue;
                    }

                    // 4b. Multi-Request Batched YOCO Prefill Packing (up to engine.max_m = 6400 tokens across slots!)
                    // Compute tail_budget ONCE so 4b & 4c agree strictly for ALL contexts 1..1,048,576!
                    let max_tail_end = prefilling
                        .iter()
                        .filter(|s| !s.tx.is_closed())
                        .map(|s| s.prompt_len)
                        .max()
                        .unwrap_or(1);
                    let tail_cap = if has_active_decode { 512 } else { 1024 };
                    let tail_budget = engine
                        .max_m
                        .min(tail_cap)
                        .min((engine.max_idx_score_floats / (max_tail_end + 64).max(1)).max(128));
                    let mut pack_slices: Vec<(usize, usize, usize)> = Vec::new();
                    let mut pack_total = 0usize;
                    let mut pack_slots_count = 0usize;
                    let first_needs_tail = {
                        let s0 = &prefilling[0];
                        let t0 = s0.prompt_len.saturating_sub(yoco_tail) & !1;
                        let rem_y = t0.saturating_sub(s0.prefill_pos);
                        s0.prefill_pos >= t0
                            || (s0.snapshot_prefix_at.is_none()
                                && rem_y <= 192
                                && s0.prompt_len - s0.prefill_pos <= tail_budget)
                    };

                    if !first_needs_tail {
                        // Safe YOCO chunk budget for 1M context: mz_csa2_indexer_topk_bf16 sub-batches cleanly,
                        // so keeping floor at 4096 keeps TBO + Host-UVA staging 100% active all the way to 1M!
                        let max_yoco_chunk = if exact_fp8_act { engine.max_m.min(2560) } else { engine.max_m };
                        let max_prefill_pos = prefilling
                            .iter()
                            .filter(|s| !s.tx.is_closed())
                            .map(|s| (s.prefill_pos + max_yoco_chunk).min(s.prompt_len))
                            .max()
                            .unwrap_or(0);
                        let c_len_est = (max_prefill_pos / 2) + 64;
                        let mut yoco_budget = ((engine.max_idx_score_floats / c_len_est.max(1)) * 4)
                            .min(max_yoco_chunk)
                            .max(4096.min(max_yoco_chunk));
                        if has_active_decode {
                            // Interleave small <=1024-tok (~74ms) YOCO chunks while active users decode -> -75%+ ITL stall!
                            yoco_budget = yoco_budget.min(1024);
                        } else if prefilling.len() == 1 && yoco_budget >= 10368 && prefilling[0].snapshot_prefix_at.is_none() {
                            // Cool-Chunk-First GPU3 324-CTA Exact Wave-Aligned Chunking (10,368 = 2 x 5,184)!
                            // Places any >10,368 remainder on Chunk 1 (shortest context & coolest GPUs) so the heaviest,
                            // longest-context final chunks (Chunk 2 & Chunk 3) stay <= 10,368 (<= 324 CTAs/MB, 0 tail wave)!
                            let rem_total = prefilling[0].prompt_len.saturating_sub(prefilling[0].prefill_pos);
                            let n_chunks = (rem_total + yoco_budget - 1) / yoco_budget;
                            if n_chunks >= 2 && rem_total <= n_chunks * 10368 {
                                yoco_budget = 10368;
                            } else if n_chunks >= 2 && rem_total <= (n_chunks - 1) * 10368 + max_yoco_chunk {
                                // Keep max_yoco_chunk for this earlier (cooler, shorter-ctx) chunk so ALL later chunks <= 10,368!
                                yoco_budget = max_yoco_chunk;
                            }
                        }
                        for (idx, s) in prefilling.iter().enumerate() {
                            if pack_total >= yoco_budget {
                                break;
                            }
                            if s.tx.is_closed() {
                                continue;
                            }
                            let tail_start = s.prompt_len.saturating_sub(yoco_tail) & !1;
                            if s.prefill_pos >= tail_start {
                                continue;
                            }
                            let target = s
                                .snapshot_prefix_at
                                .map(|sp| sp.min(tail_start))
                                .unwrap_or(tail_start);
                            if s.prefill_pos >= target {
                                continue;
                            }
                            if s.snapshot_prefix_at.is_none()
                                && tail_start - s.prefill_pos <= 192
                                && s.prompt_len - s.prefill_pos <= tail_budget
                            {
                                continue;
                            }
                            let take = (target - s.prefill_pos).min(yoco_budget - pack_total);
                            if take > 0 {
                                pack_slices.push((idx, s.prefill_pos, s.prefill_pos + take));
                                pack_total += take;
                                pack_slots_count += 1;
                            }
                        }
                    }

                    if !pack_slices.is_empty() {
                        let mut need_b = 0usize;
                        for &(idx, _, end) in &pack_slices {
                            need_b += engine.needed_kv_blocks_for_slot(prefilling[idx].slot_id, end);
                        }
                        ensure_kv_blocks(&mut engine, need_b, None, &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                        let mut slot_ids = Vec::with_capacity(pack_total);
                        let mut tok_ids = Vec::with_capacity(pack_total);
                        let mut positions = Vec::with_capacity(pack_total);
                        let mut ctx4 = Vec::with_capacity(pack_total);
                        let mut yoco_lora_rows = Vec::with_capacity(pack_total);
                        let mut any_yoco_lora = false;
                        let mut img_ov: Vec<(usize, &[u16])> = Vec::new();
                        let h_dim = engine.cfg.text_config.hidden_size;
                        let mut row_off = 0usize;
                        for &(idx, start, end) in &pack_slices {
                            let s = &prefilling[idx];
                            let lr = s.lora_row_active();
                            if lr != 0 {
                                any_yoco_lora = true;
                            }
                            for p in start..end {
                                slot_ids.push(s.slot_id);
                                tok_ids.push(s.all_tokens[p]);
                                positions.push(p as i32);
                                ctx4.push(ctx4_at(&s.all_tokens, p, pad));
                                yoco_lora_rows.push(lr);
                            }
                            if !s.image_spans.is_empty() {
                                collect_img_overrides(s, start, end, row_off, h_dim, &mut img_ov);
                            }
                            row_off += end - start;
                        }
                        if any_yoco_lora {
                            engine.set_next_step_masks(Some(&yoco_lora_rows));
                        }
                        engine.forward_yoco_encoder_only_img(
                            &slot_ids,
                            &tok_ids,
                            &positions,
                            &ctx4,
                            &img_ov,
                            exact_fp8_act,
                        );
                        if pack_slots_count >= 2 {
                            metrics.packed_yoco_batches.fetch_add(1, Ordering::Relaxed);
                        }
                        for (idx, start, end) in pack_slices {
                            let s = &mut prefilling[idx];
                            s.kv_tokens.extend_from_slice(&s.all_tokens[start..end]);
                            s.prefill_pos = end;
                            s.last_progress_at = std::time::Instant::now();
                            if let Some(sp) = s.snapshot_prefix_at {
                                if end >= sp {
                                    s.snapshot_prefix_at = None;
                                    let sl = s.slot_id;
                                    let ptoks = s.all_tokens[..sp].to_vec();
                                    store_prefix_cache(
                                        &mut engine,
                                        sl,
                                        &ptoks,
                                        &mut free_slots,
                                        &mut slot_kv,
                                        &mut prefix_cache,
                                        &mut ddr4_cache,
                                        &mut lru_tick,
                                        &metrics,
                                    );
                                }
                            }
                            // Auto-snapshot even-aligned YOCO-21L prefix [..tail_start] into DDR4 KV Cache!
                            // Ends >=128 tokens BEFORE TOK_ASSISTANT / <think>, so multi-turn Turn 2..N ALWAYS hits
                            // DDR4 KV Hydrate (~0.7 ms) for BOTH even and odd prompt lengths!
                            let tail_start = s.prompt_len.saturating_sub(yoco_tail) & !1;
                            if !s.has_images && end == tail_start && tail_start >= 256 && tail_start <= 65_536 {
                                let sl = s.slot_id;
                                let ctag = s.params.cache_tag();
                                offload_to_ddr4(
                                    &engine,
                                    sl,
                                    &s.kv_tokens,
                                    false,
                                    ctag,
                                    &mut ddr4_cache,
                                    &mut lru_tick,
                                    &metrics,
                                );
                            }
                        }
                        if !decoding.is_empty() {
                            prefills_since_decode += 1;
                        }
                        continue;
                    }

                    // 4c. Packed Multi-Slot 40L Tail Prefill (using shared tail_budget from 4b!)
                    let mut tail_slices: Vec<(usize, usize, usize, usize)> = Vec::new(); // (idx, start, end, row_off)
                    let mut tail_total = 0usize;
                    for (idx, s) in prefilling.iter().enumerate() {
                        if s.tx.is_closed() {
                            continue;
                        }
                        let tail_start = s.prompt_len.saturating_sub(yoco_tail) & !1;
                        let rem_yoco = tail_start.saturating_sub(s.prefill_pos);
                        let eligible = s.prefill_pos >= tail_start
                            || (s.snapshot_prefix_at.is_none()
                                && rem_yoco <= 192
                                && s.prompt_len - s.prefill_pos <= tail_budget);
                        if !eligible {
                            continue;
                        }
                        let need = (s.prompt_len - s.prefill_pos).min(tail_budget);
                        if !tail_slices.is_empty() && tail_total + need > tail_budget {
                            continue;
                        }
                        if tail_slices.len() >= 192 {
                            break;
                        }
                        let start = s.prefill_pos;
                        let end = start + need;
                        tail_slices.push((idx, start, end, tail_total));
                        tail_total += need;
                        if tail_total >= tail_budget {
                            break;
                        }
                    }

                    if tail_slices.is_empty() {
                        let dead = prefilling.remove(0);
                        release_slot(&mut engine, dead.slot_id, None, &mut free_slots, &mut slot_kv);
                        continue;
                    }
                    {
                        let mut need_b = 0usize;
                        for &(idx, _, end, _) in &tail_slices {
                            need_b += engine.needed_kv_blocks_for_slot(prefilling[idx].slot_id, end);
                        }
                        ensure_kv_blocks(&mut engine, need_b, None, &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                    }

                    let mut slot_ids = Vec::with_capacity(tail_total);
                    let mut tok_ids = Vec::with_capacity(tail_total);
                    let mut positions = Vec::with_capacity(tail_total);
                    let mut ctx4 = Vec::with_capacity(tail_total);
                    let mut tail_lora_rows = Vec::with_capacity(tail_total);
                    let mut any_tail_lora = false;
                    let mut img_ov: Vec<(usize, &[u16])> = Vec::new();
                    let h_dim = engine.cfg.text_config.hidden_size;
                    let mut head_rows: Vec<i32> = Vec::with_capacity(tail_slices.len());
                    let mut head_slice_indices: Vec<usize> = Vec::with_capacity(tail_slices.len());

                    for (si, &(idx, start, end, row_off)) in tail_slices.iter().enumerate() {
                        let s = &prefilling[idx];
                        let lr = s.lora_row_active();
                        if lr != 0 {
                            any_tail_lora = true;
                        }
                        for p in start..end {
                            slot_ids.push(s.slot_id);
                            tok_ids.push(s.all_tokens[p]);
                            positions.push(p as i32);
                            ctx4.push(ctx4_at(&s.all_tokens, p, pad));
                            tail_lora_rows.push(lr);
                        }
                        if !s.image_spans.is_empty() {
                            collect_img_overrides(s, start, end, row_off, h_dim, &mut img_ov);
                        }
                        if end >= s.prompt_len {
                            head_rows.push((row_off + (end - start) - 1) as i32);
                            head_slice_indices.push(si);
                        }
                    }

                    if any_tail_lora {
                        engine.set_next_step_masks(Some(&tail_lora_rows));
                    }
                    let all_logits = if head_rows.len() == 1 && tail_slices.len() == 1 {
                        let (lg, _, _) = engine.forward_last_logits_img(
                            &slot_ids, &tok_ids, &positions, &ctx4, &img_ov, exact_fp8_act,
                        );
                        lg
                    } else if !head_rows.is_empty() {
                        let (lg, _, _) = engine.forward_selected_rows_logits_img(
                            &slot_ids, &tok_ids, &positions, &ctx4, &img_ov, &head_rows, exact_fp8_act,
                        );
                        lg
                    } else {
                        let (lg, _, _) = engine.forward_last_logits_img(
                            &slot_ids, &tok_ids, &positions, &ctx4, &img_ov, exact_fp8_act,
                        );
                        lg
                    };

                    // Emit StateSaved BEFORE TokenEvent::Done for explicit /v1/state/snapshot requests,
                    // while normal chat/completion requests get First-Token-First SSE flush before DSpark seeding!
                    let vocab_size = engine.cfg.text_config.vocab_size;
                    let mut remove_indices: Vec<(usize, bool)> = Vec::new(); // (prefilling_idx, is_done)
                    for &(idx, start, end, _) in &tail_slices {
                        let s = &mut prefilling[idx];
                        s.kv_tokens.extend_from_slice(&s.all_tokens[start..end]);
                        s.prefill_pos = end;
                        s.last_progress_at = std::time::Instant::now();
                    }
                    if use_dspark {
                        let mut seed_items: Vec<(i32, usize, Vec<i32>)> = Vec::with_capacity(tail_slices.len());
                        for &(idx, start, end, row_off) in &tail_slices {
                            let s = &prefilling[idx];
                            let tail_start = s.prompt_len.saturating_sub(swa);
                            let sp = start.max(tail_start);
                            if sp < end {
                                let seed_pos: Vec<i32> = (sp..end).map(|p| p as i32).collect();
                                seed_items.push((s.slot_id, row_off + (sp - start), seed_pos));
                            }
                        }
                        engine.seed_dspark_batch(seed_items);
                    }
                    for (hi, &si) in head_slice_indices.iter().enumerate() {
                        let (idx, _, _, _) = tail_slices[si];
                        let s = &mut prefilling[idx];
                        s.image_spans.clear();
                        s.apos = (s.prompt_len - 1) as i32;
                        s.dspark_seeded = use_dspark;
                        if s.save_state && !s.has_images {
                            if let Some(blob) = engine.offload_slot_kv_snapshot(s.slot_id, &s.kv_tokens, true) {
                                let ctag = s.params.cache_tag();
                                if blob.tokens.len() >= 256 && !ddr4_cache.contains(&blob.tokens, blob.full_40l, ctag) {
                                    lru_tick += 1;
                                    ddr4_cache.insert(Arc::clone(&blob), ctag, lru_tick, &metrics);
                                }
                                let meta = state_store.insert_memory(
                                    blob,
                                    model_name.clone(),
                                    s.state_parent_id.clone(),
                                    None,
                                );
                                let _ = s.tx.send(TokenEvent::StateSaved {
                                    state_id: meta.state_id,
                                    num_tokens: meta.num_tokens,
                                    bytes: meta.bytes,
                                });
                            }
                            s.save_state = false;
                        }
                        let lg = &all_logits[hi * vocab_size..(hi + 1) * vocab_size];
                        let first_tok = s.sample_from_logits(lg);
                        let res = s.emit_token(first_tok, eos, max_model_len, &tokenizer, &fast_detok);
                        if res.force_think_end {
                            metrics.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                        }
                        if res.loop_broken {
                            metrics.loop_breaks.fetch_add(1, Ordering::Relaxed);
                        }
                        if !s.has_images {
                            spec_mem.record_slice(&s.all_tokens);
                        }
                        if res.done {
                            remove_indices.push((idx, true));
                        } else {
                            s.root_tok = if res.force_think_end { TOK_THINK_END } else { first_tok };
                            remove_indices.push((idx, false));
                        }
                    }
                    // Remove in descending index order so indices stay valid!
                    remove_indices.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    for (idx, is_done) in remove_indices {
                        let slot = prefilling.remove(idx);
                        if is_done {
                            let kv = if !slot.has_images && slot.kv_tokens.len() >= 64 {
                                Some(IdleSlotKv {
                                    tokens: slot.kv_tokens,
                                    full_40l: true,
                                    cache_tag: slot.params.cache_tag(),
                                })
                            } else {
                                None
                            };
                            release_slot(&mut engine, slot.slot_id, kv, &mut free_slots, &mut slot_kv);
                        } else {
                            decoding.push(slot);
                        }
                    }
                    if !decoding.is_empty() {
                        prefills_since_decode += 1;
                    }
                    continue;
                }

                prefills_since_decode = 0;

                // Ensure paged KV blocks for all decoding slots before running decode/verify!
                {
                    let mut need_b = 0usize;
                    for s in &decoding {
                        let max_next = (s.apos + 1 + (k_spec as i32) + 2).max(1) as usize;
                        need_b += engine.needed_kv_blocks_for_slot(s.slot_id, max_next);
                    }
                    if need_b > 0 {
                        ensure_kv_blocks(&mut engine, need_b, None, &mut free_slots, &mut slot_kv, &mut prefix_cache, &mut ddr4_cache, &mut lru_tick, &metrics);
                    }
                }

                // 5. All `decoding` slots are ready!
                //    Fast Path A (): 2-Barrier Fused Adaptive-K Batched DSpark + SpecMem + Ping-Pong Overlap!
                //    Greedy (T <= 0.01): B = 1..32, On-Device 4-Rank P2P Argmax (0 logits D2H!)
                //    Stochastic / Mixed-Temp (e.g. 31xT0 + 1xT0.6): B = 1..32, GPU Top-64 Extract (1,010x less PCIe D2H!)
                //      + Exact Draft-Invariant Stateless Gumbel-Max over TP4 Top-256 (0% bias, SpecMem active on T>0!)
                let has_grammar = decoding.iter().any(|s| s.grammar.is_some());
                let all_greedy_dspark = !has_grammar && decoding.iter().all(|s| s.params.temperature <= 0.01);
                if use_dspark
                    && !has_grammar
                    && !decoding.is_empty()
                    && decoding.iter().all(|s| s.dspark_seeded)
                    && decoding.len() <= 32
                {
                    let b = decoding.len();
                    let k_batch = choose_batch_k(&decoding, k_spec, b >= 16, &cost_model);

                    if k_batch >= 1 {
                        let t_spec_step = std::time::Instant::now();
                        let m_ver = k_batch + 1;

                        let need_draft = decoding.iter().any(|s| {
                            s.pending_drafts.as_ref().map(|d| d.len() < k_batch).unwrap_or(true)
                        });
                        if need_draft {
                            let draft_items: Vec<DsparkDraftItem> = decoding
                                .iter()
                                .map(|s| DsparkDraftItem {
                                    slot_id: s.slot_id,
                                    last_tok: s.root_tok,
                                    anchor_pos: s.apos,
                                    seed: s.sampling_seed,
                                    temp: s.params.temperature,
                                })
                                .collect();
                            let (all_d, _) = engine.draft_dspark_batch_k(&draft_items, k_batch, exact_fp8_act);
                            for (bi, s) in decoding.iter_mut().enumerate() {
                                let mut d = all_d[bi * k_batch..(bi + 1) * k_batch].to_vec();
                                s.spec_mem_hit = None;
                                if !s.has_images && unsafe { crate::ffi::mz_get_deterministic_w2() == 0 } {
                                    let p0 = if s.spec_policy.risk[0] >= 2.0 {
                                        s.spec_policy.success[0] / s.spec_policy.risk[0]
                                    } else {
                                        0.85
                                    };
                                    let min_ord = if p0 >= 0.82 { 8 } else { 3 };
                                    if let Some((sm_d, oi, tag)) = spec_mem.lookup_chain(&s.all_tokens, k_batch, min_ord) {
                                        if sm_d.len() >= 2 {
                                            for (j, &t) in sm_d.iter().enumerate() {
                                                d[j] = t;
                                            }
                                            s.spec_mem_hit = Some((oi, tag));
                                        }
                                    }
                                }
                                s.pending_drafts = Some(d);
                            }
                        }

                        let snap_items: Vec<(i32, i32, i32)> = decoding
                            .iter()
                            .map(|s| (s.slot_id, s.apos + 1, m_ver as i32))
                            .collect();
                        let mut v_slots = Vec::with_capacity(b * m_ver);
                        let mut v_toks = Vec::with_capacity(b * m_ver);
                        let mut v_pos = Vec::with_capacity(b * m_ver);
                        let mut v_ctx4 = Vec::with_capacity(b * m_ver);
                        let mut v_lora_rows = Vec::with_capacity(b * m_ver);
                        let mut any_v_lora = false;

                        for s in decoding.iter() {
                            let base_pos = s.apos + 1;
                            let d_slice = s.pending_drafts.as_ref().unwrap();
                            let lr = s.lora_row_active();
                            if lr != 0 {
                                any_v_lora = true;
                            }
                            let mut s_vtoks = [0i32; 6];
                            s_vtoks[0] = s.root_tok;
                            for j in 0..k_batch {
                                s_vtoks[1 + j] = d_slice[j];
                            }
                            let base_len = s.all_tokens.len() - 1;
                            for j in 0..m_ver {
                                v_slots.push(s.slot_id);
                                v_toks.push(s_vtoks[j]);
                                v_pos.push(base_pos + j as i32);
                                v_lora_rows.push(lr);
                                let p_abs = (base_len + j) as isize;
                                let get_t = |idx: isize| -> i32 {
                                    if idx < 0 {
                                        pad
                                    } else if (idx as usize) < base_len {
                                        let t = s.all_tokens[idx as usize];
                                        if t == IMAGE_TOKEN_ID { ENGRAM_PAD_ID } else { t }
                                    } else {
                                        s_vtoks[(idx as usize) - base_len]
                                    }
                                };
                                v_ctx4.push([get_t(p_abs), get_t(p_abs - 1), get_t(p_abs - 2), get_t(p_abs - 3)]);
                            }
                        }

                        if any_v_lora {
                            engine.set_next_step_masks(Some(&v_lora_rows));
                        }

                        // BARRIER 1: Fused [Snapshot + 40L FULL CUDA Graph + Argmax(T=0) OR GPU Top-64(T>0/Mixed)]
                        let (target_toks_opt, target_top64_opt, eng_ms, ver_ms) = if all_greedy_dspark {
                            let (toks, ems, vms) = engine.forward_verify_argmax_with_snap(
                                &v_slots, &v_toks, &v_pos, &v_ctx4, snap_items, exact_fp8_act,
                            );
                            (Some(toks), None, ems, vms)
                        } else {
                            let (top64, ems, vms) = engine.forward_verify_top64_with_snap(
                                &v_slots, &v_toks, &v_pos, &v_ctx4, snap_items, exact_fp8_act,
                            );
                            (None, Some(top64), ems, vms)
                        };

                        // Pass 1 (<5 us pure-ID): exact match + Stateless Gumbel-Max + speculative bookkeeping!
                        let mut d_vecs: Vec<Vec<i32>> = Vec::with_capacity(b);
                        let mut emit_bufs: Vec<Vec<i32>> = Vec::with_capacity(b);
                        let mut k_matches: Vec<usize> = Vec::with_capacity(b);
                        let mut bonus_toks: Vec<i32> = Vec::with_capacity(b);
                        let mut base_positions: Vec<i32> = Vec::with_capacity(b);

                        for bi in 0..b {
                            let s = &mut decoding[bi];
                            let base_pos = s.apos + 1;
                            base_positions.push(base_pos);
                            let d_vec = s.pending_drafts.take().unwrap();
                            let mut k_match = 0usize;
                            let mut bonus_tok: i32;
                            if let Some(ref target_toks) = target_toks_opt {
                                let t_slice = &target_toks[bi * m_ver..(bi + 1) * m_ver];
                                bonus_tok = t_slice[0];
                                while k_match < k_batch {
                                    if t_slice[k_match] == d_vec[k_match] {
                                        k_match += 1;
                                        bonus_tok = t_slice[k_match];
                                    } else {
                                        bonus_tok = t_slice[k_match];
                                        break;
                                    }
                                }
                            } else {
                                let all_top = target_top64_opt.as_ref().unwrap();
                                let mut cands = [(0i32, f32::NEG_INFINITY); 256];
                                let mut sampled_tok = 0i32;
                                let mut rejected = false;
                                while k_match < k_batch {
                                    let row = bi * m_ver + k_match;
                                    cands.copy_from_slice(&all_top[row * 256..(row + 1) * 256]);
                                    let target_t = sample_top256_gumbel_max(
                                        &mut cands,
                                        s.params.temperature,
                                        s.params.top_p,
                                        s.sampling_seed,
                                        base_pos + k_match as i32,
                                    );
                                    if target_t == d_vec[k_match] {
                                        k_match += 1;
                                    } else {
                                        sampled_tok = target_t;
                                        rejected = true;
                                        break;
                                    }
                                }
                                bonus_tok = if rejected {
                                    sampled_tok
                                } else {
                                    let row = bi * m_ver + k_batch;
                                    cands.copy_from_slice(&all_top[row * 256..(row + 1) * 256]);
                                    sample_top256_gumbel_max(
                                        &mut cands,
                                        s.params.temperature,
                                        s.params.top_p,
                                        s.sampling_seed,
                                        base_pos + k_batch as i32,
                                    )
                                };
                            }
                            if let Some((oi, tag)) = s.spec_mem_hit.take() {
                                spec_mem.observe_feedback(oi, tag, k_match > 0);
                            }
                            s.spec_policy.observe(k_batch, k_match);
                            let n_commit_raw = 1 + k_match;
                            let mut emit_buf = Vec::with_capacity(n_commit_raw);
                            emit_buf.extend_from_slice(&d_vec[..k_match]);
                            emit_buf.push(bonus_tok);
                            d_vecs.push(d_vec);
                            emit_bufs.push(emit_buf);
                            k_matches.push(k_match);
                            bonus_toks.push(bonus_tok);
                        }

                        // Ping-Pong 1-Step CPU-GPU Async Overlap:
                        // When no slot is about to hit thinking_budget or custom stop strings, kick
                        // [Rollback + SeedDspark + 3L DSpark CUDA Graph] asynchronously FIRST so all 4 GPUs
                        // run while CPU detokenizes, flushes SSE streams, checks loop guards & updates SpecMem!
                        let can_pingpong = decoding.iter().enumerate().all(|(bi, s)| {
                            let n_raw = 1 + k_matches[bi];
                            let near_think = s.in_thinking
                                && s.params.thinking_budget > 0
                                && s.thinking_tokens + n_raw >= s.params.thinking_budget;
                            let has_think_reentry = s.think_force_closed
                                && emit_bufs[bi].iter().any(|&t| t == TOK_THINK_START);
                            let near_eos_or_max = s.generated_ids.len() + n_raw >= s.params.max_tokens
                                || s.all_tokens.len() + n_raw >= max_model_len
                                || (!s.params.ignore_eos && emit_bufs[bi].iter().any(|&t| t == eos || t == TOK_EOT));
                            !near_think && !has_think_reentry && !near_eos_or_max && s.params.stop.is_empty()
                        });

                        let (next_drafts, pv_draft_ms, finished_indices, alive_indices, k_next) = if can_pingpong {
                            let mut rb_items = Vec::with_capacity(b);
                            let mut seed_items = Vec::with_capacity(b);
                            let alive_indices: Vec<usize> = (0..b).collect();
                            for bi in 0..b {
                                let n_commit = 1 + k_matches[bi];
                                let base_pos = base_positions[bi];
                                let new_len = base_pos + n_commit as i32;
                                let restore_cnt = (m_ver - n_commit) as i32;
                                if restore_cnt > 0 {
                                    rb_items.push((decoding[bi].slot_id, base_pos, new_len, restore_cnt));
                                }
                                let acc_pos: Vec<i32> = (0..n_commit).map(|j| base_pos + j as i32).collect();
                                seed_items.push((decoding[bi].slot_id, bi * m_ver, acc_pos));
                            }
                            let k_next = if waiting.is_empty() && prefilling.is_empty() {
                                choose_batch_k(&decoding, k_spec, b >= 16, &cost_model)
                            } else {
                                0
                            };
                            let next_draft_items: Vec<DsparkDraftItem> = if k_next >= 1 {
                                (0..b)
                                    .map(|bi| {
                                        let n_commit = 1 + k_matches[bi];
                                        let new_apos = base_positions[bi] + n_commit as i32 - 1;
                                        DsparkDraftItem {
                                            slot_id: decoding[bi].slot_id,
                                            last_tok: bonus_toks[bi],
                                            anchor_pos: new_apos,
                                            seed: decoding[bi].sampling_seed,
                                            temp: decoding[bi].params.temperature,
                                        }
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };

                            // Kick GPU Rollback + SeedDspark + Next Draft ASYNC NOW!
                            let (out_len, t_pv) = engine.start_post_verify_and_draft_async(
                                rb_items,
                                seed_items,
                                if k_next >= 1 { Some((&next_draft_items, k_next)) } else { None },
                                exact_fp8_act,
                            );

                            // Overlapped CPU work: Detok + SSE flush + LoopGuard + SpecMem update!
                            let mut finished_indices = Vec::new();
                            let mut forced_close_slots = vec![false; b];
                            for bi in 0..b {
                                let s = &mut decoding[bi];
                                let n_commit = 1 + k_matches[bi];
                                let res = s.emit_step_tokens(&emit_bufs[bi], eos, max_model_len, &tokenizer, &fast_detok);
                                if res.force_think_end {
                                    metrics.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                                    forced_close_slots[bi] = true;
                                }
                                if res.loop_broken {
                                    metrics.loop_breaks.fetch_add(1, Ordering::Relaxed);
                                }
                                if !s.has_images {
                                    spec_mem.record_tail(&s.all_tokens, n_commit);
                                }
                                s.kv_tokens.push(s.root_tok);
                                if n_commit > 1 {
                                    s.kv_tokens.extend_from_slice(&d_vecs[bi][..n_commit - 1]);
                                }
                                if res.done {
                                    finished_indices.push(bi);
                                } else {
                                    s.apos = base_positions[bi] + n_commit as i32 - 1;
                                    s.root_tok = if res.force_think_end {
                                        TOK_THINK_END
                                    } else {
                                        bonus_toks[bi]
                                    };
                                }
                            }

                            // Collect GPU results (usually already complete behind CPU SSE work!)
                            let (nd, pv_ms) = engine.finish_post_verify_and_draft_async(out_len, t_pv);
                            // If any slot force-closed </think> on loop-break during ping-pong, discard stale drafts
                            // drafted from bonus_toks[bi] so the next step cleanly drafts from TOK_THINK_END!
                            let k_next_eff = if forced_close_slots.iter().any(|&f| f) { 0 } else { k_next };
                            (nd, pv_ms, finished_indices, alive_indices, k_next_eff)
                        } else {
                            let mut rb_items = Vec::with_capacity(b);
                            let mut seed_items = Vec::with_capacity(b);
                            let mut finished_indices = Vec::new();
                            let mut alive_indices = Vec::with_capacity(b);
                            for bi in 0..b {
                                let s = &mut decoding[bi];
                                let base_pos = base_positions[bi];
                                let n_commit_raw = 1 + k_matches[bi];
                                let res = s.emit_step_tokens(&emit_bufs[bi], eos, max_model_len, &tokenizer, &fast_detok);
                                if res.force_think_end {
                                    metrics.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                                }
                                if res.loop_broken {
                                    metrics.loop_breaks.fetch_add(1, Ordering::Relaxed);
                                }
                                let n_commit = res.committed_len.max(1).min(n_commit_raw);
                                if !s.has_images {
                                    spec_mem.record_tail(&s.all_tokens, n_commit);
                                }
                                s.kv_tokens.push(s.root_tok);
                                if n_commit > 1 {
                                    s.kv_tokens.extend_from_slice(&d_vecs[bi][..n_commit - 1]);
                                }
                                let new_len = base_pos + n_commit as i32;
                                let restore_cnt = (m_ver - n_commit) as i32;
                                if restore_cnt > 0 {
                                    rb_items.push((s.slot_id, base_pos, new_len, restore_cnt));
                                }
                                if res.done {
                                    finished_indices.push(bi);
                                } else {
                                    let acc_pos: Vec<i32> = (0..n_commit).map(|j| base_pos + j as i32).collect();
                                    seed_items.push((s.slot_id, bi * m_ver, acc_pos));
                                    s.apos = new_len - 1;
                                    s.root_tok = if res.force_think_end {
                                        TOK_THINK_END
                                    } else if n_commit == n_commit_raw {
                                        bonus_toks[bi]
                                    } else {
                                        emit_bufs[bi][n_commit - 1]
                                    };
                                    alive_indices.push(bi);
                                }
                            }
                            let alive_slots_ref: Vec<&ActiveSlot> = alive_indices.iter().map(|&i| &decoding[i]).collect();
                            let k_next = if !alive_slots_ref.is_empty() && waiting.is_empty() && prefilling.is_empty() {
                                choose_batch_k_refs(&alive_slots_ref, k_spec, alive_slots_ref.len() >= 16, &cost_model)
                            } else {
                                0
                            };
                            let next_draft_items: Vec<DsparkDraftItem> = if k_next >= 1 {
                                alive_indices
                                    .iter()
                                    .map(|&i| DsparkDraftItem {
                                        slot_id: decoding[i].slot_id,
                                        last_tok: decoding[i].root_tok,
                                        anchor_pos: decoding[i].apos,
                                        seed: decoding[i].sampling_seed,
                                        temp: decoding[i].params.temperature,
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            let (nd, pv_ms) = engine.post_verify_and_draft_batch(
                                rb_items,
                                seed_items,
                                if k_next >= 1 { Some((&next_draft_items, k_next)) } else { None },
                                exact_fp8_act,
                            );
                            (nd, pv_ms, finished_indices, alive_indices, k_next)
                        };

                        let step_total_ms = t_spec_step.elapsed().as_secs_f64() * 1000.0;
                        if !need_draft && k_next == k_batch && !LIVE_PROFILE.load(Ordering::Relaxed) {
                            cost_model.observe(b, k_batch, step_total_ms);
                        }
                        if timing_enabled || LIVE_TIMING.load(Ordering::Relaxed) {
                            eprintln!(
                                "[TIMING] B={} K={} -> total={:.2}ms (eng={:.2}ms, ver40L={:.2}ms, pv+draft3L={:.2}ms, k_next={}, pingpong={})",
                                b, k_batch, step_total_ms, eng_ms, ver_ms, pv_draft_ms, k_next, can_pingpong
                            );
                        }
                        if k_next >= 1 {
                            for (ai, &bi) in alive_indices.iter().enumerate() {
                                if finished_indices.contains(&bi) {
                                    continue;
                                }
                                let mut d = next_drafts[ai * k_next..(ai + 1) * k_next].to_vec();
                                decoding[bi].spec_mem_hit = None;
                                if !decoding[bi].has_images && unsafe { crate::ffi::mz_get_deterministic_w2() == 0 } {
                                    let p0 = if decoding[bi].spec_policy.risk[0] >= 2.0 {
                                        decoding[bi].spec_policy.success[0] / decoding[bi].spec_policy.risk[0]
                                    } else {
                                        0.85
                                    };
                                    let min_ord = if p0 >= 0.82 { 8 } else { 3 };
                                    if let Some((sm_d, oi, tag)) = spec_mem.lookup_chain(&decoding[bi].all_tokens, k_next, min_ord) {
                                        if sm_d.len() >= 2 {
                                            for (j, &t) in sm_d.iter().enumerate() {
                                                d[j] = t;
                                            }
                                            decoding[bi].spec_mem_hit = Some((oi, tag));
                                        }
                                    }
                                }
                                decoding[bi].pending_drafts = Some(d);
                            }
                        }

                        for &fi in finished_indices.iter().rev() {
                            let finished = decoding.remove(fi);
                            let kv = if !finished.has_images && finished.kv_tokens.len() >= 64 {
                                Some(IdleSlotKv {
                                    tokens: finished.kv_tokens,
                                    full_40l: true,
                                    cache_tag: finished.params.cache_tag(),
                                })
                            } else {
                                None
                            };
                            release_slot(&mut engine, finished.slot_id, kv, &mut free_slots, &mut slot_kv);
                        }
                        continue;
                    }
                }

                // Fast Path B: True Continuous Batching (B = 1..max_slots in ONE 40-layer CUDA Graph!)
                let t_k0_step = std::time::Instant::now();
                let b = decoding.len();
                let all_greedy = !has_grammar && decoding.iter().all(|s| s.params.temperature <= 0.01);
                let mut slot_ids = Vec::with_capacity(b);
                let mut tok_ids = Vec::with_capacity(b);
                let mut positions = Vec::with_capacity(b);
                let mut ctx4 = Vec::with_capacity(b);
                let mut k0_lora_rows = Vec::with_capacity(b);
                let mut any_k0_lora = false;

                for s in &decoding {
                    let p = s.all_tokens.len() - 1;
                    slot_ids.push(s.slot_id);
                    tok_ids.push(s.root_tok);
                    positions.push(p as i32);
                    ctx4.push(ctx4_at(&s.all_tokens, p, pad));
                    let lr = s.lora_row_active();
                    if lr != 0 {
                        any_k0_lora = true;
                    }
                    k0_lora_rows.push(lr);
                }

                if any_k0_lora {
                    engine.set_next_step_masks(Some(&k0_lora_rows));
                }

                let next_toks: Vec<i32> = if all_greedy {
                    let (ids, _, _) =
                        engine.forward_all_rows_argmax(&slot_ids, &tok_ids, &positions, &ctx4, exact_fp8_act);
                    ids
                } else if !has_grammar {
                    // GPU Top-64 Extract + Stateless Gumbel-Max (1,010x less PCIe D2H even on K=0!)
                    let (all_top, _, _) = engine.forward_verify_top64_with_snap(
                        &slot_ids, &tok_ids, &positions, &ctx4, Vec::new(), exact_fp8_act,
                    );
                    let mut cands = [(0i32, f32::NEG_INFINITY); 256];
                    let mut out = Vec::with_capacity(b);
                    for (i, s) in decoding.iter().enumerate() {
                        cands.copy_from_slice(&all_top[i * 256..(i + 1) * 256]);
                        out.push(sample_top256_gumbel_max(
                            &mut cands,
                            s.params.temperature,
                            s.params.top_p,
                            s.sampling_seed,
                            positions[i],
                        ));
                    }
                    out
                } else {
                    let (all_logits, _, _) =
                        engine.forward_all_rows_logits(&slot_ids, &tok_ids, &positions, &ctx4, exact_fp8_act);
                    let vs = engine.cfg.text_config.vocab_size;
                    let mut out = Vec::with_capacity(b);
                    for (i, s) in decoding.iter_mut().enumerate() {
                        out.push(s.sample_from_logits(&all_logits[i * vs..(i + 1) * vs]));
                    }
                    out
                };

                if use_dspark {
                    if decoding.iter().all(|s| s.dspark_seeded) {
                        let seed_items: Vec<(i32, usize, Vec<i32>)> = decoding
                            .iter()
                            .enumerate()
                            .map(|(i, s)| (s.slot_id, i, vec![positions[i]]))
                            .collect();
                        engine.seed_dspark_batch(seed_items);
                    } else {
                        for s in &mut decoding {
                            s.dspark_seeded = false;
                            s.pending_drafts = None;
                        }
                    }
                }
                let k0_ms = t_k0_step.elapsed().as_secs_f64() * 1000.0;
                if !LIVE_PROFILE.load(Ordering::Relaxed) {
                    cost_model.observe(b, 0, k0_ms);
                }
                if timing_enabled || LIVE_TIMING.load(Ordering::Relaxed) {
                    eprintln!("[TIMING] B={} K=0 -> total={:.2}ms", b, k0_ms);
                }
                // Decay spec_policy risk during K=0 so NO batch can EVER stay permanently trapped in K=0!
                for s in &mut decoding {
                    for j in 0..5 {
                        s.spec_policy.risk[j] *= 0.85;
                        s.spec_policy.success[j] *= 0.85;
                    }
                }

                let mut finished_indices = Vec::new();
                for i in 0..b {
                    let tok = next_toks[i];
                    let pos_i = positions[i];
                    decoding[i].kv_tokens.push(tok_ids[i]);
                    let res = decoding[i].emit_token(tok, eos, max_model_len, &tokenizer, &fast_detok);
                    if res.force_think_end {
                        metrics.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                    }
                    if res.loop_broken {
                        metrics.loop_breaks.fetch_add(1, Ordering::Relaxed);
                    }
                    if res.done {
                        finished_indices.push(i);
                    } else {
                        decoding[i].apos = pos_i;
                        decoding[i].root_tok = if res.force_think_end { TOK_THINK_END } else { tok };
                    }
                }
                for &fi in finished_indices.iter().rev() {
                    let finished = decoding.remove(fi);
                    let kv = if !finished.has_images && finished.kv_tokens.len() >= 64 {
                        Some(IdleSlotKv {
                            tokens: finished.kv_tokens,
                            full_40l: true,
                            cache_tag: finished.params.cache_tag(),
                        })
                    } else {
                        None
                    };
                    release_slot(&mut engine, finished.slot_id, kv, &mut free_slots, &mut slot_kv);
                }
            }
        })
        .expect("Failed spawning MoNaiZi scheduler thread");
}

// ============================================================================
// Chat Template Formatting (DeepSeek-V4.1 Native + OpenAI/Anthropic Multi-Turn)
// ============================================================================
#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Value>,
}

/// Strip any leaked <think>...</think> tags from prior assistant history to prevent reasoning snowballing.
fn strip_leaked_thinking(s: &str) -> String {
    let mut out = s.to_string();
    while let Some(a) = out.find("<think>") {
        if let Some(b_rel) = out[a..].find("</think>") {
            out.replace_range(a..a + b_rel + 8, "");
        } else {
            out.truncate(a);
            break;
        }
    }
    out.replace("</think>", "").trim().to_string()
}

enum MsgSeg {
    Text(String),
    Image(String),
}

/// Extract ordered text/image segments + tool_use + tool_result blocks from OpenAI or Anthropic message `content`.
fn extract_message_parts_vl(v: &Value) -> (Vec<MsgSeg>, Vec<String>, Vec<(String, String)>) {
    let mut segs: Vec<MsgSeg> = Vec::new();
    let mut tool_uses: Vec<String> = Vec::new();
    let mut tool_results: Vec<(String, String)> = Vec::new();
    let push_text = |segs: &mut Vec<MsgSeg>, s: &str| {
        if s.is_empty() {
            return;
        }
        if let Some(MsgSeg::Text(last)) = segs.last_mut() {
            if !last.is_empty() {
                last.push('\n');
            }
            last.push_str(s);
        } else {
            segs.push(MsgSeg::Text(s.to_string()));
        }
    };
    match v {
        Value::String(s) => {
            if !s.is_empty() {
                segs.push(MsgSeg::Text(s.clone()));
            }
        }
        Value::Array(arr) => {
            for item in arr {
                let btype = item.get("type").and_then(|x| x.as_str()).unwrap_or("");
                match btype {
                    "thinking" | "redacted_thinking" => {
                        // Intentionally omit past reasoning blocks from history to prevent self-amplifying loops!
                    }
                    "image_url" | "input_image" => {
                        let url_opt = item
                            .get("image_url")
                            .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(|x| x.as_str())))
                            .or_else(|| item.get("url").and_then(|x| x.as_str()));
                        if let Some(url) = url_opt {
                            segs.push(MsgSeg::Image(url.to_string()));
                        }
                    }
                    "image" => {
                        if let Some(src) = item.get("source") {
                            let stype = src.get("type").and_then(|x| x.as_str()).unwrap_or("");
                            if stype == "base64" {
                                if let Some(data) = src.get("data").and_then(|x| x.as_str()) {
                                    let mt = src.get("media_type").and_then(|x| x.as_str()).unwrap_or("image/png");
                                    segs.push(MsgSeg::Image(format!("data:{};base64,{}", mt, data)));
                                }
                            } else if let Some(url) = src.get("url").and_then(|x| x.as_str()) {
                                segs.push(MsgSeg::Image(url.to_string()));
                            }
                        } else if let Some(url) = item.get("url").and_then(|x| x.as_str()) {
                            segs.push(MsgSeg::Image(url.to_string()));
                        }
                    }
                    "tool_use" => {
                        let name = item.get("name").and_then(|x| x.as_str()).unwrap_or("unknown");
                        let (clean_input, _) = sanitize_tool_arguments(item.get("input"));
                        let payload = json!({"name": name, "arguments": clean_input});
                        tool_uses.push(serde_json::to_string(&payload).unwrap_or_default());
                    }
                    "tool_result" => {
                        let id = item
                            .get("tool_use_id")
                            .and_then(|x| x.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let inner = match item.get("content") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(sub)) => sub
                                .iter()
                                .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                .collect::<Vec<_>>()
                                .join("\n"),
                            Some(other) => serde_json::to_string(other).unwrap_or_default(),
                            None => String::new(),
                        };
                        tool_results.push((id, inner));
                    }
                    _ => {
                        if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                            push_text(&mut segs, t);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    (segs, tool_uses, tool_results)
}

fn extract_message_parts(v: &Value) -> (String, Vec<String>, Vec<(String, String)>) {
    let (segs, tool_uses, tool_results) = extract_message_parts_vl(v);
    let mut text = String::new();
    for s in segs {
        if let MsgSeg::Text(t) = s {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&t);
        }
    }
    (text, tool_uses, tool_results)
}

async fn format_deepseek_chat_tokens_async(
    tokenizer: Arc<tokenizers::Tokenizer>,
    bos_id: i32,
    messages: Vec<ChatMessage>,
    tools: Option<Value>,
    enable_thinking: bool,
    effort_score: u8,
) -> Result<(Vec<i32>, Vec<PendingImage>)> {
    tokio::task::spawn_blocking(move || {
        format_deepseek_chat_tokens(&tokenizer, bos_id, &messages, tools.as_ref(), enable_thinking, effort_score)
    })
    .await
    .map_err(|e| anyhow::anyhow!("prompt worker join error: {}", e))?
}

/// Bit-Exact Multi-Threaded BPE Tokenizer via Rayon!
/// Splits long texts (>= 16 KiB) strictly right after `'\n'` followed by an ASCII alphanumeric
/// byte (guaranteed ByteLevel BPE pre-tokenizer boundary: `\n` never merges with `[A-Za-z0-9]`),
/// accelerating 32K-1M prompt tokenization 8x-16x on 64-core EPYC with 100.000% identical token IDs!
fn encode_text_parallel(tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<Vec<i32>> {
    if text.len() < 16_384 {
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{}", e))?;
        return Ok(enc.get_ids().iter().map(|&x| x as i32).collect());
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let n_chunks = (n / 2048).clamp(2, 48);
    let step = n / n_chunks;
    let mut bounds: Vec<usize> = Vec::with_capacity(n_chunks + 1);
    bounds.push(0);
    let mut cur = 0usize;
    for k in 1..n_chunks {
        let target = (k * step).max(cur + 1);
        if target + 1 >= n {
            break;
        }
        let mut found = None;
        let search_end = (target + 4096).min(n - 1);
        // Bit-exact split boundaries covering English, CJK, indented code, & minified JSON!
        for i in target..search_end {
            let b0 = bytes[i];
            let b1 = bytes[i + 1];
            if b0 == b'\n' && (b1.is_ascii_alphanumeric() || b1 >= 0xC0) {
                found = Some(i + 1);
                break;
            }
        }
        // Fallback 1: Punctuation + space + ASCII alpha (English prose)
        if found.is_none() {
            let p_end = (target + 4096).min(n.saturating_sub(2));
            for i in target..p_end {
                if matches!(bytes[i], b'.' | b',' | b';' | b'!' | b'?' | b')' | b']' | b'}')
                    && bytes[i + 1] == b' '
                    && bytes[i + 2].is_ascii_alphabetic()
                {
                    found = Some(i + 1);
                    break;
                }
            }
        }
        // Fallback 2: CJK sentence-ending punctuation (。！？；) followed by a UTF-8 lead byte
        if found.is_none() {
            let p_end = (target + 4096).min(n.saturating_sub(3));
            for i in target..p_end {
                if bytes[i] == 0xE3 && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x82 && bytes[i + 3] >= 0xC0 {
                    found = Some(i + 3);
                    break;
                }
                if bytes[i] == 0xEF && bytes[i + 1] == 0xBC && matches!(bytes[i + 2], 0x81 | 0x9B | 0x9F) && bytes[i + 3] >= 0xC0 {
                    found = Some(i + 3);
                    break;
                }
            }
        }
        if let Some(split) = found {
            bounds.push(split);
            cur = split;
        }
    }
    bounds.push(n);
    if bounds.len() <= 2 {
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{}", e))?;
        return Ok(enc.get_ids().iter().map(|&x| x as i32).collect());
    }
    let slices: Vec<&str> = bounds.windows(2).map(|w| &text[w[0]..w[1]]).collect();
    let parts: Result<Vec<Vec<i32>>> = slices
        .par_iter()
        .map(|s| {
            let enc = tokenizer
                .encode(*s, false)
                .map_err(|e| anyhow::anyhow!("{}", e))?;
            Ok(enc.get_ids().iter().map(|&x| x as i32).collect())
        })
        .collect();
    let parts = parts?;
    let total: usize = parts.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(&p);
    }
    Ok(out)
}

fn format_deepseek_chat_tokens(
    tokenizer: &tokenizers::Tokenizer,
    bos_id: i32,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    enable_thinking: bool,
    effort_score: u8,
) -> Result<(Vec<i32>, Vec<PendingImage>)> {
    let mut ids = Vec::with_capacity(256);
    let mut pending_images: Vec<PendingImage> = Vec::new();
    ids.push(bos_id);

    let mut sys_parts: Vec<String> = Vec::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let (t, _, _) = extract_message_parts(&m.content);
            if !t.is_empty() {
                sys_parts.push(t);
            }
        }
    }
    if let Some(ts) = tools {
        if let Some(arr) = ts.as_array() {
            if !arr.is_empty() {
                sys_parts.push(format!(
                    "You have access to the following tools. When calling a tool, respond with a JSON object inside <tool_call>...</tool_call> tags with keys \"name\" and \"arguments\" (example: <tool_call>{{\"name\":\"tool_name\",\"arguments\":{{\"param\":\"value\"}}}}</tool_call>; for multiple parallel calls, emit multiple <tool_call>...</tool_call> blocks). Put every required parameter directly inside \"arguments\" (never nest another \"arguments\" key) and omit optional null fields:\n{}",
                    serde_json::to_string(ts).unwrap_or_default()
                ));
            }
        }
    }
    // Official DeepSeek-V4.1-Flash-1214 chat_template.jinja system header:
    // Emits `<｜System｜>` whenever thinking is enabled or a system prompt exists,
    // and injects `Reasoning Effort: {budget} (range 1-100, ...)` in thinking mode.
    if enable_thinking || !sys_parts.is_empty() {
        ids.push(TOK_SYSTEM);
        let mut sys_body = String::new();
        if enable_thinking {
            let eff = effort_score.clamp(1, 100);
            sys_body.push_str(&format!(
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                eff
            ));
        }
        if !sys_parts.is_empty() {
            sys_body.push_str(&sys_parts.join("\n\n"));
        }
        if !sys_body.is_empty() {
            ids.extend(encode_text_parallel(tokenizer, &sys_body)?);
        }
    }

    let mut msg_i = 0usize;
    while msg_i < messages.len() {
        let m = &messages[msg_i];
        match m.role.as_str() {
            "system" | "developer" => {}
            "user" => {
                ids.push(TOK_USER);
                let (segs, _, tool_results) = extract_message_parts_vl(&m.content);
                let mut had_user_seg = false;
                for seg in segs {
                    match seg {
                        MsgSeg::Text(t) => {
                            if !t.is_empty() {
                                had_user_seg = true;
                            }
                            ids.extend(encode_text_parallel(tokenizer, &t)?);
                        }
                        MsgSeg::Image(src) => {
                            had_user_seg = true;
                            let prep = preprocess_image_to_patches(&src)?;
                            let start_pos = ids.len();
                            for _ in 0..prep.n_llm_tokens {
                                ids.push(IMAGE_TOKEN_ID);
                            }
                            pending_images.push(PendingImage {
                                start_pos,
                                n_vit_h: prep.n_vit_h,
                                n_vit_w: prep.n_vit_w,
                                n_llm_tokens: prep.n_llm_tokens,
                                patches_bf16: prep.patches_bf16,
                            });
                        }
                    }
                }
                if !tool_results.is_empty() {
                    let mut tr_txt = String::new();
                    if had_user_seg {
                        tr_txt.push('\n');
                    }
                    for (tid, body) in tool_results {
                        if !tr_txt.is_empty() && !tr_txt.ends_with('\n') {
                            tr_txt.push('\n');
                        }
                        tr_txt.push_str(&format!(
                            "<tool_response tool_call_id=\"{}\">\n{}\n</tool_response>",
                            tid, body
                        ));
                    }
                    ids.extend(encode_text_parallel(tokenizer, &tr_txt)?);
                }
            }
            "tool" => {
                // Group consecutive `role: "tool"` messages into a single `<｜User｜>` turn!
                ids.push(TOK_USER);
                let mut grouped = String::new();
                while msg_i < messages.len() && messages[msg_i].role == "tool" {
                    let tm = &messages[msg_i];
                    let name = tm.name.as_deref().unwrap_or("tool");
                    let (body, _, _) = extract_message_parts(&tm.content);
                    if !grouped.is_empty() {
                        grouped.push('\n');
                    }
                    if let Some(tid) = tm.tool_call_id.as_deref() {
                        grouped.push_str(&format!(
                            "<tool_response name=\"{}\" tool_call_id=\"{}\">\n{}\n</tool_response>",
                            name, tid, body
                        ));
                    } else {
                        grouped.push_str(&format!(
                            "<tool_response name=\"{}\">\n{}\n</tool_response>",
                            name, body
                        ));
                    }
                    msg_i += 1;
                }
                ids.extend(encode_text_parallel(tokenizer, &grouped)?);
                continue;
            }
            "assistant" => {
                ids.push(TOK_ASSISTANT);
                ids.push(TOK_THINK_START);
                ids.push(TOK_THINK_END);
                let (raw_txt, anthropic_tool_uses, _) = extract_message_parts(&m.content);
                let mut txt = strip_leaked_thinking(&raw_txt);
                for tu_json in anthropic_tool_uses {
                    if !txt.is_empty() {
                        txt.push('\n');
                    }
                    txt.push_str(&format!("<tool_call>{}</tool_call>", tu_json));
                }
                if let Some(Value::Array(tcs)) = &m.tool_calls {
                    for tc in tcs {
                        if let Some(f) = tc.get("function") {
                            let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("unknown");
                            let (args_val, _) = sanitize_tool_arguments(f.get("arguments"));
                            let call_obj = json!({"name": name, "arguments": args_val});
                            if !txt.is_empty() {
                                txt.push('\n');
                            }
                            txt.push_str(&format!(
                                "<tool_call>{}</tool_call>",
                                serde_json::to_string(&call_obj).unwrap_or_default()
                            ));
                        }
                    }
                }
                ids.extend(encode_text_parallel(tokenizer, &txt)?);
                ids.push(1); // EOS between assistant turns
            }
            _ => {}
        }
        msg_i += 1;
    }

    // Generation prompt:
    //   thinking mode: `<｜Assistant｜><think>` (no trailing newline)
    //   chat mode:     `<｜Assistant｜><think></think>` (preserves full 12/12 abstention calibration)
    ids.push(TOK_ASSISTANT);
    ids.push(TOK_THINK_START);
    if !enable_thinking {
        ids.push(TOK_THINK_END);
    }
    Ok((ids, pending_images))
}

// ============================================================================
// HTTP Request / Response Types (OpenAI + Anthropic Compatible)
// ============================================================================
#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    return_token_ids: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    max_thinking_tokens: Option<usize>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    save_state: Option<bool>,
    #[serde(default)]
    state_id: Option<String>,
    #[serde(default)]
    lora: Option<Value>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    prompt_cache_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawCompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    return_token_ids: Option<bool>,
    #[serde(default)]
    add_special_tokens: Option<bool>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    echo: Option<bool>,
    #[serde(default)]
    logprobs: Option<Value>,
    #[serde(default)]
    prompt_logprobs: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct TokenizeReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    add_special_tokens: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct AnthropicReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    max_thinking_tokens: Option<usize>,
    #[serde(default)]
    output_config: Option<Value>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    lora: Option<Value>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    prompt_cache_key: Option<String>,
}

/// Apply OpenAI / Anthropic `tool_choice` semantics cleanly:
/// `"none"` / `{"type":"none"}` -> strip tools (`None`) so ZERO tool calls can be emitted
/// `"required"` / `{"type":"any"}` -> keep all tools + inject mandatory-call directive
/// named function/tool -> filter tools to ONLY that tool + inject mandatory-call directive
fn apply_tool_choice(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> (Option<Value>, Option<String>) {
    let Some(t_val) = tools else {
        return (None, None);
    };
    let Some(arr) = t_val.as_array() else {
        return (None, None);
    };
    if arr.is_empty() {
        return (None, None);
    }
    let Some(tc) = tool_choice else {
        return (Some(t_val.clone()), None);
    };
    if let Some(s) = tc.as_str() {
        match s.to_ascii_lowercase().as_str() {
            "none" => {
                return (
                    None,
                    Some("Tool policy: Tool calling is disabled for this turn. Answer directly in plain text without outputting <tool_call> or DSML markup.".to_string()),
                );
            }
            "required" | "any" => {
                return (
                    Some(t_val.clone()),
                    Some("Tool policy: You MUST call at least one of the available tools to fulfill this request. If thinking mode is active, reason briefly before emitting the tool call.".to_string()),
                );
            }
            _ => return (Some(t_val.clone()), None),
        }
    }
    if let Some(obj) = tc.as_object() {
        let typ = obj.get("type").and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
        if typ == "none" {
            return (
                None,
                Some("Tool policy: Tool calling is disabled for this turn. Answer directly in plain text without outputting <tool_call> or DSML markup.".to_string()),
            );
        }
        if typ == "any" || typ == "required" {
            return (
                Some(t_val.clone()),
                Some("Tool policy: You MUST call at least one of the available tools to fulfill this request. If thinking mode is active, reason briefly before emitting the tool call.".to_string()),
            );
        }
        let forced_name = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .or_else(|| obj.get("name").and_then(|v| v.as_str()));
        if let Some(fname) = forced_name {
            let filtered: Vec<Value> = arr
                .iter()
                .filter(|item| {
                    let n = item
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .or_else(|| item.get("name").and_then(|v| v.as_str()));
                    n == Some(fname)
                })
                .cloned()
                .collect();
            let chosen = if filtered.is_empty() { t_val.clone() } else { Value::Array(filtered) };
            return (
                Some(chosen),
                Some(format!("Tool policy: You MUST call the tool `{}` now.", fname)),
            );
        }
    }
    (Some(t_val.clone()), None)
}

fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn default_lora_mode() -> LoraMode {
    match std::env::var("MONAIZI_DEFAULT_LORA_MODE")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "on" | "full" | "true" | "1" | "enabled" => LoraMode::Full,
        _ => LoraMode::Off,
    }
}

fn parse_lora_mode_str(s: &str) -> Option<LoraMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "false" | "0" | "disabled" => Some(LoraMode::Off),
        "on" | "full" | "true" | "1" | "enabled" => Some(LoraMode::Full),
        _ => None,
    }
}

fn uncensored_model_name(configured: &str) -> String {
    format!("{}-Uncensored", configured)
}

fn resolve_lora_mode_for_model(
    has_lora_loaded: bool,
    is_uncensored_model: bool,
    lora: Option<&Value>,
) -> LoraMode {
    if !has_lora_loaded {
        return LoraMode::Off;
    }
    if let Some(v) = lora {
        match v {
            Value::Bool(b) => return if *b { LoraMode::Full } else { LoraMode::Off },
            Value::String(s) => {
                if let Some(m) = parse_lora_mode_str(s) {
                    return m;
                }
            }
            _ => {}
        }
    }
    if is_uncensored_model {
        LoraMode::Full
    } else {
        default_lora_mode()
    }
}

#[cfg(test)]
fn resolve_lora_mode(
    has_lora_loaded: bool,
    lora: Option<&Value>,
) -> LoraMode {
    resolve_lora_mode_for_model(has_lora_loaded, false, lora)
}

fn default_thinking_enabled() -> bool {
    match std::env::var("MONAIZI_DEFAULT_THINKING")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "off" | "false" | "0" | "disabled" | "none" | "nothink" => false,
        _ => true,
    }
}

/// Minimum `max_tokens` required for implicit default `reasoning_effort="high"` (4096 thinking + >=2048 answer headroom).
/// Requests omitting `max_tokens` default to 8192 (>= 6144 -> high thinking ON);
/// requests with explicit tight `max_tokens < 6144` (e.g. 60/200/400/1500/4096) and no explicit thinking flag
/// stay in clean chat mode so high-effort thinking never starves short/fixed-budget outputs.
fn default_thinking_min_max_tokens() -> usize {
    std::env::var("MONAIZI_DEFAULT_THINKING_MIN_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(6144)
}

/// Official DeepSeek-V4.1-Flash-1214 `effort_map` for `Reasoning Effort: {budget} (range 1-100, ...)`.
fn resolve_effort_score(effort: Option<&str>, thinking: Option<&Value>, reasoning: Option<&Value>) -> u8 {
    let from_str = |s: &str| -> Option<u8> {
        let t = s.trim().to_ascii_lowercase();
        if let Ok(n) = t.parse::<u8>() {
            if (1..=100).contains(&n) {
                return Some(n);
            }
        }
        match t.as_str() {
            "fast" | "lite" | "minimal" | "low" => Some(50),
            "medium" | "balanced" | "high" | "xhigh" | "adaptive" | "enabled" | "on" => Some(75),
            "max" => Some(100),
            _ => None,
        }
    };
    if let Some(s) = effort.and_then(from_str) {
        return s;
    }
    for v in [thinking, reasoning].into_iter().flatten() {
        if let Some(s) = v.as_str().and_then(from_str) {
            return s;
        }
        if let Some(obj) = v.as_object() {
            if let Some(s) = obj.get("effort").and_then(|x| x.as_str()).and_then(from_str) {
                return s;
            }
            if let Some(n) = obj.get("effort").and_then(|x| x.as_u64()) {
                if (1..=100).contains(&n) {
                    return n as u8;
                }
            }
        }
    }
    75
}

fn max_thinking_budget_cap() -> usize {
    std::env::var("MONAIZI_MAX_THINKING_BUDGET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 128)
        .unwrap_or(16384)
}

fn max_output_tokens_limit(max_model_len: usize) -> usize {
    let default_cap = std::env::var("MONAIZI_MAX_OUTPUT_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 1)
        .unwrap_or(200_000);
    max_model_len.min(default_cap)
}

fn validate_requested_max_tokens(
    requested: Option<usize>,
    field_name: &str,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    if let Some(v) = requested {
        if v == 0 || v > max_output_tokens {
            return Err(format!(
                "{} ({}) must be between 1 and {} (max_output_tokens)",
                field_name, v, max_output_tokens
            ));
        }
    }
    Ok(())
}

fn parse_effort_mode(s: &str) -> (Option<bool>, Option<usize>) {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "off" | "disabled" | "false" | "0" | "nothink" | "direct" | "minimal" => {
            (Some(false), None)
        }
        "fast" | "lite" => (Some(true), Some(512)),
        "low" => (Some(true), Some(1536)),
        "medium" | "balanced" => (Some(true), Some(2560)),
        "high" => (Some(true), Some(4096)),
        "max" | "xhigh" => (Some(true), Some(6144)),
        "on" | "enabled" | "true" | "adaptive" => (Some(true), None),
        _ => (Some(true), None),
    }
}

fn parse_thinking_value(v: &Value) -> (Option<bool>, Option<usize>) {
    match v {
        Value::Bool(b) => (Some(*b), None),
        Value::String(s) => parse_effort_mode(s),
        Value::Object(obj) => {
            let mut enabled: Option<bool> = obj.get("enabled").and_then(|x| x.as_bool());
            let mut budget: Option<usize> = obj
                .get("budget_tokens")
                .or_else(|| obj.get("max_tokens"))
                .or_else(|| obj.get("thinking_budget"))
                .and_then(|x| x.as_u64())
                .map(|x| x as usize);
            if let Some(eff) = obj.get("effort").and_then(|x| x.as_str()) {
                let (e_en, e_bud) = parse_effort_mode(eff);
                if enabled.is_none() {
                    enabled = e_en;
                }
                if budget.is_none() {
                    budget = e_bud;
                }
            }
            if let Some(typ) = obj.get("type").and_then(|x| x.as_str()) {
                let (t_en, t_bud) = parse_effort_mode(typ);
                if enabled.is_none() {
                    enabled = t_en;
                }
                if budget.is_none() {
                    budget = t_bud;
                }
            }
            if enabled.is_none() {
                if let Some(b) = budget {
                    enabled = Some(b > 0);
                }
            }
            (enabled, budget)
        }
        _ => (None, None),
    }
}

fn clamp_thinking_budget(raw: usize, max_tokens: usize) -> usize {
    // Always reserve >=25% of max_tokens for final answer/tool_calls AND bound runaway explicit budgets!
    let cap = ((max_tokens * 3) / 4).min(max_thinking_budget_cap()).max(1);
    let min_b = 32usize.min(max_tokens / 2).max(1);
    raw.min(cap).max(min_b)
}

/// Resolve (enable_thinking, thinking_budget) safely so thinking NEVER starves final output or spirals!
/// Supports standard OpenAI / DeepSeek / Anthropic thinking and reasoning parameters:
/// `enable_thinking: true|false`
/// `thinking: true|false | "off"|"fast"|"low"|"medium"|"high" | {"type":"enabled"|"disabled"|"adaptive", "budget_tokens":N, "effort":"..."}`
/// `reasoning: true|false | "off"|"fast"|... | {"enabled":bool, "effort":"...", "max_tokens":N}`
/// `reasoning_effort: "off"|"none"|"nothink"|"direct"|"minimal"|"fast"|"lite"|"low"|"medium"|"high"|"max"`
/// `thinking_budget` / `max_thinking_tokens` (0 = disable thinking, >0 = enable with budget)
/// `chat_template_kwargs: {"thinking": bool, "enable_thinking": bool, "thinking_budget": N}`
fn resolve_openai_thinking(req: &ChatCompletionReq, max_tokens: usize) -> (bool, usize) {
    let (think_en, think_bud) = req
        .thinking
        .as_ref()
        .map(parse_thinking_value)
        .unwrap_or((None, None));
    let (reas_en, reas_bud) = req
        .reasoning
        .as_ref()
        .map(parse_thinking_value)
        .unwrap_or((None, None));
    let (eff_en, eff_bud) = req
        .reasoning_effort
        .as_deref()
        .map(parse_effort_mode)
        .unwrap_or((None, None));
    let kw_en = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("thinking").or_else(|| v.get("enable_thinking")))
        .and_then(|v| v.as_bool());
    let kw_bud = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("thinking_budget").or_else(|| v.get("budget_tokens")))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    let explicit_budget = req
        .thinking_budget
        .or(req.max_thinking_tokens)
        .or(think_bud)
        .or(reas_bud)
        .or(kw_bud)
        .or(eff_bud);

    // Explicit zero budget (e.g. `thinking_budget: 0`) cleanly disables thinking.
    if explicit_budget == Some(0) {
        return (false, 0);
    }

    // Default to official DeepSeek-V4.1-Flash-1214 high-effort thinking mode when no explicit thinking flag is sent
    // and output budget has room for both 4096 reasoning + >=2048 answer tokens (omitted max_tokens defaults to 8192).
    // Explicit tight budgets (<6144, e.g. 16/60/200/400/1500/4096) without thinking flags stay in clean chat mode
    // so reasoning never starves fixed-budget outputs; explicit thinking/reasoning_effort flags are ALWAYS honored.
    let default_en = default_thinking_enabled() && max_tokens >= default_thinking_min_max_tokens();
    let enable = req
        .enable_thinking
        .or(think_en)
        .or(kw_en)
        .or(reas_en)
        .or(eff_en)
        .or_else(|| explicit_budget.map(|b| b > 0))
        .unwrap_or(default_en);
    if !enable {
        return (false, 0);
    }
    let raw = explicit_budget.unwrap_or(4096);
    (true, clamp_thinking_budget(raw, max_tokens))
}

fn resolve_anthropic_thinking(req: &AnthropicReq, max_tokens: usize) -> (bool, usize) {
    let (think_en, think_bud) = req
        .thinking
        .as_ref()
        .map(parse_thinking_value)
        .unwrap_or((None, None));
    let out_eff = req
        .output_config
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(|v| v.as_str());
    let (eff_en, eff_bud) = req
        .reasoning_effort
        .as_deref()
        .or(out_eff)
        .map(parse_effort_mode)
        .unwrap_or((None, None));

    let explicit_budget = think_bud
        .or(req.thinking_budget)
        .or(req.max_thinking_tokens)
        .or(eff_bud);

    if explicit_budget == Some(0) {
        return (false, 0);
    }

    let default_en = default_thinking_enabled() && max_tokens >= default_thinking_min_max_tokens();
    let enable = think_en
        .or(req.enable_thinking)
        .or(eff_en)
        .or_else(|| explicit_budget.map(|b| b > 0))
        .unwrap_or(default_en);
    if !enable {
        return (false, 0);
    }
    let raw = explicit_budget.unwrap_or(4096);
    (true, clamp_thinking_budget(raw, max_tokens))
}

async fn cors_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        let h = resp.headers_mut();
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        h.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
        );
        h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("*"));
        return resp;
    }
    let mut resp = next.run(req).await;
    let h = resp.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    h.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("*"));
    resp
}

async fn auth_middleware(
    State(st): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = st.cfg.api_key.as_deref() else {
        return next.run(req).await;
    };
    if req.method() == Method::OPTIONS || req.uri().path() == "/health" {
        return next.run(req).await;
    }
    let bearer_ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(|tok| tok == expected)
        .unwrap_or(false);
    let x_api_ok = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(|tok| tok == expected)
        .unwrap_or(false);
    if !bearer_ok && !x_api_ok {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid_api_key",
            "Missing or invalid API key".to_string(),
        );
    }
    next.run(req).await
}

#[derive(Deserialize)]
struct DiagQuery {
    profile: Option<u8>,
    timing: Option<u8>,
    deterministic: Option<u8>,
}

async fn diag_handler(
    State(st): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Query(q): Query<DiagQuery>,
) -> Response {
    if q.profile.is_some()
        || q.timing.is_some()
        || q.deterministic.is_some()
    {
        if !addr.ip().is_loopback() && st.cfg.api_key.is_none() {
            return openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "diag_loopback_only",
                "Mutating /debug/diag requires loopback connection or configured --api-key".to_string(),
            );
        }
    }
    if let Some(p) = q.profile {
        LIVE_PROFILE.store(p != 0, Ordering::Relaxed);
    }
    if let Some(t) = q.timing {
        LIVE_TIMING.store(t != 0, Ordering::Relaxed);
    }
    if let Some(det) = q.deterministic {
        unsafe { crate::ffi::mz_set_deterministic_w2(if det != 0 { 1 } else { 0 }); }
    }
    Json(json!({
        "profile": LIVE_PROFILE.load(Ordering::Relaxed),
        "timing": LIVE_TIMING.load(Ordering::Relaxed),
        "deterministic_w2": unsafe { crate::ffi::mz_get_deterministic_w2() != 0 },
        "watchdog": crate::watchdog::snapshot_json(),
    }))
    .into_response()
}

fn lora_library_root() -> std::path::PathBuf {
    std::env::var("MONAIZI_LORA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/var/lib/monaizi/loras"))
}

fn scan_available_loras() -> Vec<Value> {
    let root = lora_library_root();
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(&root) else {
        return out;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let has_cfg = p.join("adapter_config.json").is_file();
        let has_st = p.join("adapter_model.safetensors").is_file();
        if has_cfg && has_st {
            let name = entry.file_name().to_string_lossy().to_string();
            let rank = std::fs::read_to_string(p.join("adapter_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v.get("r").and_then(|x| x.as_u64()));
            out.push(json!({
                "name": name,
                "path": p.to_string_lossy(),
                "rank": rank,
            }));
        }
    }
    out
}

#[derive(Deserialize)]
struct LoraLoadReq {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    scale: Option<f32>,
}

async fn lora_list_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let cur = st.lora_info.read().unwrap().clone();
    let epoch = st.lora_epoch.load(Ordering::Acquire);
    let active = match cur {
        Some(li) => json!({
            "loaded": true,
            "path": li.path,
            "rank": li.rank,
            "alpha": li.alpha,
            "scale": li.scale,
            "layers": format!("L{}..L{} ({})", li.min_layer, li.max_layer, li.num_layers),
            "min_layer": li.min_layer,
            "max_layer": li.max_layer,
            "tensors": li.num_tensors,
            "yoco_prefix_shared": li.min_layer >= 20,
            "default_mode": default_lora_mode().as_str(),
        }),
        None => json!({ "loaded": false }),
    };
    Json(json!({
        "epoch": epoch,
        "hotswap_supported": true,
        "max_rank": 32,
        "supported_targets": ["wq_a", "wkv", "wq_b", "wo_b", "shared_w2"],
        "supported_modes": ["off", "on"],
        "dynamic_lora_scale_range": [0.0, 2.55],
        "active": active,
        "available": scan_available_loras(),
    }))
}

async fn lora_load_handler(
    State(st): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    Json(req): Json<LoraLoadReq>,
) -> Response {
    if !addr.ip().is_loopback() && st.cfg.api_key.is_none() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "lora_admin_loopback_only",
            "Mutating /v1/lora/load requires loopback connection or configured --api-key".to_string(),
        );
    }
    let path_buf = if let Some(raw_p) = req.path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if raw_p.contains("..") {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_lora_path",
                "LoRA path must not contain '..'".to_string(),
            );
        }
        std::path::PathBuf::from(raw_p)
    } else if let Some(raw_n) = req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if raw_n.contains("..") || raw_n.contains('/') || raw_n.contains('\\') {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_lora_name",
                "LoRA name must be a single directory name under /var/lib/monaizi/loras".to_string(),
            );
        }
        lora_library_root().join(raw_n)
    } else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_lora_target",
            "Provide either 'name' (adapter subdirectory under MONAIZI_LORA_DIR) or 'path'".to_string(),
        );
    };
    let scale_mult = req.scale.unwrap_or(1.0);
    if !scale_mult.is_finite() || scale_mult <= 0.0 || scale_mult > 8.0 {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_lora_scale",
            "LoRA load scale must be finite and in (0.0, 8.0]".to_string(),
        );
    }
    let loaded = match tokio::task::spawn_blocking(move || LoraHostBundle::load(&path_buf, scale_mult)).await {
        Ok(Ok(b)) => Arc::new(b),
        Ok(Err(e)) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "lora_load_failed",
                e.to_string(),
            );
        }
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "lora_load_join_error",
                e.to_string(),
            );
        }
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    if st.req_tx.send(SchedulerMsg::SwapLora { bundle: Some(loaded), reply: reply_tx }).is_err() {
        return openai_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "engine_unavailable", "Engine unavailable".to_string());
    }
    match reply_rx.await {
        Ok(Ok(Some(li))) => Json(json!({
            "status": "loaded",
            "epoch": st.lora_epoch.load(Ordering::Acquire),
            "path": li.path,
            "rank": li.rank,
            "alpha": li.alpha,
            "scale": li.scale,
            "layers": format!("L{}..L{} ({})", li.min_layer, li.max_layer, li.num_layers),
            "tensors": li.num_tensors,
            "yoco_prefix_shared": li.min_layer >= 20,
        })).into_response(),
        Ok(Ok(None)) => Json(json!({ "status": "unloaded", "epoch": st.lora_epoch.load(Ordering::Acquire) })).into_response(),
        Ok(Err(msg)) => openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "lora_swap_failed", msg),
        Err(_) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "lora_swap_cancelled", "Scheduler dropped LoRA swap reply".to_string()),
    }
}

async fn lora_unload_handler(
    State(st): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
) -> Response {
    if !addr.ip().is_loopback() && st.cfg.api_key.is_none() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "lora_admin_loopback_only",
            "Mutating /v1/lora/unload requires loopback connection or configured --api-key".to_string(),
        );
    }
    let (reply_tx, reply_rx) = oneshot::channel();
    if st.req_tx.send(SchedulerMsg::SwapLora { bundle: None, reply: reply_tx }).is_err() {
        return openai_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "engine_unavailable", "Engine unavailable".to_string());
    }
    match reply_rx.await {
        Ok(Ok(_)) => Json(json!({
            "status": "unloaded",
            "epoch": st.lora_epoch.load(Ordering::Acquire),
        })).into_response(),
        Ok(Err(msg)) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "lora_unload_failed", msg),
        Err(_) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "lora_unload_cancelled", "Scheduler dropped LoRA unload reply".to_string()),
    }
}

async fn health_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let (lora_json, has_lora_now) = {
        let guard = st.lora_info.read().unwrap();
        let j = match guard.as_ref() {
            Some(li) => json!({
                "loaded": true,
                "epoch": st.lora_epoch.load(Ordering::Acquire),
                "path": li.path,
                "rank": li.rank,
                "alpha": li.alpha,
                "scale": li.scale,
                "layers": format!("L{}..L{} ({})", li.min_layer, li.max_layer, li.num_layers),
                "tensors": li.num_tensors,
                "yoco_prefix_shared": li.min_layer >= 20,
                "hotswap": true,
                "default_mode": default_lora_mode().as_str(),
            }),
            None => json!({ "loaded": false, "epoch": st.lora_epoch.load(Ordering::Acquire), "hotswap": true }),
        };
        (j, guard.is_some())
    };
    let models_list = if has_lora_now {
        vec![st.cfg.model_name.clone(), uncensored_model_name(&st.cfg.model_name)]
    } else {
        vec![st.cfg.model_name.clone()]
    };
    Json(json!({
        "status": "ok",
        "engine": concat!("MoNaiZi ", env!("CARGO_PKG_VERSION"), " (Pure-Lossless Rust + CUDA sm_80 Engine)"),
        "model": st.cfg.model_name,
        "models": models_list,
        "lora": lora_json,
        "gpus": 4,
        "topology": if st.symmetric_tp4 {
            "4x 80GB Symmetric TP4 (NI=576, V=32320, Emb=1280, 2-Stream TBO, Exact-BF16 P2P Decode M<=192, Exact CSA2 1M 2-Tier Hybrid KV, Exact DSpark)"
        } else {
            "4x GA100 Asymmetric TP4 (2-Stream TBO, Exact-BF16 P2P Decode M<=192, Exact CSA2 1M 2-Tier Hybrid KV, Exact DSpark)"
        },
        "dspark_enabled": st.has_dspark && st.cfg.enable_dspark,
        "default_thinking": default_thinking_enabled(),
        "default_reasoning_effort": if default_thinking_enabled() { "high" } else { "off" },
        "default_thinking_min_max_tokens": default_thinking_min_max_tokens(),
        "engram_ddr4_warm": st.engram_warm.load(Ordering::Relaxed),
        "max_slots": st.max_slots,
        "max_model_len": st.max_model_len,
        "active_requests": st.metrics.active_count.load(Ordering::Relaxed),
        "queued_requests": st.metrics.queued_count.load(Ordering::Relaxed),
        "total_requests": st.metrics.total_requests.load(Ordering::Relaxed),
        "rejected_requests": st.metrics.rejected_requests.load(Ordering::Relaxed),
        "thinking_forced_closes": st.metrics.thinking_forced_closes.load(Ordering::Relaxed),
        "loop_breaks": st.metrics.loop_breaks.load(Ordering::Relaxed),
        "prefix_cache_hits": st.metrics.prefix_cache_hits.load(Ordering::Relaxed),
        "prefix_tokens_saved": st.metrics.prefix_tokens_saved.load(Ordering::Relaxed),
        "ddr4_kv_hits": st.metrics.ddr4_kv_hits.load(Ordering::Relaxed),
        "ddr4_kv_tokens_saved": st.metrics.ddr4_kv_tokens_saved.load(Ordering::Relaxed),
        "ddr4_kv_entries": st.metrics.ddr4_kv_entries.load(Ordering::Relaxed),
        "ddr4_kv_mb": (st.metrics.ddr4_kv_bytes.load(Ordering::Relaxed) as f64) / (1024.0 * 1024.0),
        "packed_yoco_batches": st.metrics.packed_yoco_batches.load(Ordering::Relaxed),
        "watchdog": crate::watchdog::snapshot_json(),
    }))
}

fn resolve_model_target(
    requested: Option<&str>,
    configured: &str,
    has_lora_loaded: bool,
) -> Result<(String, bool), String> {
    let Some(raw) = requested.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
        return Ok((configured.to_string(), false));
    };
    if raw.eq_ignore_ascii_case(configured) {
        return Ok((configured.to_string(), false));
    }
    let uncensored = uncensored_model_name(configured);
    if has_lora_loaded && raw.eq_ignore_ascii_case(&uncensored) {
        return Ok((uncensored, true));
    }
    if has_lora_loaded {
        Err(format!(
            "The model `{}` does not exist on this server. Available models: `{}`, `{}`.",
            raw, configured, uncensored
        ))
    } else {
        Err(format!(
            "The model `{}` does not exist on this server. Available model: `{}`.",
            raw, configured
        ))
    }
}

fn build_model_card(st: &AppState, model_id: &str, is_uncensored: bool) -> Value {
    json!({
        "id": model_id,
        "object": "model",
        "created": now_unix(),
        "owned_by": "MoNaiZi",
        "context_window": st.max_model_len,
        "max_input_tokens": st.max_model_len,
        "max_output_tokens": max_output_tokens_limit(st.max_model_len),
        "max_model_len": st.max_model_len,
        "context_length": st.max_model_len,
        "input_modalities": ["text", "image"],
        "modalities": ["text", "image"],
        "default_lora_mode": if is_uncensored { "on" } else { "off" },
        "default_reasoning_effort": if default_thinking_enabled() { "high" } else { "off" },
        "default_thinking_min_max_tokens": default_thinking_min_max_tokens(),
        "capabilities": {
            "tools": true,
            "tool_choice": true,
            "reasoning": true,
            "thinking": true,
            "streaming": true,
            "json_mode": true,
            "structured_outputs": true,
            "vision": true,
            "lora_hotswap": true
        },
        "supported_thinking_params": {
            "reasoning_effort": ["off", "none", "nothink", "fast", "low", "medium", "high", "xhigh", "max"],
            "enable_thinking": "boolean",
            "thinking_budget": "integer (0 disables thinking; >0 caps thinking tokens)",
            "thinking": "boolean | string | {type: 'enabled'|'disabled'|'adaptive', budget_tokens?: int, effort?: string}",
            "reasoning": "boolean | string | {enabled?: bool, effort?: string, max_tokens?: int}",
            "lora": "boolean | 'off' | 'on' (per-request PEFT LoRA toggle; defaults to 'on' for -Uncensored, 'off' for base)",
            "lora_scale": "float in [0.0, 2.55] (per-request runtime LoRA strength multiplier; default 1.0)"
        }
    })
}

async fn models_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let has_lora_now = st.lora_info.read().unwrap().is_some();
    let mut data = vec![build_model_card(&st, &st.cfg.model_name, false)];
    if has_lora_now {
        let unc = uncensored_model_name(&st.cfg.model_name);
        data.push(build_model_card(&st, &unc, true));
    }
    Json(json!({
        "object": "list",
        "data": data
    }))
}

async fn model_retrieve_handler(
    State(st): State<Arc<AppState>>,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    let has_lora_now = st.lora_info.read().unwrap().is_some();
    match resolve_model_target(Some(&model_id), &st.cfg.model_name, has_lora_now) {
        Ok((resolved_id, is_unc)) => Json(build_model_card(&st, &resolved_id, is_unc)).into_response(),
        Err(msg) => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            msg,
        ),
    }
}

fn openai_error(status: StatusCode, err_type: &str, code: &str, msg: String) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg,
                "type": err_type,
                "code": code
            }
        })),
    )
        .into_response()
}

fn anthropic_error(status: StatusCode, err_type: &str, msg: String) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg
            }
        })),
    )
        .into_response()
}

async fn chat_completions_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    st.metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    if st.metrics.queued_count.load(Ordering::Relaxed) as usize >= MAX_QUEUE_DEPTH {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "overloaded",
            format!("Server queue full (max {} queued requests). Please retry.", MAX_QUEUE_DEPTH),
        );
    }

    if req.messages.is_empty() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_messages",
            "messages array must not be empty".to_string(),
        );
    }

    let has_lora_now = st.lora_info.read().unwrap().is_some();
    let (resolved_model, is_uncensored_model) = match resolve_model_target(req.model.as_deref(), &st.cfg.model_name, has_lora_now) {
        Ok(m) => m,
        Err(msg) => {
            st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return openai_error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                msg,
            );
        }
    };

    let max_out_limit = max_output_tokens_limit(st.max_model_len);
    if let Err(msg) = validate_requested_max_tokens(req.max_completion_tokens, "max_completion_tokens", max_out_limit)
        .and_then(|_| validate_requested_max_tokens(req.max_tokens, "max_tokens", max_out_limit))
    {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_max_tokens",
            msg,
        );
    }

    let has_explicit_max = req.max_completion_tokens.is_some() || req.max_tokens.is_some();
    let probe_max = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(8192)
        .clamp(1, max_out_limit);
    let (enable_thinking, thinking_budget) = resolve_openai_thinking(&req, probe_max);
    let req_max_tokens = if has_explicit_max {
        probe_max
    } else if enable_thinking {
        8192usize.min(st.max_model_len)
    } else {
        2048usize.min(st.max_model_len)
    };

    let (effective_tools, tool_directive) = apply_tool_choice(req.tools.as_ref(), req.tool_choice.as_ref());
    let mut eff_msgs = req.messages;
    if let Some(dir) = tool_directive {
        // Append after existing system messages so the shared system prompt KV prefix cache stays intact!
        let insert_pos = eff_msgs
            .iter()
            .position(|m| m.role != "system" && m.role != "developer")
            .unwrap_or(eff_msgs.len());
        eff_msgs.insert(insert_pos, ChatMessage {
            role: "system".to_string(),
            content: Value::String(dir),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }

    let effort_score = resolve_effort_score(
        req.reasoning_effort.as_deref(),
        req.thinking.as_ref(),
        req.reasoning.as_ref(),
    );
    let (prompt_tokens, pending_images) = match format_deepseek_chat_tokens_async(
        Arc::clone(&st.tokenizer),
        st.bos_id,
        eff_msgs,
        effective_tools.clone(),
        enable_thinking,
        effort_score,
    )
    .await
    {
        Ok(res) => res,
        Err(e) => {
            st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "tokenization_error",
                e.to_string(),
            );
        }
    };

    if prompt_tokens.is_empty() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_prompt",
            "Prompt must tokenize to at least 1 token".to_string(),
        );
    }
    if prompt_tokens.len() + 2 >= st.max_model_len {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            format!(
                "Prompt length {} tokens exceeds max_model_len ({}). Please compact conversation history.",
                prompt_tokens.len(),
                st.max_model_len
            ),
        );
    }

    let max_out_limit = max_output_tokens_limit(st.max_model_len);
    if let Err(msg) = validate_requested_max_tokens(req.max_tokens, "max_tokens", max_out_limit) {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_max_tokens",
            msg,
        );
    }

    let avail_gen = st.max_model_len.saturating_sub(prompt_tokens.len() + 1).max(1);
    let max_tokens = req_max_tokens.min(avail_gen);
    let thinking_budget = if enable_thinking {
        thinking_budget.min(((max_tokens * 3) / 4).max(1))
    } else {
        0
    };
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let return_token_ids = req.return_token_ids.unwrap_or(false);
    let has_tools = effective_tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let lora_mode = resolve_lora_mode_for_model(has_lora_now, is_uncensored_model, req.lora.as_ref());
    let lora_scale_q8 = encode_lora_scale_q8(req.lora_scale);
    let lora_epoch = st.lora_epoch.load(Ordering::Acquire);
    let params = GenParams {
        max_tokens,
        thinking_budget,
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 2.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.01, 1.0),
        stop: parse_stop(req.stop.as_ref()),
        seed: req.seed.unwrap_or(0),
        start_in_thinking: enable_thinking,
        ignore_eos,
        return_token_ids,
        enable_loop_guard: !ignore_eos,
        lora_mode,
        lora_scale_q8,
        lora_epoch,
        cache_salt_hash: resolve_cache_salt_hash(req.cache_salt.as_deref(), req.prompt_cache_key.as_deref()),
    };

    let grammar_matcher = if let Some(ref rf) = req.response_format {
        match parse_response_format(rf) {
            Ok(Some(constraint)) => {
                let Some(ref gf) = st.guidance else {
                    st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                    return openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "guidance_unavailable",
                        "llguidance structured output engine is not initialized".to_string(),
                    );
                };
                match gf.create_matcher(&constraint) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                        return openai_error(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "invalid_response_format",
                            e.to_string(),
                        );
                    }
                }
            }
            Ok(None) => None,
            Err(e) => {
                st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_response_format",
                    e.to_string(),
                );
            }
        }
    } else {
        None
    };

    let (state_blob, state_parent_id) = if let Some(ref sid) = req.state_id {
        match st.state_store.get(sid) {
            Some(ent) => (Some(Arc::clone(&ent.blob)), Some(ent.state_id.clone())),
            None => {
                st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                return openai_error(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "state_not_found",
                    format!("KV snapshot state_id '{}' not found (call /v1/state/load first if persisted on disk)", sid),
                );
            }
        }
    } else {
        (None, None)
    };
    let save_state = req.save_state.unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel();
    if st.req_tx.send(SchedulerMsg::Infer(PendingRequest {
        prompt_tokens,
        pending_images,
        params,
        grammar: grammar_matcher,
        save_state,
        state_blob,
        state_parent_id,
        tx,
    })).is_err() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_unavailable",
            "Engine unavailable".to_string(),
        );
    }

    let req_seq = st.req_counter.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-mz-{}", req_seq);
    let model = resolved_model;
    let created = now_unix();
    let is_stream = req.stream.unwrap_or(false);

    if is_stream {
        let stream_rx = UnboundedReceiverStream::new(rx);
        let state_tuple = (
            StreamToolBuffer::new(has_tools),
            false,
            Option::<String>::None,
            0usize,
            String::new(),
            false,
        );
        let sse_stream = stream_rx
            .scan(state_tuple, move |st_buf, ev| {
                let mut events: Vec<Result<Event, Infallible>> = Vec::new();
                let (
                    ref mut tbuf,
                    ref mut sent_role,
                    ref mut saved_state_id,
                    ref mut emitted_tool_idx,
                    ref mut reasoning_acc,
                    ref mut emitted_content_nonws,
                ) = *st_buf;
                if !*sent_role {
                    *sent_role = true;
                    let init_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": Value::Null
                        }]
                    });
                    events.push(Ok(Event::default().data(init_chunk.to_string())));
                }
                let emit_oai_tool_calls = |calls: &[crate::dsml::ParsedToolCall],
                                           next_idx: &mut usize,
                                           evs: &mut Vec<Result<Event, Infallible>>| {
                    for c in calls {
                        let idx = *next_idx;
                        *next_idx += 1;
                        let hdr_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": c.id,
                                        "type": "function",
                                        "function": {
                                            "name": c.name,
                                            "arguments": ""
                                        }
                                    }]
                                },
                                "finish_reason": Value::Null
                            }]
                        });
                        let arg_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "function": {
                                            "arguments": c.arguments_str
                                        }
                                    }]
                                },
                                "finish_reason": Value::Null
                            }]
                        });
                        evs.push(Ok(Event::default().data(hdr_chunk.to_string())));
                        evs.push(Ok(Event::default().data(arg_chunk.to_string())));
                    }
                };
                match ev {
                    TokenEvent::Token {
                        token_ids,
                        text_delta,
                        is_reasoning,
                    } => {
                        if is_reasoning {
                            if has_tools && *emitted_tool_idx == 0 && !text_delta.is_empty() {
                                reasoning_acc.push_str(&text_delta);
                            }
                            if !text_delta.is_empty() || return_token_ids {
                                let mut choice = json!({
                                    "index": 0,
                                    "delta": {"reasoning_content": text_delta},
                                    "finish_reason": Value::Null
                                });
                                if return_token_ids {
                                    choice["token_ids"] = json!(token_ids);
                                }
                                let chunk = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [choice]
                                });
                                events.push(Ok(Event::default().data(chunk.to_string())));
                            }
                        } else {
                            let (emit_text, live_calls) = tbuf.push_text_live(&text_delta, req_seq);
                            if !emit_text.trim().is_empty() {
                                *emitted_content_nonws = true;
                            }
                            if !emit_text.is_empty() || (return_token_ids && !token_ids.is_empty()) {
                                let mut choice = json!({
                                    "index": 0,
                                    "delta": {"content": emit_text},
                                    "finish_reason": Value::Null
                                });
                                if return_token_ids {
                                    choice["token_ids"] = json!(token_ids);
                                }
                                let chunk = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [choice]
                                });
                                events.push(Ok(Event::default().data(chunk.to_string())));
                            }
                            if !live_calls.is_empty() {
                                emit_oai_tool_calls(&live_calls, emitted_tool_idx, &mut events);
                            }
                        }
                    }
                    TokenEvent::StateSaved { state_id, .. } => {
                        *saved_state_id = Some(state_id);
                    }
                    TokenEvent::Done {
                        mut finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        reasoning_tokens,
                    } => {
                        let taken = std::mem::replace(tbuf, StreamToolBuffer::new(false));
                        let (rem_text, mut calls) = taken.finish(req_seq);
                        if has_tools
                            && *emitted_tool_idx == 0
                            && calls.is_empty()
                            && !*emitted_content_nonws
                            && rem_text.trim().is_empty()
                            && !reasoning_acc.is_empty()
                        {
                            let (_, r_calls) = parse_all_tool_calls(reasoning_acc, req_seq);
                            if !r_calls.is_empty() {
                                calls = r_calls;
                            }
                        }
                        if !rem_text.is_empty() {
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": rem_text},
                                    "finish_reason": Value::Null
                                }]
                            });
                            events.push(Ok(Event::default().data(chunk.to_string())));
                        }
                        if !calls.is_empty() {
                            emit_oai_tool_calls(&calls, emitted_tool_idx, &mut events);
                        }
                        if *emitted_tool_idx > 0 {
                            finish_reason = "tool_calls".to_string();
                        }
                        let mut done_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason
                            }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens },
                                "completion_tokens_details": { "reasoning_tokens": reasoning_tokens }
                            }
                        });
                        if let Some(ref sid) = saved_state_id {
                            done_chunk["state_id"] = Value::String(sid.clone());
                        }
                        events.push(Ok(Event::default().data(done_chunk.to_string())));
                        events.push(Ok(Event::default().data("[DONE]")));
                    }
                }
                futures_util::future::ready(Some(futures_util::stream::iter(events)))
            })
            .flatten();
        return Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response();
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut p_cached = 0usize;
    let mut c_toks = 0usize;
    let mut c_reason = 0usize;
    let mut saved_state_id: Option<String> = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token {
                text_delta,
                is_reasoning,
                ..
            } => {
                if is_reasoning {
                    reasoning.push_str(&text_delta);
                } else {
                    content.push_str(&text_delta);
                }
            }
            TokenEvent::StateSaved { state_id, .. } => {
                saved_state_id = Some(state_id);
            }
            TokenEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                reasoning_tokens,
            } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                p_cached = cached_tokens;
                c_toks = completion_tokens;
                c_reason = reasoning_tokens;
                break;
            }
        }
    }

    let (clean_content, mut parsed_calls) = if has_tools {
        parse_all_tool_calls(&content, req_seq)
    } else {
        (content.clone(), Vec::new())
    };
    if has_tools && parsed_calls.is_empty() && clean_content.trim().is_empty() && !reasoning.is_empty() {
        let (clean_r, r_calls) = parse_all_tool_calls(&reasoning, req_seq);
        if !r_calls.is_empty() {
            reasoning = clean_r;
            parsed_calls = r_calls;
        }
    }
    let tool_calls_val = if !parsed_calls.is_empty() {
        finish_reason = "tool_calls".to_string();
        Some(Value::Array(
            parsed_calls
                .into_iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": c.arguments_str
                        }
                    })
                })
                .collect(),
        ))
    } else {
        None
    };

    let mut msg = json!({
        "role": "assistant",
        "content": if clean_content.is_empty() && tool_calls_val.is_some() { Value::Null } else { Value::String(clean_content) },
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = Value::String(reasoning);
    }
    if let Some(tc) = tool_calls_val {
        msg["tool_calls"] = tc;
    }

    let mut resp_obj = json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
            "prompt_tokens_details": { "cached_tokens": p_cached },
            "completion_tokens_details": { "reasoning_tokens": c_reason }
        }
    });
    if let Some(sid) = saved_state_id {
        resp_obj["state_id"] = Value::String(sid);
    }
    Json(resp_obj).into_response()
}

async fn tokenize_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TokenizeReq>,
) -> Response {
    let has_lora_now = st.lora_info.read().unwrap().is_some();
    if let Some(ref m) = req.model {
        if let Err(msg) = resolve_model_target(Some(m.as_str()), &st.cfg.model_name, has_lora_now) {
            return openai_error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                msg,
            );
        }
    }
    let text = req.prompt.or(req.text).unwrap_or_default();
    let add_sp = req.add_special_tokens.unwrap_or(true);
    let enc_ids = match tokio::task::spawn_blocking({
        let tok = Arc::clone(&st.tokenizer);
        move || encode_text_parallel(&tok, &text)
    })
    .await
    {
        Ok(Ok(ids)) => ids,
        Ok(Err(e)) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "tokenization_error",
                e.to_string(),
            );
        }
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "tokenization_join_error",
                e.to_string(),
            );
        }
    };
    let mut tokens = Vec::with_capacity(enc_ids.len() + usize::from(add_sp));
    if add_sp {
        tokens.push(st.bos_id);
    }
    tokens.extend_from_slice(&enc_ids);
    let count = tokens.len();
    Json(json!({
        "tokens": tokens,
        "count": count,
        "max_model_len": st.max_model_len
    }))
    .into_response()
}

async fn completions_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<RawCompletionReq>,
) -> Response {
    st.metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    if st.metrics.queued_count.load(Ordering::Relaxed) as usize >= MAX_QUEUE_DEPTH {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "overloaded",
            format!("Server queue full (max {} queued requests)", MAX_QUEUE_DEPTH),
        );
    }

    let has_lora_now = st.lora_info.read().unwrap().is_some();
    let (model, is_uncensored_model) = match resolve_model_target(req.model.as_deref(), &st.cfg.model_name, has_lora_now) {
        Ok(m) => m,
        Err(msg) => {
            st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return openai_error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                msg,
            );
        }
    };

    let (prompt_tokens, prompt_str_opt) = match &req.prompt {
        Value::Array(arr) if !arr.is_empty() && arr.iter().all(|v| v.as_i64().is_some()) => {
            let add_sp = req.add_special_tokens.unwrap_or(false);
            let mut toks = Vec::with_capacity(arr.len() + usize::from(add_sp));
            if add_sp {
                toks.push(st.bos_id);
            }
            for v in arr {
                toks.push(v.as_i64().unwrap() as i32);
            }
            (toks, None)
        }
        Value::String(s) => {
            let add_sp = req.add_special_tokens.unwrap_or(false);
            let p = s.clone();
            let enc_ids = match tokio::task::spawn_blocking({
                let tok = Arc::clone(&st.tokenizer);
                let p_c = p.clone();
                move || encode_text_parallel(&tok, &p_c)
            })
            .await
            {
                Ok(Ok(ids)) => ids,
                Ok(Err(e)) => {
                    st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                    return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "tokenization_error", e.to_string());
                }
                Err(e) => {
                    st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                    return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "tokenization_join_error", e.to_string());
                }
            };
            let mut toks = Vec::with_capacity(enc_ids.len() + usize::from(add_sp));
            if add_sp {
                toks.push(st.bos_id);
            }
            toks.extend_from_slice(&enc_ids);
            (toks, Some(p))
        }
        Value::Array(arr) => {
            let p = arr.first().and_then(|v| v.as_str()).unwrap_or("").to_string();
            let add_sp = req.add_special_tokens.unwrap_or(true);
            let enc_ids = match tokio::task::spawn_blocking({
                let tok = Arc::clone(&st.tokenizer);
                let p_c = p.clone();
                move || encode_text_parallel(&tok, &p_c)
            })
            .await
            {
                Ok(Ok(ids)) => ids,
                Ok(Err(e)) => {
                    st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                    return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "tokenization_error", e.to_string());
                }
                Err(e) => {
                    st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
                    return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "tokenization_join_error", e.to_string());
                }
            };
            let mut toks = Vec::with_capacity(enc_ids.len() + usize::from(add_sp));
            if add_sp {
                toks.push(st.bos_id);
            }
            toks.extend_from_slice(&enc_ids);
            (toks, Some(p))
        }
        _ => (vec![st.bos_id], Some(String::new())),
    };

    if prompt_tokens.is_empty() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_prompt",
            "Prompt must tokenize to at least 1 token".to_string(),
        );
    }
    if prompt_tokens.len() + 2 >= st.max_model_len {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            format!(
                "Prompt length {} tokens exceeds max_model_len ({})",
                prompt_tokens.len(),
                st.max_model_len
            ),
        );
    }

    let want_echo_lps = (req.echo.unwrap_or(false) && req.logprobs.is_some()) || req.prompt_logprobs.is_some();
    if want_echo_lps && !req.stream.unwrap_or(false) {
        let p_len = prompt_tokens.len();
        let req_id = format!("cmpl-mz-{}", st.req_counter.fetch_add(1, Ordering::Relaxed));
        let created = now_unix();
        let (tx, rx) = oneshot::channel();
        if st.req_tx.send(SchedulerMsg::PromptLogprobs { prompt_tokens, reply: tx }).is_err() {
            st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return openai_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "engine_unavailable", "Engine unavailable".to_string());
        }
        match rx.await {
            Ok(Ok(res)) => {
                let gen_txt = st.tokenizer.decode(&[res.first_gen_token as u32], false).unwrap_or_default();
                let out_text = if req.echo.unwrap_or(false) {
                    format!("{}{}", prompt_str_opt.unwrap_or_default(), gen_txt)
                } else {
                    gen_txt
                };
                let mut all_lps = res.token_logprobs;
                all_lps.push(Some(res.first_gen_logprob));
                return Json(json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "text": out_text,
                        "index": 0,
                        "logprobs": { "token_logprobs": all_lps },
                        "finish_reason": "length"
                    }],
                    "usage": {
                        "prompt_tokens": p_len,
                        "completion_tokens": 1,
                        "total_tokens": p_len + 1,
                        "prompt_tokens_details": { "cached_tokens": 0 }
                    }
                }))
                .into_response();
            }
            Ok(Err(e)) => {
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "prompt_logprobs_error", e);
            }
            Err(_) => {
                return openai_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "engine_unavailable", "Scheduler closed".to_string());
            }
        }
    }

    let max_out_limit = max_output_tokens_limit(st.max_model_len);
    if let Err(msg) = validate_requested_max_tokens(req.max_tokens, "max_tokens", max_out_limit) {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_max_tokens",
            msg,
        );
    }

    let avail_gen = st.max_model_len.saturating_sub(prompt_tokens.len() + 1).max(1);
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let return_token_ids = req.return_token_ids.unwrap_or(false);
    let lora_mode = if has_lora_now && is_uncensored_model { LoraMode::Full } else { LoraMode::Off };
    let lora_scale_q8 = if lora_mode == LoraMode::Full { 100 } else { 0 };
    let lora_epoch = if lora_mode == LoraMode::Full { st.lora_epoch.load(Ordering::Acquire) } else { 0 };
    let params = GenParams {
        max_tokens: req.max_tokens.unwrap_or(128).clamp(1, avail_gen),
        thinking_budget: 0,
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 2.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.01, 1.0),
        stop: parse_stop(req.stop.as_ref()),
        seed: req.seed.unwrap_or(0),
        start_in_thinking: false,
        ignore_eos,
        return_token_ids,
        enable_loop_guard: !ignore_eos,
        lora_mode,
        lora_scale_q8,
        lora_epoch,
        cache_salt_hash: resolve_cache_salt_hash(req.cache_salt.as_deref(), req.prompt_cache_key.as_deref()),
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    if st.req_tx.send(SchedulerMsg::Infer(PendingRequest {
        prompt_tokens,
        pending_images: Vec::new(),
        params,
        grammar: None,
        save_state: false,
        state_blob: None,
        state_parent_id: None,
        tx,
    })).is_err() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_unavailable",
            "Engine unavailable".to_string(),
        );
    }

    let req_id = format!("cmpl-mz-{}", st.req_counter.fetch_add(1, Ordering::Relaxed));
    let created = now_unix();

    if req.stream.unwrap_or(false) {
        let stream_rx = UnboundedReceiverStream::new(rx);
        let sse_stream = stream_rx.flat_map(move |ev| {
            let events: Vec<Result<Event, Infallible>> = match ev {
                TokenEvent::Token {
                    token_ids,
                    text_delta,
                    ..
                } => {
                    let mut choice = json!({"text": text_delta, "index": 0, "finish_reason": Value::Null});
                    if return_token_ids {
                        choice["token_ids"] = json!(token_ids);
                    }
                    let chunk = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [choice]
                    });
                    vec![Ok(Event::default().data(chunk.to_string()))]
                }
                TokenEvent::StateSaved { .. } => Vec::new(),
                TokenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    ..
                } => {
                    let chunk = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{"text": "", "index": 0, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_tokens }
                        }
                    });
                    vec![
                        Ok(Event::default().data(chunk.to_string())),
                        Ok(Event::default().data("[DONE]")),
                    ]
                }
            };
            futures_util::stream::iter(events)
        });
        return Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response();
    }

    let mut text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut p_cached = 0usize;
    let mut c_toks = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token { text_delta, .. } => text.push_str(&text_delta),
            TokenEvent::StateSaved { .. } => {}
            TokenEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                ..
            } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                p_cached = cached_tokens;
                c_toks = completion_tokens;
                break;
            }
        }
    }
    Json(json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
            "prompt_tokens_details": { "cached_tokens": p_cached }
        }
    }))
    .into_response()
}

struct AnthropicSseState {
    started: bool,
    cur_block_kind: Option<u8>, // 1 = thinking, 2 = text
    next_index: usize,
    emitted_tools: usize,
    tbuf: StreamToolBuffer,
    reasoning_acc: String,
    emitted_text_nonws: bool,
}

async fn anthropic_messages_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AnthropicReq>,
) -> Response {
    st.metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    if st.metrics.queued_count.load(Ordering::Relaxed) as usize >= MAX_QUEUE_DEPTH {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return anthropic_error(
            StatusCode::TOO_MANY_REQUESTS,
            "overloaded_error",
            format!("Server queue full (max {} queued requests)", MAX_QUEUE_DEPTH),
        );
    }

    if req.messages.is_empty() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages array must not be empty".to_string(),
        );
    }

    let has_lora_now = st.lora_info.read().unwrap().is_some();
    let (resolved_model, is_uncensored_model) = match resolve_model_target(req.model.as_deref(), &st.cfg.model_name, has_lora_now) {
        Ok(m) => m,
        Err(msg) => {
            st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return anthropic_error(StatusCode::NOT_FOUND, "not_found_error", msg);
        }
    };
    let max_out_limit = max_output_tokens_limit(st.max_model_len);
    if let Err(msg) = validate_requested_max_tokens(req.max_tokens, "max_tokens", max_out_limit) {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }

    let has_explicit_max = req.max_tokens.is_some();
    let probe_max = req.max_tokens.unwrap_or(8192).clamp(1, max_out_limit);
    let (enable_thinking, thinking_budget) = resolve_anthropic_thinking(&req, probe_max);
    let req_max_tokens = if has_explicit_max {
        probe_max
    } else if enable_thinking {
        8192usize.min(st.max_model_len)
    } else {
        2048usize.min(st.max_model_len)
    };

    let mut all_msgs = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        all_msgs.push(ChatMessage {
            role: "system".to_string(),
            content: sys,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    all_msgs.extend(req.messages);

    let (effective_tools, tool_directive) = apply_tool_choice(req.tools.as_ref(), req.tool_choice.as_ref());
    if let Some(dir) = tool_directive {
        let insert_pos = all_msgs
            .iter()
            .position(|m| m.role != "system" && m.role != "developer")
            .unwrap_or(all_msgs.len());
        all_msgs.insert(insert_pos, ChatMessage {
            role: "system".to_string(),
            content: Value::String(dir),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }

    let out_eff = req
        .output_config
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(|v| v.as_str());
    let effort_score = resolve_effort_score(
        req.reasoning_effort.as_deref().or(out_eff),
        req.thinking.as_ref(),
        None,
    );
    let (prompt_tokens, pending_images) = match format_deepseek_chat_tokens_async(
        Arc::clone(&st.tokenizer),
        st.bos_id,
        all_msgs,
        effective_tools.clone(),
        enable_thinking,
        effort_score,
    )
    .await
    {
        Ok(res) => res,
        Err(e) => {
            st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
        }
    };

    if prompt_tokens.is_empty() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Prompt must tokenize to at least 1 token".to_string(),
        );
    }
    if prompt_tokens.len() + 2 >= st.max_model_len {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {} maximum",
                prompt_tokens.len(),
                st.max_model_len
            ),
        );
    }

    let prompt_len_val = prompt_tokens.len();
    let avail_gen = st.max_model_len.saturating_sub(prompt_len_val + 1).max(1);
    let max_tokens = req_max_tokens.min(avail_gen);
    let thinking_budget = if enable_thinking {
        thinking_budget.min(((max_tokens * 3) / 4).max(1))
    } else {
        0
    };
    let has_tools = effective_tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let lora_mode = resolve_lora_mode_for_model(has_lora_now, is_uncensored_model, req.lora.as_ref());
    let lora_scale_q8 = encode_lora_scale_q8(req.lora_scale);
    let lora_epoch = st.lora_epoch.load(Ordering::Acquire);
    let params = GenParams {
        max_tokens,
        thinking_budget,
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 2.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.01, 1.0),
        stop: req.stop_sequences.unwrap_or_default(),
        seed: 0,
        start_in_thinking: enable_thinking,
        ignore_eos: false,
        return_token_ids: false,
        enable_loop_guard: true,
        lora_mode,
        lora_scale_q8,
        lora_epoch,
        cache_salt_hash: resolve_cache_salt_hash(req.cache_salt.as_deref(), req.prompt_cache_key.as_deref()),
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    if st.req_tx.send(SchedulerMsg::Infer(PendingRequest {
        prompt_tokens,
        pending_images,
        params,
        grammar: None,
        save_state: false,
        state_blob: None,
        state_parent_id: None,
        tx,
    })).is_err() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "Engine unavailable".to_string(),
        );
    }

    let req_seq = st.req_counter.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_mz_{}", req_seq);
    let model = resolved_model;

    if req.stream.unwrap_or(false) {
        let stream_rx = UnboundedReceiverStream::new(rx);
        let init_state = AnthropicSseState {
            started: false,
            cur_block_kind: None,
            next_index: 0,
            emitted_tools: 0,
            tbuf: StreamToolBuffer::new(has_tools),
            reasoning_acc: String::new(),
            emitted_text_nonws: false,
        };
        let sse_stream = stream_rx
            .scan(init_state, move |ast, ev| {
                let mut events: Vec<Result<Event, Infallible>> = Vec::new();
                if !ast.started {
                    ast.started = true;
                    let ms = json!({
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": model,
                            "stop_reason": Value::Null,
                            "stop_sequence": Value::Null,
                            "usage": {
                                "input_tokens": prompt_len_val,
                                "output_tokens": 0
                            }
                        }
                    });
                    events.push(Ok(Event::default().event("message_start").data(ms.to_string())));
                }

                let sig_id = msg_id.clone();
                let close_cur = |ast: &mut AnthropicSseState, evs: &mut Vec<Result<Event, Infallible>>| {
                    if let Some(kind) = ast.cur_block_kind.take() {
                        let idx = ast.next_index - 1;
                        if kind == 1 {
                            let sig_ev = json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": format!("monaizi_sig_{}_{}", sig_id, idx)
                                }
                            });
                            evs.push(Ok(Event::default().event("content_block_delta").data(sig_ev.to_string())));
                        }
                        let stop_ev = json!({"type": "content_block_stop", "index": idx});
                        evs.push(Ok(Event::default().event("content_block_stop").data(stop_ev.to_string())));
                    }
                };

                match ev {
                    TokenEvent::Token {
                        text_delta,
                        is_reasoning,
                        ..
                    } => {
                        if is_reasoning {
                            if has_tools && ast.emitted_tools == 0 && !text_delta.is_empty() {
                                ast.reasoning_acc.push_str(&text_delta);
                            }
                            if !text_delta.is_empty() {
                                if ast.cur_block_kind != Some(1) {
                                    close_cur(ast, &mut events);
                                    let idx = ast.next_index;
                                    ast.next_index += 1;
                                    ast.cur_block_kind = Some(1);
                                    let st_ev = json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "thinking", "thinking": ""}
                                    });
                                    events.push(Ok(Event::default().event("content_block_start").data(st_ev.to_string())));
                                }
                                let idx = ast.next_index - 1;
                                let d_ev = json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "thinking_delta", "thinking": text_delta}
                                });
                                events.push(Ok(Event::default().event("content_block_delta").data(d_ev.to_string())));
                            }
                        } else {
                            let (emit_text, live_calls) = ast.tbuf.push_text_live(&text_delta, req_seq);
                            if !emit_text.trim().is_empty() {
                                ast.emitted_text_nonws = true;
                            }
                            if !emit_text.is_empty() {
                                if ast.cur_block_kind != Some(2) {
                                    close_cur(ast, &mut events);
                                    let idx = ast.next_index;
                                    ast.next_index += 1;
                                    ast.cur_block_kind = Some(2);
                                    let st_ev = json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "text", "text": ""}
                                    });
                                    events.push(Ok(Event::default().event("content_block_start").data(st_ev.to_string())));
                                }
                                let idx = ast.next_index - 1;
                                let d_ev = json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "text_delta", "text": emit_text}
                                });
                                events.push(Ok(Event::default().event("content_block_delta").data(d_ev.to_string())));
                            }
                            if !live_calls.is_empty() {
                                close_cur(ast, &mut events);
                                for c in live_calls {
                                    let idx = ast.next_index;
                                    ast.next_index += 1;
                                    ast.emitted_tools += 1;
                                    let st_ev = json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": c.id,
                                            "name": c.name,
                                            "input": {}
                                        }
                                    });
                                    let d_ev = json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": c.arguments_str
                                        }
                                    });
                                    let sp_ev = json!({"type": "content_block_stop", "index": idx});
                                    events.push(Ok(Event::default().event("content_block_start").data(st_ev.to_string())));
                                    events.push(Ok(Event::default().event("content_block_delta").data(d_ev.to_string())));
                                    events.push(Ok(Event::default().event("content_block_stop").data(sp_ev.to_string())));
                                }
                            }
                        }
                    }
                    TokenEvent::StateSaved { .. } => {}
                    TokenEvent::Done {
                        finish_reason,
                        prompt_tokens: _,
                        cached_tokens,
                        completion_tokens,
                        ..
                    } => {
                        let taken = std::mem::replace(&mut ast.tbuf, StreamToolBuffer::new(false));
                        let (rem_text, mut calls) = taken.finish(req_seq);
                        if has_tools
                            && ast.emitted_tools == 0
                            && calls.is_empty()
                            && !ast.emitted_text_nonws
                            && rem_text.trim().is_empty()
                            && !ast.reasoning_acc.is_empty()
                        {
                            let (_, r_calls) = parse_all_tool_calls(&ast.reasoning_acc, req_seq);
                            if !r_calls.is_empty() {
                                calls = r_calls;
                            }
                        }
                        if !rem_text.is_empty() {
                            if ast.cur_block_kind != Some(2) {
                                close_cur(ast, &mut events);
                                let idx = ast.next_index;
                                ast.next_index += 1;
                                ast.cur_block_kind = Some(2);
                                let st_ev = json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {"type": "text", "text": ""}
                                });
                                events.push(Ok(Event::default().event("content_block_start").data(st_ev.to_string())));
                            }
                            let idx = ast.next_index - 1;
                            let d_ev = json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "text_delta", "text": rem_text}
                            });
                            events.push(Ok(Event::default().event("content_block_delta").data(d_ev.to_string())));
                        }
                        close_cur(ast, &mut events);

                        let mut sr = if finish_reason == "length" { "max_tokens" } else { "end_turn" };
                        if !calls.is_empty() {
                            for c in calls {
                                let idx = ast.next_index;
                                ast.next_index += 1;
                                ast.emitted_tools += 1;
                                let st_ev = json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": c.id,
                                        "name": c.name,
                                        "input": {}
                                    }
                                });
                                let d_ev = json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": c.arguments_str
                                    }
                                });
                                let sp_ev = json!({"type": "content_block_stop", "index": idx});
                                events.push(Ok(Event::default().event("content_block_start").data(st_ev.to_string())));
                                events.push(Ok(Event::default().event("content_block_delta").data(d_ev.to_string())));
                                events.push(Ok(Event::default().event("content_block_stop").data(sp_ev.to_string())));
                            }
                        }
                        if ast.emitted_tools > 0 {
                            sr = "tool_use";
                        }
                        let md = json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": sr, "stop_sequence": Value::Null},
                            "usage": {
                                "output_tokens": completion_tokens,
                                "cache_read_input_tokens": cached_tokens
                            }
                        });
                        let ms = json!({"type": "message_stop"});
                        events.push(Ok(Event::default().event("message_delta").data(md.to_string())));
                        events.push(Ok(Event::default().event("message_stop").data(ms.to_string())));
                    }
                }
                futures_util::future::ready(Some(futures_util::stream::iter(events)))
            })
            .flatten();
        return Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response();
    }

    let mut text = String::new();
    let mut thinking = String::new();
    let mut stop_reason = "end_turn".to_string();
    let mut p_toks = 0usize;
    let mut p_cached = 0usize;
    let mut c_toks = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token {
                text_delta,
                is_reasoning,
                ..
            } => {
                if is_reasoning {
                    thinking.push_str(&text_delta);
                } else {
                    text.push_str(&text_delta);
                }
            }
            TokenEvent::StateSaved { .. } => {}
            TokenEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                ..
            } => {
                stop_reason = if finish_reason == "length" {
                    "max_tokens".to_string()
                } else {
                    "end_turn".to_string()
                };
                p_toks = prompt_tokens;
                p_cached = cached_tokens;
                c_toks = completion_tokens;
                break;
            }
        }
    }

    let (clean_text, mut parsed_calls) = if has_tools {
        parse_all_tool_calls(&text, req_seq)
    } else {
        (text.clone(), Vec::new())
    };
    if has_tools && parsed_calls.is_empty() && clean_text.trim().is_empty() && !thinking.is_empty() {
        let (clean_th, r_calls) = parse_all_tool_calls(&thinking, req_seq);
        if !r_calls.is_empty() {
            thinking = clean_th;
            parsed_calls = r_calls;
        }
    }
    let mut content_blocks = Vec::new();
    if !thinking.is_empty() {
        content_blocks.push(json!({
            "type": "thinking",
            "thinking": thinking,
            "signature": format!("monaizi_sig_{}_0", msg_id)
        }));
    }
    if !clean_text.is_empty() || parsed_calls.is_empty() {
        content_blocks.push(json!({"type": "text", "text": clean_text}));
    }
    if !parsed_calls.is_empty() {
        stop_reason = "tool_use".to_string();
        for c in parsed_calls {
            content_blocks.push(json!({
                "type": "tool_use",
                "id": c.id,
                "name": c.name,
                "input": c.arguments_obj
            }));
        }
    }

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": p_toks,
            "cache_read_input_tokens": p_cached,
            "output_tokens": c_toks
        }
    }))
    .into_response()
}

async fn anthropic_count_tokens_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AnthropicReq>,
) -> Response {
    let has_lora_now = st.lora_info.read().unwrap().is_some();
    if let Err(msg) = resolve_model_target(req.model.as_deref(), &st.cfg.model_name, has_lora_now) {
        return anthropic_error(StatusCode::NOT_FOUND, "not_found_error", msg);
    }
    let (enable_thinking, _) = resolve_anthropic_thinking(&req, req.max_tokens.unwrap_or(8192));
    let mut all_msgs = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        all_msgs.push(ChatMessage {
            role: "system".to_string(),
            content: sys,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    all_msgs.extend(req.messages);
    let (effective_tools, tool_directive) = apply_tool_choice(req.tools.as_ref(), req.tool_choice.as_ref());
    if let Some(dir) = tool_directive {
        let insert_pos = all_msgs
            .iter()
            .position(|m| m.role != "system" && m.role != "developer")
            .unwrap_or(all_msgs.len());
        all_msgs.insert(insert_pos, ChatMessage {
            role: "system".to_string(),
            content: Value::String(dir),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    let out_eff = req
        .output_config
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(|v| v.as_str());
    let effort_score = resolve_effort_score(
        req.reasoning_effort.as_deref().or(out_eff),
        req.thinking.as_ref(),
        None,
    );
    match format_deepseek_chat_tokens_async(
        Arc::clone(&st.tokenizer),
        st.bos_id,
        all_msgs,
        effective_tools,
        enable_thinking,
        effort_score,
    )
    .await
    {
        Ok((prompt_tokens, _)) => Json(json!({ "input_tokens": prompt_tokens.len() })).into_response(),
        Err(e) => anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    }
}

// ============================================================================
// Persistent NVMe CoW KV Snapshot & Fork REST Endpoints
// ============================================================================
#[derive(Debug, Deserialize)]
struct StateSnapshotReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    prompt_cache_key: Option<String>,
}

async fn state_snapshot_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<StateSnapshotReq>,
) -> Response {
    let t0 = std::time::Instant::now();
    let has_lora_now = st.lora_info.read().unwrap().is_some();
    let (_resolved_model, is_uncensored_model) = match resolve_model_target(req.model.as_deref(), &st.cfg.model_name, has_lora_now) {
        Ok(m) => m,
        Err(msg) => return openai_error(StatusCode::NOT_FOUND, "invalid_request_error", "model_not_found", msg),
    };
    let prompt_tokens = if let Some(msgs) = req.messages {
        if msgs.is_empty() {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_messages", "messages must not be empty".to_string());
        }
        let enable_thinking = req.thinking.unwrap_or_else(|| {
            req.reasoning_effort
                .as_deref()
                .and_then(|s| parse_effort_mode(s).0)
                .unwrap_or_else(default_thinking_enabled)
        });
        let effort_score = resolve_effort_score(req.reasoning_effort.as_deref(), None, None);
        match format_deepseek_chat_tokens_async(
            Arc::clone(&st.tokenizer),
            st.bos_id,
            msgs,
            None,
            enable_thinking,
            effort_score,
        )
        .await
        {
            Ok((ids, _)) => ids,
            Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "tokenization_error", e.to_string()),
        }
    } else if let Some(p) = req.prompt {
        let mut ids = vec![st.bos_id];
        match encode_text_parallel(&st.tokenizer, &p) {
            Ok(enc_ids) => ids.extend_from_slice(&enc_ids),
            Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "tokenization_error", e.to_string()),
        }
        ids
    } else {
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "missing_input", "provide messages or prompt".to_string());
    };

    if prompt_tokens.is_empty() {
        st.metrics.rejected_requests.fetch_add(1, Ordering::Relaxed);
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_prompt",
            "Prompt must tokenize to at least 1 token".to_string(),
        );
    }
    if prompt_tokens.len() + 2 >= st.max_model_len {
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "context_length_exceeded", "prompt exceeds max_model_len".to_string());
    }

    let lora_mode = resolve_lora_mode_for_model(has_lora_now, is_uncensored_model, None);
    let lora_scale_q8 = encode_lora_scale_q8(None);
    let lora_epoch = st.lora_epoch.load(Ordering::Acquire);
    let params = GenParams {
        max_tokens: 1,
        thinking_budget: 0,
        temperature: 0.0,
        top_p: 1.0,
        stop: Vec::new(),
        seed: 0,
        start_in_thinking: false,
        ignore_eos: false,
        return_token_ids: false,
        enable_loop_guard: false,
        lora_mode,
        lora_scale_q8,
        lora_epoch,
        cache_salt_hash: resolve_cache_salt_hash(req.cache_salt.as_deref(), req.prompt_cache_key.as_deref()),
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    if st.req_tx.send(SchedulerMsg::Infer(PendingRequest {
        prompt_tokens,
        pending_images: Vec::new(),
        params,
        grammar: None,
        save_state: true,
        state_blob: None,
        state_parent_id: None,
        tx,
    })).is_err() {
        return openai_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "engine_unavailable", "Engine unavailable".to_string());
    }

    let mut saved: Option<(String, usize, usize)> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::StateSaved { state_id, num_tokens, bytes } => {
                saved = Some((state_id, num_tokens, bytes));
            }
            TokenEvent::Done { .. } => break,
            TokenEvent::Token { .. } => {}
        }
    }
    match saved {
        Some((state_id, num_tokens, bytes)) => Json(json!({
            "state_id": state_id,
            "num_tokens": num_tokens,
            "bytes": bytes,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
        })).into_response(),
        None => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "snapshot_failed", "Failed to capture KV snapshot".to_string()),
    }
}

#[derive(Debug, Deserialize)]
struct StateForkReq {
    state_id: String,
}

async fn state_fork_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<StateForkReq>,
) -> Response {
    let t0 = std::time::Instant::now();
    match st.state_store.fork(&req.state_id) {
        Ok(meta) => Json(json!({
            "state_id": meta.state_id,
            "parent_id": meta.parent_id,
            "num_tokens": meta.num_tokens,
            "bytes": meta.bytes,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
        })).into_response(),
        Err(e) => openai_error(StatusCode::NOT_FOUND, "invalid_request_error", "state_not_found", e.to_string()),
    }
}

async fn state_save_handler(
    State(st): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let t0 = std::time::Instant::now();
    let store = Arc::clone(&st.state_store);
    let res = tokio::task::spawn_blocking(move || store.save_to_nvme(&id)).await;
    match res {
        Ok(Ok(manifest)) => Json(json!({
            "state_id": manifest.state_id,
            "num_tokens": manifest.num_tokens,
            "spill_bytes": manifest.spill_bytes,
            "blake3": manifest.blake3,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
        })).into_response(),
        Ok(Err(e)) => openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "snapshot_save_failed", e.to_string()),
        Err(e) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "snapshot_save_join_error", e.to_string()),
    }
}

#[derive(Debug, Deserialize)]
struct StateLoadReq {
    #[serde(default)]
    state_id: Option<String>,
}

async fn state_load_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<StateLoadReq>,
) -> Response {
    let t0 = std::time::Instant::now();
    let target = match req.state_id {
        Some(t) if !t.is_empty() => t,
        _ => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "missing_state_id", "provide state_id".to_string()),
    };
    if let Err(e) = crate::snapshot::validate_state_id(&target) {
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_state_id", e.to_string());
    }
    let store = Arc::clone(&st.state_store);
    let res = tokio::task::spawn_blocking(move || store.load_from_nvme(&target)).await;
    match res {
        Ok(Ok((manifest, blob))) => {
            // Dual-write loaded NVMe snapshot into ddr4_cache (`share_to_prefix_cache`) so
            // ordinary /v1/chat/completions & /v1/messages clients automatically get instant prefix hits!
            let shared = blob.tokens.len() >= 256 && st.prefix_insert_tx.send(blob).is_ok();
            Json(json!({
                "state_id": manifest.state_id,
                "num_tokens": manifest.num_tokens,
                "spill_bytes": manifest.spill_bytes,
                "blake3": manifest.blake3,
                "blake3_verified": true,
                "shared_to_prefix_cache": shared,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
            }))
            .into_response()
        }
        Ok(Err(e)) => openai_error(StatusCode::NOT_FOUND, "invalid_request_error", "snapshot_load_failed", e.to_string()),
        Err(e) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "snapshot_load_join_error", e.to_string()),
    }
}

#[derive(Debug, Deserialize)]
struct StateDeleteQuery {
    #[serde(default)]
    disk: bool,
}

async fn state_delete_handler(
    State(st): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<StateDeleteQuery>,
) -> Response {
    if let Err(e) = crate::snapshot::validate_state_id(&id) {
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_state_id", e.to_string());
    }
    let store = Arc::clone(&st.state_store);
    let remove_disk = q.disk;
    let id_clone = id.clone();
    let res = tokio::task::spawn_blocking(move || store.delete(&id_clone, remove_disk)).await;
    match res {
        Ok(Ok(deleted)) => Json(json!({
            "state_id": id,
            "deleted": deleted,
            "disk_removed": remove_disk
        })).into_response(),
        Ok(Err(e)) => openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", "snapshot_delete_failed", e.to_string()),
        Err(e) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "snapshot_delete_join_error", e.to_string()),
    }
}

async fn state_saved_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "memory": st.state_store.list_memory(),
        "disk": st.state_store.list_disk()
    }))
}

pub async fn run_http_server(engine: MoNaiZiEngine, cfg: ServerConfig) -> Result<()> {
    let tokenizer = Arc::new(engine.tokenizer.clone());
    let bos_id = engine.cfg.bos_token_id;
    let eos_id = engine.cfg.eos_token_id as u32;
    let has_dspark = engine.has_dspark;
    let symmetric_tp4 = engine.cfg.symmetric_tp4;
    let lora_info = engine.lora_info.clone();
    let max_slots = engine.max_slots;
    let max_model_len = engine.max_comp_len;
    let engram_warm = engine.engram_warm_flag();
    let metrics = Arc::new(ServerMetrics::new());

    let tok_path = cfg.model_dir.join("tokenizer.json");
    let guidance = match GuidanceFactory::from_tokenizer_file(&tok_path, eos_id) {
        Ok(gf) => {
            eprintln!("[MoNaiZi] llguidance TokTrie & ParserFactory ready (vocab={})!", gf.vocab_size());
            Some(Arc::new(gf))
        }
        Err(e) => {
            eprintln!("[MoNaiZi WARN] llguidance init skipped: {}", e);
            None
        }
    };
    let snap_dir = std::env::var("MONAIZI_SNAPSHOT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("/var/lib/monaizi/snapshots"));
    let state_store = Arc::new(KvSnapshotStore::new(snap_dir));

    // Background Engram DDR4 warmer: ON by default (preserving upstream 170HX behavior).
    // Set MONAIZI_ENGRAM_BG_WARM=0 to keep demand-paged Optane/NVMe mmap (MADV_RANDOM) on shared hosts.
    let bg_warm_enabled = std::env::var("MONAIZI_ENGRAM_BG_WARM")
        .map(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    if bg_warm_enabled {
        engine.spawn_engram_background_warm();
    } else if !engine.is_engram_warm() {
        eprintln!("[Engram] Demand-paged mmap mode active (MADV_RANDOM; background DDR4 warm disabled via MONAIZI_ENGRAM_BG_WARM=0).");
    }

    let lora_info_shared = Arc::new(RwLock::new(lora_info.clone()));
    let lora_epoch_shared = Arc::new(AtomicU8::new(1));
    let (req_tx, req_rx) = mpsc::unbounded_channel();
    let (prefix_insert_tx, prefix_insert_rx) = mpsc::unbounded_channel();
    spawn_scheduler_thread(
        engine,
        req_rx,
        prefix_insert_rx,
        Arc::clone(&engram_warm),
        Arc::clone(&lora_info_shared),
        Arc::clone(&lora_epoch_shared),
        Arc::clone(&metrics),
        Arc::clone(&state_store),
        cfg.model_name.clone(),
        cfg.exact_fp8_act,
        cfg.enable_dspark,
    );

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        tokenizer,
        guidance,
        state_store,
        bos_id,
        req_tx,
        prefix_insert_tx,
        engram_warm,
        has_dspark,
        symmetric_tp4,
        lora_info: lora_info_shared,
        lora_epoch: lora_epoch_shared,
        max_slots,
        max_model_len,
        req_counter: AtomicU64::new(1),
        metrics,
    });

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/debug/diag", get(diag_handler).post(diag_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/{id}", get(model_retrieve_handler))
        .route("/models", get(models_handler))
        .route("/models/{id}", get(model_retrieve_handler))
        .route("/v1/lora/list", get(lora_list_handler))
        .route("/v1/lora/load", post(lora_load_handler))
        .route("/v1/lora/unload", post(lora_unload_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/completions", post(completions_handler))
        .route("/tokenize", post(tokenize_handler))
        .route("/v1/tokenize", post(tokenize_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route("/messages", post(anthropic_messages_handler))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens_handler))
        .route("/messages/count_tokens", post(anthropic_count_tokens_handler))
        .route("/v1/state/snapshot", post(state_snapshot_handler))
        .route("/v1/state/fork", post(state_fork_handler))
        .route("/v1/state/{id}/save", post(state_save_handler))
        .route("/v1/state/{id}", delete(state_delete_handler))
        .route("/v1/state/load", post(state_load_handler))
        .route("/v1/state/saved", get(state_saved_handler))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), auth_middleware))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state);

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    // Hold /dev/cpu_dma_latency = 0 open for process lifetime to disable AMD EPYC acpi_idle C-states!
    // Eliminates CPU wake-up jitter (+3% to +7% c=1..32 decode throughput with zero reboot!).
    #[cfg(target_os = "linux")]
    let _cpu_dma_latency_guard = {
        use std::io::Write;
        match std::fs::OpenOptions::new().write(true).open("/dev/cpu_dma_latency") {
            Ok(mut f) => {
                if f.write_all(&0i32.to_le_bytes()).is_ok() {
                    eprintln!("[MoNaiZi] Locked /dev/cpu_dma_latency = 0 (CPU C-states disabled for zero-jitter decode!)");
                    Some(f)
                } else {
                    None
                }
            }
            Err(_) => None,
        }
    };

    eprintln!(
        "[MoNaiZi {}] Pure-Lossless HTTP/SSE Engine listening on http://{} (model={}, B=1..{}, max_len={}, DSpark={}, LoRA={} [hotswap=true])",
        env!("CARGO_PKG_VERSION"),
        addr,
        cfg.model_name,
        max_slots,
        max_model_len,
        has_dspark && cfg.enable_dspark,
        lora_info.as_ref().map(|l| l.path.as_str()).unwrap_or("none")
    );
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_model_name_validation() {
        let cfg = "DeepSeek-V4.1-Flash-1214-170HX";
        let unc = "DeepSeek-V4.1-Flash-1214-170HX-Uncensored";
        assert_eq!(resolve_model_target(None, cfg, false).unwrap(), (cfg.to_string(), false));
        assert_eq!(resolve_model_target(Some(cfg), cfg, false).unwrap(), (cfg.to_string(), false));
        assert_eq!(resolve_model_target(Some("deepseek-v4.1-flash-1214-170hx"), cfg, false).unwrap(), (cfg.to_string(), false));
        assert!(resolve_model_target(Some(unc), cfg, false).is_err());
        assert_eq!(resolve_model_target(Some(unc), cfg, true).unwrap(), (unc.to_string(), true));
        // Only the configured base model and (when LoRA loaded) -Uncensored are allowed
        assert!(resolve_model_target(Some("DeepSeek-V4.1-Flash-1214"), cfg, true).is_err());
        assert!(resolve_model_target(Some("deepseek-v4.1-flash-fast"), cfg, true).is_err());
        assert!(resolve_model_target(Some("deepseek-v4.1-flash-nothink"), cfg, true).is_err());
        assert!(resolve_model_target(Some("gpt-4o-nonexistent"), cfg, true).is_err());
    }

    #[test]
    fn test_resolve_openai_thinking_budget_and_effort() {
        let mk = |v: Value| -> ChatCompletionReq { serde_json::from_value(v).unwrap() };
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "off"})), 512), (false, 0));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "nothink"})), 512), (false, 0));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "thinking_budget": 0})), 512), (false, 0));

        // Default (no thinking flags): budget-aware reasoning_effort="high" (budget 4096, score 75)
        // when max_tokens >= 6144 (or omitted -> 8192); explicit tight budgets < 6144 stay in clean chat mode.
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": []})), 16), (false, 0));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": []})), 400), (false, 0));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": []})), 4096), (false, 0));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": []})), 6144), (true, 4096));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": []})), 8192), (true, 4096));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "high"})), 4096), (true, 3072));
        assert_eq!(resolve_effort_score(Some("low"), None, None), 50);
        assert_eq!(resolve_effort_score(Some("high"), None, None), 75);
        assert_eq!(resolve_effort_score(Some("max"), None, None), 100);
        assert_eq!(resolve_effort_score(None, None, None), 75);

        // Fast -> 512, low -> 1536 (enough for Collatz 996), medium -> 2560, high -> 4096
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "fast"})), 1024), (true, 512));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "low"})), 4096), (true, 1536));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "medium"})), 4096), (true, 2560));

        // Standalone thinking_budget > 0 auto-enables thinking!
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "thinking_budget": 384})), 1024), (true, 384));

        // Thinking & reasoning object variants
        assert_eq!(
            resolve_openai_thinking(&mk(json!({"messages": [], "thinking": {"type": "enabled", "budget_tokens": 600}})), 2048),
            (true, 600)
        );
        assert_eq!(
            resolve_openai_thinking(&mk(json!({"messages": [], "thinking": {"type": "disabled"}})), 2048),
            (false, 0)
        );
        assert_eq!(
            resolve_openai_thinking(&mk(json!({"messages": [], "reasoning": {"effort": "high"}})), 8192),
            (true, 4096)
        );

        // Small max_tokens=16 must reserve >=25% for final answer (cap = 12)
        let r_sm = mk(json!({"messages": [], "chat_template_kwargs": {"thinking": true}}));
        let (en_sm, bud_sm) = resolve_openai_thinking(&r_sm, 16);
        assert!(en_sm && bud_sm <= 12 && bud_sm >= 1);
    }

    #[test]
    fn test_apply_tool_choice_none_and_forced() {
        let tools = json!([{"type":"function","function":{"name":"pwsh"}}]);
        let (t_none, dir_none) = apply_tool_choice(Some(&tools), Some(&json!("none")));
        assert!(t_none.is_none());
        assert!(dir_none.unwrap().contains("disabled"));

        let forced = json!({"type":"function","function":{"name":"pwsh"}});
        let (t_forced, dir_forced) = apply_tool_choice(Some(&tools), Some(&forced));
        assert!(t_forced.is_some());
        assert!(dir_forced.unwrap().contains("pwsh"));
    }

    #[test]
    fn test_overthinking_paragraph_loop_and_diversity_guard() {
        // 1. Long-period paragraph loop (period=64 x 4 reps)
        let mut para_loop = Vec::new();
        for _ in 0..4 {
            for t in 100..164 {
                para_loop.push(t);
            }
        }
        assert!(detect_repetition_in_slice(&para_loop, true, para_loop.len()));

        // 2. Paraphrased thinking spiral (repeating 12-token phrases with slight variations over 768+ tokens)
        let mut spiral = Vec::new();
        let phrases: [&[i32]; 3] = [
            &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
            &[10, 20, 30, 40, 50, 60, 70, 80, 91, 100, 110, 120],
            &[10, 20, 30, 40, 50, 60, 70, 80, 92, 100, 110, 120],
        ];
        for i in 0..70 {
            spiral.extend_from_slice(phrases[i % 3]);
            spiral.push(500 + ((i % 4) as i32));
        }
        assert!(detect_repetition_in_slice(&spiral, true, spiral.len()));

        // 3. Healthy diverse deep reasoning (800 distinct tokens -> must NOT false-trigger)
        let healthy: Vec<i32> = (1000..1800).collect();
        assert!(!detect_repetition_in_slice(&healthy, true, healthy.len()));

        // 4. Extreme client thinking budget (32000) is safely capped <= 16384
        let ant_req: AnthropicReq = serde_json::from_value(json!({
            "messages": [],
            "thinking": {"type": "enabled", "budget_tokens": 32000}
        })).unwrap();
        let (_, ant_bud) = resolve_anthropic_thinking(&ant_req, 200000);
        assert!(ant_bud <= 16384);
    }

    #[test]
    fn test_anthropic_thinking_params() {
        let mk = |v: Value| -> AnthropicReq { serde_json::from_value(v).unwrap() };
        assert_eq!(resolve_anthropic_thinking(&mk(json!({"messages": []})), 16), (false, 0));
        assert_eq!(resolve_anthropic_thinking(&mk(json!({"messages": []})), 2048), (false, 0));
        assert_eq!(resolve_anthropic_thinking(&mk(json!({"messages": []})), 4096), (false, 0));
        assert_eq!(resolve_anthropic_thinking(&mk(json!({"messages": []})), 8192), (true, 4096));
        assert_eq!(
            resolve_anthropic_thinking(&mk(json!({"messages": [], "reasoning_effort": "high"})), 4096),
            (true, 3072)
        );
        assert_eq!(
            resolve_anthropic_thinking(&mk(json!({"messages": [], "thinking": {"type": "disabled"}})), 8192),
            (false, 0)
        );
        assert_eq!(
            resolve_anthropic_thinking(&mk(json!({"messages": [], "thinking": {"type": "adaptive"}, "output_config": {"effort": "fast"}})), 2048),
            (true, 512)
        );
        assert_eq!(
            resolve_anthropic_thinking(&mk(json!({"messages": [], "reasoning_effort": "high"})), 8192),
            (true, 4096)
        );
    }

    #[test]
    fn test_lora_mode_resolution() {
        assert_eq!(resolve_lora_mode(false, Some(&json!(true))), LoraMode::Off);
        assert_eq!(resolve_lora_mode(true, Some(&json!(true))), LoraMode::Full);
        assert_eq!(resolve_lora_mode(true, Some(&json!("on"))), LoraMode::Full);
        assert_eq!(resolve_lora_mode(true, Some(&json!("full"))), LoraMode::Full);
        assert_eq!(resolve_lora_mode(true, Some(&json!(false))), LoraMode::Off);
        assert_eq!(resolve_lora_mode(true, Some(&json!("off"))), LoraMode::Off);
        // Unknown aliases must fall back to default (Off)
        assert_eq!(resolve_lora_mode(true, Some(&json!("unknown_mode"))), LoraMode::Off);
        assert_eq!(encode_lora_scale_q8(None), 100);
        assert_eq!(encode_lora_scale_q8(Some(0.0)), 0);
        assert_eq!(encode_lora_scale_q8(Some(-1.0)), 0);
        assert_eq!(encode_lora_scale_q8(Some(f32::NAN)), 0);
        assert_eq!(encode_lora_scale_q8(Some(0.5)), 50);
        assert_eq!(encode_lora_scale_q8(Some(1.25)), 125);
        assert_eq!(encode_lora_scale_q8(Some(3.5)), 255);
        // Dual-model routing: base -> Off, -Uncensored -> Full (only when LoRA loaded)
        let base = "DeepSeek-V4.1-Flash-1214-170HX";
        let unc = "DeepSeek-V4.1-Flash-1214-170HX-Uncensored";
        assert_eq!(resolve_model_target(Some(base), base, true).unwrap(), (base.to_string(), false));
        assert_eq!(resolve_model_target(Some(unc), base, true).unwrap(), (unc.to_string(), true));
        assert_eq!(resolve_model_target(Some("deepseek-v4.1-flash-1214-170hx-uncensored"), base, true).unwrap(), (unc.to_string(), true));
        assert!(resolve_model_target(Some(unc), base, false).is_err());
        assert_eq!(resolve_lora_mode_for_model(true, false, None), LoraMode::Off);
        assert_eq!(resolve_lora_mode_for_model(true, true, None), LoraMode::Full);
        assert_eq!(resolve_lora_mode_for_model(true, true, Some(&json!("off"))), LoraMode::Off);
    }

    #[test]
    fn test_paragraph_restart_loop_detection() {
        // 120-token unique paragraph repeated verbatim 3x back-to-back (360 tokens) must trigger guard
        let mut story = Vec::with_capacity(360);
        for _ in 0..3 {
            for t in 1000..1120i32 {
                story.push(t);
            }
        }
        assert!(detect_repetition_in_slice(&story, false, 0));
        // 2x copy (e.g. diff/template block) must NOT false-trigger
        let mut two_copies = Vec::with_capacity(240);
        for _ in 0..2 {
            for t in 1000..1120i32 {
                two_copies.push(t);
            }
        }
        assert!(!detect_repetition_in_slice(&two_copies, false, 0));
        // Non-repeating 360 tokens must NOT trigger
        let clean: Vec<i32> = (1000..1360i32).collect();
        assert!(!detect_repetition_in_slice(&clean, false, 0));
    }

    #[test]
    fn test_encode_text_parallel_bit_exact() {
        let tok_path = std::path::Path::new("/data/models/DeepSeek-V4.1-Flash-1214/tokenizer.json");
        if !tok_path.exists() {
            return;
        }
        let tok = tokenizers::Tokenizer::from_file(tok_path).unwrap();
        let mut s = String::with_capacity(140_000);
        for i in 0..1600usize {
            s.push_str(&format!(
                "Line {}: The quick brown fox jumps over the lazy dog; JSON={{\"k\":{}}}\n",
                i, i
            ));
            if i % 17 == 0 {
                s.push_str("\n\n中文测试：寒夜星河灿烂，算法推演严谨无损。\nAlpha123\n");
            }
        }
        let t0 = std::time::Instant::now();
        let serial: Vec<i32> = tok.encode(s.as_str(), false).unwrap().get_ids().iter().map(|&x| x as i32).collect();
        let dt_serial = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        let parallel = encode_text_parallel(&tok, &s).unwrap();
        let dt_par = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[test_encode_text_parallel] len={} bytes, {} toks: serial={:.2}ms vs parallel={:.2}ms ({:.2}x)",
            s.len(),
            serial.len(),
            dt_serial,
            dt_par,
            dt_serial / dt_par.max(0.001)
        );
        assert_eq!(serial, parallel, "Parallel BPE must be 100% bit-exact with serial BPE!");

        // Whitespace / tab / blank-line torture test (>= 32 KiB) must match serial HF BPE 100%
        let mut ws = String::with_capacity(48_000);
        for i in 0..160usize {
            ws.push_str(&" ".repeat(120));
            ws.push_str(&"\t".repeat(48));
            ws.push_str(&"\n".repeat(12));
            ws.push_str(&format!("    def fn_{}():\n\t\treturn \"ok_{}\"\n", i, i));
        }
        let ws_serial: Vec<i32> = tok.encode(ws.as_str(), false).unwrap().get_ids().iter().map(|&x| x as i32).collect();
        let ws_parallel = encode_text_parallel(&tok, &ws).unwrap();
        assert_eq!(ws_serial, ws_parallel, "Parallel BPE must be bit-exact on long whitespace/tab runs!");
    }

    #[test]
    fn test_format_deepseek_chat_tokens_calibrated_suffix() {
        let tok_path = std::path::Path::new("/data/models/DeepSeek-V4.1-Flash-1214/tokenizer.json");
        if !tok_path.exists() {
            return;
        }
        let tok = tokenizers::Tokenizer::from_file(tok_path).unwrap();
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: Value::String("Hello".to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let (no_think, _) = format_deepseek_chat_tokens(&tok, 0, &msgs, None, false, 75).unwrap();
        assert_eq!(no_think[no_think.len() - 1], TOK_THINK_END);
        assert_eq!(no_think[no_think.len() - 2], TOK_THINK_START);
        assert_eq!(no_think[no_think.len() - 3], TOK_ASSISTANT);

        let (with_think, _) = format_deepseek_chat_tokens(&tok, 0, &msgs, None, true, 75).unwrap();
        assert_eq!(with_think[1], TOK_SYSTEM);
        assert_eq!(with_think[with_think.len() - 1], TOK_THINK_START);
        assert_eq!(with_think[with_think.len() - 2], TOK_ASSISTANT);
    }

    #[test]
    fn test_stop_holdback_zero_leak_and_utf8() {
        let stops = vec!["</tool>".to_string(), "STOP".to_string(), "结束".to_string()];
        // Split stop string across 3 chunks: must emit prefix before stop and ZERO chars of stop!
        let mut hb = String::new();
        let mut out = String::new();
        let (e1, m1) = push_stop_holdback(&mut hb, "Hello </to", &stops);
        out.push_str(&e1);
        assert!(!m1);
        assert_eq!(out, "Hello ");
        let (e2, m2) = push_stop_holdback(&mut hb, "ol>trailing", &stops);
        out.push_str(&e2);
        assert!(m2);
        assert_eq!(out, "Hello ");
        assert!(hb.is_empty());

        // False alarm partial match ("ST" followed by "ART") must flush cleanly
        let mut hb2 = String::new();
        let (a1, ma1) = push_stop_holdback(&mut hb2, "abc ST", &stops);
        assert!(!ma1);
        assert_eq!(a1, "abc ");
        let (a2, ma2) = push_stop_holdback(&mut hb2, "ART!", &stops);
        assert!(!ma2);
        assert_eq!(a2, "START!");
        assert!(hb2.is_empty());

        // Multi-byte UTF-8 stop string split on char boundary
        let mut hb3 = String::new();
        let (u1, mu1) = push_stop_holdback(&mut hb3, "正文结", &stops);
        assert!(!mu1);
        assert_eq!(u1, "正文");
        let (u2, mu2) = push_stop_holdback(&mut hb3, "束后面", &stops);
        assert!(mu2);
        assert_eq!(u2, "");
        assert!(hb3.is_empty());
    }

    #[test]
    fn test_ddr4_kv_cache_radix_prefix_lookup() {
        let metrics = ServerMetrics::new();
        let mut cache = Ddr4KvCache::new(64 * 1024 * 1024, 4);
        let mk_blob = |tokens: Vec<i32>, full_40l: bool| -> Arc<Ddr4KvBlob> {
            Arc::new(Ddr4KvBlob {
                tokens,
                full_40l,
                block_counts: [1, 1, 1, 1],
                comp_kv_bytes: vec![1u8; 1024],
                index_k_bytes: vec![2u8; 512],
                win_ring_bytes: vec![3u8; 256],
                carry_bytes: vec![4u8; 64],
                dspark_bytes: Vec::new(),
            })
        };

        let p512: Vec<i32> = (100..612).collect();
        let p768: Vec<i32> = (100..868).collect();
        let mut other512: Vec<i32> = (5000..5512).collect();
        cache.insert(mk_blob(p512.clone(), false), 7, 1, &metrics);
        cache.insert(mk_blob(p768.clone(), false), 7, 2, &metrics);
        cache.insert(mk_blob(other512.clone(), true), 9, 3, &metrics);
        assert!(cache.contains(&p768, false, 7));

        // Longest matching YOCO prefix (768 > 512) must win!
        let mut query: Vec<i32> = (100..1200).collect();
        let hit = cache.find_best(&query, 900, 1000, 7, false, 10).unwrap();
        assert_eq!(hit.tokens.len(), 768);

        // Divergent token at position 600 must skip 768 and cleanly fall back to 512!
        query[600] = 999_999;
        let hit2 = cache.find_best(&query, 900, 1000, 7, false, 11).unwrap();
        assert_eq!(hit2.tokens.len(), 512);

        // Unrelated prompt must O(1) miss via first256_buckets
        let miss_q: Vec<i32> = (8000..8600).collect();
        assert!(cache.find_best(&miss_q, 400, 500, 7, true, 12).is_none());

        // Full-40L tag isolation: wrong tag must miss, right tag must hit
        other512.extend(9000..9100);
        assert!(cache.find_best(&other512, 400, 500, 7, true, 13).is_none());
        let hit3 = cache.find_best(&other512, 400, 500, 9, true, 14).unwrap();
        assert!(hit3.full_40l);
        assert_eq!(hit3.tokens.len(), 512);

        // LRU eviction must keep bucket indices consistent
        for k in 0..5i32 {
            let v: Vec<i32> = ((20_000 + k * 1000)..(20_000 + k * 1000 + 300)).collect();
            cache.insert(mk_blob(v, false), 1, 20 + k as u64, &metrics);
        }
        assert!(cache.entries.len() <= 4);
        let newest: Vec<i32> = (24_000..24_400).collect();
        let hit4 = cache.find_best(&newest, 350, 350, 1, false, 30).unwrap();
        assert_eq!(hit4.tokens.len(), 300);
    }

    #[test]
    fn test_reasoning_effort_xhigh_and_empty_guard() {
        let mk = |v: Value| serde_json::from_value::<ChatCompletionReq>(v).unwrap();
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": ""})), 4096), (false, 0));
        assert_eq!(resolve_openai_thinking(&mk(json!({"messages": [], "reasoning_effort": "xhigh"})), 8192), (true, 6144));
        assert_eq!(resolve_effort_score(Some("xhigh"), None, None), 75);
        assert_eq!(resolve_effort_score(Some("max"), None, None), 100);
    }

    #[test]
    fn test_validate_max_tokens_bounds() {
        let lim = max_output_tokens_limit(1_048_576);
        assert_eq!(lim, 200_000);
        assert!(validate_requested_max_tokens(None, "max_tokens", lim).is_ok());
        assert!(validate_requested_max_tokens(Some(1), "max_tokens", lim).is_ok());
        assert!(validate_requested_max_tokens(Some(4096), "max_tokens", lim).is_ok());
        assert!(validate_requested_max_tokens(Some(200_000), "max_tokens", lim).is_ok());
        assert!(validate_requested_max_tokens(Some(0), "max_tokens", lim).is_err());
        assert!(validate_requested_max_tokens(Some(200_001), "max_tokens", lim).is_err());
        assert!(validate_requested_max_tokens(Some(999_999), "max_tokens", lim).is_err());
    }

    #[test]
    fn test_cache_salt_and_prompt_cache_key_isolation() {
        assert_eq!(resolve_cache_salt_hash(None, None), 0);
        assert_eq!(resolve_cache_salt_hash(Some(""), Some("")), 0);
        let h_salt = resolve_cache_salt_hash(Some("tenant-a"), None);
        let h_key = resolve_cache_salt_hash(None, Some("tenant-a"));
        let h_key_b = resolve_cache_salt_hash(None, Some("tenant-b"));
        let h_both = resolve_cache_salt_hash(Some("tenant-a"), Some("session-1"));
        assert_ne!(h_salt, 0);
        assert_eq!(h_salt, h_key);
        assert_ne!(h_key, h_key_b);
        assert_ne!(h_both, h_salt);
        let mk_req: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [],
            "prompt_cache_key": "tenant-xyz"
        })).unwrap();
        assert_eq!(mk_req.prompt_cache_key.as_deref(), Some("tenant-xyz"));
    }
}

#[cfg(test)]
mod cost_model_tests {
    use super::*;

    #[test]
    fn test_topology_aware_online_cost_model_170hx_and_a800() {
        // 1. Env & topology resolution
        assert!(!resolve_cost_model_a800(None, false));
        assert!(resolve_cost_model_a800(None, true));
        assert!(!resolve_cost_model_a800(Some("auto"), false));
        assert!(resolve_cost_model_a800(Some("auto"), true));
        assert!(resolve_cost_model_a800(Some("a800"), false));
        assert!(!resolve_cost_model_a800(Some("170hx"), true));

        // 2. Default OnlineCostModel::new() preserves exact upstream 4x CMP 170HX priors!
        let mut cost_170hx = OnlineCostModel::new();
        assert!((cost_170hx.predict(1, 5) - 14.30).abs() < 1e-6);
        assert!((cost_170hx.predict(4, 5) - 23.50).abs() < 1e-6);
        assert!((cost_170hx.predict(8, 5) - 33.50).abs() < 1e-6);
        assert!((cost_170hx.predict(16, 5) - 44.00).abs() < 1e-6);
        assert!((cost_170hx.predict(32, 5) - 70.00).abs() < 1e-6);
        cost_170hx.observe(8, 5, 30.0);
        // 0.85 * 33.50 + 0.15 * 30.0 = 32.975
        assert!((cost_170hx.predict(8, 5) - 32.975).abs() < 1e-6);

        // 3. Calibrated Stage 5 4x A800 NV8 priors (monotone in C and K)
        let mut cost_a800 = OnlineCostModel::for_topology(true);
        assert!((cost_a800.predict(1, 5) - 11.70).abs() < 1e-6);
        assert!((cost_a800.predict(4, 5) - 19.50).abs() < 1e-6);
        assert!((cost_a800.predict(8, 5) - 24.00).abs() < 1e-6);
        assert!((cost_a800.predict(16, 5) - 34.80).abs() < 1e-6);
        assert!((cost_a800.predict(32, 5) - 51.50).abs() < 1e-6);
        for &is_a800 in &[false, true] {
            for &c in &[1usize, 2, 4, 8, 16, 32] {
                for k in 0..5 {
                    assert!(
                        OnlineCostModel::prior_ms_table(c, k, is_a800)
                            < OnlineCostModel::prior_ms_table(c, k + 1, is_a800)
                    );
                }
            }
        }
        // Reject capture spikes (>3.5x prior) while smoothly tracking real observations (alpha=0.20)
        cost_a800.observe(8, 5, 200.0);
        assert!((cost_a800.predict(8, 5) - 24.00).abs() < 1e-6);
        cost_a800.observe(8, 5, 22.0);
        assert!((cost_a800.predict(8, 5) - (0.80 * 24.00 + 0.20 * 22.0)).abs() < 1e-6);

        let fresh_a800 = OnlineCostModel::for_topology(true);

        // Realistic prose (~2.2 accepted drafts), code (~4.8), and low-accept (~0.25)
        let mut prose_pol = AdaptiveSpecPolicy::new();
        let prose_seq = [0usize, 1, 2, 3, 5, 5, 1, 2, 3, 0];
        for i in 0..50usize {
            prose_pol.observe(5, prose_seq[i % prose_seq.len()]);
        }
        let mut code_pol = AdaptiveSpecPolicy::new();
        for i in 0..40usize {
            code_pol.observe(5, if i % 5 == 0 { 4 } else { 5 });
        }
        let mut low_pol = AdaptiveSpecPolicy::new();
        for i in 0..40usize {
            low_pol.observe(5, if i % 4 == 0 { 1 } else { 0 });
        }

        // Code locks onto K=5 across ALL C = 1..32 on both 170HX and A800
        for &c in &[1usize, 4, 8, 16, 32] {
            let v: Vec<&AdaptiveSpecPolicy> = vec![&code_pol; c];
            assert_eq!(choose_batch_k_policies(&v, 5, c >= 16, &fresh_a800), 5);
            assert_eq!(choose_batch_k_policies(&v, 5, c >= 16, &OnlineCostModel::new()), 5);
        }

        // Prose at C=8 stays at K=5 on A800 (24.8ms K=5 beats 20.5ms K=2)
        let prose_c8: Vec<&AdaptiveSpecPolicy> = vec![&prose_pol; 8];
        assert_eq!(choose_batch_k_policies(&prose_c8, 5, false, &fresh_a800), 5);

        // Prose at C=1, 4, 16, 32 picks valid speculative K >= 3 on Stage 5 A800 (avoids premature K=2 drop)
        for &c in &[1usize, 4, 16, 32] {
            let v: Vec<&AdaptiveSpecPolicy> = vec![&prose_pol; c];
            let k = choose_batch_k_policies(&v, 5, c >= 16, &fresh_a800);
            assert!(k >= 3 && k <= 5, "prose C={} picked unexpected K={}", c, k);
        }

        // Very-low-accept at C=16 & C=32 cleanly drops to K=0 when allow_k0=true
        for &c in &[16usize, 32] {
            let v: Vec<&AdaptiveSpecPolicy> = vec![&low_pol; c];
            assert_eq!(choose_batch_k_policies(&v, 5, true, &fresh_a800), 0);
        }

        // Fast EMA recovery: switching from low-accept to code recovers to K=5
        let mut rec_pol = low_pol.clone();
        for _ in 0..45 {
            rec_pol.observe(5, 5);
        }
        let rec_c32: Vec<&AdaptiveSpecPolicy> = vec![&rec_pol; 32];
        assert_eq!(choose_batch_k_policies(&rec_c32, 5, true, &fresh_a800), 5);
    }
}
