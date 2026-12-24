use anyhow::Result;
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling: RopeScaling,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f32,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_pad_token_id: usize,
    pub engram_compressed_vocab_size: usize,
    #[serde(default = "default_num_mtp")]
    pub num_nextn_predict_layers: usize,
    #[serde(default = "default_dspark_blk")]
    pub dspark_block_size: usize,
    #[serde(default = "default_dspark_noise")]
    pub dspark_noise_token_id: i32,
    #[serde(default = "default_dspark_mk_rank")]
    pub dspark_markov_rank: usize,
    #[serde(default = "default_dspark_exp")]
    pub dspark_n_routed_experts: usize,
    #[serde(default = "default_dspark_topk")]
    pub dspark_num_experts_per_tok: usize,
}

fn default_num_mtp() -> usize { 3 }
fn default_dspark_blk() -> usize { 5 }
fn default_dspark_noise() -> i32 { 128799 }
fn default_dspark_mk_rank() -> usize { 256 }
fn default_dspark_exp() -> usize { 128 }
fn default_dspark_topk() -> usize { 3 }

/// Minimum per-GPU total VRAM (75 GiB) required to auto-select Symmetric 4x80G TP4 layout.
/// Systems with any 64 GiB GPU (e.g. 4x CMP 170HX 80G+64G+80G+80G) stay on the Asymmetric 5:4:5:5 layout.
pub const SYMMETRIC_TP4_MIN_VRAM_BYTES: usize = 75 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub text_config: TextConfig,
    /// Runtime-selected TP4 layout: false = Asymmetric 170HX (5:4:5:5), true = Symmetric 4x80G (576/32320/1280).
    #[serde(skip)]
    pub symmetric_tp4: bool,
    /// Minimum total VRAM (bytes) across the 4 GPUs queried at load time (0 if unset in unit tests).
    #[serde(skip)]
    pub min_gpu_vram_bytes: usize,
}

impl ModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let raw = fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: ModelConfig = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    /// Resolve whether Symmetric 4x80G TP4 should be used given `MONAIZI_TP4_LAYOUT` and `min_gpu_vram_bytes`.
    /// - `"symmetric"` / `"sym"` / `"4x80g"`: force Symmetric TP4 (NI=576, V=32320, Emb=1280)
    /// - `"170hx"` / `"asymmetric"` / `"asym"`: force Asymmetric 170HX TP4 (5:4:5:5)
    /// - `"auto"` or unset (default): Symmetric iff `min_gpu_vram_bytes >= 75 GiB`, else Asymmetric 170HX
    pub fn resolve_tp4_layout(env_val: Option<&str>, min_gpu_vram_bytes: usize) -> bool {
        if let Some(raw) = env_val {
            let v = raw.trim().to_ascii_lowercase();
            match v.as_str() {
                "symmetric" | "sym" | "4x80g" | "1" | "true" => return true,
                "170hx" | "asymmetric" | "asym" | "0" | "false" => return false,
                "" | "auto" => {}
                other => {
                    eprintln!(
                        "[MoNaiZi WARN] Unknown MONAIZI_TP4_LAYOUT='{}'; falling back to auto detection",
                        other
                    );
                }
            }
        }
        min_gpu_vram_bytes >= SYMMETRIC_TP4_MIN_VRAM_BYTES
    }

    /// Apply auto-detected (or `MONAIZI_TP4_LAYOUT`-overridden) TP4 sharding layout.
    pub fn set_tp4_layout_auto(&mut self, min_gpu_vram_bytes: usize) {
        self.min_gpu_vram_bytes = min_gpu_vram_bytes;
        let env_val = std::env::var("MONAIZI_TP4_LAYOUT").ok();
        self.symmetric_tp4 = Self::resolve_tp4_layout(env_val.as_deref(), min_gpu_vram_bytes);
    }

    /// Pure TP4 (EP=1) MoE NI partition:
    ///   - Symmetric 4x80G (`symmetric_tp4 == true`): exact [576, 576, 576, 576] (mult of 64)
    ///   - Asymmetric 4x CMP 170HX (`symmetric_tp4 == false`, default): bandwidth-matched [608, 480, 608, 608]
    pub fn tp4_ni_range(&self, rank: usize) -> (usize, usize) {
        assert_eq!(self.text_config.moe_intermediate_size, 2304);
        if self.symmetric_tp4 {
            assert!(rank < 4, "Invalid rank {}", rank);
            return (rank * 576, 576);
        }
        match rank {
            0 => (0, 608),
            1 => (608, 480),
            2 => (1088, 608),
            3 => (1696, 608),
            _ => panic!("Invalid rank {}", rank),
        }
    }

    /// Per-layer TP4 MoE NI partition:
    ///   - Symmetric 4x80G (`symmetric_tp4 == true`): uniform [576, 576, 576, 576] across all 40 layers (40L sum = [23040; 4])
    ///   - Asymmetric 4x CMP 170HX (`symmetric_tp4 == false`): 40L interleaved equi-time schedule (40L sum = [24320, 19200, 24320, 24320])
    pub fn tp4_ni_range_for_layer(&self, layer_id: usize, rank: usize) -> (usize, usize) {
        assert_eq!(self.text_config.moe_intermediate_size, 2304);
        if self.symmetric_tp4 {
            return self.tp4_ni_range(rank);
        }
        if self.text_config.num_hidden_layers == 40 {
            const L0_19: [[usize; 4]; 20] = [
                [608, 608, 544, 544], // L0  (A)
                [640, 608, 512, 544], // L1  (B)
                [640, 608, 544, 512], // L2  (C)
                [608, 608, 544, 544], // L3  (A)
                [608, 608, 544, 544], // L4  (A)
                [640, 608, 512, 544], // L5  (B)
                [608, 608, 544, 544], // L6  (A)
                [640, 608, 544, 512], // L7  (C)
                [640, 576, 544, 544], // L8  (D)
                [608, 608, 544, 544], // L9  (A)
                [640, 608, 512, 544], // L10 (B)
                [640, 608, 544, 512], // L11 (C)
                [608, 608, 544, 544], // L12 (A)
                [640, 608, 544, 512], // L13 (C)
                [640, 608, 512, 544], // L14 (B)
                [608, 608, 544, 544], // L15 (A)
                [640, 576, 544, 544], // L16 (D)
                [640, 608, 544, 512], // L17 (C)
                [608, 608, 544, 544], // L18 (A)
                [640, 608, 512, 544], // L19 (B)
            ];
            const PAIR_SUM: [usize; 4] = [1216, 960, 1216, 1216];
            let lens = if layer_id < 20 {
                L0_19[layer_id]
            } else {
                let p = L0_19[layer_id - 20];
                [
                    PAIR_SUM[0] - p[0],
                    PAIR_SUM[1] - p[1],
                    PAIR_SUM[2] - p[2],
                    PAIR_SUM[3] - p[3],
                ]
            };
            let mut off = 0usize;
            for r in 0..rank {
                off += lens[r];
            }
            (off, lens[rank])
        } else {
            self.tp4_ni_range(rank)
        }
    }

    pub fn tp4_max_ni_local(&self, rank: usize) -> usize {
        let mut mx = self.tp4_ni_range(rank).1;
        for lid in 0..self.text_config.num_hidden_layers {
            mx = mx.max(self.tp4_ni_range_for_layer(lid, rank).1);
        }
        mx
    }

    /// TP4 Vocab Sharding for LM-Head & Markov-256:
    ///   - Symmetric 4x80G (`symmetric_tp4 == true`): exact [32320, 32320, 32320, 32320] (mult of 64)
    ///   - Asymmetric 4x CMP 170HX (`symmetric_tp4 == false`): bandwidth-matched [35328, 23808, 35072, 35072] (mult of 256)
    pub fn tp4_vocab_range(&self, rank: usize) -> (usize, usize) {
        let v = self.text_config.vocab_size;
        if v == 129_280 {
            if self.symmetric_tp4 {
                assert!(rank < 4, "Invalid rank {}", rank);
                return (rank * 32_320, 32_320);
            }
            match rank {
                0 => (0, 35_328),
                1 => (35_328, 23_808),
                2 => (59_136, 35_072),
                3 => (94_208, 35_072),
                _ => panic!("Invalid rank {}", rank),
            }
        } else {
            let local = v / 4;
            (rank * local, local)
        }
    }

    /// TP4 Column-Sharded Exact-BF16 Embeddings:
    ///   - Symmetric 4x80G (`symmetric_tp4 == true`): exact [1280, 1280, 1280, 1280] (mult of 128)
    ///   - Asymmetric 4x CMP 170HX (`symmetric_tp4 == false`): VRAM-matched [1664, 384, 1664, 1408] (mult of 128)
    pub fn tp4_embed_col_range(&self, rank: usize) -> (usize, usize) {
        let h = self.text_config.hidden_size;
        if h == 5120 {
            if self.symmetric_tp4 {
                assert!(rank < 4, "Invalid rank {}", rank);
                return (rank * 1280, 1280);
            }
            match rank {
                0 => (0, 1664),
                1 => (1664, 384),
                2 => (2048, 1664),
                3 => (3712, 1408),
                _ => panic!("Invalid rank {}", rank),
            }
        } else {
            let local = h / 4;
            (rank * local, local)
        }
    }

    pub fn kv_src_idx(&self, layer_id: usize) -> i32 {
        // Layers 0,1 -> -1; 2..7 -> 0 (src=2); 8..13 -> 1 (src=8); 14..19 -> 2 (src=14); 20..39 -> 3 (src=20)
        let mut idx = -1i32;
        for (i, &src) in self.text_config.kv_source_layer_ids.iter().enumerate() {
            if layer_id >= src {
                idx = i as i32;
            }
        }
        idx
    }

    pub fn is_kv_src(&self, layer_id: usize) -> bool {
        self.text_config.kv_source_layer_ids.contains(&layer_id)
    }

    pub fn is_index_src(&self, layer_id: usize) -> bool {
        self.text_config.index_source_layer_ids.contains(&layer_id)
    }

    pub fn engram_idx(&self, layer_id: usize) -> Option<usize> {
        self.text_config.engram_layer_ids.iter().position(|&l| l == layer_id)
    }

    /// Compute YaRN inverse frequencies [rope_dim / 2] for DeepSeek-V4.1-Flash CSA2 RoPE.
    pub fn compute_rope_inv_freqs(&self, compressed: bool) -> Vec<f32> {
        let tc = &self.text_config;
        let dim = tc.qk_rope_head_dim;
        let base = if compressed { tc.compress_rope_theta } else { tc.rope_theta } as f64;
        let orig_len = if compressed { tc.rope_scaling.original_max_position_embeddings as f64 } else { 0.0 };
        let factor = tc.rope_scaling.factor as f64;
        let beta_fast = tc.rope_scaling.beta_fast as f64;
        let beta_slow = tc.rope_scaling.beta_slow as f64;

        let half = dim / 2;
        let mut freqs = vec![0.0f32; half];
        for i in 0..half {
            let mut f = 1.0 / base.powf((2 * i) as f64 / dim as f64);
            if orig_len > 0.0 {
                let corrected = |rot: f64| -> f64 {
                    (dim as f64) * (orig_len / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
                };
                let low = corrected(beta_fast).floor().max(0.0);
                let high = corrected(beta_slow).ceil().min((dim - 1) as f64);
                let ramp = (((i as f64) - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                f = (f / factor) * (1.0 - smooth) + f * smooth;
            }
            freqs[i] = f as f32;
        }
        freqs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cfg(symmetric_tp4: bool) -> ModelConfig {
        ModelConfig {
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            symmetric_tp4,
            min_gpu_vram_bytes: if symmetric_tp4 { 80 * 1024 * 1024 * 1024 } else { 64 * 1024 * 1024 * 1024 },
            text_config: TextConfig {
                vocab_size: 129280,
                hidden_size: 5120,
                moe_intermediate_size: 2304,
                num_hidden_layers: 40,
                num_attention_heads: 64,
                head_dim: 512,
                qk_rope_head_dim: 64,
                q_lora_rank: 1536,
                o_lora_rank: 512,
                o_groups: 8,
                swiglu_limit: 7.0,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                rope_scaling: RopeScaling {
                    factor: 8.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    original_max_position_embeddings: 16384,
                },
                n_routed_experts: 384,
                num_experts_per_tok: 6,
                routed_scaling_factor: 2.5,
                sliding_window: 128,
                compress_ratios: vec![0; 40],
                compress_rope_theta: 1000000.0,
                kv_source_layer_ids: vec![2, 8, 14, 20],
                index_source_layer_ids: vec![2, 8, 14, 20],
                index_n_heads: 32,
                index_head_dim: 128,
                index_topk: 2048,
                candidate_source_layer_id: 14,
                candidate_topk_blocks: 128,
                candidate_block_size: 32,
                hc_mult: 4,
                hc_sinkhorn_iters: 20,
                hc_eps: 1e-6,
                engram_layer_ids: vec![1, 14],
                engram_pad_token_id: 0,
                engram_compressed_vocab_size: 129280,
                num_nextn_predict_layers: 3,
                dspark_block_size: 5,
                dspark_noise_token_id: 128799,
                dspark_markov_rank: 256,
                dspark_n_routed_experts: 128,
                dspark_num_experts_per_tok: 3,
            },
        }
    }

    #[test]
    fn test_tp4_embed_col_range_partition() {
        // 1. Default Asymmetric 170HX (5:4:5:5) layout must remain bit-identical to upstream.
        let mut cfg = sample_cfg(false);
        let mut cursor = 0usize;
        for r in 0..4 {
            let (off, len) = cfg.tp4_embed_col_range(r);
            assert_eq!(off, cursor);
            assert_eq!(len % 128, 0);
            assert!(len > 0);
            cursor += len;
        }
        assert_eq!(cursor, 5120);
        assert_eq!(
            (0..4).map(|r| cfg.tp4_vocab_range(r)).collect::<Vec<_>>(),
            vec![(0, 35_328), (35_328, 23_808), (59_136, 35_072), (94_208, 35_072)]
        );
        let mut sums = [0usize; 4];
        for lid in 0..40 {
            let mut lcur = 0usize;
            for r in 0..4 {
                let (off, len) = cfg.tp4_ni_range_for_layer(lid, r);
                assert_eq!(off, lcur);
                assert_eq!(len % 32, 0);
                lcur += len;
                sums[r] += len;
            }
            assert_eq!(lcur, 2304);
        }
        assert_eq!(sums, [24320, 19200, 24320, 24320]);
        cfg.text_config.hidden_size = 4096;
        assert_eq!(cfg.tp4_embed_col_range(2), (2048, 1024));
    }

    #[test]
    fn test_tp4_symmetric_4x80g_partition_and_auto_detect() {
        // Auto-detection: 64 GiB GPU1 -> 170HX asymmetric; uniform 79+ GiB -> symmetric 4x80G
        let gib = 1024usize * 1024 * 1024;
        assert!(!ModelConfig::resolve_tp4_layout(None, 63 * gib));
        assert!(!ModelConfig::resolve_tp4_layout(Some("auto"), 64 * gib));
        assert!(ModelConfig::resolve_tp4_layout(None, 79 * gib));
        assert!(ModelConfig::resolve_tp4_layout(Some("auto"), 80 * gib));
        assert!(ModelConfig::resolve_tp4_layout(Some("symmetric"), 64 * gib));
        assert!(!ModelConfig::resolve_tp4_layout(Some("170hx"), 80 * gib));

        let mut cfg = sample_cfg(true);
        for r in 0..4 {
            assert_eq!(cfg.tp4_ni_range(r), (r * 576, 576));
            assert_eq!(cfg.tp4_vocab_range(r), (r * 32_320, 32_320));
            assert_eq!(cfg.tp4_embed_col_range(r), (r * 1280, 1280));
            assert_eq!(cfg.tp4_max_ni_local(r), 576);
        }
        let mut sums = [0usize; 4];
        for lid in 0..40 {
            let mut lcur = 0usize;
            for r in 0..4 {
                let (off, len) = cfg.tp4_ni_range_for_layer(lid, r);
                assert_eq!(off, lcur);
                assert_eq!(len, 576);
                assert_eq!(len % 64, 0);
                lcur += len;
                sums[r] += len;
            }
            assert_eq!(lcur, 2304);
        }
        assert_eq!(sums, [23040, 23040, 23040, 23040]);
        cfg.text_config.hidden_size = 4096;
        assert_eq!(cfg.tp4_embed_col_range(2), (2048, 1024));
    }
}
