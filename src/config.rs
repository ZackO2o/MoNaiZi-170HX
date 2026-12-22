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

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rope_scaling: RopeScaling,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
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
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: usize,
    pub engram_compressed_vocab_size: usize,
    #[serde(default = "default_num_mtp")]
    pub num_nextn_predict_layers: usize,
    #[serde(default = "default_dspark_blk")]
    pub dspark_block_size: usize,
    #[serde(default = "default_dspark_noise")]
    pub dspark_noise_token_id: i32,
    #[serde(default = "default_dspark_taps")]
    pub dspark_target_layer_ids: Vec<usize>,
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
fn default_dspark_taps() -> Vec<usize> { vec![37, 38, 39] }
fn default_dspark_mk_rank() -> usize { 256 }
fn default_dspark_exp() -> usize { 128 }
fn default_dspark_topk() -> usize { 3 }

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub text_config: TextConfig,
}

impl ModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let raw = fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: ModelConfig = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    /// Bandwidth-Matched Asymmetric Pure TP4 (EP=1) partition tuned for 4x Modded CMP 170HX (80G+64G+80G+80G):
    /// All 384 main experts & 128 DSpark experts are present on ALL 4 GPUs, sliced along NI=2304!
    ///   GPU0 (79.3 GiB, 1621 GB/s, 128 SMs): NI = 608 [0..608)     -> 608/1621 = 0.375
    ///   GPU1 (63.4 GiB, 1296 GB/s, 124 SMs): NI = 480 [608..1088)  -> 480/1296 = 0.370
    ///   GPU2 (79.3 GiB, 1626 GB/s, 110 SMs): NI = 608 [1088..1696) -> 608/1626 = 0.374
    ///   GPU3 (79.3 GiB, 1625 GB/s, 108 SMs): NI = 608 [1696..2304) -> 608/1625 = 0.374
    /// 100% deterministic load balance (ZERO MoE routing stragglers!) & exact multiples of 32!
    pub fn tp4_ni_range(&self, rank: usize) -> (usize, usize) {
        assert_eq!(self.text_config.moe_intermediate_size, 2304);
        match rank {
            0 => (0, 608),
            1 => (608, 480),
            2 => (1088, 608),
            3 => (1696, 608),
            _ => panic!("Invalid rank {}", rank),
        }
    }

    /// MoNaiZi v22.0 Multi-CTA 250W-TDP Global-Optimum Asymmetric Pure TP4 (0 B extra weight VRAM!):
    ///   - L0..19:  [640 (NW=8+4, 2CTA+4CTA), 640 (NW=8+4, 2CTA+4CTA), 512 (NW=8, 2CTA), 512 (NW=8, 2CTA)]
    ///     Multi-CTA NW=8/8+4 eliminates 1-CTA/SM __syncthreads() bubbles (-19.5 ms/chk = -58.5 ms/31K!)
    /// MoNaiZi v26.0: 4-GPU Interleaved Equi-Time Asymmetric TP4 Sharding (0 B extra weight VRAM!):
    /// Silicon-calibrated on v25.3 Chunk 3 (GPU0=448.5, GPU1=444.7, GPU2=447.1, GPU3=449.1 ms):
    ///   Shifting 2 baseline D layers -> 1xA + 1xC gives (8xA, 5xB, 5xC, 2xD):
    ///   all 4 GPUs converge within 1.4 ms (446.4..447.8 ms/chunk) with exact 0-VRAM mirror on L20..39:
    ///   40-layer weight sum per GPU IDENTICAL [24320, 19200, 24320, 24320]!
    pub fn tp4_ni_range_for_layer(&self, layer_id: usize, rank: usize) -> (usize, usize) {
        assert_eq!(self.text_config.moe_intermediate_size, 2304);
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

    /// Bandwidth-Matched Asymmetric TP4 Vocab Sharding for LM-Head & Markov-256!
    /// Matches live post-unlock HBM2e bandwidths [2116, 1618, 2119, 2120] GB/s:
    ///   GPU0 (128 SM, 2116 GB/s): 35,328 [0..35328)
    ///   GPU1 (124 SM, 1618 GB/s): 23,808 [35328..59136) -> -26.3% lighter & frees +85 MiB VRAM!
    ///   GPU2 (110 SM, 2119 GB/s): 35,072 [59136..94208)
    ///   GPU3 (108 SM, 2120 GB/s): 35,072 [94208..129280)
    /// Exact sum = 129,280, every shard is a multiple of 256!
    pub fn tp4_vocab_range(&self, rank: usize) -> (usize, usize) {
        let v = self.text_config.vocab_size;
        if v == 129_280 {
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

    /// MoNaiZi v17.2 VRAM-Matched Asymmetric TP4 Column-Sharded Exact-BF16 Embeddings:
    ///   GPU0 (80G): 1664 cols [0..1664)    -> 410.31 MiB (~541 MiB free!)
    ///   GPU1 (64G):  384 cols [1664..2048) ->  94.69 MiB (~395 MiB free! +126 MiB CUDA Graph headroom!)
    ///   GPU2 (80G): 1664 cols [2048..3712) -> 410.31 MiB (~550 MiB free!)
    ///   GPU3 (80G): 1408 cols [3712..5120) -> 347.19 MiB (~467 MiB free!)
    /// Exact sum = 5120, every shard is a multiple of 128 (16-byte uint4 aligned, max 33.3 MiB <= 36 MiB s1_bufs!).
    pub fn tp4_embed_col_range(&self, rank: usize) -> (usize, usize) {
        let h = self.text_config.hidden_size;
        if h == 5120 {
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

    /// Compute YaRN inverse frequencies [rope_dim / 2] matching golden_teacher_1214.py:465-486!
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

    #[test]
    fn test_tp4_embed_col_range_partition() {
        let mut cfg = ModelConfig {
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            text_config: TextConfig {
                vocab_size: 129280,
                hidden_size: 5120,
                moe_intermediate_size: 2304,
                num_hidden_layers: 40,
                num_attention_heads: 64,
                num_key_value_heads: 1,
                head_dim: 512,
                qk_rope_head_dim: 64,
                q_lora_rank: 1536,
                o_lora_rank: 512,
                o_groups: 8,
                swiglu_limit: 7.0,
                rms_norm_eps: 1e-6,
                max_position_embeddings: 1_048_576,
                rope_theta: 10000.0,
                rope_scaling: RopeScaling {
                    factor: 8.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    original_max_position_embeddings: 16384,
                },
                n_routed_experts: 384,
                n_shared_experts: 1,
                num_experts_per_tok: 6,
                norm_topk_prob: true,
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
                engram_num_embeddings: vec![0, 0],
                engram_max_ngram_size: 3,
                engram_vocab_size: 129280,
                engram_n_heads: 8,
                engram_head_dim: 768,
                engram_pad_token_id: 0,
                engram_compressed_vocab_size: 129280,
                num_nextn_predict_layers: 3,
                dspark_block_size: 5,
                dspark_noise_token_id: 128799,
                dspark_target_layer_ids: vec![37, 38, 39],
                dspark_markov_rank: 256,
                dspark_n_routed_experts: 128,
                dspark_num_experts_per_tok: 3,
            },
        };
        let mut cursor = 0usize;
        for r in 0..4 {
            let (off, len) = cfg.tp4_embed_col_range(r);
            assert_eq!(off, cursor);
            assert_eq!(len % 128, 0);
            assert!(len > 0);
            cursor += len;
        }
        assert_eq!(cursor, 5120);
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
}
