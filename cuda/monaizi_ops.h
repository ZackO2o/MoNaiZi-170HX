#pragma once
#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Device / LUT / P2P / Weight Repack management ----
int mz_init_luts_on_current_device(void);
int mz_init_p2p(int num_gpus);

// One-time GPU load-time repackers into 32-col x 32-k Tensor Core tiles (0 B extra VRAM)
int mz_repack_mxfp4_tile32(
    const uint8_t* w_raw, const uint8_t* s_raw,
    void* w_tile, void* s_tile,
    int N, int K, cudaStream_t stream
);
int mz_repack_fp8_tile32(
    const uint8_t* w_raw, const uint8_t* s_raw,
    void* w_tile, void* s_tile,
    int N, int K, cudaStream_t stream
);

// NUMA-aware Hybrid AllReduce v3:
//   - M <= 12:  Multi-SM Butterfly-2N (1.77ms @ M=1, 3.50ms @ M=6, CUDA Graph safe)
//   - M 13..64: Multi-SM NUMA-RSAG-1.5N (HALF cross-NUMA traffic! 13.6ms @ M=48, 16.1ms @ M=64, CUDA Graph safe)
//   - M > 64:   NUMA-RSAG-1.5N Block-32 INT8 Copy-Engine DMA (0.265N cross-NUMA xGMI traffic!)
int mz_p2p_allreduce_v3_bf16(
    int rank,
    const void* local_in_bf16,
    void** s1_bufs_0, void** s1_bufs_1,   // [4] stage-1 inbox (Intra-NUMA 0<->1, 2<->3)
    void** s2_bufs_0, void** s2_bufs_1,   // [4] stage-2 inbox (Cross-NUMA 0<->2, 1<->3)
    void** s3_bufs_0, void** s3_bufs_1,   // [4] stage-3 inbox (Intra-NUMA AG 0<->1, 2<->3)
    uint32_t** f1_ptrs,                   // [4] stage-1 peer flags
    uint32_t** f2_ptrs,                   // [4] stage-2 peer flags
    uint32_t** f3_ptrs,                   // [4] stage-3 peer flags
    uint32_t* d_seq_counter,              // local GPU monotonic step counter (CUDA-Graph safe!)
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
);

// Fused FP32-input -> BF16 P2P AllReduce v3 (eliminates separate mz_f32_to_bf16 launch & HBM roundtrip!)
int mz_p2p_allreduce_v3_f32in_bf16(
    int rank,
    const float* local_in_f32,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    void** s3_bufs_0, void** s3_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t** f2_ptrs,
    uint32_t** f3_ptrs,
    uint32_t* d_seq_counter,
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
);

// Fused Exact-BF16 Butterfly (M=1..192) + mHC Post-Combine + Next Pre-RMSNorm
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
);

// On-device 4-GPU Butterfly Argmax reduction (reduces local ValIdPair[M] -> global token_ids[M] on GPU0!)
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
);

// MoNaiZi v8.0 3-Hop Unidirectional Fast-Ring AllGather (u32) for TP4 Indexer Query-Row Sharding!
int mz_p2p_allgather_u32(
    int rank,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    uint32_t* buf_u32,
    int chunk_u32,
    cudaStream_t stream
);

// MoNaiZi v17.2: GPU Column-Sharded Exact-BF16 Embeddings + 3-Hop P2P Fast-Ring AllGather!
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
);

// ---- FP8 E4M3 + UE8M0 Block-[32,32] Tiled 1x-HBM lop3 Tensor Core Ops ----
int mz_fp8_linear_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w_fp8_tile,
    const uint8_t* w_scale_tile,
    void* y_bf16,
    void* scratch_bf16,
    int32_t* sync_cnt,
    int M, int N, int K,
    int out_f32,
    int accum_f32,
    cudaStream_t stream
);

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
);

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
);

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
);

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
);

int mz_bf16_linear(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_f32,
    cudaStream_t stream
);

int mz_bf16_lm_head_argmax(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    void* scratch_logits_f32,
    void* scratch_part_pairs,
    void* out_local_pairs,
    int M, int N, int K, int vocab_start,
    cudaStream_t stream
);

int mz_act_quant_dequant_fp8_bf16(void* x_bf16, int M, int K, cudaStream_t stream);
int mz_act_quant_dequant_fp4_bf16(void* x_bf16, int M, int K, int block_size, int use_e4m3_scale, cudaStream_t stream);

// ---- MXFP4 E2M1 + UE8M0 Asymmetric Pure TP4 (EP=1) dq=3 PTX mma.sync Routed Experts ----
int mz_mxfp4_moe_prealign_prescale(
    const void* x_bf16,
    const int32_t* topk_ids,
    void* deq_scratch_bf16,
    void* tok_scratch,
    int M, int topk,
    int num_experts,
    int do_prescale,
    cudaStream_t stream
);

int mz_mxfp4_moe_tp4_forward(
    cublasHandle_t cublas,
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* w1_tile, const void* s1_tile,
    const void* w3_tile, const void* s3_tile,
    const void* w2_tile, const void* s2_tile,
    float* y_accum_f32,
    void* mid_bf16,
    void* deq_scratch_bf16,
    void* tok_scratch,
    int32_t* sync_cnt,
    int M, int topk,
    int num_experts, int ni_local,
    float swiglu_limit,
    int exact_fp8_act,
    cudaStream_t stream
);

// ---- Norm, mHC Sinkhorn-20, Engram, RoPE, Router, SwiGLU ----
int mz_rmsnorm_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16, int M, int D, float eps, cudaStream_t stream);

int mz_mhc_sinkhorn20_bf16(
    cublasHandle_t cublas,
    const void* h4_bf16, const void* hc_fn_bf16, const float* hc_scale_f32, const float* hc_base_f32,
    const float* h4_sqrsum_opt,
    float* scratch_mix_25,     // [M * 8 * 25] FP32 scratch (zero-memset split-K!)
    float* out_pre, float* out_post, float* out_comb,
    int M, int H, float rms_eps, float hc_eps, int iters, cudaStream_t stream
);

int mz_mhc_pre_collapse_rmsnorm_bf16(
    const void* h4_bf16, const float* pre_mix, const void* norm_w_bf16, void* out_bf16,
    int M, int H, float eps, cudaStream_t stream
);

int mz_mhc_post_combine_bf16(
    const void* residual_h4, const void* sub_out_bf16, const float* post_mix, const float* comb_mix,
    void* out_h4, float* out_h4_sqrsum_opt, int M, int H, cudaStream_t stream
);

int mz_mhc_post_combine_pre_rmsnorm_bf16(
    const void* residual_h4, const void* sub_out_bf16,
    const float* post_mix, const float* comb_mix,
    const float* next_pre_mix, const void* next_norm_w_bf16,
    void* out_h4, void* out_x_norm, float* out_h4_sqrsum_opt,
    int M, int H, float eps, cudaStream_t stream
);

int mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
    cublasHandle_t cublas,
    const void* residual_h4, const void* sub_out_bf16,
    const float* post_mix, const float* comb_mix,
    const float* cur_pre_mix, const void* cur_norm_w_bf16,
    const void* next_hc_fn_bf16, const float* next_hc_scale_f32, const float* next_hc_base_f32,
    void* out_h4, void* out_x_norm, float* out_h4_sqrsum_opt,
    float* scratch_f32,
    float* out_next_pre, float* out_next_post, float* out_next_comb,
    int M, int H, float rms_eps, float hc_eps, int sink_iters, cudaStream_t stream
);

int mz_apply_rope_yarn_bf16(
    void* x_bf16, const int32_t* positions, const float* inv_freqs,
    int M, int num_heads, int head_dim, int rope_dim, int inverse, cudaStream_t stream
);

int mz_apply_rope_cpos_bf16(
    void* x_bf16, const int32_t* emit_cpos, const float* inv_freqs,
    int M, int head_dim, int rope_dim, int ratio, cudaStream_t stream
);

// Horizontally-fused: RoPE(Q) + RMSNorm(KV) + RoPE(KV) + FP8-QDQ(KV) + optional win_ring commit (5 launches -> 1!)
int mz_fused_qrope_kv_prep_bf16(
    void* q_bf16,
    void* kv_win_bf16,
    const void* kv_norm_w_bf16,
    const int32_t* slot_ids,
    const int32_t* positions,
    const float* inv_freqs,
    void* win_ring_bf16,
    int M, int H_local, int layer_id, int num_layers,
    float eps, int commit_ring, cudaStream_t stream
);

int mz_moe_router_sqrtsoftplus_topk6(
    cublasHandle_t cublas,
    const void* x_bf16, const void* gate_w_bf16, const float* gate_bias,
    float* scratch_logits_f32, // [M * num_experts] FP32 scratch
    int32_t* out_ids, float* out_weights,
    int M, int H, int num_experts, int topk, float route_scale, cudaStream_t stream
);

// ---- MoNaiZi v14.0 SM80 Row-Masked BF16 LoRA Ops ----
int mz_lora_add_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* a_t_bf16,
    const void* b_bf16,
    const uint8_t* lora_rows,
    float* part_scratch_f32,
    void* tmp_bf16,
    void* out_ptr,
    int M, int K, int R, int N,
    int out_f32,
    cudaStream_t stream
);

int mz_lora_add_qkv_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* a_qkv_t_bf16,
    const void* b_q_bf16,
    const void* b_kv_bf16,
    const uint8_t* lora_rows,
    float* part_scratch_f32,
    void* tmp_bf16,
    void* out_q_bf16,
    void* out_kv_bf16,
    int M, int K, int Rq, int Rkv, int Nq, int Nkv,
    cudaStream_t stream
);

int mz_clamped_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16, int num_elems, float limit, cudaStream_t stream);

int mz_expand_embed_mhc4_bf16(const void* emb_bf16, void* out_h4_bf16, float* out_pre_mix, float* out_h4_sqrsum_opt, int M, int H, cudaStream_t stream);

int mz_engram_deq_fp8_ue8m0_bf16(const uint8_t* raw_w, const uint8_t* raw_s, void* out_bf16, int M, cudaStream_t stream);

// ---- CSA2 Attention & KV Cache Ops ----
int mz_kv_win_commit_bf16(
    const void* kv_win_bf16, const int32_t* slot_ids, const int32_t* positions,
    void* win_ring_bf16, int M, int layer_id, int num_layers, cudaStream_t stream
);

int mz_csa2_compress_pool_bf16(
    const void* ckv_bf16, const void* cgate_bf16, const void* norm_w_bf16,
    const int32_t* slot_ids, const int32_t* positions,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* out_latent_bf16, int32_t* out_emit_cpos,
    int M, int ratio, float eps, cudaStream_t stream
);

int mz_paged_kv_clone_blocks(
    void* comp_kv_gpu, void* comp_kv_host, int gpu_comp_blocks,
    void* index_k_gpu, void* index_k_host, int gpu_ik_blocks,
    void* ik_bbox_gpu, void* ik_bbox_host, uint8_t* ik_bbox_valid_gpu, uint8_t* ik_bbox_valid_host,
    const int32_t* src_blks_dev, const int32_t* dst_blks_dev,
    int num_blocks, cudaStream_t stream
);

int mz_csa2_commit_compressed_kv_bf16(
    const void* latent_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    const int32_t* kv_block_table, void* comp_kv_gpu, void* comp_kv_host, int gpu_comp_blocks,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, cudaStream_t stream
);

int mz_csa2_commit_index_k_bf16(
    const void* index_k_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    const int32_t* kv_block_table, void* index_k_gpu, void* index_k_host, int gpu_ik_blocks,
    void* ik_bbox_gpu, void* ik_bbox_host, uint8_t* ik_bbox_valid_gpu, uint8_t* ik_bbox_valid_host,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, cudaStream_t stream
);

int mz_csa2_indexer_topk_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const void* index_k_gpu, const void* index_k_host, int gpu_ik_blocks,
    const void* ik_bbox_gpu, const void* ik_bbox_host, const uint8_t* ik_bbox_valid_gpu, const uint8_t* ik_bbox_valid_host,
    const int32_t* kv_block_table,
    const int32_t* slot_ids, const int32_t* positions,
    float* scratch_scores_f32, size_t max_score_floats,
    int32_t* out_topk_idxs, int32_t* cand_blocks,
    int M, int kv_src_idx, int max_comp_len, int max_kv_blocks, int c_len_bound, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
);

int mz_csa2_stage_persist_comp_kv(
    const void* comp_kv_host, int gpu_comp_blocks,
    const int32_t* kv_block_table, int single_slot, int kv_src_idx,
    int max_kv_blocks, int n_blks, int prev_n_blks,
    void* persist_scratch, int persist_cap_blocks, cudaStream_t stream
);

int mz_csa2_flash_attn_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const void* comp_kv_gpu, const void* comp_kv_host, int gpu_comp_blocks,
    const int32_t* kv_block_table, const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, void* split_scratch, const void* persist_stage, int persist_cap_blocks,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_kv_blocks, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int ctx_bucket, int single_slot, int single_c_len, cudaStream_t stream
);

// ---- DSpark 5-Token Speculative Decoding & Exact KV Rollback ----
int mz_dspark_pack_k_rows_bf16(
    const void* src_bf16, void* dst_bf16,
    const float* src_pre_f32, float* dst_pre_f32,
    int B, int blk, int K, int row_dim, cudaStream_t stream
);

int mz_gather_taps_bf16(
    const void* src_taps_bf16, const int32_t* src_rows, void* dst_taps_bf16,
    int n_out, int tap_dim, cudaStream_t stream
);

int mz_capture_mhc_mean_tap_bf16(
    const void* h4_bf16, void* batch_taps_bf16,
    int M, int tap_idx, int H, cudaStream_t stream
);

int mz_dspark_kv_norm_rope_qdq_scatter_bf16(
    void* kv_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    const int32_t* slot_ids, void* win_kv_pool_bf16,
    int N, float eps, cudaStream_t stream
);

int mz_dspark_bidir_flash_attn_bf16(
    const void* q_local_bf16, const void* win_kv_pool_bf16,
    const int32_t* slot_ids, const int32_t* win_start, const int32_t* win_count,
    const void* draft_kv_bf16, const float* attn_sink,
    const int32_t* draft_positions, const float* freqs32,
    void* o_local_bf16, int B, int blk, int H_local, cudaStream_t stream
);

int mz_dspark_markov_step_p2p_argmax(
    cublasHandle_t cublas,
    int rank,
    const float* base_logits_f32,
    int32_t* prev_toks,
    const void* mk_embed_bf16,
    const void* mk_head_bf16,
    const uint64_t* d_seeds,
    const int32_t* d_base_pos,
    const float* d_temps,
    void* dot_scratch,
    void* part_scratch,
    void* local_best_scratch,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs,
    uint32_t* d_seq_counter,
    int32_t* draft_out,
    int B, int K, int step_j, int V_local, int vocab_off, int D_mk,
    cudaStream_t stream
);

int mz_argmax_rows_f32(
    const float* logits_f32,
    void* part_scratch,
    void* out_pairs_8b,
    int M, int V_local, int vocab_off, cudaStream_t stream
);

int mz_spec_win_ring_snapshot_bf16(
    const void* win_ring_bf16, void* snap_ring_bf16,
    int slot_id, int base_pos, int snap_cnt, int num_layers, cudaStream_t stream
);

int mz_spec_win_ring_restore_bf16(
    const void* snap_ring_bf16, void* win_ring_bf16,
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers, cudaStream_t stream
);

int mz_spec_carry_restore_bf16(
    const void* even_ring_ckv, const void* even_ring_cgate,
    void* carry_ckv, void* carry_cgate,
    int slot_id, int max_slots, int new_len, cudaStream_t stream
);

int mz_dspark_scatter_embed_bf16(
    const void* root_embeds_bf16, const void* noise_embed_bf16,
    void* dst_embeds_bf16, int B, int blk, int H, cudaStream_t stream
);

typedef struct MzVisionHostWeights {
    const void* patch_proj_w;
    const void* patch_proj_b;
    const void* norm1_w[32];
    const void* wqkv_w[32];
    const void* wqkv_b[32];
    const void* wo_w[32];
    const void* wo_b[32];
    const void* norm2_w[32];
    const void* mlp_w1[32];
    const void* mlp_w2[32];
    const void* final_norm_w;
    const void* aligner_w1_w;
    const void* aligner_w1_b;
    const void* aligner_w2_w;
    const void* aligner_w2_b;
    const void* image_start;
    const void* image_newline;
    const void* image_end;
} MzVisionHostWeights;

int mz_vision_encode_image_bf16(
    cublasHandle_t cublas,
    const MzVisionHostWeights* w_host,
    const void* patches_host_bf16,
    int n_vit_h,
    int n_vit_w,
    void* out_span_host_bf16,
    cudaStream_t stream
);

int mz_engram_tp4_key_gate_bf16(
    const void* h4_bf16, const void* kv_10240_bf16,
    const void* q_weight_bf16, const void* k_weight_bf16,
    const uint8_t* img_mask, float* out_g_local,
    int rank, int M, int H, float eps, cudaStream_t stream
);

int mz_engram_tp4_val_add_sqrsum_bf16(
    void* h4_bf16, const void* kv_10240_bf16,
    const float* gates_4xM, float* out_h4_sqrsum,
    int M, int H, cudaStream_t stream
);

int mz_p2p_allgather_f32_4rank(
    int rank,
    const float* g_local,
    void** s2_bufs_1,
    uint32_t** f2_ptrs,
    uint32_t* d_seq_counter,
    float* out_4xM,
    int M,
    cudaStream_t stream
);

int mz_p2p_allgather_u16_idx(
    int rank,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    uint32_t* buf_u32,
    int chunk_u32,
    cudaStream_t stream
);

int mz_spec_rollback_batch_bf16(
    const void* snap_ring_bf16, void* win_ring_bf16,
    const void* even_ring_ckv, const void* even_ring_cgate,
    void* carry_ckv, void* carry_cgate,
    const int32_t* meta_i32, int n_rb, int max_slots, int num_layers, cudaStream_t stream
);

int mz_spec_snapshot_batch_bf16(
    const void* win_ring_bf16, void* snap_ring_bf16,
    const int32_t* meta_i32, int n_sn, int num_layers, cudaStream_t stream
);

int mz_top64_rows_f32(
    const float* logits, void* out_top64_pairs,
    int M, int V, int vocab_start, cudaStream_t stream
);

// Phase 2 SP4 Split Collectives, SP4 Engram & L2 Discard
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
);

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
);

int mz_p2p_allgather_v5_bf16(
    int rank,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* buf_bf16,
    int q_elems,
    cudaStream_t stream
);

int mz_p2p_alltoall_4rank_bf16(
    int rank,
    const void* in_k_bf16,
    void** s1_bufs_0, void** s1_bufs_1,
    uint32_t** f1_ptrs,
    uint32_t* d_seq_counter,
    void* out_k4_bf16,
    int q_elems,
    cudaStream_t stream
);

int mz_engram_sp4_extract_k_bf16(
    const void* kv_10240_bf16, void* out_k_bf16,
    int M, int H, cudaStream_t stream
);

int mz_engram_sp4_apply_bf16(
    void* h4_q_bf16,
    const void* k4_q_bf16,
    const void* kv_10240_q_bf16,
    const void* q_weight_bf16,
    const void* k_weight_bf16,
    const uint8_t* img_mask_q,
    float* out_h4_sqrsum_q,
    int M_valid, int q_rows, int H, float eps, cudaStream_t stream
);

int mz_l2_discard_range(void* ptr, size_t bytes, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
