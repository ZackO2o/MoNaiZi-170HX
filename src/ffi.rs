#![allow(dead_code, non_camel_case_types)]

use libc::{c_float, c_int, c_void, size_t};

pub type CudaStream = *mut c_void;
pub type CudaEvent = *mut c_void;
pub type CublasHandle = *mut c_void;
pub type CudaGraph = *mut c_void;
pub type CudaGraphExec = *mut c_void;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_HOST_ALLOC_PORTABLE: libc::c_uint = 1;
pub const CUDA_HOST_ALLOC_MAPPED: libc::c_uint = 2;
pub const CUDA_STREAM_NON_BLOCKING: libc::c_uint = 1;
pub const CUDA_EVENT_DISABLE_TIMING: libc::c_uint = 2;

extern "C" {
    // ---- CUDA Runtime API ----
    pub fn cudaGetDeviceCount(count: *mut c_int) -> c_int;
    pub fn cudaDeviceGetPCIBusId(pci_bus_id: *mut libc::c_char, len: c_int, device: c_int) -> c_int;
    pub fn cudaSetDevice(device: c_int) -> c_int;
    pub fn cudaDeviceSynchronize() -> c_int;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: size_t) -> c_int;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: size_t) -> c_int;
    pub fn cudaHostAlloc(ptr: *mut *mut c_void, size: size_t, flags: libc::c_uint) -> c_int;
    pub fn cudaFree(dev_ptr: *mut c_void) -> c_int;
    pub fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: c_int, count: size_t) -> c_int;
    pub fn cudaMemsetAsync(dev_ptr: *mut c_void, value: c_int, count: size_t, stream: CudaStream) -> c_int;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: size_t, kind: c_int) -> c_int;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: size_t, kind: c_int, stream: CudaStream) -> c_int;
    pub fn cudaStreamCreate(stream: *mut CudaStream) -> c_int;
    pub fn cudaStreamCreateWithFlags(stream: *mut CudaStream, flags: libc::c_uint) -> c_int;
    pub fn cudaDeviceGetStreamPriorityRange(least: *mut c_int, greatest: *mut c_int) -> c_int;
    pub fn cudaStreamCreateWithPriority(stream: *mut CudaStream, flags: libc::c_uint, priority: c_int) -> c_int;
    pub fn cudaStreamDestroy(stream: CudaStream) -> c_int;
    pub fn cudaStreamSynchronize(stream: CudaStream) -> c_int;
    pub fn cudaStreamQuery(stream: CudaStream) -> c_int;
    pub fn cudaStreamWaitEvent(stream: CudaStream, event: CudaEvent, flags: libc::c_uint) -> c_int;
    pub fn cudaEventCreate(event: *mut CudaEvent) -> c_int;
    pub fn cudaEventCreateWithFlags(event: *mut CudaEvent, flags: libc::c_uint) -> c_int;
    pub fn cudaEventDestroy(event: CudaEvent) -> c_int;
    pub fn cudaEventRecord(event: CudaEvent, stream: CudaStream) -> c_int;
    pub fn cudaEventSynchronize(event: CudaEvent) -> c_int;
    pub fn cudaEventElapsedTime(ms: *mut c_float, start: CudaEvent, end: CudaEvent) -> c_int;
    pub fn cudaMemGetInfo(free: *mut size_t, total: *mut size_t) -> c_int;
    pub fn cudaGetErrorString(error: c_int) -> *const libc::c_char;

    // ---- CUDA Graphs ----
    pub fn cudaStreamBeginCapture(stream: CudaStream, mode: c_int) -> c_int;
    pub fn cudaStreamEndCapture(stream: CudaStream, graph: *mut CudaGraph) -> c_int;
    pub fn cudaGraphInstantiateWithFlags(graph_exec: *mut CudaGraphExec, graph: CudaGraph, flags: u64) -> c_int;
    pub fn cudaGraphLaunch(graph_exec: CudaGraphExec, stream: CudaStream) -> c_int;
    pub fn cudaGraphDestroy(graph: CudaGraph) -> c_int;
    pub fn cudaGraphExecDestroy(graph_exec: CudaGraphExec) -> c_int;

    // ---- cuBLAS API ----
    pub fn cublasCreate_v2(handle: *mut CublasHandle) -> c_int;
    pub fn cublasDestroy_v2(handle: CublasHandle) -> c_int;
    pub fn cublasSetStream_v2(handle: CublasHandle, stream: CudaStream) -> c_int;

    // ---- MoNaiZi Custom sm_80 CUDA Kernels ----
    pub fn mz_init_luts_on_current_device() -> c_int;
    pub fn mz_init_p2p(num_gpus: c_int) -> c_int;

    pub fn mz_repack_mxfp4_tile32(
        w_raw: *const u8,
        s_raw: *const u8,
        w_tile: *mut c_void,
        s_tile: *mut c_void,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_repack_fp8_tile32(
        w_raw: *const u8,
        s_raw: *const u8,
        w_tile: *mut c_void,
        s_tile: *mut c_void,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allreduce_v3_bf16(
        rank: c_int,
        local_in_bf16: *const c_void,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        s2_bufs_0: *const *mut c_void,
        s2_bufs_1: *const *mut c_void,
        s3_bufs_0: *const *mut c_void,
        s3_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        f2_ptrs: *const *mut u32,
        f3_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        out_bf16: *mut c_void,
        num_elems: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allreduce_v3_f32in_bf16(
        rank: c_int,
        local_in_f32: *const f32,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        s2_bufs_0: *const *mut c_void,
        s2_bufs_1: *const *mut c_void,
        s3_bufs_0: *const *mut c_void,
        s3_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        f2_ptrs: *const *mut u32,
        f3_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        out_bf16: *mut c_void,
        num_elems: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allreduce_mhc_post_pre_bf16(
        rank: c_int,
        local_in_bf16: *const c_void,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        s2_bufs_0: *const *mut c_void,
        s2_bufs_1: *const *mut c_void,
        s3_bufs_0: *const *mut c_void,
        s3_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        f2_ptrs: *const *mut u32,
        f3_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        scratch_sub_out_bf16: *mut c_void,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        next_pre_mix: *const f32,
        next_norm_w_bf16: *const c_void,
        out_h4: *mut c_void,
        out_x_norm: *mut c_void,
        out_h4_sqrsum_opt: *mut f32,
        m: c_int,
        h: c_int,
        eps: c_float,
        f32_in: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_argmax_4rank(
        rank: c_int,
        local_pairs_8b: *const c_void,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        s2_bufs_0: *const *mut c_void,
        s2_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        f2_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        out_ids: *mut i32,
        m: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allgather_u32(
        rank: c_int,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        buf_u32: *mut u32,
        chunk_u32: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allgather_u16_idx(
        rank: c_int,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        buf_u32: *mut u32,
        chunk_u32: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_embed_colshard_allgather_bf16(
        rank: c_int,
        embed_shard_bf16: *const c_void,
        d_tok_ids: *const i32,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        out_full_bf16: *mut c_void,
        m: c_int,
        vocab_size: c_int,
        h: c_int,
        col_offs: *const i32,
        col_lens: *const i32,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_fp8_linear_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale: *const u8,
        y_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        sync_cnt: *mut i32,
        m: c_int,
        n: c_int,
        k: c_int,
        out_f32: c_int,
        accum_f32: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_fp8_fused_qkv_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        wq_fp8: *const u8,
        sq: *const u8,
        nq: c_int,
        wkv_fp8: *const u8,
        skv: *const u8,
        nkv: c_int,
        yq_bf16: *mut c_void,
        ykv_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        sync_cnt: *mut i32,
        m: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_fp8_fused_qkv_qnorm_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        wq_fp8: *const u8,
        sq: *const u8,
        nq: c_int,
        wkv_fp8: *const u8,
        skv: *const u8,
        nkv: c_int,
        q_norm_w_bf16: *const c_void,
        rms_eps: f32,
        yq_bf16: *mut c_void,
        ykv_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        sync_cnt: *mut i32,
        m: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_fp8_shared_w1w3_swiglu_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w1_fp8: *const u8,
        s1: *const u8,
        w3_fp8: *const u8,
        s3: *const u8,
        out_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        gate_tmp: *mut c_void,
        up_tmp: *mut c_void,
        sync_cnt: *mut i32,
        m: c_int,
        n: c_int,
        k: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_fp8_grouped_wo_a_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale: *const u8,
        y_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        sync_cnt: *mut i32,
        m: c_int,
        g: c_int,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_bf16_linear(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        y_out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        out_f32: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_bf16_lm_head_argmax(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        scratch_logits_f32: *mut c_void,
        scratch_part_pairs: *mut c_void,
        out_local_pairs: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        vocab_start: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_act_quant_dequant_fp8_bf16(x_bf16: *mut c_void, m: c_int, k: c_int, stream: CudaStream) -> c_int;

    pub fn mz_act_quant_dequant_fp4_bf16(
        x_bf16: *mut c_void,
        m: c_int,
        k: c_int,
        block_size: c_int,
        use_e4m3_scale: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_mxfp4_moe_prealign_prescale(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        deq_scratch_bf16: *mut c_void,
        tok_scratch: *mut c_void,
        m: i32,
        topk: i32,
        num_experts: i32,
        do_prescale: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn mz_mxfp4_moe_tp4_forward(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w1_tile: *const c_void,
        s1_tile: *const c_void,
        w3_tile: *const c_void,
        s3_tile: *const c_void,
        w2_tile: *const c_void,
        s2_tile: *const c_void,
        y_accum_f32: *mut f32,
        mid_bf16: *mut c_void,
        deq_scratch_bf16: *mut c_void,
        tok_scratch: *mut c_void,
        sync_cnt: *mut i32,
        m: c_int,
        topk: c_int,
        num_experts: c_int,
        ni_local: c_int,
        swiglu_limit: c_float,
        exact_fp8_act: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_rmsnorm_bf16(
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        y_bf16: *mut c_void,
        m: c_int,
        d: c_int,
        eps: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_mhc_sinkhorn20_bf16(
        cublas: CublasHandle,
        h4_bf16: *const c_void,
        hc_fn_bf16: *const c_void,
        hc_scale_f32: *const f32,
        hc_base_f32: *const f32,
        h4_sqrsum_opt: *const f32,
        scratch_mix_25: *mut f32,
        out_pre: *mut f32,
        out_post: *mut f32,
        out_comb: *mut f32,
        m: c_int,
        h: c_int,
        rms_eps: c_float,
        hc_eps: c_float,
        iters: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_mhc_pre_collapse_rmsnorm_bf16(
        h4_bf16: *const c_void,
        pre_mix: *const f32,
        norm_w_bf16: *const c_void,
        out_bf16: *mut c_void,
        m: c_int,
        h: c_int,
        eps: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_mhc_post_combine_bf16(
        residual_h4: *const c_void,
        sub_out_bf16: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        out_h4_sqrsum_opt: *mut f32,
        m: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_mhc_post_combine_pre_rmsnorm_bf16(
        residual_h4: *const c_void,
        sub_out_bf16: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        next_pre_mix: *const f32,
        next_norm_w_bf16: *const c_void,
        out_h4: *mut c_void,
        out_x_norm: *mut c_void,
        out_h4_sqrsum_opt: *mut f32,
        m: c_int,
        h: c_int,
        eps: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_mhc_post_combine_pre_rmsnorm_sinkhorn_bf16(
        cublas: CublasHandle,
        residual_h4: *const c_void,
        sub_out_bf16: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        cur_pre_mix: *const f32,
        cur_norm_w_bf16: *const c_void,
        next_hc_fn_bf16: *const c_void,
        next_hc_scale_f32: *const f32,
        next_hc_base_f32: *const f32,
        out_h4: *mut c_void,
        out_x_norm: *mut c_void,
        out_h4_sqrsum_opt: *mut f32,
        scratch_f32: *mut f32,
        out_next_pre: *mut f32,
        out_next_post: *mut f32,
        out_next_comb: *mut f32,
        m: c_int,
        h: c_int,
        rms_eps: c_float,
        hc_eps: c_float,
        sink_iters: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_apply_rope_yarn_bf16(
        x_bf16: *mut c_void,
        positions: *const i32,
        inv_freqs: *const f32,
        m: c_int,
        num_heads: c_int,
        head_dim: c_int,
        rope_dim: c_int,
        inverse: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_apply_rope_cpos_bf16(
        x_bf16: *mut c_void,
        emit_cpos: *const i32,
        inv_freqs: *const f32,
        m: c_int,
        head_dim: c_int,
        rope_dim: c_int,
        ratio: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_fused_qrope_kv_prep_bf16(
        q_bf16: *mut c_void,
        kv_win_bf16: *mut c_void,
        kv_norm_w_bf16: *const c_void,
        slot_ids: *const i32,
        positions: *const i32,
        inv_freqs: *const f32,
        win_ring_bf16: *mut c_void,
        m: c_int,
        h_local: c_int,
        layer_id: c_int,
        num_layers: c_int,
        eps: c_float,
        commit_ring: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_moe_router_sqrtsoftplus_topk6(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        gate_w_bf16: *const c_void,
        gate_bias: *const f32,
        scratch_logits_f32: *mut f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        m: c_int,
        h: c_int,
        num_experts: c_int,
        topk: c_int,
        route_scale: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_clamped_swiglu_bf16(
        gate_bf16: *const c_void,
        up_bf16: *const c_void,
        out_bf16: *mut c_void,
        num_elems: c_int,
        limit: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_expand_embed_mhc4_bf16(
        emb_bf16: *const c_void,
        out_h4_bf16: *mut c_void,
        out_pre_mix: *mut f32,
        out_h4_sqrsum_opt: *mut f32,
        m: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_engram_deq_fp8_ue8m0_bf16(
        raw_w: *const u8,
        raw_s: *const u8,
        out_bf16: *mut c_void,
        m: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_lora_add_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        a_t_bf16: *const c_void,
        b_bf16: *const c_void,
        lora_rows: *const u8,
        part_scratch_f32: *mut f32,
        tmp_bf16: *mut c_void,
        out_ptr: *mut c_void,
        m: c_int,
        k: c_int,
        r: c_int,
        n: c_int,
        out_f32: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_lora_add_qkv_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        a_qkv_t_bf16: *const c_void,
        b_q_bf16: *const c_void,
        b_kv_bf16: *const c_void,
        lora_rows: *const u8,
        part_scratch_f32: *mut f32,
        tmp_bf16: *mut c_void,
        out_q_bf16: *mut c_void,
        out_kv_bf16: *mut c_void,
        m: c_int,
        k: c_int,
        rq: c_int,
        rkv: c_int,
        nq: c_int,
        nkv: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_kv_win_commit_bf16(
        kv_win_bf16: *const c_void,
        slot_ids: *const i32,
        positions: *const i32,
        win_ring_bf16: *mut c_void,
        m: c_int,
        layer_id: c_int,
        num_layers: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_csa2_compress_pool_bf16(
        ckv_bf16: *const c_void,
        cgate_bf16: *const c_void,
        norm_w_bf16: *const c_void,
        slot_ids: *const i32,
        positions: *const i32,
        carry_ckv_bf16: *mut c_void,
        carry_cgate_bf16: *mut c_void,
        even_ring_ckv_bf16: *mut c_void,
        even_ring_cgate_bf16: *mut c_void,
        out_latent_bf16: *mut c_void,
        out_emit_cpos: *mut i32,
        m: c_int,
        ratio: c_int,
        eps: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_paged_kv_clone_blocks(
        comp_kv_gpu: *mut c_void,
        comp_kv_host: *mut c_void,
        gpu_comp_blocks: c_int,
        index_k_gpu: *mut c_void,
        index_k_host: *mut c_void,
        gpu_ik_blocks: c_int,
        ik_bbox_gpu: *mut c_void,
        ik_bbox_host: *mut c_void,
        ik_bbox_valid_gpu: *mut u8,
        ik_bbox_valid_host: *mut u8,
        src_blks_dev: *const i32,
        dst_blks_dev: *const i32,
        num_blocks: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_csa2_commit_compressed_kv_bf16(
        latent_bf16: *const c_void,
        slot_ids: *const i32,
        emit_cpos: *const i32,
        kv_block_table: *const i32,
        comp_kv_gpu: *mut c_void,
        comp_kv_host: *mut c_void,
        gpu_comp_blocks: c_int,
        m: c_int,
        kv_src_idx: c_int,
        max_comp_len: c_int,
        max_kv_blocks: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_csa2_commit_index_k_bf16(
        index_k_bf16: *const c_void,
        slot_ids: *const i32,
        emit_cpos: *const i32,
        kv_block_table: *const i32,
        index_k_gpu: *mut c_void,
        index_k_host: *mut c_void,
        gpu_ik_blocks: c_int,
        ik_bbox_gpu: *mut c_void,
        ik_bbox_host: *mut c_void,
        ik_bbox_valid_gpu: *mut u8,
        ik_bbox_valid_host: *mut u8,
        m: c_int,
        kv_src_idx: c_int,
        max_comp_len: c_int,
        max_kv_blocks: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_csa2_indexer_topk_bf16(
        iq_bf16: *const c_void,
        iw_bf16: *const c_void,
        index_k_gpu: *const c_void,
        index_k_host: *const c_void,
        gpu_ik_blocks: c_int,
        ik_bbox_gpu: *const c_void,
        ik_bbox_host: *const c_void,
        ik_bbox_valid_gpu: *const u8,
        ik_bbox_valid_host: *const u8,
        kv_block_table: *const i32,
        slot_ids: *const i32,
        positions: *const i32,
        scratch_scores_f32: *mut f32,
        max_score_floats: size_t,
        out_topk_idxs: *mut i32,
        cand_blocks: *mut i32,
        m: c_int,
        kv_src_idx: c_int,
        max_comp_len: c_int,
        max_kv_blocks: c_int,
        c_len_bound: c_int,
        ratio: c_int,
        index_topk: c_int,
        is_cand_src: c_int,
        use_cand_mask: c_int,
        cand_topk_blocks: c_int,
        cand_block_size: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_csa2_stage_persist_comp_kv(
        comp_kv_host: *const c_void,
        gpu_comp_blocks: c_int,
        kv_block_table: *const i32,
        single_slot: c_int,
        kv_src_idx: c_int,
        max_kv_blocks: c_int,
        n_blks: c_int,
        prev_n_blks: c_int,
        persist_scratch: *mut c_void,
        persist_cap_blocks: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_csa2_flash_attn_bf16(
        q_bf16: *const c_void,
        kv_win_cur: *const c_void,
        win_ring_bf16: *const c_void,
        comp_kv_gpu: *const c_void,
        comp_kv_host: *const c_void,
        gpu_comp_blocks: c_int,
        kv_block_table: *const i32,
        topk_idxs: *const i32,
        attn_sink: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        inv_freqs: *const f32,
        out_bf16: *mut c_void,
        split_scratch: *mut c_void,
        persist_stage: *const c_void,
        persist_cap_blocks: c_int,
        m: c_int,
        h_local: c_int,
        layer_id: c_int,
        num_layers: c_int,
        kv_src_idx: c_int,
        max_comp_len: c_int,
        max_kv_blocks: c_int,
        ratio: c_int,
        index_topk: c_int,
        swa_window: c_int,
        swa_min_pos: c_int,
        ctx_bucket: c_int,
        single_slot: c_int,
        single_c_len: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_dspark_pack_k_rows_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        src_pre_f32: *const f32,
        dst_pre_f32: *mut f32,
        b: c_int,
        blk: c_int,
        k: c_int,
        row_dim: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_gather_taps_bf16(
        src_taps_bf16: *const c_void,
        src_rows: *const i32,
        dst_taps_bf16: *mut c_void,
        n_out: c_int,
        tap_dim: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_capture_mhc_mean_tap_bf16(
        h4_bf16: *const c_void,
        batch_taps_bf16: *mut c_void,
        m: c_int,
        tap_idx: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_dspark_kv_norm_rope_qdq_scatter_bf16(
        kv_bf16: *mut c_void,
        kv_norm_bf16: *const c_void,
        positions: *const i32,
        freqs32: *const f32,
        slot_ids: *const i32,
        win_kv_pool_bf16: *mut c_void,
        n: c_int,
        eps: c_float,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_dspark_bidir_flash_attn_bf16(
        q_local_bf16: *const c_void,
        win_kv_pool_bf16: *const c_void,
        slot_ids: *const i32,
        win_start: *const i32,
        win_count: *const i32,
        draft_kv_bf16: *const c_void,
        attn_sink: *const f32,
        draft_positions: *const i32,
        freqs32: *const f32,
        o_local_bf16: *mut c_void,
        b: c_int,
        blk: c_int,
        h_local: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_dspark_markov_step_p2p_argmax(
        cublas: CublasHandle,
        rank: c_int,
        base_logits_f32: *const f32,
        prev_toks: *mut i32,
        mk_embed_bf16: *const c_void,
        mk_head_bf16: *const c_void,
        d_seeds: *const u64,
        d_base_pos: *const i32,
        d_temps: *const f32,
        dot_scratch: *mut c_void,
        part_scratch: *mut c_void,
        local_best_scratch: *mut c_void,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        s2_bufs_0: *const *mut c_void,
        s2_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        f2_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        draft_out: *mut i32,
        b: c_int,
        k: c_int,
        step_j: c_int,
        v_local: c_int,
        vocab_off: c_int,
        d_mk: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_argmax_rows_f32(
        logits_f32: *const f32,
        part_scratch: *mut c_void,
        out_pairs_8b: *mut c_void,
        m: c_int,
        v_local: c_int,
        vocab_off: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_spec_win_ring_snapshot_bf16(
        win_ring_bf16: *const c_void,
        snap_ring_bf16: *mut c_void,
        slot_id: c_int,
        base_pos: c_int,
        snap_cnt: c_int,
        num_layers: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_spec_win_ring_restore_bf16(
        snap_ring_bf16: *const c_void,
        win_ring_bf16: *mut c_void,
        slot_id: c_int,
        base_pos: c_int,
        new_len: c_int,
        restore_cnt: c_int,
        num_layers: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_spec_carry_restore_bf16(
        even_ring_ckv: *const c_void,
        even_ring_cgate: *const c_void,
        carry_ckv: *mut c_void,
        carry_cgate: *mut c_void,
        slot_id: c_int,
        max_slots: c_int,
        new_len: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_dspark_scatter_embed_bf16(
        root_embeds_bf16: *const c_void,
        noise_embed_bf16: *const c_void,
        dst_embeds_bf16: *mut c_void,
        b: c_int,
        blk: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_spec_rollback_batch_bf16(
        snap_ring_bf16: *const c_void,
        win_ring_bf16: *mut c_void,
        even_ring_ckv: *const c_void,
        even_ring_cgate: *const c_void,
        carry_ckv: *mut c_void,
        carry_cgate: *mut c_void,
        meta_i32: *const i32,
        n_rb: c_int,
        max_slots: c_int,
        num_layers: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_spec_snapshot_batch_bf16(
        win_ring_bf16: *const c_void,
        snap_ring_bf16: *mut c_void,
        meta_i32: *const i32,
        n_sn: c_int,
        num_layers: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_vision_encode_image_bf16(
        cublas: CublasHandle,
        w_host: *const MzVisionHostWeights,
        patches_host_bf16: *const c_void,
        n_vit_h: c_int,
        n_vit_w: c_int,
        out_span_host_bf16: *mut c_void,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_engram_tp4_key_gate_bf16(
        h4_bf16: *const c_void,
        kv_10240_bf16: *const c_void,
        q_weight_bf16: *const c_void,
        k_weight_bf16: *const c_void,
        img_mask: *const u8,
        out_g_local: *mut f32,
        rank: c_int,
        m: c_int,
        h: c_int,
        eps: f32,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_engram_tp4_val_add_sqrsum_bf16(
        h4_bf16: *mut c_void,
        kv_10240_bf16: *const c_void,
        gates_4x_m: *const f32,
        out_h4_sqrsum: *mut f32,
        m: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allgather_f32_4rank(
        rank: c_int,
        g_local: *const f32,
        s2_bufs_1: *const *mut c_void,
        f2_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        out_4x_m: *mut f32,
        m: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_top64_rows_f32(
        logits: *const f32,
        out_top64_pairs: *mut c_void,
        m: c_int,
        v: c_int,
        vocab_start: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_set_deterministic_w2(enabled: c_int);
    pub fn mz_get_deterministic_w2() -> c_int;

    pub fn mz_p2p_reducescatter_v5_bf16(
        rank: c_int,
        local_in_bf16: *const c_void,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        tmp_pack: *mut c_void,
        out_q_bf16: *mut c_void,
        q_elems: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_reducescatter_v5_f32in_bf16(
        rank: c_int,
        local_in_f32: *const f32,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        tmp_pack: *mut c_void,
        out_q_bf16: *mut c_void,
        q_elems: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_allgather_v5_bf16(
        rank: c_int,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        buf_bf16: *mut c_void,
        q_elems: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_p2p_alltoall_4rank_bf16(
        rank: c_int,
        in_k_bf16: *const c_void,
        s1_bufs_0: *const *mut c_void,
        s1_bufs_1: *const *mut c_void,
        f1_ptrs: *const *mut u32,
        d_seq_counter: *mut u32,
        out_k4_bf16: *mut c_void,
        q_elems: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_engram_sp4_extract_k_bf16(
        kv_10240_bf16: *const c_void,
        out_k_bf16: *mut c_void,
        m: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_engram_sp4_apply_bf16(
        h4_q_bf16: *mut c_void,
        k4_q_bf16: *const c_void,
        kv_10240_q_bf16: *const c_void,
        q_weight_bf16: *const c_void,
        k_weight_bf16: *const c_void,
        img_mask_q: *const u8,
        out_h4_sqrsum_q: *mut f32,
        m_valid: c_int,
        q_rows: c_int,
        h: c_int,
        eps: f32,
        stream: CudaStream,
    ) -> c_int;

    pub fn mz_l2_discard_range(ptr: *mut c_void, bytes: usize, stream: CudaStream) -> c_int;
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MzVisionHostWeights {
    pub patch_proj_w: *const c_void,
    pub patch_proj_b: *const c_void,
    pub norm1_w: [*const c_void; 32],
    pub wqkv_w: [*const c_void; 32],
    pub wqkv_b: [*const c_void; 32],
    pub wo_w: [*const c_void; 32],
    pub wo_b: [*const c_void; 32],
    pub norm2_w: [*const c_void; 32],
    pub mlp_w1: [*const c_void; 32],
    pub mlp_w2: [*const c_void; 32],
    pub final_norm_w: *const c_void,
    pub aligner_w1_w: *const c_void,
    pub aligner_w1_b: *const c_void,
    pub aligner_w2_w: *const c_void,
    pub aligner_w2_b: *const c_void,
    pub image_start: *const c_void,
    pub image_newline: *const c_void,
    pub image_end: *const c_void,
}
unsafe impl Send for MzVisionHostWeights {}
unsafe impl Sync for MzVisionHostWeights {}

#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, Default)]
pub struct ValIdPair {
    pub val: f32,
    pub id: i32,
}

pub fn cuda_check(code: c_int, ctx: &str) {
    if code != 0 {
        let msg = unsafe {
            let ptr = cudaGetErrorString(code);
            if ptr.is_null() {
                "unknown".to_string()
            } else {
                std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        crate::watchdog::handle_fatal_cuda(code, &msg, ctx);
    }
}

pub const GPU_BIG_PAGE: usize = 2 * 1024 * 1024; // 2 MiB Ampere GPU MMU leaf page!

#[inline]
pub fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// 2 MiB GPU MMU Big-Page Slab Allocator.
/// Packs weights, scales, and KV/scratch tensors into contiguous 2 MiB-aligned VRAM slabs
/// so CUDA Driver backs 100% of allocations with 2 MiB GPU MMU leaf PTEs (zero 4 KiB/64 KiB
/// small-page fragmentation & TLB thrash on sparse 384-expert MoE + CSA2 Top-512 KV reads).
pub struct VramSlabArena {
    chunk_bytes: usize,
    slabs: Vec<*mut u8>,
    cur_base: *mut u8,
    cur_off: usize,
    cur_cap: usize,
    pub total_reserved: usize,
    pub alloc_count: usize,
}

unsafe impl Send for VramSlabArena {}

impl VramSlabArena {
    pub fn new(chunk_bytes: usize) -> Self {
        let chunk = align_up(chunk_bytes.max(GPU_BIG_PAGE), GPU_BIG_PAGE);
        Self {
            chunk_bytes: chunk,
            slabs: Vec::new(),
            cur_base: std::ptr::null_mut(),
            cur_off: 0,
            cur_cap: 0,
            total_reserved: 0,
            alloc_count: 0,
        }
    }

    pub fn alloc_bytes(&mut self, bytes: usize, align: usize) -> *mut u8 {
        let req = bytes.max(16);
        let a = align.max(256);
        self.alloc_count += 1;
        // Large tensors (> half chunk) get their own exact 2 MiB-multiple slab directly
        if req >= self.chunk_bytes / 2 {
            let sz = align_up(req, GPU_BIG_PAGE);
            let ptr = cuda_alloc::<u8>(sz);
            self.slabs.push(ptr);
            self.total_reserved += sz;
            return ptr;
        }
        let off = align_up(self.cur_off, a);
        if self.cur_base.is_null() || off + req > self.cur_cap {
            let sz = align_up(self.chunk_bytes.max(req), GPU_BIG_PAGE);
            let ptr = cuda_alloc::<u8>(sz);
            self.slabs.push(ptr);
            self.cur_base = ptr;
            self.cur_off = 0;
            self.cur_cap = sz;
            self.total_reserved += sz;
        }
        let off2 = align_up(self.cur_off, a);
        self.cur_off = off2 + req;
        unsafe { self.cur_base.add(off2) }
    }

    pub fn alloc<T>(&mut self, count: usize) -> *mut T {
        let bytes = count * std::mem::size_of::<T>();
        self.alloc_bytes(bytes, 256) as *mut T
    }

    pub fn alloc_zeroed<T>(&mut self, count: usize) -> *mut T {
        let bytes = count * std::mem::size_of::<T>();
        let ptr = self.alloc_bytes(bytes, 256);
        if bytes > 0 {
            let rc = unsafe { cudaMemset(ptr as *mut c_void, 0, bytes) };
            cuda_check(rc, "VramSlabArena::cudaMemset(0)");
        }
        ptr as *mut T
    }

    pub fn alloc_filled_ff<T>(&mut self, count: usize) -> *mut T {
        let bytes = count * std::mem::size_of::<T>();
        let ptr = self.alloc_bytes(bytes, 256);
        if bytes > 0 {
            let rc = unsafe { cudaMemset(ptr as *mut c_void, 0xFF, bytes) };
            cuda_check(rc, "VramSlabArena::cudaMemset(0xFF)");
        }
        ptr as *mut T
    }

    /// Allocate a 2 MiB-aligned dedicated slab (e.g. for KV cache pools or packed layer expert banks)
    pub fn alloc_bigpage_zeroed<T>(&mut self, count: usize) -> *mut T {
        let bytes = count * std::mem::size_of::<T>();
        let sz = align_up(bytes.max(16), GPU_BIG_PAGE);
        let ptr = cuda_alloc::<u8>(sz);
        if sz > 0 {
            let rc = unsafe { cudaMemset(ptr as *mut c_void, 0, sz) };
            cuda_check(rc, "VramSlabArena::bigpage cudaMemset(0)");
        }
        self.slabs.push(ptr);
        self.total_reserved += sz;
        self.alloc_count += 1;
        ptr as *mut T
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }
}

pub fn cuda_alloc<T>(count: usize) -> *mut T {
    let bytes = count * std::mem::size_of::<T>();
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(16)) };
    cuda_check(rc, &format!("cudaMalloc({} bytes)", bytes));
    ptr as *mut T
}

pub fn cuda_alloc_zeroed<T>(count: usize) -> *mut T {
    let ptr = cuda_alloc::<T>(count);
    let bytes = count * std::mem::size_of::<T>();
    if bytes > 0 {
        let rc = unsafe { cudaMemset(ptr as *mut c_void, 0, bytes) };
        cuda_check(rc, "cudaMemset");
    }
    ptr
}

pub fn cuda_alloc_filled_ff<T>(count: usize) -> *mut T {
    let ptr = cuda_alloc::<T>(count);
    let bytes = count * std::mem::size_of::<T>();
    if bytes > 0 {
        let rc = unsafe { cudaMemset(ptr as *mut c_void, 0xFF, bytes) };
        cuda_check(rc, "cudaMemset(0xFF)");
    }
    ptr
}

pub fn cuda_copy_h2d<T>(dst: *mut T, src: &[T]) {
    if src.is_empty() {
        return;
    }
    let bytes = src.len() * std::mem::size_of::<T>();
    let rc = unsafe {
        cudaMemcpy(
            dst as *mut c_void,
            src.as_ptr() as *const c_void,
            bytes,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    };
    cuda_check(rc, "cudaMemcpy H2D");
}

pub fn cuda_copy_h2d_bytes(dst: *mut c_void, src: &[u8]) {
    if src.is_empty() {
        return;
    }
    let rc = unsafe {
        cudaMemcpy(
            dst,
            src.as_ptr() as *const c_void,
            src.len(),
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    };
    cuda_check(rc, "cudaMemcpy H2D bytes");
}
