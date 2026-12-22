mod config;
mod dsml;
mod engram;
mod engine;
mod ffi;
mod guidance;
mod loader;
mod server;
mod snapshot;
mod specmem;
mod vision;
mod watchdog;

use anyhow::Result;
use clap::{Parser, Subcommand};
use engine::MoNaiZiEngine;
use server::{run_http_server, ServerConfig};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "monaizi", about = "MoNaiZi — Dedicated Rust + CUDA sm_80 Engine for 4x CMP 170HX (5:4:5:5)")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run local inference & benchmark directly on DeepSeek-V4.1-Flash-1214
    Bench {
        #[arg(long, default_value = "/data/models/DeepSeek-V4.1-Flash-1214")]
        model_dir: PathBuf,
        #[arg(long)]
        overlay: Option<PathBuf>,
        #[arg(long)]
        lora: Option<PathBuf>,
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
        #[arg(long, default_value_t = 1024)]
        max_chunk: usize,
        #[arg(long, default_value_t = 8192)]
        max_comp_len: usize,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
        #[arg(long)]
        no_engram: bool,
        #[arg(long)]
        preload_engram: bool,
        #[arg(long)]
        no_cuda_graph: bool,
        #[arg(long)]
        exact_fp8_act: bool,
        #[arg(long)]
        dspark: bool,
        #[arg(long)]
        verify_dspark: bool,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 0)]
        bench_prefill_len: usize,
    },
    /// Launch production continuous-batching OpenAI + Anthropic HTTP/SSE server
    Serve {
        #[arg(long, default_value = "/data/models/DeepSeek-V4.1-Flash-1214")]
        model_dir: PathBuf,
        #[arg(long)]
        overlay: Option<PathBuf>,
        #[arg(long)]
        lora: Option<PathBuf>,
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8100)]
        port: u16,
        #[arg(long, default_value = "DeepSeek-V4.1-Flash-1214-170HX")]
        model_name: String,
        #[arg(long, default_value_t = 1024)]
        max_chunk: usize,
        #[arg(long, default_value_t = 16)]
        max_slots: usize,
        #[arg(long, default_value_t = 8192)]
        max_comp_len: usize,
        #[arg(long)]
        no_engram: bool,
        #[arg(long)]
        preload_engram: bool,
        #[arg(long)]
        no_cuda_graph: bool,
        #[arg(long)]
        no_dspark: bool,
        #[arg(long)]
        exact_fp8_act: bool,
    },
}

fn main() -> Result<()> {
    // MoNaiZi v21.0: Force eager CUDA module loading BEFORE any thread or CUDA context starts!
    // Eliminates CUDA 12 lazy cuLibraryGetModule() rwlock deadlocks during live multi-GPU P2P execution.
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Bench {
            model_dir,
            overlay,
            lora,
            lora_scale,
            max_chunk,
            max_comp_len,
            max_tokens,
            no_engram,
            preload_engram,
            no_cuda_graph,
            exact_fp8_act,
            dspark,
            verify_dspark,
            prompt,
            bench_prefill_len,
        } => {
            watchdog::install_worker_panic_hook();
            let overlay = overlay.or_else(|| {
                std::env::var("MONAIZI_OVERLAY")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            let lora = lora.or_else(|| {
                std::env::var("MONAIZI_LORA")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            let load_dspark = dspark || verify_dspark;
            let mut eng = MoNaiZiEngine::load(
                &model_dir,
                overlay.as_deref(),
                lora.as_deref(),
                lora_scale,
                max_chunk,
                2,
                max_comp_len,
                !no_engram,
                preload_engram,
                !no_cuda_graph,
                load_dspark,
            )?;

            let prompts: Vec<(&str, String)> = if let Some(p) = prompt {
                vec![("custom", p)]
            } else {
                vec![
                    ("capital", "The capital of France is".to_string()),
                    ("math", "Question: What is 17 * 23? Answer step by step:\n".to_string()),
                    ("code", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n".to_string()),
                    ("chinese", "请简明扼要地解释什么是量子纠缠：\n".to_string()),
                    ("code_warm", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n".to_string()),
                ]
            };

            for (name, text) in prompts {
                let enc = eng
                    .tokenizer
                    .encode(text.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("encode err: {}", e))?;
                let mut ids: Vec<i32> = Vec::with_capacity(enc.get_ids().len() + 1);
                ids.push(eng.cfg.bos_token_id);
                for &id in enc.get_ids() {
                    ids.push(id as i32);
                }

                println!("\n==================== [{}] (prompt={} toks) ====================", name, ids.len());

                if verify_dspark {
                    let (base_ids, pp_b, tg_b, e_b, g_b) = eng.generate_greedy(&ids, max_tokens, exact_fp8_act);
                    let (dsp_ids, st) = eng.generate_dspark_greedy(&ids, max_tokens, exact_fp8_act);
                    let exact_match = base_ids == dsp_ids;
                    let mut first_diff = None;
                    for i in 0..base_ids.len().min(dsp_ids.len()) {
                        if base_ids[i] != dsp_ids[i] {
                            first_diff = Some((i, base_ids[i], dsp_ids[i]));
                            break;
                        }
                    }
                    let u32_ids: Vec<u32> = dsp_ids.iter().map(|&x| x as u32).collect();
                    let decoded = eng.tokenizer.decode(&u32_ids, true).map_err(|e| anyhow::anyhow!("{}", e))?;
                    println!("OUTPUT ({} toks):\n{}", dsp_ids.len(), decoded);
                    println!("PARITY: exact_match={} (first_diff={:?})", exact_match, first_diff);
                    println!(
                        "BASE:   Prefill = {:.1} tok/s | Decode = {:.2} tok/s (CPU/Engram {:.2} ms + GPU {:.2} ms)",
                        pp_b, tg_b, e_b, g_b
                    );
                    println!(
                        "DSPARK: Prefill = {:.1} tok/s | Decode = {:.2} tok/s | MeanAccept = {:.2}/6.0 tok/step ({} steps) | Draft = {:.2} ms + Verify(M=6) = {:.2} ms + Engram = {:.2} ms",
                        st.prefill_tps, st.decode_tps, st.mean_accept, st.steps, st.mean_draft_ms, st.mean_verify_ms, st.mean_engram_ms
                    );
                } else if dspark {
                    let (dsp_ids, st) = eng.generate_dspark_greedy(&ids, max_tokens, exact_fp8_act);
                    let u32_ids: Vec<u32> = dsp_ids.iter().map(|&x| x as u32).collect();
                    let decoded = eng.tokenizer.decode(&u32_ids, true).map_err(|e| anyhow::anyhow!("{}", e))?;
                    println!("OUTPUT ({} toks):\n{}", dsp_ids.len(), decoded);
                    println!(
                        "DSPARK: Prefill = {:.1} tok/s | Decode = {:.2} tok/s | MeanAccept = {:.2}/6.0 tok/step ({} steps) | Draft = {:.2} ms + Verify(M=6) = {:.2} ms + Engram = {:.2} ms",
                        st.prefill_tps, st.decode_tps, st.mean_accept, st.steps, st.mean_draft_ms, st.mean_verify_ms, st.mean_engram_ms
                    );
                } else {
                    let (gen_ids, pp_tps, tg_tps, eng_ms, gpu_ms) = eng.generate_greedy(&ids, max_tokens, exact_fp8_act);
                    let u32_ids: Vec<u32> = gen_ids.iter().map(|&x| x as u32).collect();
                    let decoded = eng.tokenizer.decode(&u32_ids, true).map_err(|e| anyhow::anyhow!("{}", e))?;
                    println!("OUTPUT ({} toks):\n{}", gen_ids.len(), decoded);
                    println!(
                        "SPEED: Prefill = {:.1} tok/s | Decode = {:.2} tok/s ({:.2} ms/tok = CPU/Engram {:.2} ms + 4-GPU Graph {:.2} ms)",
                        pp_tps, tg_tps, eng_ms + gpu_ms, eng_ms, gpu_ms
                    );
                }
            }

            if bench_prefill_len > 0 {
                let base = "In modern computer architecture, memory bandwidth rather than floating-point compute increasingly dictates LLM inference latency. ";
                let enc = eng.tokenizer.encode(base, false).map_err(|e| anyhow::anyhow!("{}", e))?;
                let mut ids = vec![eng.cfg.bos_token_id];
                while ids.len() < bench_prefill_len {
                    for &t in enc.get_ids() {
                        if ids.len() < bench_prefill_len {
                            ids.push(t as i32);
                        }
                    }
                }
                println!("\n==================== [PREFILL BENCH {} toks] ====================", ids.len());
                if dspark || verify_dspark {
                    let (_, st) = eng.generate_dspark_greedy(&ids, 96, exact_fp8_act);
                    println!(
                        "PREFILL ({} toks): {:.1} tok/s | Post-Prefill DSpark Decode: {:.2} tok/s (Accept={:.2}, Draft={:.2}ms, Ver={:.2}ms, Eng={:.2}ms)",
                        ids.len(), st.prefill_tps, st.decode_tps, st.mean_accept, st.mean_draft_ms, st.mean_verify_ms, st.mean_engram_ms
                    );
                } else {
                    let (_, pp_tps, tg_tps, eng_ms, gpu_ms) = eng.generate_greedy(&ids, 32, exact_fp8_act);
                    println!(
                        "PREFILL ({} toks): {:.1} tok/s | Post-Prefill Decode: {:.2} tok/s (CPU/Engram {:.2} ms + GPU {:.2} ms)",
                        ids.len(), pp_tps, tg_tps, eng_ms, gpu_ms
                    );
                }
            }
        }
        Commands::Serve {
            model_dir,
            overlay,
            lora,
            lora_scale,
            api_key,
            host,
            port,
            model_name,
            max_chunk,
            max_slots,
            max_comp_len,
            no_engram,
            preload_engram,
            no_cuda_graph,
            no_dspark,
            exact_fp8_act,
        } => {
            watchdog::install_worker_panic_hook();
            let overlay = overlay.or_else(|| {
                std::env::var("MONAIZI_OVERLAY")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            let lora = lora.or_else(|| {
                std::env::var("MONAIZI_LORA")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            let eng = MoNaiZiEngine::load(
                &model_dir,
                overlay.as_deref(),
                lora.as_deref(),
                lora_scale,
                max_chunk,
                max_slots,
                max_comp_len,
                !no_engram,
                preload_engram,
                !no_cuda_graph,
                !no_dspark,
            )?;
            let api_key = api_key.or_else(|| {
                std::env::var("MONAIZI_API_KEY")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
            let scfg = ServerConfig {
                model_dir,
                overlay: overlay.as_ref().map(|p| p.display().to_string()),
                api_key,
                host,
                port,
                model_name,
                exact_fp8_act,
                enable_dspark: !no_dspark,
            };
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(8)
                .enable_all()
                .build()?;
            rt.block_on(run_http_server(eng, scfg))?;
        }
    }
    Ok(())
}
