<p align="center">
  <img src="assets/logo.png" alt="MoNaiZi Logo" width="240" />
</p>

<h1 align="center">MoNaiZi-170HX</h1>

<p align="center">
  <strong>Dedicated Pure Rust + CUDA <code>sm_80</code> LLM Inference Engine for 4× Modded NVIDIA CMP 170HX</strong><br/>
  Zero Python · 100% Official Lossless Weights · 20,146 tok/s 31K Prefill · 456 tok/s Decode · 1M Context · Zero-Restart Multi-LoRA
</p>

<p align="center">
  <a href="README_CN.md"><strong>简体中文</strong></a> ·
  <a href="#performance">Performance</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#http-api">API</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.0.0-10B981?style=flat-square" alt="Release v1.0.0" />
  <img src="https://img.shields.io/badge/Language-100%25%20Rust%20%2B%20CUDA%20sm__80-06B6D4?style=flat-square" alt="Rust + CUDA sm_80" />
  <img src="https://img.shields.io/badge/Python-0%20Files-0F172A?style=flat-square" alt="Zero Python" />
  <img src="https://img.shields.io/badge/Hardware-4x%20CMP%20170HX%20(304GB%20HBM2e)-22C55E?style=flat-square" alt="4x CMP 170HX" />
  <img src="https://img.shields.io/badge/Unit%20Tests-32%2F32%20Pass-10B981?style=flat-square" alt="32/32 Tests" />
  <img src="https://img.shields.io/badge/License-MITNC--1.0-3B82F6?style=flat-square" alt="MIT + NO CLAUDE License (MITNC-1.0)" />
</p>

---

<p align="center">
  <img src="assets/benchmark_overview.png" alt="MoNaiZi 1.0.0 Performance Overview" width="100%" />
</p>

## Performance

| Metric | Mode | Result |
| :--- | :--- | ---: |
| **31K Cold Prefill (`31,216 tok`, `cached=0`) — Peak** | Pure Lossless Native | **`20,145.7 tok/s`** (`1.55 s` TTFT) |
| **31K Cold Prefill (`31,216 tok`, `cached=0`) — Sustained** | Pure Lossless Native | **`20,001 – 20,053 tok/s`** |
| **8K Cold Prefill (`7,842 tok`, `cached=0`)** | Pure Lossless Native | **`17,542.4 tok/s`** (`0.447 s` TTFT) |
| **C=1 Reasoning Decode (LoRA)** | Official Base + TinyERC2 (`scale=1.0`) | **`358.4 – 456.0 tok/s`** |
| **C=1 Reasoning Decode (Native)** | Pure Lossless Native (`scale=0.0`) | **`276.5 – 300.8 tok/s`** |
| **C=1 LoRazor Thinking Decode** | Official Base + Runtime LoRA | **`231.5 – 275.0 tok/s`** |
| **C=1 Sustained Decode / Chinese Prose** | Pure Lossless Native | **`188.1 – 230.5 tok/s`** |
| **C=1 Complex Code / SVG** | Pure Lossless Native | **`400.7 tok/s`** (`2,559 tok`) |
| **C=8 Concurrent Aggregate** | Continuous Batching (`1M` KV Pool) | **`588.2 tok/s`** (`0.157 s` max TTFT) |
| **Fictional-Entity Abstention** | Pure Lossless Native | **`12 / 12 (100%)`** · `0` Loops |
| **Hard Reasoning & Logic** | Pure Lossless Native | **`17 / 18 (94.4%)`** |
| **Tool-Calling + Thinking** | OpenAI + Anthropic | **`100% Pass`** · `0` DSML Leaks |
| **Pure-Rust Multimodal Vision** | Native Image + GPU ViT | **`4 / 4 (100%)`** (`0.14 s` TTFT) |
| **Hot-Swap Multi-LoRA** | Zero-Restart `/v1/lora/load` | **`156.1 ms`** · `lora_scale ∈ [0.0, 2.55]` |
| **Stability & Hardware** | 4× CMP 170HX (`304 GB HBM2e`) | `Watchdog 0` · `ECC 0/0/0/0` · `32/32` Tests |

---

## Architecture

- **4-GPU Interleaved Equi-Time Asymmetric TP4 (0 B Extra Weight VRAM)** — Matches heterogeneous modded CMP 170HX stacks (`80G + 64G + 80G + 80G`, `128 / 124 / 110 / 108 SMs`) by slicing MoE intermediate dimensions (`NI = 2304`) with interleaved `L0..19` balance and Multi-CTA occupancy (`±1.4 ms` skew).
- **Custom `sm_80` MXFP4 & FP8 Tensor Core Kernels** — Hand-tuned Ampere `sm_80` kernels (`cuda/monaizi_mxfp4_sm80.cu`, `cuda/monaizi_fp8_sm80.cu`) with fused dequantization for 100% lossless official `DeepSeek-V4.1-Flash-1214`.
- **PCIe Gen4 x4 Zero-Stall P2P Collectives & CUDA Graphs** — Custom P2P All-Reduce (`cuda/monaizi_p2p.cu`) for `iommu=pt` + ACS-off topologies with persistent CUDA Graphs and `CUDA_MODULE_LOADING=EAGER`.
- **1M-Token Paged CSA2 Attention + Prefix Caching + DSpark + Engram** — Full `1,048,576`-token KV capacity, Blake3 radix prefix cache, CSA2 attention (`cuda/monaizi_csa2_attn.cu`), DSpark (`cuda/monaizi_dspark.cu`), and zero-copy mmap Engram (`src/engram.rs`).
- **Zero-Restart Hot-Swap Multi-LoRA** — Dedicated `sm_80` LoRA kernels (`cuda/monaizi_lora_sm80.cu`) with live `~156 ms` adapter mount/unmount and per-request `lora_scale`.
- **Production Agentic Runtime** — Drop-in OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`, `llguidance` + `toktrie` constrained decoding, zero-leak DSML tool parser, pure-Rust + CUDA ViT vision, KV snapshots, and lock-free watchdog.

---

## Quick Start

### 1. Build (Pure Cargo + NVCC, Zero Python)

```bash
# Prerequisites: Rust toolchain (cargo/rustc), CUDA Toolkit (/usr/local/cuda/bin/nvcc), g++-14
git clone https://github.com/ZackO2o/MoNaiZi-170HX.git
cd MoNaiZi-170HX

cargo test --release
cargo build --release
```

### 2. OS & PCIe Tuning

Recommended GRUB kernel flags for direct PCIe P2P DMA:
```text
iommu=pt pci=realloc
```
See [deploy/monaizi-hw-tune.service](deploy/monaizi-hw-tune.service) and [deploy/monaizi-serve.service](deploy/monaizi-serve.service) for turnkey systemd units.

### 3. Run Server

```bash
CUDA_MODULE_LOADING=EAGER \
LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
./target/release/monaizi serve \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --host 0.0.0.0 \
  --port 8100 \
  --model-name DeepSeek-V4.1-Flash-1214-170HX \
  --max-chunk 10496 \
  --max-slots 32 \
  --max-comp-len 1048576
```

---

## HTTP API

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness probe & live GPU/KV telemetry |
| `GET` | `/v1/models` | List served model (`DeepSeek-V4.1-Flash-1214-170HX`) |
| `POST` | `/v1/chat/completions` | OpenAI Chat / Tools / Vision / Reasoning / SSE + `lora_scale` |
| `POST` | `/v1/messages` | Anthropic Messages API |
| `GET` | `/v1/lora/list` | Inspect active LoRA adapter & scale |
| `POST` | `/v1/lora/load` | Zero-restart hot-load PEFT `safetensors` LoRA (`~156 ms`) |
| `POST` | `/v1/lora/unload` | Instant unload back to 100% pure base weights |
| `POST` | `/v1/state/save` / `/v1/state/load` | Prefix KV cache snapshot management |
| `GET` | `/debug/diag` | Live scheduler, latency, P2P & watchdog diagnostics |

```bash
# Hot-load LoRA adapter (~156 ms, zero downtime)
curl -s -X POST http://127.0.0.1:8100/v1/lora/load \
  -H "Content-Type: application/json" \
  -d '{"path": "/var/lib/monaizi/loras/tiny-erc2", "scale": 1.0}'

# Per-request lora_scale (0.0 = pure official base, 1.0 = full LoRA)
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214-170HX",
    "messages": [{"role": "user", "content": "Explain PCIe ACS impact on 4x GA100 P2P DMA."}],
    "max_tokens": 512,
    "lora_scale": 0.0
  }'

# Unload adapter
curl -s -X POST http://127.0.0.1:8100/v1/lora/unload
```

---

## Repository Layout

```text
MoNaiZi-170HX/
├── Cargo.toml                 # Pure Rust manifest (v1.0.0, 0 Python)
├── build.rs                   # Automated NVCC sm_80 static CUDA library builder
├── src/                       # Rust engine, TP4 scheduler, HTTP/SSE server, DSML, Vision, LoRA
├── cuda/                      # Custom sm_80 CUDA kernels (MXFP4, FP8, CSA2, DSpark, P2P, LoRA, ViT)
├── deploy/                    # Systemd service & 4x CMP 170HX hardware-tuning units
└── assets/                    # Project logo & performance infographic
```

---

## License

Copyright (c) 2026 ZackO2o. Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`).
