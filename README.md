<p align="center">
  <img src="assets/logo.png" alt="MoNaiZi Logo" width="220" />
</p>

<h1 align="center">MoNaiZi-170HX</h1>

<p align="center">
  <strong>Dedicated Pure Rust + CUDA <code>sm_80</code> Inference Engine for 4× Modded NVIDIA CMP 170HX</strong><br/>
  Zero Python · 100% Pure Lossless Native Weights · 19,093 tok/s 64K Cold Prefill · 1,375 tok/s C=32 Decode · 1M Context · Hot-Swap Multi-LoRA
</p>

<p align="center">
  <a href="README_CN.md"><strong>简体中文</strong></a> ·
  <a href="README_A100_A800.md"><strong>4× A100 / A800 80GB Guide</strong></a> (<a href="README_A100_A800_CN.md">中文</a>) ·
  <a href="#benchmark-results">Benchmarks</a> ·
  <a href="#hardware-drivers--kernel-requirements">Hardware &amp; Drivers</a> ·
  <a href="#step-by-step-deployment">Deployment</a> ·
  <a href="#cli-flags--environment-variables">Parameters</a> ·
  <a href="#http-api-reference">API</a> ·
  <a href="#contributors">Contributors</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.1.2-10B981?style=flat-square" alt="Release v1.1.2" />
  <img src="https://img.shields.io/badge/Stack-100%25%20Rust%20%2B%20CUDA%20sm__80-06B6D4?style=flat-square" alt="Rust + CUDA sm_80" />
  <img src="https://img.shields.io/badge/Python-0%20Files-0F172A?style=flat-square" alt="Zero Python" />
  <img src="https://img.shields.io/badge/Precision-100%25%20Pure%20Lossless%20(NLL%200.55536)-22C55E?style=flat-square" alt="Pure Lossless" />
  <img src="https://img.shields.io/badge/Hardware-4x%20CMP%20170HX%20(304%20GiB%20HBM2e)-0EA5E9?style=flat-square" alt="4x CMP 170HX" />
  <img src="https://img.shields.io/badge/Unit%20Tests-37%2F37%20Pass-10B981?style=flat-square" alt="37/37 Tests" />
  <img src="https://img.shields.io/badge/License-MITNC--1.0-3B82F6?style=flat-square" alt="MIT + NO CLAUDE License (MITNC-1.0)" />
</p>

---

> **4× NVIDIA A100 / A800 80GB (`a100-a800` Branch)**: This branch integrates all 5 symmetric 4×80GB TP4, NV8-First TwoShot, Async-L14 Engram, CUDA Graph padding, and L2-streaming MXFP4 MoE optimizations (while staying 100% compatible with 4× CMP 170HX).
> See **[README_A100_A800.md](README_A100_A800.md)** ([中文版](README_A100_A800_CN.md)) and [`deploy/monaizi-a100-a800.service`](deploy/monaizi-a100-a800.service) for A100/A800 build, deployment, and verified benchmarks.

<p align="center">
  <img src="assets/benchmark_overview.png" alt="MoNaiZi 1.1.0 Real-Silicon Benchmark Overview" width="100%" />
</p>

## Benchmark Results

All numbers below are measured live on **4× Modded NVIDIA CMP 170HX (`80G + 64G + 80G + 80G`)** serving official lossless **`DeepSeek-V4.1-Flash-1214`** weights (zero activation quantization, zero FP8 Q/K/V/P approximation, zero router pruning).

### 1. SparkModelBench — Fidelity, Prefill, Needles & Generation

| Benchmark Lane | Metric | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| **Prompt Fidelity (NLL)** | Short Mix (`23,527 tok`) | **`1.29121`** (`PPL 3.64`) | `non_finite = 0` |
| **Prompt Fidelity (NLL)** | Long 32K Doc (`31,430 tok`) | **`0.55536`** (`PPL 1.74`) | Native lossless parity · `non_finite = 0` |
| **Prompt Fidelity (NLL)** | Overall (`54,957 tok`) | **`0.87037`** (`PPL 2.39`) | `non_finite = 0` |
| **2-Hop Long-Context Needles** | `16K / 32K / 64K / 128K` | **`24 / 24 (100.0%)`** | `58.09 s` total (`6/6` at every depth) |
| **8K Prefill** | Cold (`cached=0`) / Warm Replay | **`15,494`** / **`160,577 tok/s`** | Cold TTFT `0.53 s` · Warm `0.05 s` |
| **32K Prefill** | Cold (`cached=0`) / Warm Replay | **`18,272`** / **`424,973 tok/s`** | Peak `18,312` · Cold TTFT `1.79 s` |
| **64K Prefill** | Cold (`cached=0`) / Warm Replay | **`19,093`** / **`566,152 tok/s`** | Median `18,949` · Cold TTFT `3.43 s` |
| **128K Prefill** | Cold (`cached=0`) / Warm Replay | **`18,618`** / **`714,242 tok/s`** | Peak `18,638` · Cold TTFT `7.04 s` |
| **256K Prefill** | Cold (`cached=0`) / Warm Replay | **`16,216`** / **`820,287 tok/s`** | Cold TTFT `16.16 s` · Warm `0.32 s` |
| **RigMark Generation** | Code / Prose / Structured JSON | **`273.0`** / **`157.2`** / **`423.9 tok/s`** | **`15 / 15`** basic gates passed |
| **RigMark Concurrency (Code)** | `C=1 / C=2 / C=4 / C=8` | **`248`** / **`285`** / **`583`** / **`744 tok/s`** | `C=4`: `178/stream` · `C=8`: `124/stream` |
| **SparkGLM Staggered C4** | `4 × 15.5K` prompt + `400 tok` | **`11.59 s`** median wall (`11.35 s` best) | `max_visible_gap = 0.24 s` · 100% full |
| **RigMark Agent Quality** | Coding, Tools, Retrieval, Security | **`11 / 12`** tasks passed | Go / Node / Python / Tooling / Security |

### 2. High-Concurrency, Sampling Temperature & Extreme-Context Stress Tests

| Stress Test | Workload | Accuracy / Pass | Measured Throughput |
| :--- | :--- | :--- | ---: |
| **C=32 Full Saturation (`T=0.0`)** | 32 concurrent × 256 tok (24 Base + 8 Uncensored) | **`32 / 32 (100%)`** | **`1,375.4 tok/s`** (`43.0 tok/s` per req) |
| **C=32 Coupled Gumbel (`T=0.8`)** | 32 concurrent × 256 tok (`top_p=0.95`, 0% bias) | **`32 / 32 (100%)`** | **`1,219.0 tok/s`** (`38.1 tok/s` per req, **88.6%** of `T=0`) |
| **C=16 Mixed Concurrency** | `T=0.0` / `T=0.6` (192 tok/req) | **`16 / 16 (100%)`** | **`844.1`** / **`832.7 tok/s`** (**98.7%** of `T=0`) |
| **C=1 Coupled Gumbel DSpark** | Code `T=0.0 / 0.6 / 0.8 / 1.0` | `0%` distribution bias | **`228.5 / 239.8 / 235.3 / 232.3 tok/s`** |
| **C=1 Coupled Gumbel DSpark** | Prose `T=0.0 / 0.6 / 0.8 / 1.0` | `0%` distribution bias | **`287.2 / 208.7 / 241.3 / 187.4 tok/s`** |
| **40-Layer PEFT LoRA Prefill** | `Uncensored` `8K / 32K / 64K` Cold NIAH | **`100%`** exact recall | **`14,590 / 17,271 / 18,001 tok/s`** (`<1%` overhead) |
| **C=4 × 64K Concurrent NIAH** | `235,189` active KV tokens simultaneously | **`4 / 4 (100%)`** exact | **`16,800.3 tok/s`** aggregate (`14.00 s`) |
| **414K Single-Session Cold NIAH** | `413,963` tokens, `cached=0` | **`100%`** exact recall | **`14,514.0 tok/s`** (`28.52 s`) |
| **Tier-3 DDR4 KV Restore (12K)** | Coalesced Pinned H2D DMA after full GPU eviction | **`100%`** exact recall | **`54.8 ms`** E2E (`~6.9 ms` restore, **222K+ tok/s**) |
| **Endurance & Watchdog** | 581+ stress requests + 14-min full suite | **`Watchdog 0`** · **`35/35`** tests | GPU Temps `35–54°C` · Free VRAM `601/453/673/525 MiB` |

---

## Hardware, Drivers & Kernel Requirements

<p align="center">
  <img src="assets/hardware_topology.png" alt="MoNaiZi 4x CMP 170HX Asymmetric TP4 + SP4 Hardware Topology" width="100%" />
</p>

### Verified Production Stack

| Layer | Specification | Requirement / Notes |
| :--- | :--- | :--- |
| **GPUs** | **4× Modded NVIDIA CMP 170HX** (`GA100`, `sm_80`) | `80G (128 SM)` + `64G (124 SM)` + `80G (110 SM)` + `80G (108 SM)` = **304 GiB HBM2e**, VBIOS `92.00.67.00.01`, `250W TDP`, PCIe **Gen4 x16** |
| **GPU Driver & P2P Module** | **NVIDIA `615.71.09` Open Kernel Module (`Dual MIT/GPL`)** + **CMP170HX P2P / Unlocker (`cmpunlocker/nvidia.ko`)** | **Critical:** Stock NVIDIA drivers disable GPU-to-GPU P2P on CMP 170HX. A patched open kernel module (`cmpunlocker` / `cmp170hx-linux-p2p`) is required to unlock full-mesh PCIe Gen4 x16 P2P DMA (`cudaDeviceEnablePeerAccess`). |
| **CUDA Toolkit** | **CUDA `12.8` (`V12.8.93`)** | Installed at `/usr/local/cuda` with `nvcc` and `libcublas.so`. |
| **Host Compiler & Rust** | **`g++-14`** + **`rustc 1.100+` (`cargo`)** | Zero Python required for build or runtime (`0 .py` files). |
| **CPU & Host RAM** | **Dual AMD EPYC 7452** (64C / 128T, 2 NUMA) + **256 GiB DDR4** | Holds `189 GiB` zero-copy `mmap` Engram + `23.86 GiB` shared portable UVA 1M KV pool + `12 GiB` Tier-3 Radix DDR4 KV cache. |
| **OS & Linux Kernel** | **Ubuntu 26.04 LTS**, Linux **`7.0.0-48-generic x86_64`** | Any modern Linux kernel (6.8+ / 7.0+) with `iommu=pt` works. |
| **Storage** | **NVMe SSD (`>= 600 GiB` free)** | Stores `~510 GiB` official `DeepSeek-V4.1-Flash-1214` weights + optional BLAKE3 KV snapshots (`POSIX_FADV_DONTNEED` protected). |

### Required GRUB Kernel Parameters & PCIe Tuning

Add the following to `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`) and run `sudo update-grub && sudo reboot`:

```text
iommu=pt iomem=relaxed apparmor=0
```

What [deploy/monaizi-hw-tune.service](deploy/monaizi-hw-tune.service) applies automatically on boot:
1. **GPU Clocks & Persistence**: `nvidia-smi -pm 1` and `nvidia-smi -lgc 1410,1410` (locks CMP 170HX SM clock at 1410 MHz).
2. **PCIe ACS Disable (under `iommu=pt`)**: Clears `ECAP_ACS+0x6.w=0000` on every GPU root port so Peer-to-Peer DMA bypasses the CPU root complex.
3. **PCIe `MaxReadReq = 4096B`**: Sets `CAP_EXP+08.w=5000:7000` on all 4 NVIDIA PCIe endpoints for maximum Gen4 DMA burst throughput.
4. **CPU & NUMA Zero-Jitter**: `cpupower frequency-set -g performance`, disables deep `cpuidle` C-states (`state[1-9]*`), holds `/dev/cpu_dma_latency = 0` at runtime, disables `kernel.numa_balancing=0`, sets `vm.swappiness=1`, and disables NVMe APST (`nvme set-feature -f 0x0c -v 0`).
5. **Optional HBM2e Clock Tuning**: Under `iomem=relaxed` (when `/usr/local/bin/hbm_mclk` is installed), tunes per-BDF HBM2e NDIV safely with stock refresh timing.

---

## Step-by-Step Deployment

### Step 1 — Verify GPU Driver, P2P Topology & Toolchain

```bash
# 1. Confirm 4x CMP 170HX, PCIe Gen4 x16, and Open/P2P driver module
nvidia-smi --query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,memory.total --format=csv
nvidia-smi topo -m
modinfo nvidia | grep -E "filename|version|license"

# 2. Confirm kernel cmdline contains iommu=pt
grep -oE 'iommu=[^ ]+|iomem=[^ ]+' /proc/cmdline

# 3. Confirm CUDA 12.8, g++-14, and Rust cargo are in PATH
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
nvcc --version | tail -n 2
g++-14 --version | head -n 1
rustc --version
```

### Step 2 — Clone, Compile & Verify Unit Tests (Zero Python)

```bash
git clone https://github.com/ZackO2o/MoNaiZi-170HX.git /root/MoNaiZi
cd /root/MoNaiZi

export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
cargo build --release
cargo test --release   # Expect: 37 passed; 0 failed
```

### Step 3 — Install Production Systemd Units

```bash
# 1. Install hardware-tuning service (update PCI BDFs in monaizi-hw-tune.service if using hbm_mclk)
sudo cp deploy/monaizi-hw-tune.service /etc/systemd/system/
sudo cp deploy/monaizi-serve.service /etc/systemd/system/

# 2. Reload systemd, run hardware tune, and start inference server
sudo systemctl daemon-reload
sudo systemctl enable --now monaizi-hw-tune.service
sudo systemctl enable --now monaizi-serve.service

# 3. Follow live boot progress (4 parallel GPU loaders -> ~8-9 min cold NVMe load)
journalctl -u monaizi-serve.service -f
```

> **Dual-Model Serving (Base + Uncensored LoRA on 1 Shared Base):** Pass `--lora /path/to/peft-lora` in `monaizi-serve.service` to expose both `DeepSeek-V4.1-Flash-1214-170HX` (`lora=off`, 100% pure official base) and `DeepSeek-V4.1-Flash-1214-170HX-Uncensored` (`lora=on`) simultaneously with zero extra base-weight VRAM.

### Step 4 — Verify Readiness & Run Smoke Test

```bash
# Readiness & telemetry check
curl -s http://127.0.0.1:8100/health | jq '{status, models, dspark_enabled, engram_ddr4_warm, watchdog}'

# Pure lossless inference test
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214-170HX",
    "messages": [{"role": "user", "content": "Compute 27 * 43 + 19."}],
    "max_tokens": 256,
    "reasoning_effort": "low"
  }' | jq '.choices[0].message'
```

---

## CLI Flags & Environment Variables

### `monaizi serve` CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model-dir <PATH>` | `/data/models/DeepSeek-V4.1-Flash-1214` | Read-only HuggingFace safetensors directory (includes Vision & Engram) |
| `--lora <PATH>` | *(none)* | Optional startup PEFT `safetensors` LoRA directory (enables `-Uncensored` model alias) |
| `--lora-scale <FLOAT>` | `1.0` | Default LoRA scaling factor (`0.0..2.55`, overridable per-request) |
| `--model-name <STR>` | `DeepSeek-V4.1-Flash-1214-170HX` | Served OpenAI/Anthropic base model ID |
| `--host <IP>` / `--port <U16>` | `0.0.0.0` / `8100` | HTTP/SSE listen address and port |
| `--api-key <STR>` | *(none)* | Optional Bearer / `x-api-key` authentication token (`MONAIZI_API_KEY`) |
| `--max-chunk <N>` | `1024` *(prod: `10496`)* | Max prefill chunk size (10,496 recommended for SP4 + TBO peak throughput) |
| `--max-slots <N>` | `16` *(prod: `32`)* | Max concurrent active batch slots (`C=1..32`) |
| `--max-comp-len <N>` | `8192` *(prod: `1048576`)* | Max context window length (set `1048576` for full 1M hybrid KV) |
| `--no-dspark` | `false` | Disable DSpark 5-token speculative decoding (enabled by default) |
| `--no-cuda-graph` | `false` | Disable persistent CUDA Graph capture |
| `--no-engram` / `--preload-engram` | `false` / `false` | Disable Engram or block startup until all 189 GiB Engram pages are warm |
| `--exact-fp8-act` | `false` | Force strict BF16 activation matmul path everywhere |

### Runtime Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CUDA_MODULE_LOADING` | `EAGER` | Automatically forced to `EAGER` at process start to prevent CUDA 12 lazy-load P2P stalls |
| `MONAIZI_TBO_SP4` | `1` | SP4 split-collective (RS → `M/4` mHC/Norm → Exact-BF16 AG); saves `435 MiB`/GPU VRAM |
| `MONAIZI_YOCO_CED` | `1` | Exact YOCO Cross-Layer Early-Drop (`keep(L) = 128 + (39 - L) * 127`, 100% lossless) |
| `MONAIZI_L2_DISCARD` | `1` | Ampere `discard.global.L2` on dead prefill temporaries to eliminate HBM2e writeback waste |
| `MONAIZI_MOE_PAIR` | `0` | `0` selects zero-spill `v17/v25 + v21` MoE kernels (fastest on CMP 170HX); `1` enables paired `v27/v26` |
| `MONAIZI_DEFAULT_LORA_MODE` | `off` | Default LoRA state on base model (`off` = pure base; `-Uncensored` model always defaults `on`) |
| `MONAIZI_DEFAULT_THINKING` | `on` (`high`) | Default thinking state when request omits thinking/effort flags (`reasoning_effort="high"`, score `75`, budget `4096` when `max_tokens` omitted or `>= 6144`; set `off`/`0` to disable) |
| `MONAIZI_DEFAULT_THINKING_MIN_MAX_TOKENS` | `6144` | Minimum `max_tokens` for implicit default thinking (prevents reasoning from starving explicit tight budgets like `60/400/4096`; explicit `reasoning_effort` flags are always honored) |
| `MONAIZI_MAX_CUDA_GRAPHS` | `12` (`SP4`+LoRA) | Rank-invariant 40L CUDA Graph LRU slot cap (`2..32`); defaults to `12` with SP4+LoRA / `14` base |
| `MONAIZI_MAX_THINKING_BUDGET` | `16384` | Hard safety ceiling on per-request thinking tokens |
| `MONAIZI_MAX_OUTPUT_TOKENS` | `200000` | Maximum allowed `max_tokens` / `max_completion_tokens` (requests exceeding this return HTTP `400`) |
| `MONAIZI_DETERMINISTIC_W2` | `0` | `0` = max throughput (`atomicAdd` W2 MoE); `1` = strict bit-exact deterministic W2 + CUDA Graphs (also live-toggleable via `/debug/diag?deterministic=1`) |
| `MONAIZI_LOOP_GUARD` | `1` | Automatic repetition/overthinking loop protection |
| `MONAIZI_SNAPSHOT_DIR` | `/var/lib/monaizi/snapshots` | Persistent BLAKE3-verified NVMe CoW KV snapshot directory |
| `MONAIZI_LORA_DIR` | `/var/lib/monaizi/loras` | Allowed root directory for zero-restart `/v1/lora/load` hot-swapping |

---

## HTTP API Reference

| Method | Endpoint | Capabilities |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness, GPU/VRAM/KV telemetry, `engram_ddr4_warm`, `watchdog` counters |
| `GET` | `/v1/models` | Lists served models (`DeepSeek-V4.1-Flash-1214-170HX`, optional `-Uncensored`) & capabilities |
| `POST` | `/v1/chat/completions` | OpenAI Chat, SSE streaming, Vision (`image_url`), DSML Tool Calling, Strict JSON Schema (`llguidance`), `reasoning_effort` (`off`/`none`/`low`/`medium`/`high`/`xhigh`/`max`), `lora`/`lora_scale`, `cache_salt`/`prompt_cache_key`, `state_id` |
| `POST` | `/v1/completions` | Raw text completions, echo logprobs (`SparkModelBench` fidelity compatible), SSE streaming |
| `POST` | `/v1/messages` · `/v1/messages/count_tokens` | Anthropic Messages API (thinking blocks, tools, vision, SSE streaming) |
| `GET` / `POST` | `/v1/lora/list` · `/v1/lora/load` · `/v1/lora/unload` | Zero-restart PEFT `safetensors` LoRA inspection & live hot-swap (`~156 ms`) |
| `POST` / `DELETE` / `GET` | `/v1/state/snapshot` · `/fork` · `/{id}/save` · `/load` · `/saved` | Sub-ms CoW KV fork + BLAKE3-verified NVMe snapshot persistence (`POSIX_FADV_DONTNEED`) |
| `POST` | `/v1/tokenize` | Parallel bit-exact BPE tokenization |
| `GET` | `/debug/diag` | Live scheduler, profiling & watchdog diagnostics (loopback / API-key gated) |

---

## Architecture Highlights

- **Asymmetric Equi-Time TP4 + SP4 (`0 B` Extra Weight VRAM)** — Balances heterogeneous modded CMP 170HX cards (`80G + 64G + 80G + 80G`, `128 / 124 / 110 / 108 SMs`) with interleaved MoE intermediate sharding and SP4 split-collectives (`cuda/monaizi_p2p.cu`), delivering **+484 MiB** steady-state free VRAM on the 64G card.
- **Hand-Written Zero-Spill `sm_80` Kernels** — Custom Ampere MXFP4 MoE (`cuda/monaizi_mxfp4_sm80.cu`), FP8 Linear (`cuda/monaizi_fp8_sm80.cu`), CSA2 Attention with `0 B` spill slab scoring (`cuda/monaizi_csa2_attn.cu`), 2-Stream TBO, and `discard.global.L2`.
- **Coupled Stateless Gumbel-Max DSpark + SpecMem** — Bit-exact GPU/CPU `(seed, abs_pos, vocab_id)` Gumbel-Max coupling (`cuda/monaizi_dspark.cu`, `src/specmem.rs`) keeps speculative decoding near greedy speed even at `T = 0.6–1.0` with **0.000% distribution bias** and zero CUDA Graph re-captures.
- **3-Tier 1M-Token Hybrid KV + Coalesced Pinned DMA** — GPU HBM2e hot tier + `23.86 GiB` portable Host UVA pool (`26.84M` tokens) + `12 GiB` 256-token block-hash Radix DDR4 cache with coalesced pinned H2D restore (`~6.9 ms` for 12K tokens) and BLAKE3 NVMe CoW snapshots.
- **Production Agent Runtime** — Pure-Rust + CUDA ViT multimodal engine (`cuda/monaizi_vision.cu`), zero-leak SSE `stop` holdback & DSML tool parser (`src/dsml.rs`), `llguidance` constrained JSON Schema (`src/guidance.rs`), and hot-swap PEFT LoRA (`cuda/monaizi_lora_sm80.cu`).

---

## Contributors

Thanks to everyone supporting and collaborating across the WenFeng & MoNaiZi ecosystem:

<table>
  <tr>
    <td align="center" width="120"><a href="https://github.com/ZackO2o"><img src="https://avatars.githubusercontent.com/u/132591805?v=4&s=96" width="64" height="64" alt="ZackO2o"/><br/><sub><b>ZackO2o</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/volvo007"><img src="https://avatars.githubusercontent.com/u/30701632?v=4&s=96" width="64" height="64" alt="volvo007"/><br/><sub><b>volvo007</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/solopole"><img src="https://avatars.githubusercontent.com/u/11937438?v=4&s=96" width="64" height="64" alt="solopole"/><br/><sub><b>solopole</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/Holdmyhand"><img src="https://avatars.githubusercontent.com/u/16079362?v=4&s=96" width="64" height="64" alt="Holdmyhand"/><br/><sub><b>Holdmyhand</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/LECYWZA"><img src="https://avatars.githubusercontent.com/u/22796879?v=4&s=96" width="64" height="64" alt="LECYWZA"/><br/><sub><b>LECYWZA</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/xxuuzhen"><img src="https://avatars.githubusercontent.com/u/30979281?v=4&s=96" width="64" height="64" alt="xxuuzhen"/><br/><sub><b>xxuuzhen</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="120"><a href="https://github.com/hurrydown"><img src="https://avatars.githubusercontent.com/u/39252580?v=4&s=96" width="64" height="64" alt="hurrydown"/><br/><sub><b>hurrydown</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/youluo1230"><img src="https://avatars.githubusercontent.com/u/65381585?v=4&s=96" width="64" height="64" alt="youluo1230"/><br/><sub><b>youluo1230</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/DulyHao"><img src="https://avatars.githubusercontent.com/u/78410098?v=4&s=96" width="64" height="64" alt="DulyHao"/><br/><sub><b>DulyHao</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/sunqian-CN"><img src="https://avatars.githubusercontent.com/u/96754457?v=4&s=96" width="64" height="64" alt="sunqian-CN"/><br/><sub><b>sunqian-CN</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/5JXZY"><img src="https://avatars.githubusercontent.com/u/127080243?v=4&s=96" width="64" height="64" alt="5JXZY"/><br/><sub><b>5JXZY</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/gudalang"><img src="https://avatars.githubusercontent.com/u/130445925?v=4&s=96" width="64" height="64" alt="gudalang"/><br/><sub><b>gudalang</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="120"><a href="https://github.com/unholySora"><img src="https://avatars.githubusercontent.com/u/136414227?v=4&s=96" width="64" height="64" alt="unholySora"/><br/><sub><b>unholySora</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/ntxf31415"><img src="https://avatars.githubusercontent.com/u/137681546?v=4&s=96" width="64" height="64" alt="ntxf31415"/><br/><sub><b>ntxf31415</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/lwd11223"><img src="https://avatars.githubusercontent.com/u/138687162?v=4&s=96" width="64" height="64" alt="lwd11223"/><br/><sub><b>lwd11223</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/rikka3110"><img src="https://avatars.githubusercontent.com/u/149549012?v=4&s=96" width="64" height="64" alt="rikka3110"/><br/><sub><b>rikka3110</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/alwdulang"><img src="https://avatars.githubusercontent.com/u/167496380?v=4&s=96" width="64" height="64" alt="alwdulang"/><br/><sub><b>alwdulang</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/qimaosan"><img src="https://avatars.githubusercontent.com/u/184077650?v=4&s=96" width="64" height="64" alt="qimaosan"/><br/><sub><b>qimaosan</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="120"><a href="https://github.com/wylgl"><img src="https://avatars.githubusercontent.com/u/184334380?v=4&s=96" width="64" height="64" alt="wylgl"/><br/><sub><b>wylgl</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/yongj6948-lgtm"><img src="https://avatars.githubusercontent.com/u/250461497?v=4&s=96" width="64" height="64" alt="yongj6948-lgtm"/><br/><sub><b>yongj6948-lgtm</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/hdjnh122-max"><img src="https://avatars.githubusercontent.com/u/254143381?v=4&s=96" width="64" height="64" alt="hdjnh122-max"/><br/><sub><b>hdjnh122-max</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/chenchenw42-cpu"><img src="https://avatars.githubusercontent.com/u/258721715?v=4&s=96" width="64" height="64" alt="chenchenw42-cpu"/><br/><sub><b>chenchenw42-cpu</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/chenbinbin3838-cell"><img src="https://avatars.githubusercontent.com/u/267310411?v=4&s=96" width="64" height="64" alt="chenbinbin3838-cell"/><br/><sub><b>chenbinbin3838-cell</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/JoaotianJostar"><img src="https://avatars.githubusercontent.com/u/282812409?v=4&s=96" width="64" height="64" alt="JoaotianJostar"/><br/><sub><b>JoaotianJostar</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="120"><a href="https://github.com/newnewmoka001"><img src="https://avatars.githubusercontent.com/u/289095375?v=4&s=96" width="64" height="64" alt="newnewmoka001"/><br/><sub><b>newnewmoka001</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/DCH126-coder"><img src="https://avatars.githubusercontent.com/u/371752278?v=4&s=96" width="64" height="64" alt="DCH126-coder"/><br/><sub><b>DCH126-coder</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/a181463454-art"><img src="https://avatars.githubusercontent.com/u/371763990?v=4&s=96" width="64" height="64" alt="a181463454-art"/><br/><sub><b>a181463454-art</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/ddszhi"><img src="https://avatars.githubusercontent.com/u/30747408?v=4&s=96" width="64" height="64" alt="ddszhi"/><br/><sub><b>ddszhi</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/gzsy8"><img src="https://avatars.githubusercontent.com/u/271654790?v=4&s=96" width="64" height="64" alt="gzsy8"/><br/><sub><b>gzsy8</b></sub></a></td>
    <td align="center" width="120"><a href="https://github.com/chaosuwang"><img src="https://avatars.githubusercontent.com/u/371732470?v=4&s=96" width="64" height="64" alt="chaosuwang"/><br/><sub><b>chaosuwang</b></sub></a></td>
  </tr>
</table>

---

## License

Copyright (c) 2026 ZackO2o. Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`).
