# MoNaiZi — 4× NVIDIA A100 / A800 80GB (`a100-a800` Branch)

<p>
  <strong>English</strong> ·
  <a href="README_A100_A800_CN.md">中文</a> ·
  <a href="README.md">Main 170HX README</a>
</p>

> **100% Pure Lossless Native Weights · Symmetric 4×80GB Pure TP4 · Plug-and-Play**
>
> Pure Rust + CUDA `sm_80` lossless inference engine for **4× NVIDIA A100 / A800 80GB** (`320 GiB HBM2e` total), built on **MoNaiZi `1.1.2` (`05327f9`)** with all 5 verified A100/A800 PRs integrated. Every optimization auto-detects hardware at runtime while preserving **100% backward compatibility with 4× CMP 170HX**.

---

## 1. Hardware & OS Requirements

Compared to modded 4× CMP 170HX setups, standard **4× NVIDIA A100 80GB / A800 80GB** (PCIe or SXM, Ampere `sm_80`, `320 GiB HBM2e` total) requires far less host tuning:

- **GPUs**: 4× NVIDIA A100 80GB or 4× NVIDIA A800 80GB (`sm_80`, supporting 2× NVLink/NV8 + PCIe NODE pairs, full-mesh SXM, or pure PCIe).
- **No 170HX-specific workarounds required**: **No** `cmpunlocker`, **no** `hbm_mclk` unlock, **no** `1410 MHz` clock lock, and **no** `monaizi-hw-tune.service`.
- **BIOS / Kernel recommendation**: On dual-socket PCIe servers where cross-Root-Complex (NODE) P2P bandwidth is throttled, enable `iommu=pt` on the Linux kernel command line and disable PCIe ACS (Access Control Services) in BIOS so all 4 GPUs communicate directly over CUDA P2P.
- **Host RAM & Storage**:
  - **Full-RAM mode (recommended `>= 512 GiB` host RAM)**: Launch with `--preload-engram` to keep the ~189 GiB Engram tables 100% resident in dual-socket DDR4/DDR5 (zero storage IO latency).
  - **Shared-host / low-RAM + fast NVMe/Optane mode (e.g., `256 GiB` host RAM)**: Run demand-paged `mmap` (`MADV_RANDOM`) with the coexistence environment variables in Section 4; total host RAM footprint stays around **~20–25 GiB** (leaving `~184 GiB` free on a 251 GiB host alongside other GPU services).
- **Toolchain**: CUDA Toolkit 12.x (`nvcc`), Rust stable (`cargo`), and any standard `g++` (`g++-14` / `g++` / `g++-13` / `g++-12`, auto-detected by `build.rs`).

---

## 2. Integrated Features (All 5 Verified PRs)

The `a100-a800` branch is based directly on upstream **MoNaiZi `1.1.2` (`05327f9`)** and integrates 5 silicon-verified commits with runtime hardware auto-detection:

1. **Portable Build, Dynamic Sysfs NUMA Pinning & Auto-Detected Symmetric 4×80G TP4** (`feat/portable-build-numa-symmetric-tp4`):
   - `build.rs` auto-detects `CUDA_HOME` / `CUDA_PATH`, `NVCC_CCBIN` (preferring `g++-14 → g++ → g++-13 → g++-12`), `MONAIZI_CUDA_ARCH=sm_80`, and links both `lib64` and `targets/x86_64-linux/lib`.
   - `src/engram.rs` reads `/sys/devices/system/node/node{0,1}/cpulist` dynamically so L1 and L14 Engram thread pools pin strictly to physical cores on NUMA Node 0 and Node 1 respectively (fixing 64-core/socket EPYC systems where hardcoded `32..64` collided on Node 0).
   - `MONAIZI_TP4_LAYOUT=auto|symmetric|170hx` (default `auto`): automatically selects **Symmetric 4×80G TP4** (`NI=[576;4]`, 40L sum `23,040`/GPU, `Vocab=[32320;4]`, `Embed=[1280;4]`) whenever all 4 GPUs have `>= 75 GiB` total VRAM, and falls back to exact upstream 170HX `5:4:5:5` whenever any GPU is `< 75 GiB`.
   - VRAM-aware CUDA Graph LRU cap: auto-scales to `32` 40L graphs + `32` DSpark graphs on 4×80G (covering the full `C=1..32` working set with zero LRU thrashing), while keeping upstream 64G-safe `12`/`14` (`16` DSpark) on 170HX.
   - Coexistence host RAM knobs preserving exact upstream defaults: `MONAIZI_TOTAL_KV_BLOCKS` (default `262144`), `MONAIZI_DDR4_KV_GIB` (default `12`), `MONAIZI_ENGRAM_BG_WARM` (default `1` / ON).
2. **Hierarchical NV8-First TwoShot AllReduce + Single-Launch Fused mHC (`M=1..192`)** (`perf/nv8-twoshot-allreduce`):
   - 0-ULP Exact-BF16 3-hop collective (`NV8 RS 0.5N → Cross-RC NODE 0.5N → NV8 AG 0.5N`) for NVLink-paired topologies `(0↔1, 2↔3)` bridged across PCIe/NODE `(0↔2, 1↔3)`, cutting cross-RC PCIe traffic **3× vs 6-Hop Ring** (`0.5N` vs `1.5N`) and **2× vs Butterfly** with **0 B extra VRAM**.
   - Auto-enabled **only** when `cudaDevP2PAttrNativeAtomicSupported > 0` on `(0,1)/(2,3)` and `perfRank(0,1) < perfRank(0,2) && perfRank(2,3) < perfRank(1,3)` (pure PCIe 170HX stays OFF with `MONAIZI_P2P_RING_MIN_M=13`).
3. **Parallel Small-Batch Decode Engram & 2-Segment Async-L14 CUDA Graph Overlap** (`perf/parallel-async-decode-engram`):
   - Runs L1 (NUMA 0) and L14 (NUMA 1) concurrently for **all `M >= 1`**, partitioning `M < 16` into 8-head (`64 B` cache-line aligned) chunks per token (`36` concurrent readers at `C=1 M=6`, zero false sharing).
   - Splits decode CUDA Graphs at the `L14` boundary (`Seg 0: L0..L13` / `Seg 1: L14..L39 + LM-Head`, preserving `1.1.1` deterministic `det_w2` graph keys) so L14 gather and H2D DMA hide completely behind `L0..L13` GPU execution.
   - Controlled by `MONAIZI_ASYNC_DECODE_ENGRAM=auto|1|0` (`auto` enables on 4×80G or demand-paged `!preloaded` Engram).
4. **Lossless CUDA Graph Batch Padding (`B=1..32`, `M=1..192`)** (`perf/cuda-graph-batch-padding`):
   - Reserves 1 isolated scratch slot (`pad_slot = max_slots`, `+6.1 MiB/GPU`, `0 B` when `MONAIZI_GRAPH_PAD=0`) and pads non-canonical batches (e.g., `C=7, 13, 25`) onto the nearest canonical `CANON_M`/`CANON_B` bucket, eliminating 100% of eager fallback with exact output slicing.
5. **L2-Streaming `hmul2u` MXFP4 MoE Decode (`M=40..255`) + Topology-Aware `OnlineCostModel`** (`perf/mxfp4-decode-hmul2u-cost-model`):
   - Eliminates `prescale_x` HBM roundtrips using `L2::evict_first` + inline `hmul2u`: 5-CTA/SM warp-independent `BM=16` for sparse `M=40..128`, 3-stage `v10` for sparse `M=129..255`, and 6-CTA/SM warp-split `BM=32` for concentrated `M=112..255` (**1.49×** speedup at concentrated `M=192`).
   - Strictly guarded by `ni_local % 64 == 0` so 170HX odd-NT layers (`544`/`608`/`672`) stay untouched on upstream `v10`/`v75`.
   - `OnlineCostModel` keeps exact upstream `T_MS_170HX` as default and auto-selects calibrated `T_MS_A800_NV8` on uniform `>= 75 GiB` NV8 topologies (override via `MONAIZI_COST_MODEL=auto|a800|170hx`).

---

## 3. Quick Build & Test

```bash
git clone -b a100-a800 https://github.com/ZackO2o/MoNaiZi-170HX.git
cd MoNaiZi-170HX

# Native release build (auto-detects CUDA_HOME and g++-14/g++; 0 warnings)
cargo build --release

# Run all 47 unit + live 4-GPU CUDA tests (pin exact 4 target GPU UUIDs on multi-GPU hosts)
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx,GPU-yyyyyyyy-yyyy-yyyy-yyyy-yyyyyyyyyyyy,GPU-zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz,GPU-wwwwwwww-wwww-wwww-wwww-wwwwwwwwwwww \
  cargo test --release
```

> Optional build environment variables: `CUDA_HOME=/usr/local/cuda`, `NVCC_CCBIN=g++`, `MONAIZI_CUDA_ARCH=sm_80`.

---

## 4. Run & Deployment Recipes

### Option A: Dedicated High-RAM Server (`>= 512 GiB` RAM, Full DDR4/DDR5 Engram Residency)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=<4x_A100_or_A800_UUIDs> \
CUDA_MODULE_LOADING=EAGER \
./target/release/monaizi serve \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --host 0.0.0.0 \
  --port 8100 \
  --model-name DeepSeek-V4.1-Flash-1214 \
  --preload-engram \
  --max-chunk 10496 \
  --max-slots 32 \
  --max-comp-len 1048576
```

### Option B: Shared-Host / Low-RAM + Fast NVMe/Optane Demand-Paged Coexistence Mode

Ideal for `256 GiB` RAM hosts or multi-tenant GPU servers running other inference containers alongside MoNaiZi (omits `--preload-engram` and disables the 189 GiB background warmer; total host RAM stays ~20–25 GiB):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=<4x_A100_or_A800_UUIDs> \
CUDA_MODULE_LOADING=EAGER \
MONAIZI_TOTAL_KV_BLOCKS=131072 \
MONAIZI_DDR4_KV_GIB=8 \
MONAIZI_ENGRAM_BG_WARM=0 \
MONAIZI_MAX_CUDA_GRAPHS=32 \
./target/release/monaizi serve \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --host 127.0.0.1 \
  --port 8100 \
  --model-name DeepSeek-V4.1-Flash-1214 \
  --max-chunk 10496 \
  --max-slots 32 \
  --max-comp-len 1048576
```

> A ready-to-use generic `systemd` unit template (with no `monaizi-hw-tune.service` dependency) is provided at [`deploy/monaizi-a100-a800.service`](deploy/monaizi-a100-a800.service).

### Environment Variable Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MONAIZI_TP4_LAYOUT` | `auto` | `auto` (`symmetric` when all 4 GPUs `>= 75 GiB`, else `170hx`) / `symmetric` / `170hx` |
| `MONAIZI_MAX_CUDA_GRAPHS` | `auto` (`32` on 4×80G) | 40L CUDA Graph LRU cache cap (`2..=64`) |
| `MONAIZI_P2P_NV8_TWOSHOT` | `auto` | Force `1` / `0` for NV8-First TwoShot AllReduce |
| `MONAIZI_ASYNC_DECODE_ENGRAM` | `auto` | `auto` (ON on 4×80G or demand-paged mmap) / `1` / `0` |
| `MONAIZI_GRAPH_PAD` | `1` | `1` enables canonical bucket padding (`+6.1 MiB/GPU`); `0` disables (`0 B` overhead) |
| `MONAIZI_MOE_DECODE_OPT` | `1` | `1` enables L2-streaming `hmul2u` MXFP4 decode (`ni_local % 64 == 0`); `0` falls back to `v10`/`v75` |
| `MONAIZI_COST_MODEL` | `auto` | `auto` (`a800` on 4×80G NV8, else `170hx`) / `a800` / `170hx` |
| `MONAIZI_TOTAL_KV_BLOCKS` | `262144` | Shared pinned Host UVA KV blocks (`131072` halves pinned host RAM for shared hosts) |
| `MONAIZI_DDR4_KV_GIB` | `12` | Tier-3 Radix DDR4 KV cache cap in GiB (`1..=64`) |
| `MONAIZI_ENGRAM_BG_WARM` | `1` | `0` disables background 189 GiB DDR4 Engram warming (keeps pure `MADV_RANDOM` mmap) |

---

## 5. Verified 4× A800 80GB Benchmarks

All numbers below were measured live on **4× NVIDIA A800 80GB PCIe** (2× NV8 NVLink pairs + PCIe NODE, `275W` low-power cap, dual-socket 64-core/socket EPYC, demand-paged Optane NVMe mmap without DDR4 preloading) serving 100% pure lossless official **`DeepSeek-V4.1-Flash-1214`** weights:

| Benchmark | Regime | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| **Cold Prefill** | 32K / 64K / 128K | **18,275 / 18,761 / 18,573 tok/s** | Zero activation quantization, 2-Stream TBO |
| **Single-Stream Decode (C=1)** | Cold / Steady Prose | **175.7 / 196.4 tok/s** | `11.63 ms/step` (exposed Engram `0.34 ms`) |
| **Batched Decode (C=8)** | Prose / Code | **676.0 / 1,515.5 tok/s** | `26.19 ms/step` (`ver40L 23.87 ms`) |
| **Batched Decode (C=16)** | Prose | **984.0 tok/s** | Adaptive `OnlineCostModel` speculation |
| **Batched Decode (C=32)** | Prose / Code | **1,510.5 / 2,960.8 tok/s** | `54.42 ms/step` (`ver40L 49.76 ms`) |
| **Non-Canonical Padded (C=7 / 13 / 25)** | Prose | **550.6 / 827.4 / 1,100.4 tok/s** | **0 eager fallback steps** (100% CUDA Graph hits) |
| **GPU VRAM Headroom** | Symmetric 4× 80GB | **~3.94 GiB free / GPU** | Balanced across all 4 GPUs (~76.0 / 80.0 GiB) |
| **Host RAM Headroom (Coexistence)** | 251 GiB Shared Host | **~184 GiB host RAM free** | Demand-paged Optane mmap + `131072` UVA KV blocks |
| **Health & Correctness** | Regression + Stress | **47/47 tests pass · 6/6 smoke bit-identical** | **0 ECC errors · 0 PCIe replays · 0 watchdog faults** |

---

## 6. Acknowledgments & License

- Thanks to **[ZackO2o/MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX)** for the pure Rust + CUDA `sm_80` lossless inference engine architecture and 170HX optimization baseline.
- We gratefully acknowledge and thank **[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80)** for inspiring key architectural ideas across all 5 PRs:
  - Symmetric 4×80G Pure TP4 (`EP=1`, `NI=576`) layout and coexistence-friendly host RAM / Engram configuration knobs;
  - TwoShot collective communication on Ampere PCIe/NVLink topologies (`VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=force`);
  - High-queue-depth Optane/SSD Engram reads and overlapping Engram fetches with GPU execution;
  - Bucketed `FULL_DECODE_ONLY` CUDA Graph batch padding to eliminate concurrency ramp-down eager fallback;
  - SM80 MXFP4 decode benchmarks and `adaptive_verification_decay=0.95` DSpark speculative decoding tuning.
  - All Rust and CUDA code on this branch is clean-room original implementation written specifically for MoNaiZi.
- Licensed under the upstream **[LICENSE](LICENSE)** (`MIT + NO CLAUDE License (MITNC-1.0)`).
