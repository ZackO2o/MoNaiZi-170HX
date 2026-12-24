# MoNaiZi — 4× NVIDIA A100 / A800 80GB（`a100-a800` 分支）

<p>
  <a href="README_A100_A800.md">English</a> ·
  <strong>中文</strong> ·
  <a href="README_CN.md">170HX 主文档</a>
</p>

> **100% 纯无损原生权重 · 对称 4×80GB Pure TP4 · 开箱即用**
>
> 面向 **4× NVIDIA A100 / A800 80GB**（总计 `320 GiB HBM2e`）的纯 Rust + CUDA `sm_80` 无损推理引擎分支，基于上游 **MoNaiZi `1.1.2`（`05327f9`）** 完整集成全部 5 项基础 A100/A800 PR 与 **Stage 5 深度解码优化**。所有优化均在运行时自动检测硬件（或采用零开销可选开关），同时对 **4× CMP 170HX 保持 100% 向后兼容**。

---

## 1. 硬件与系统要求

相比魔改 4× CMP 170HX，标准 **4× NVIDIA A100 80GB / A800 80GB**（PCIe 或 SXM，Ampere `sm_80`，总显存 `320 GiB HBM2e`）部署更为简洁：

- **GPU**: 4× NVIDIA A100 80GB 或 4× NVIDIA A800 80GB（`sm_80`，支持 2× NVLink/NV8 + PCIe NODE 成对拓扑、全互联 SXM 或纯 PCIe）。
- **无需 170HX 专用魔改工具**: **不需要** `cmpunlocker`、**不需要** `hbm_mclk` 显存解锁、**不需要** `1410 MHz` 锁频，也**无需** `monaizi-hw-tune.service`。
- **BIOS / 内核建议**: 若在双路 PCIe 服务器上跨 Root Complex（NODE）P2P 吞吐受限，建议在 Linux 内核启动参数开启 `iommu=pt` 并在 BIOS 关闭 PCIe ACS（Access Control Services），确保 4 卡 CUDA P2P 直通满速。
- **主机内存与存储**:
  - **全内存模式（推荐 `≥ 512 GiB` 内存）**: 启动加 `--preload-engram` 将 ~189 GiB Engram 表常驻双路 DDR4/DDR5（零磁盘 IO 延迟）。
  - **共享主机 / 低内存 + 高速 NVMe/Optane 模式（例如 `256 GiB` 内存）**: 采用按需 `mmap`（`MADV_RANDOM`）配合第 4 节的共存环境变量（推荐额外启用 `MONAIZI_ENGRAM_CACHE_GIB=8` 有界无锁 NUMA 本地热行缓存，稳态命中率约 `73%`），主机总内存占用约 **~28–33 GiB**（在 251 GiB 共享宿主机上实测可保留 `~176 GiB` 空闲内存，与其它 GPU 服务安全共存）。
- **编译工具链**: CUDA Toolkit 12.x（`nvcc`）、Rust stable（`cargo`）、任意标准 `g++`（`g++-14` / `g++` / `g++-13` / `g++-12`，由 `build.rs` 自动检测）。

---

## 2. 本分支集成的核心特性（5 项基础 PR + Stage 5 深度解码优化）

`a100-a800` 分支基于上游 **`MoNaiZi 1.1.2`（`05327f9`）**，完整集成了 5 个基础 A100/A800 PR 与 5 个 Stage 5 深度解码优化提交，全部经真机硅片验证且支持运行时硬件自动检测：

1. **便携编译 + 动态 sysfs NUMA 绑核 + 自动检测对称 4×80G TP4 切分**（`feat/portable-build-numa-symmetric-tp4`）：
   - `build.rs` 自动检测 `CUDA_HOME` / `CUDA_PATH`、`NVCC_CCBIN`（按 `g++-14 → g++ → g++-13 → g++-12` 优先检测）、`MONAIZI_CUDA_ARCH=sm_80`，并同时链接 `lib64` 与 `targets/x86_64-linux/lib`。
   - `src/engram.rs` 动态读取 `/sys/devices/system/node/node{0,1}/cpulist`，确保 L1 与 L14 线程池分别精准绑定至 NUMA Node 0 与 Node 1 的物理核（修复双路 64 核/路 EPYC 上硬编码 `32..64` 落入同一 Node 0 的问题）。
   - `MONAIZI_TP4_LAYOUT=auto|symmetric|170hx`（默认 `auto`）：当 4 卡显存均 `>= 75 GiB` 时自动启用**对称 4×80G TP4**（`NI=[576;4]`、`40L` 合计 `23,040`/卡、`Vocab=[32320;4]`、`Embed=[1280;4]`）；若任一 GPU `< 75 GiB` 则自动回落至上游 170HX `5:4:5:5`。
   - 显存感知的 CUDA Graph LRU 上限：4×80G 自动扩展至 `32` 张 40L Graph + `32` 张 DSpark Graph（完整覆盖 `C=1..32` 工作集，零 LRU 抖动）；64G 170HX 保持上游安全上限 `12`/`14`（DSpark `16`）。
   - 共存主机内存开关（保留上游默认值）：`MONAIZI_TOTAL_KV_BLOCKS`（默认 `262144`）、`MONAIZI_DDR4_KV_GIB`（默认 `12`）、`MONAIZI_ENGRAM_BG_WARM`（默认 `1` / 开启）。
2. **分层 NV8 优先 TwoShot AllReduce + 单 Launch 融合 mHC（`M=1..192`）**（`perf/nv8-twoshot-allreduce`）：
   - 面向 NVLink 成对拓扑 `(0↔1, 2↔3)` + 跨对 PCIe/NODE `(0↔2, 1↔3)` 的 0-ULP 精确 BF16 三跳集合通信（`NV8 RS 0.5N → Cross-RC NODE 0.5N → NV8 AG 0.5N`），跨 RC PCIe 字节数比 6-Hop Ring 降低 **3×**（`0.5N` vs `1.5N`）、比 Butterfly 降低 **2×**，且**零额外显存**。
   - 仅在 `(0,1)/(2,3)` 同时满足 `cudaDevP2PAttrNativeAtomicSupported > 0` 且 `perfRank(0,1) < perfRank(0,2) && perfRank(2,3) < perfRank(1,3)` 时自动启用（纯 PCIe 170HX 默认关闭，保留 `MONAIZI_P2P_RING_MIN_M=13`）。
3. **小并发高 QD 并行 Engram + 2 段式 Async-L14 CUDA Graph 重叠**（`perf/parallel-async-decode-engram`）：
   - 对所有 `M >= 1` 全并发执行 L1（NUMA 0）+ L14（NUMA 1），`M < 16` 按 8-head（`64 B` 缓存行对齐）分片（`C=1 M=6` 下达 `36` 路并发读，零伪共享）。
   - 在 `L14` 边界将 Decode CUDA Graph 拆分为 `Seg 0 (L0..L13)` 与 `Seg 1 (L14..L39 + LM-Head)`（完整保留 `1.1.1` 确定性 `det_w2` 图键），将 L14 读取与 H2D 传输完全隐藏在 `L0..L13` GPU 计算之后。
   - 由 `MONAIZI_ASYNC_DECODE_ENGRAM=auto|1|0` 控制（`auto` 在 4×80G 或按需 `!preloaded` mmap 时自动开启）。
4. **无损标准桶 CUDA Graph Batch Padding（`B=1..32`, `M=1..192`）**（`perf/cuda-graph-batch-padding`）：
   - 预留 1 个独立 `pad_slot = max_slots`（与活跃用户槽位完全隔离，`+6.1 MiB/GPU`，`MONAIZI_GRAPH_PAD=0` 时 `0 B` 开销），将非标准并发（如 `C=7, 13, 25`）无损补齐至最近标准 `CANON_M`/`CANON_B` 桶，彻底消除 Eager 回退并精确截断输出。
5. **Stage 5 深度解码优化（FP8 `M<=192` + MXFP4 `L2::evict_first` `M=1..255` + mHC Sinkhorn 前移 + Engram 热行缓存 + `OnlineCostModel` 重校准）**：
   - **融合 FP8 Decode 扩展至 `M<=192`**（`MONAIZI_FP8_DECODE_OPT=1|0`）：为宽 Split-K 核加入 PTX `L2::evict_first` 流式加载、为 `M=17..32` 小 NT 投影加入 `TB=3/4` 调度（`wo_a M=24` **1.41×**），并在 `M=33..192` 引入 `choose_fp8_wide_splitk` 关键路径 SM 启发式（`qkv_a M=160/192` **1.59×/1.55×**，真机 `M=192` 40L FP8 总耗时 **-2.17 ms / -21.2%**，28/28 微基准全 `>= 1.00×`）。
   - **全范围 MXFP4 MoE `L2::evict_first` 解码（`M=1..255`）**（`MONAIZI_MOE_DECODE_OPT=1|0`，严格以 `ni_local % 64 == 0` 保护，170HX 奇数 NT 层 `544`/`608`/`672` 不受影响）：`M<=39` 原位 `EVICT_L2`（`M=6` **1.02×**、`M=24` **1.04×**）；`M=40..111` 3-stage `5-CTA/SM` `s3_w1w3_bm16_hmul2u`（`M=48` **1.06×**、`M=96` **1.11×**）；`M=112..255` 零溢出 `4-CTA/SM` `L2::evict_first` 稀疏 `BM=16` + `6-CTA/SM` warp-split `BM=32`（`M=192` 集中路由 **1.54×**）；以及全范围 `M=40..255` 3-stage `L2::evict_first` `s5_w2_bm16_evict`。
   - **FFN mHC Sinkhorn-20 前移消除 W2 饥饿**：在 40L 与 3L DSpark 的 `side_stream` 上将 `mz_mhc_sinkhorn20_bf16` 紧随 `shared_w2` 入队并通过独立 `ev_join_mhc` 同步（`ev_join` 立即放行 `mxfp4_moe_w2`），消除 `p2p_mhc_ffn_fused` 前的 SM 饥饿（`M=24..96` 真机降耗 **-0.51 ~ -1.18 ms/37L**，0-ULP 位一致，CUDA Graph 安全）。
   - **有界无锁用户态 Engram 热行缓存**（`MONAIZI_ENGRAM_CACHE_GIB`，默认 `0` = `0 B` 分配；启用 `--preload-engram` 时自动跳过）：64B 对齐 `320 B` 槽位 + 无数据竞争 Boehm-2012 `AtomicU64` seqlock（零锁、命中零原子 RMW）、SplitMix64 + Lemire fast-range 映射（`8 GiB` 共存 `2,684 万` 热行）、按 `L1=Node 0 / L14=Node 1` 并行 NUMA 本地首次触页。Optane 按需负载下命中率迅速升至 **73.0%**，Prose 暴露 Engram 耗时下降 **24%–39%**。
   - **拓扑感知 `OnlineCostModel`**（`MONAIZI_COST_MODEL=auto|a800|170hx`）：默认保留上游 `T_MS_170HX` 不变，在 4×80G NV8 拓扑自动使用按 Stage 5 真机步时校准的 `T_MS_A800_NV8` 先验，使 `C16`/`C32` Prose 稳定维持 `K=3/5` 避免过早降档至 `K=2`。

---

## 3. 快速编译与测试

```bash
git clone -b a100-a800 https://github.com/ZackO2o/MoNaiZi-170HX.git
cd MoNaiZi-170HX

# 原生 Release 编译（自动检测 CUDA_HOME 与 g++-14/g++，零告警）
cargo build --release

# 运行全部 51 项单元测试与 4 卡真机 CUDA 算子校验（多卡宿主机请绑定目标 4 卡 UUID）
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx,GPU-yyyyyyyy-yyyy-yyyy-yyyy-yyyyyyyyyyyy,GPU-zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz,GPU-wwwwwwww-wwww-wwww-wwww-wwwwwwwwwwww \
  cargo test --release -- --test-threads=1
```

> 可选编译环境变量：`CUDA_HOME=/usr/local/cuda`、`NVCC_CCBIN=g++`、`MONAIZI_CUDA_ARCH=sm_80`。

---

## 4. 启动与部署示例

### 方案 A：独立大内存服务器（`≥ 512 GiB` RAM，Engram 全量常驻 DDR4/DDR5）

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

### 方案 B：共享主机 / 低内存 + 高速 NVMe/Optane 按需 mmap 共存模式

适用于宿主机内存受限（如 `256 GiB` RAM）或需与其它 GPU 推理容器共存的场景（不传 `--preload-engram`、关闭后台 189 GiB 预热，并推荐开启 `8 GiB` NUMA 本地 Engram 热行缓存，主机总内存占用约 ~28–33 GiB）：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=<4x_A100_or_A800_UUIDs> \
CUDA_MODULE_LOADING=EAGER \
MONAIZI_TOTAL_KV_BLOCKS=131072 \
MONAIZI_DDR4_KV_GIB=8 \
MONAIZI_ENGRAM_BG_WARM=0 \
MONAIZI_ENGRAM_CACHE_GIB=8 \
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

> 通用 `systemd` 服务模板见 [`deploy/monaizi-a100-a800.service`](deploy/monaizi-a100-a800.service)（无需 `monaizi-hw-tune.service` 依赖）。

### 常用环境变量速查

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MONAIZI_TP4_LAYOUT` | `auto` | `auto`（4 卡均 `>= 75 GiB` 选 `symmetric`，否则 `170hx`）/ `symmetric` / `170hx` |
| `MONAIZI_MAX_CUDA_GRAPHS` | `auto`（4×80G 为 `32`） | 40L CUDA Graph LRU 缓存上限（`2..=64`） |
| `MONAIZI_P2P_NV8_TWOSHOT` | `auto` | `1` / `0` 强制开关 NV8-First TwoShot AllReduce |
| `MONAIZI_ASYNC_DECODE_ENGRAM` | `auto` | `auto`（4×80G 或按需 mmap 自动开启）/ `1` / `0` |
| `MONAIZI_GRAPH_PAD` | `1` | `1` 开启标准桶 Padding（`+6.1 MiB/GPU`）；`0` 关闭（`0 B` 开销） |
| `MONAIZI_FP8_DECODE_OPT` | `1` | `1` 开启 Stage 5 融合 FP8 Decode（`M<=192`、`L2::evict_first`、关键 SM Split-K）；`0` 回退基线 |
| `MONAIZI_MOE_DECODE_OPT` | `1` | `1` 开启 Stage 5 `L2::evict_first` MXFP4 MoE Decode（仅 `ni_local % 64 == 0`）；`0` 回退 `v10`/`v75` |
| `MONAIZI_ENGRAM_CACHE_GIB` | `0` | 可选有界无锁 NUMA 本地 Engram 热行缓存（GiB；Optane/NVMe 推荐 `8`；`0` = `0 B`；`--preload-engram` 下自动跳过） |
| `MONAIZI_COST_MODEL` | `auto` | `auto`（4×80G NV8 选 `a800`，否则 `170hx`）/ `a800` / `170hx` |
| `MONAIZI_TOTAL_KV_BLOCKS` | `262144` | 共享锁页 Host UVA KV 块数（`131072` 约省一半锁页内存，适合共享主机） |
| `MONAIZI_DDR4_KV_GIB` | `12` | Tier-3 Radix DDR4 缓存上限（GiB，`1..=64`） |
| `MONAIZI_ENGRAM_BG_WARM` | `1` | `0` 关闭后台 189 GiB Engram DDR4 预热，保持纯按需 `MADV_RANDOM` mmap |

---

## 5. 4× A800 80GB 真机实测性能（Stage 5）

以下全部数据实测于 **4× NVIDIA A800 80GB PCIe**（2× NV8 NVLink 成对 + 跨对 PCIe NODE，`275W` 低功耗限制，双路 64 核/路 EPYC，按需 Optane NVMe mmap + `MONAIZI_ENGRAM_CACHE_GIB=8`，未预热 189 GiB DDR4），加载 100% 纯无损官方 **`DeepSeek-V4.1-Flash-1214`** 权重（`max_tokens=500`, `T=0`）：

| 测试项 | 场景 | 实测吞吐（`full / pure`） | 备注 |
| :--- | :--- | ---: | :--- |
| **冷预填充（Cold Prefill）** | 32K / 64K / 128K | **18,275 / 18,761 / 18,573 tok/s** | 零激活量化，2-Stream TBO |
| **单路解码（C=1）** | Prose / Code | **171.5–195.9 / 385.4 tok/s** | `11.83 ms/step`（`ver40L 10.24 ms`，暴露 `eng 0.27–0.41 ms`） |
| **并发解码（C=4）** | Prose / Code | **469.3–470.6 / 1,001.2–1,100.8 tok/s** | `M=24` 40L 耗时较基线 **-1.55 ms（-8.2%）** |
| **并发解码（C=8）** | Prose / Code | **636.0–665.6 / 1,715.2–1,737.8 tok/s** | `K=5` 步时 `22.62–26.87 ms`（较基线 `-2.65 ms`） |
| **并发解码（C=16）** | Prose / Code | **972.8–1,015.3 / 2,224.3–2,478.5 tok/s** | 重校准 `OnlineCostModel`：`K=2` 降至 15 步，**0 次 `K=0`** |
| **并发解码（C=32）** | Prose / Code | **1,363.6–1,382.8 / 2,987.3（3,069.5 pure）tok/s** | `K=5` 步时 `51.02 ms`（`-4.49 ms`）；**275W 下突破 3,000 pure tok/s** |
| **非标准桶（C=7 / 13 / 25）** | Prose | **550.6 / 827.4 / 1,100.4 tok/s** | **0 次 Eager 回退**（100% CUDA Graph 命中） |
| **GPU 显存余量** | 4× 80GB 对称切分 | **约 3.93 GiB / 卡空闲** | 4 卡完全均衡（`77,127 MiB` 已用，`0 MiB` 偏差） |
| **主机内存余量（共存模式）** | 251 GiB 共享宿主机 | **约 176 GiB 空闲内存** | Optane mmap + `8 GiB` 热行缓存（`73.0%` 命中率）+ `131072` UVA KV 块 |
| **稳定性与正确性** | 单测 + 微基准 + 压力 | **51/51 单测 · 35/35 算子 `>= 1.00×` · 6/6 Smoke** | **0 告警 · 0 ECC 错误 · 0 PCIe Replay · 0 Watchdog 告警** |

---

## 6. 致谢与许可

- 感谢 **[ZackO2o/MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX)** 提供的纯 Rust + CUDA `sm_80` 无损推理引擎架构与 170HX 深度优化基线。
- 衷心感谢 **[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80)** 在以下 5 项核心架构思路上的启发：
  - 对称 4×80G Pure TP4（`EP=1`, `NI=576`）切分与共享主机内存 / Engram 共存配置思路；
  - Ampere PCIe/NVLink 拓扑上的 TwoShot 集合通信思路（`VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=force`）；
  - 高队列深度 Optane/SSD Engram 读取与 CPU/GPU 重叠执行设计；
  - 桶化 `FULL_DECODE_ONLY` CUDA Graph Batch Padding 消除并发回落 Eager 开销的思路；
  - SM80 MXFP4 Decode 基准参考与 `adaptive_verification_decay=0.95` DSpark 投机调优思路。
  - 本分支中所有 Rust 与 CUDA 代码均为针对 MoNaiZi 架构独立净室（clean-room）原创实现。
- 许可证沿用上游 **[LICENSE](LICENSE)**（`MIT + NO CLAUDE License (MITNC-1.0)`）。
