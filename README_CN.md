<p align="center">
  <img src="assets/logo.png" alt="MoNaiZi Logo" width="220" />
</p>

<h1 align="center">MoNaiZi-170HX</h1>

<p align="center">
  <strong>专为 4× 魔改 NVIDIA CMP 170HX 打造的纯 Rust + CUDA <code>sm_80</code> 大模型推理引擎</strong><br/>
  零 Python · 100% 纯无损官方原版权重 · 64K 冷预填充 19,093 tok/s · C=32 并发 1,375 tok/s · 1M 上下文 · 零重启热插拔 Multi-LoRA
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README_A100_A800_CN.md"><strong>4× A100 / A800 80GB 部署指南</strong></a> (<a href="README_A100_A800.md">English</a>) ·
  <a href="#真机实测性能数据">性能数据</a> ·
  <a href="#硬件驱动与内核环境要求">硬件与驱动</a> ·
  <a href="#一步到位部署指南">部署指南</a> ·
  <a href="#启动参数与环境变量">参数说明</a> ·
  <a href="#http-api-接口速查">API 接口</a> ·
  <a href="#contributors">贡献者</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.1.2-10B981?style=flat-square" alt="Release v1.1.2" />
  <img src="https://img.shields.io/badge/Stack-100%25%20Rust%20%2B%20CUDA%20sm__80-06B6D4?style=flat-square" alt="Rust + CUDA sm_80" />
  <img src="https://img.shields.io/badge/Python-0%20Files-0F172A?style=flat-square" alt="零 Python" />
  <img src="https://img.shields.io/badge/Precision-100%25%20纯无损%20(NLL%200.55536)-22C55E?style=flat-square" alt="纯无损精度" />
  <img src="https://img.shields.io/badge/Hardware-4x%20CMP%20170HX%20(304%20GiB%20HBM2e)-0EA5E9?style=flat-square" alt="4x CMP 170HX" />
  <img src="https://img.shields.io/badge/Unit%20Tests-37%2F37%20Pass-10B981?style=flat-square" alt="37/37 单元测试" />
  <img src="https://img.shields.io/badge/License-MITNC--1.0-3B82F6?style=flat-square" alt="MIT + NO CLAUDE License (MITNC-1.0)" />
</p>

---

> **4× NVIDIA A100 / A800 80GB（`a100-a800` 分支）**：本分支集成对称 4×80GB TP4、NV8-First TwoShot、Async-L14 Engram、CUDA Graph Batch Padding 与 L2 流式 MXFP4 MoE 等全部 5 项优化（同时保持 4× CMP 170HX 100% 向后兼容）。
> A100/A800 80GB 硬件说明、部署模板与真机实测数据请参阅 **[README_A100_A800_CN.md](README_A100_A800_CN.md)**（[English](README_A100_A800.md)）与 [`deploy/monaizi-a100-a800.service`](deploy/monaizi-a100-a800.service)。

<p align="center">
  <img src="assets/benchmark_overview.png" alt="MoNaiZi 1.1.0 四卡 170HX 真机实测性能总览" width="100%" />
</p>

## 真机实测性能数据

以下全部数据均在 **4× 魔改 NVIDIA CMP 170HX（`80G + 64G + 80G + 80G`）** 实机上运行官方原版 **`DeepSeek-V4.1-Flash-1214`** 实测获得——坚持 **100% 纯无损原生精度**（零激活量化、零 FP8 Q/K/V/P 近似、零路由剪枝）。

### 1. 官方 SparkModelBench 全套基准（精度 / 预填充 / 2-Hop 大海捞针 / 生成 / 并发）

| 评测项 | 指标 | 真机实测结果 | 备注 |
| :--- | :--- | ---: | :--- |
| **Prompt 精度 (NLL)** | Short Mix（`23,527 tok`） | **`1.29121`**（`PPL 3.64`） | `non_finite = 0` |
| **Prompt 精度 (NLL)** | Long 32K 文档（`31,430 tok`） | **`0.55536`**（`PPL 1.74`） | 原生无损对齐 · `non_finite = 0` |
| **Prompt 精度 (NLL)** | Overall（`54,957 tok`） | **`0.87037`**（`PPL 2.39`） | `non_finite = 0` |
| **长上下文 2-Hop 大海捞针** | `16K / 32K / 64K / 128K` | **`24 / 24 (100.0%)`** | 总耗时 `58.09 s`（全深度 `6/6`） |
| **8K Prefill** | 纯冷（`cached=0`）/ 热重放 | **`15,494`** / **`160,577 tok/s`** | 冷 TTFT `0.53 s` · 热重放 `0.05 s` |
| **32K Prefill** | 纯冷（`cached=0`）/ 热重放 | **`18,272`** / **`424,973 tok/s`** | 峰值 `18,312` · 冷 TTFT `1.79 s` |
| **64K Prefill** | 纯冷（`cached=0`）/ 热重放 | **`19,093`** / **`566,152 tok/s`** | 中位数 `18,949` · 冷 TTFT `3.43 s` |
| **128K Prefill** | 纯冷（`cached=0`）/ 热重放 | **`18,618`** / **`714,242 tok/s`** | 峰值 `18,638` · 冷 TTFT `7.04 s` |
| **256K Prefill** | 纯冷（`cached=0`）/ 热重放 | **`16,216`** / **`820,287 tok/s`** | 冷 TTFT `16.16 s` · 热重放 `0.32 s` |
| **RigMark 单路生成** | Code / Prose / Structured JSON | **`273.0`** / **`157.2`** / **`423.9 tok/s`** | **`15 / 15`** 输出门禁全过 |
| **RigMark 并发（Code）** | `C=1 / C=2 / C=4 / C=8` | **`248`** / **`285`** / **`583`** / **`744 tok/s`** | `C=4` 单路 `178` · `C=8` 单路 `124 tok/s` |
| **SparkGLM Staggered C4** | `4 × 15.5K` 输入 + `400 tok` | 中位数总耗时 **`11.59 s`**（最快 `11.35 s`） | 最大可见停顿 `0.24 s` · 100% 完整 |
| **RigMark Agent 质量任务** | 编程 / 工具调用 / 检索 / 安全边界 | **`11 / 12`** 通过 | Go / Node / Python / 工具 / 安全 |

### 2. 满槽高并发、全温度采样与超长上下文压力测试

| 压测场景 | 负载配置 | 通过率 / 精度 | 真机实测吞吐 |
| :--- | :--- | :--- | ---: |
| **C=32 满槽饱和（`T=0.0`）** | 32 并发 × 256 tok（24 Base + 8 Uncensored） | **`32 / 32 (100%)`** | **`1,375.4 tok/s`**（单路 **`43.0 tok/s`**） |
| **C=32 耦合 Gumbel（`T=0.8`）** | 32 并发 × 256 tok（`top_p=0.95`，0% 分布偏差） | **`32 / 32 (100%)`** | **`1,219.0 tok/s`**（单路 **`38.1 tok/s`**，保持 `T=0` 的 **88.6%**） |
| **C=16 混合并发** | `T=0.0` / `T=0.6`（每路 192 tok） | **`16 / 16 (100%)`** | **`844.1`** / **`832.7 tok/s`**（保持 `T=0` 的 **98.7%**） |
| **C=1 耦合 Gumbel DSpark** | Code `T=0.0 / 0.6 / 0.8 / 1.0` | `0%` 分布偏差 | **`228.5 / 239.8 / 235.3 / 232.3 tok/s`** |
| **C=1 耦合 Gumbel DSpark** | Prose `T=0.0 / 0.6 / 0.8 / 1.0` | `0%` 分布偏差 | **`287.2 / 208.7 / 241.3 / 187.4 tok/s`** |
| **全 40 层 PEFT LoRA 预填充** | `Uncensored` `8K / 32K / 64K` 纯冷 NIAH | **`100%`** 精准命中 | **`14,590 / 17,271 / 18,001 tok/s`**（开销 `<1%`） |
| **C=4 × 64K 并发大海捞针** | 同时在线 **`235,189`** KV Token | **`4 / 4 (100%)`** 精准命中 | **`16,800.3 tok/s`** 聚合（`14.00 s`） |
| **414K 单路纯冷大海捞针** | `413,963` Token（`cached=0`） | **`100%`** 精准命中 | **`14,514.0 tok/s`**（`28.52 s`） |
| **Tier-3 DDR4 KV 锁页恢复（12K）** | 全部 GPU 槽位驱逐后合并锁页 H2D DMA 恢复 | **`100%`** 精准命中 | 端到端 **`54.8 ms`**（净恢复 `~6.9 ms`，等效 **222K+ tok/s**） |
| **长稳压测与看门狗** | 581+ 连续压测请求 + 14 分钟全套基准 | **`Watchdog 0`** · **`35/35`** 单测 | 四卡温度 `35–54°C` · 剩余显存 `601/453/673/525 MiB` |

---

## 硬件、驱动与内核环境要求

<p align="center">
  <img src="assets/hardware_topology.png" alt="MoNaiZi 四卡 CMP 170HX 非对称 TP4 + SP4 硬件与三级内存拓扑" width="100%" />
</p>

### 实机验证环境清单

| 层级 | 实测配置 | 关键说明 |
| :--- | :--- | :--- |
| **显卡硬件** | **4× 魔改 NVIDIA CMP 170HX**（`GA100`, `sm_80`） | `80G (128 SM)` + `64G (124 SM)` + `80G (110 SM)` + `80G (108 SM)` = **304 GiB HBM2e**，VBIOS `92.00.67.00.01`，`250W TDP`，PCIe **Gen4 x16** |
| **显卡驱动与 P2P 内核模块** | **NVIDIA `615.71.09` 开源内核驱动（`Dual MIT/GPL`）** + **CMP170HX P2P 解锁模块（`cmpunlocker/nvidia.ko`）** | **极其关键：** 官方原版驱动会屏蔽 CMP 170HX 的多卡 P2P；必须安装带 P2P 解锁补丁的开源内核模块（`cmpunlocker` / `cmp170hx-linux-p2p`），以启用四卡全互联 PCIe Gen4 x16 GPU Direct P2P（`cudaDeviceEnablePeerAccess`）。 |
| **CUDA 工具链** | **CUDA `12.8`（`V12.8.93`）** | 安装于 `/usr/local/cuda`，包含 `nvcc` 与 `libcublas.so`。 |
| **编译器与 Rust** | **`g++-14`** + **`rustc 1.100+`（`cargo`）** | 编译与运行全程 **0 Python**。 |
| **CPU 与主机内存** | **双路 AMD EPYC 7452**（64 核 128 线程，双 NUMA）+ **256 GiB DDR4** | 承载 `189 GiB` 零拷贝 `mmap` Engram + `23.86 GiB` 共享锁页 UVA 1M KV 池 + `12 GiB` Tier-3 Radix DDR4 缓存。 |
| **操作系统与内核** | **Ubuntu 26.04 LTS**，Linux **`7.0.0-48-generic x86_64`** | 兼容主流 6.8+ / 7.0+ Linux 内核（需开启 `iommu=pt`）。 |
| **存储** | **NVMe 固态硬盘（剩余空间 `>= 600 GiB`）** | 存放约 `510 GiB` 官方 `DeepSeek-V4.1-Flash-1214` 权重与可选 BLAKE3 KV 快照（受 `POSIX_FADV_DONTNEED` 保护，不驱逐热 Engram 页）。 |

### 必需 GRUB 内核参数与底层 PCIe 调优

在 `/etc/default/grub` 的 `GRUB_CMDLINE_LINUX_DEFAULT` 中添加以下参数后执行 `sudo update-grub && sudo reboot`：

```text
iommu=pt iomem=relaxed apparmor=0
```

[deploy/monaizi-hw-tune.service](deploy/monaizi-hw-tune.service) 开机自动完成全部硬件调优：
1. **持久模式与核心锁频**：`nvidia-smi -pm 1` 与 `nvidia-smi -lgc 1410,1410`（锁定 170HX SM 主频 1410 MHz）。
2. **关闭 PCIe ACS（需 `iommu=pt`）**：遍历全部 NVIDIA 显卡上游 Root Port 写入 `ECAP_ACS+0x6.w=0000`，确保 P2P DMA 绕过 CPU Root Complex 直通。
3. **PCIe `MaxReadReq = 4096B`**：对 4 张卡全部写入 `CAP_EXP+08.w=5000:7000`，拉满 Gen4 突发传输带宽。
4. **EPYC 零抖动优化**：CPU 性能模式（`cpupower frequency-set -g performance`）、禁用 `cpuidle` 深睡 C-State、进程内常驻打开 `/dev/cpu_dma_latency = 0`、关闭 `kernel.numa_balancing=0`、设置 `vm.swappiness=1` 并关闭 NVMe APST 节能休眠。
5. **可选 HBM2e 频率微调**：在 `iomem=relaxed` 下（且存在 `/usr/local/bin/hbm_mclk` 时）按显式 PCI BDF 安全微调 HBM2e NDIV。

---

## 一步到位部署指南

### 第 1 步 — 检查驱动、P2P 拓扑与编译工具链

```bash
# 1. 确认四卡 CMP 170HX、PCIe Gen4 x16 及开源 P2P 驱动模块已就绪
nvidia-smi --query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,memory.total --format=csv
nvidia-smi topo -m
modinfo nvidia | grep -E "filename|version|license"

# 2. 确认内核已开启 iommu=pt
grep -oE 'iommu=[^ ]+|iomem=[^ ]+' /proc/cmdline

# 3. 确认 CUDA 12.8、g++-14、Rust cargo 均可用
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
nvcc --version | tail -n 2
g++-14 --version | head -n 1
rustc --version
```

### 第 2 步 — 拉取源码、编译发布版并运行全量单元测试（零 Python）

```bash
git clone https://github.com/ZackO2o/MoNaiZi-170HX.git /root/MoNaiZi
cd /root/MoNaiZi

export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
cargo build --release
cargo test --release   # 预期输出：37 passed; 0 failed
```

### 第 3 步 — 安装并启动 Systemd 硬件调优与推理服务

```bash
# 1. 复制 systemd 单元文件（若启用 hbm_mclk 请先按本机 lspci -D -d 10de: 修改 BDF）
sudo cp deploy/monaizi-hw-tune.service /etc/systemd/system/
sudo cp deploy/monaizi-serve.service /etc/systemd/system/

# 2. 重载 systemd、执行硬件调优并启动服务
sudo systemctl daemon-reload
sudo systemctl enable --now monaizi-hw-tune.service
sudo systemctl enable --now monaizi-serve.service

# 3. 查看实时权重加载日志（4 卡并行加载，冷盘约 8~9 分钟就绪）
journalctl -u monaizi-serve.service -f
```

> **双模型共享基座（官方原版 + Uncensored LoRA）：** 在 `monaizi-serve.service` 中加入 `--lora /path/to/peft-lora` 即可在同一份无损原版权重上同时对外提供 `DeepSeek-V4.1-Flash-1214-170HX`（`lora=off`，纯官方原版）与 `DeepSeek-V4.1-Flash-1214-170HX-Uncensored`（`lora=on`），零额外基座显存占用。

### 第 4 步 — 健康检查与接口冒烟测试

```bash
# 检查服务就绪状态、模型列表、Engram 预热与 Watchdog
curl -s http://127.0.0.1:8100/health | jq '{status, models, dspark_enabled, engram_ddr4_warm, watchdog}'

# 发起一次纯无损对话测试
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214-170HX",
    "messages": [{"role": "user", "content": "计算 27 * 43 + 19 的精确结果。"}],
    "max_tokens": 256,
    "reasoning_effort": "low"
  }' | jq '.choices[0].message'
```

---

## 启动参数与环境变量

### `monaizi serve` 命令行参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--model-dir <PATH>` | `/data/models/DeepSeek-V4.1-Flash-1214` | 只读 HuggingFace safetensors 权重目录（含 Vision 与 Engram） |
| `--lora <PATH>` | *(无)* | 可选启动时挂载 PEFT `safetensors` LoRA 目录（自动暴露 `-Uncensored` 模型） |
| `--lora-scale <FLOAT>` | `1.0` | 默认 LoRA 缩放系数（`0.0..2.55`，支持单请求级覆盖） |
| `--model-name <STR>` | `DeepSeek-V4.1-Flash-1214-170HX` | 对外暴露的基座模型名称 |
| `--host <IP>` / `--port <U16>` | `0.0.0.0` / `8100` | HTTP/SSE 监听地址与端口 |
| `--api-key <STR>` | *(无)* | 可选 Bearer / `x-api-key` 鉴权密钥（也可设 `MONAIZI_API_KEY`） |
| `--max-chunk <N>` | `1024`（生产推荐 `10496`） | 单次预填充分块上限（`10496` 可充分发挥 SP4 + TBO 双流重叠吞吐） |
| `--max-slots <N>` | `16`（生产推荐 `32`） | 最大并发活跃槽位数（支持 `C=1..32` 满槽并发） |
| `--max-comp-len <N>` | `8192`（生产推荐 `1048576`） | 最大上下文长度（设为 `1048576` 解锁完整 1M 混合 KV 池） |
| `--no-dspark` | `false` | 关闭 DSpark 5-Token 投机解码（默认开启） |
| `--no-cuda-graph` | `false` | 关闭持久化 CUDA Graph 捕获 |
| `--no-engram` / `--preload-engram` | `false` / `false` | 关闭 Engram，或启动时同步预热全部 189 GiB Engram 至 DDR4 |
| `--exact-fp8-act` | `false` | 全局强制 BF16 激活矩阵乘路径 |

### 运行期环境变量

| 环境变量 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `CUDA_MODULE_LOADING` | `EAGER` | 进程启动自动强制设为 `EAGER`，杜绝 CUDA 12 懒加载锁阻塞多卡 P2P |
| `MONAIZI_TBO_SP4` | `1` | SP4 拆分通信（RS → 每卡 `M/4` mHC/Norm → 精确 BF16 AG），每卡节省 `435 MiB` 显存 |
| `MONAIZI_YOCO_CED` | `1` | 精确无损 YOCO 跨层早剪（`keep(L) = 128 + (39 - L) * 127`） |
| `MONAIZI_L2_DISCARD` | `1` | 启用 Ampere `discard.global.L2` 丢弃已失效预填充中间缓冲，节省 HBM2e 写回带宽 |
| `MONAIZI_MOE_PAIR` | `0` | `0` 启用实测最快的零溢出 `v17/v25 + v21` MoE 核；`1` 切换为配对 `v27/v26` |
| `MONAIZI_DEFAULT_LORA_MODE` | `off` | 基座模型默认 LoRA 开关（`off` = 纯原版；`-Uncensored` 恒默认 `on`） |
| `MONAIZI_DEFAULT_THINKING` | `on`（`high`） | 请求未指定思考参数时的默认思考模式（未传 `max_tokens` 或 `>= 6144` 时自动开启 `reasoning_effort="high"`，官方分值 `75`，预算 `4096`；设 `off`/`0` 可全局关闭） |
| `MONAIZI_DEFAULT_THINKING_MIN_MAX_TOKENS` | `6144` | 隐式默认思考所需的最小 `max_tokens` 阈值（防止在 `60/400/4096` 等显式紧预算下思考挤爆输出；显式传 `reasoning_effort` 时始终生效） |
| `MONAIZI_MAX_CUDA_GRAPHS` | `12`（`SP4`+LoRA） | 四卡一致的 40L CUDA Graph LRU 缓存槽数上限（`2..32`）；SP4+LoRA 默认 `12`，纯基座默认 `14` |
| `MONAIZI_MAX_THINKING_BUDGET` | `16384` | 单次请求思考 Token 硬上限保护 |
| `MONAIZI_MAX_OUTPUT_TOKENS` | `200000` | 单次请求 `max_tokens` / `max_completion_tokens` 上限校验（越界直接返回 HTTP `400`） |
| `MONAIZI_DETERMINISTIC_W2` | `0` | `0` = 极致吞吐（并行 `atomicAdd` W2 归约）；`1` = 严格确定性 W2 与独立确定性 CUDA Graph（亦支持 `/debug/diag?deterministic=1` 热切） |
| `MONAIZI_LOOP_GUARD` | `1` | 复读 / 雷霆大思考循环自动检测与熔断保护 |
| `MONAIZI_SNAPSHOT_DIR` | `/var/lib/monaizi/snapshots` | BLAKE3 校验 NVMe CoW KV 快照存储目录 |
| `MONAIZI_LORA_DIR` | `/var/lib/monaizi/loras` | `/v1/lora/load` 零重启热插拔允许加载的根目录 |

---

## HTTP API 接口速查

| 方法 | 路由 | 核心能力 |
| :--- | :--- | :--- |
| `GET` | `/health` | 就绪探针、四卡/KV 实时遥测、`engram_ddr4_warm` 与 `watchdog` 计数 |
| `GET` | `/v1/models` | 返回已加载模型列表（`DeepSeek-V4.1-Flash-1214-170HX` 及可选 `-Uncensored`）与参数能力 |
| `POST` | `/v1/chat/completions` | OpenAI 对话、SSE 流式、多模态视觉（`image_url`）、DSML 工具调用、严格 JSON Schema（`llguidance`）、`reasoning_effort`（含 `xhigh`）、`lora`/`lora_scale`、`cache_salt`/`prompt_cache_key`、`state_id` |
| `POST` | `/v1/completions` | 原始文本补全、支持 `echo` + `logprobs`（兼容 `SparkModelBench` 精度评测）、SSE 流式 |
| `POST` | `/v1/messages` · `/v1/messages/count_tokens` | Anthropic Messages 协议（思考块、工具调用、视觉、SSE 流式与 Token 计数） |
| `GET` / `POST` | `/v1/lora/list` · `/v1/lora/load` · `/v1/lora/unload` | 零重启 PEFT `safetensors` LoRA 查看、热加载（约 `156 ms`）与即时卸载 |
| `POST` / `DELETE` / `GET` | `/v1/state/snapshot` · `/fork` · `/{id}/save` · `/load` · `/saved` | 亚毫秒 CoW KV 分叉 + BLAKE3 校验 NVMe 快照持久化（`POSIX_FADV_DONTNEED` 保护） |
| `POST` | `/v1/tokenize` | 并行比特级精确 BPE 分词接口 |
| `GET` | `/debug/diag` | 调度器、耗时剖析与看门狗内部诊断（仅限回环地址或 API Key 访问） |

---

## Contributors

感谢 WenFeng 与 MoNaiZi 生态的全部共建者与协作者：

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

## 版权与协议

Copyright (c) 2026 ZackO2o. 本项目遵循 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`LicenseRef-MITNC-1.0`）。
