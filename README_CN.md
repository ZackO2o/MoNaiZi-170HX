<p align="center">
  <img src="assets/logo.png" alt="MoNaiZi Logo" width="240" />
</p>

<h1 align="center">MoNaiZi-170HX</h1>

<p align="center">
  <strong>专为 4× 魔改 NVIDIA CMP 170HX 打造的纯 Rust + CUDA <code>sm_80</code> 大模型推理引擎</strong><br/>
  零 Python · 100% 官方无损原版权重 · 31K Prefill 20,146 tok/s · 推理 Decode 456 tok/s · 1M 上下文 · 零重启热插拔 Multi-LoRA
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> ·
  <a href="#核心性能数据">核心数据</a> ·
  <a href="#架构亮点">架构亮点</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#http-api">API 接口</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.0.0-10B981?style=flat-square" alt="Release v1.0.0" />
  <img src="https://img.shields.io/badge/Language-100%25%20Rust%20%2B%20CUDA%20sm__80-06B6D4?style=flat-square" alt="Rust + CUDA sm_80" />
  <img src="https://img.shields.io/badge/Python-0%20Files-0F172A?style=flat-square" alt="零 Python" />
  <img src="https://img.shields.io/badge/Hardware-4x%20CMP%20170HX%20(304GB%20HBM2e)-22C55E?style=flat-square" alt="4x CMP 170HX" />
  <img src="https://img.shields.io/badge/Unit%20Tests-32%2F32%20Pass-10B981?style=flat-square" alt="32/32 单测通过" />
  <img src="https://img.shields.io/badge/License-MITNC--1.0-3B82F6?style=flat-square" alt="MIT + NO CLAUDE License (MITNC-1.0)" />
</p>

---

<p align="center">
  <img src="assets/benchmark_overview.png" alt="MoNaiZi 1.0.0 核心数据总览" width="100%" />
</p>

## 核心性能数据

| 指标 | 运行模式 | 实测结果 |
| :--- | :--- | ---: |
| **31K 冷启动 Prefill（`31,216 tok`, `cached=0`）— 峰值** | 纯无损官方原版 | **`20,145.7 tok/s`**（TTFT `1.55 s`） |
| **31K 冷启动 Prefill（`31,216 tok`, `cached=0`）— 稳态** | 纯无损官方原版 | **`20,001 – 20,053 tok/s`** |
| **8K 冷启动 Prefill（`7,842 tok`, `cached=0`）** | 纯无损官方原版 | **`17,542.4 tok/s`**（TTFT `0.447 s`） |
| **单路推理 Decode（热插拔 LoRA）** | 官方基座 + TinyERC2（`scale=1.0`） | **`358.4 – 456.0 tok/s`** |
| **单路推理 Decode（纯无损原版）** | 纯无损官方原版（`scale=0.0`） | **`276.5 – 300.8 tok/s`** |
| **单路思考 Decode（LoRazor）** | 官方基座 + 动态 LoRA | **`231.5 – 275.0 tok/s`** |
| **单路长文本 / 中文散文 Decode** | 纯无损官方原版 | **`188.1 – 230.5 tok/s`** |
| **复杂代码 / SVG 生成** | 纯无损官方原版 | **`400.7 tok/s`**（`2,559 tok`） |
| **C=8 高并发聚合 Decode** | 连续批处理（`1M` KV 池） | **`588.2 tok/s`**（最大 TTFT `0.157 s`） |
| **虚构实体零幻觉拒答** | 纯无损官方原版 | **`12 / 12 (100%)`** · `0` 复读循环 |
| **高难度逻辑与推理** | 纯无损官方原版 | **`17 / 18 (94.4%)`** |
| **工具调用 + 思考协议** | OpenAI + Anthropic | **`100% 通过`** · `0` DSML 泄露 |
| **纯 Rust 多模态视觉** | 原生解码 + GPU ViT | **`4 / 4 (100%)`**（TTFT `0.14 s`） |
| **零重启热插拔 Multi-LoRA** | `/v1/lora/load` 实时挂载 | **`156.1 ms`** · `lora_scale ∈ [0.0, 2.55]` |
| **稳定性与硬件健康** | 4× CMP 170HX（`304 GB HBM2e`） | `Watchdog 0` · `ECC 0/0/0/0` · `32/32` 单测 |

---

## 架构亮点

- **4 卡交错等时非对称 TP4 分片（0 字节额外权重显存）** — 精准适配异构魔改 CMP 170HX（`80G + 64G + 80G + 80G`，`128 / 124 / 110 / 108 SM`），通过 `L0..19` 交错均衡与 Multi-CTA 满占空比排布将四卡同步偏斜控制在 `±1.4 ms` 内。
- **手写 `sm_80` MXFP4 & FP8 Tensor Core 算子** — 从底层针对 Ampere `sm_80` 编写融合反量化算子（`cuda/monaizi_mxfp4_sm80.cu`、`cuda/monaizi_fp8_sm80.cu`），原汁原味运行 100% 无损官方 `DeepSeek-V4.1-Flash-1214`。
- **PCIe Gen4 x4 零阻塞 P2P 通信与持久化 CUDA Graph** — 自研 P2P All-Reduce（`cuda/monaizi_p2p.cu`），配合 `iommu=pt` + ACS 关闭、持久化 CUDA Graph 及 `CUDA_MODULE_LOADING=EAGER`。
- **1M 上下文分页 CSA2 注意力 + 前缀缓存 + DSpark + Engram** — 完整 `1,048,576` Token KV 池、Blake3 Radix 前缀缓存、CSA2 注意力（`cuda/monaizi_csa2_attn.cu`）、DSpark（`cuda/monaizi_dspark.cu`）与零拷贝 mmap Engram（`src/engram.rs`）。
- **零重启热插拔 Multi-LoRA** — 独立手写 `sm_80` LoRA 算子（`cuda/monaizi_lora_sm80.cu`），支持 `~156 ms` 实时挂载/卸载任意 PEFT LoRA，以及单请求级 `lora_scale` 动态调节。
- **生产级 Agent 运行时** — 原生兼容 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`、`llguidance` + `toktrie` 严格语法约束解码、零泄露 DSML 工具解析、纯 Rust + CUDA ViT 多模态视觉、KV 快照与无锁看门狗。

---

## 快速开始

### 1. 编译（纯 Cargo + NVCC，零 Python）

```bash
# 环境要求：Rust 工具链 (cargo/rustc)、CUDA Toolkit (/usr/local/cuda/bin/nvcc)、g++-14
git clone https://github.com/ZackO2o/MoNaiZi-170HX.git
cd MoNaiZi-170HX

cargo test --release
cargo build --release
```

### 2. 系统与 PCIe 调优

推荐 GRUB 内核启动参数以解锁 PCIe P2P 直通：
```text
iommu=pt pci=realloc
```
开箱即用的 systemd 调优与服务模板见 [deploy/monaizi-hw-tune.service](deploy/monaizi-hw-tune.service) 与 [deploy/monaizi-serve.service](deploy/monaizi-serve.service)。

### 3. 启动服务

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

| 方法 | 路由 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 健康检查与四卡/KV 实时状态 |
| `GET` | `/v1/models` | 返回当前模型名（`DeepSeek-V4.1-Flash-1214-170HX`） |
| `POST` | `/v1/chat/completions` | OpenAI 对话 / 工具 / 视觉 / 思考 / SSE + `lora_scale` |
| `POST` | `/v1/messages` | Anthropic Messages 协议 |
| `GET` | `/v1/lora/list` | 查看当前已挂载的 LoRA 适配器与缩放系数 |
| `POST` | `/v1/lora/load` | 零重启热加载 PEFT `safetensors` LoRA（约 `156 ms`） |
| `POST` | `/v1/lora/unload` | 即时卸载 LoRA，回退至 100% 纯无损官方原版基座 |
| `POST` | `/v1/state/save` / `/v1/state/load` | KV 缓存前缀快照持久化管理 |
| `GET` | `/debug/diag` | 调度槽位、延迟、P2P 与看门狗内部诊断 |

```bash
# 热挂载 LoRA 适配器（~156 ms，不中断在线请求）
curl -s -X POST http://127.0.0.1:8100/v1/lora/load \
  -H "Content-Type: application/json" \
  -d '{"path": "/var/lib/monaizi/loras/tiny-erc2", "scale": 1.0}'

# 单条请求自由切换纯原版 (0.0) 或 LoRA 增强 (1.0)
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214-170HX",
    "messages": [{"role": "user", "content": "简述在 4x GA100 上关闭 PCIe ACS 对 P2P 带宽的影响"}],
    "max_tokens": 512,
    "lora_scale": 0.0
  }'

# 一键卸载，恢复纯官方原版基座
curl -s -X POST http://127.0.0.1:8100/v1/lora/unload
```

---

## 版权与协议

Copyright (c) 2026 ZackO2o. 本项目遵循 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`LicenseRef-MITNC-1.0`）。
