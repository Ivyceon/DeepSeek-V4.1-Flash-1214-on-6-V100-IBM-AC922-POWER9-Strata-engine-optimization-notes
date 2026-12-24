# Strata DeepSeek‑V4.1‑Flash‑1214 在 6×V100（IBM AC922 / POWER9）上的引擎优化

[English](README.md) · **简体中文**

本仓库记录在 **6× Tesla V100‑SXM2‑16GB**（SM 7.0、`ppc64le`）节点上，用 **Strata** 的 DeepSeek‑V4.1‑Flash‑1214 引擎（`strata-dsv41`，`Niko1221/Strata` 自 v0.2.39 引入的 `deepseek41` 架构；固定快照：**Terminal 0.2.40 / engine 0.1.92**）运行 **DeepSeek‑V4.1‑Flash‑1214 IQ1_M** 的优化、配置与实测记录。

本机没有“全专家入卡”：1214 的全部专家权重 107.9 GiB，6×16 GB 显存只有 96 GiB，因此约 7,000 个专家（约 52 GB）常驻主机内存，由 POWER9 CPU 侧参与计算。下面所有优化都围绕这一点展开。

| 负载 | 官方 V100‑32GB 文档参考 | 本机初始 | 本机现在 |
|---|---:|---:|---:|
| 25K prefill（合成提示） | 433 / 633 / 845 tok/s | **534 tok/s**（46.8 s） | **1,368.5 tok/s**（18.26 s，2.63×） |
| 32K prefill（31,539 token） | 同上（条件不同） | — | **1,356.3 tok/s**（23.25 s） |
| 128K prefill（126,070 token） | 同上（条件不同） | — | **1,753.3 tok/s**（71.90 s） |
| ~189K prefill（189,080 token） | 同上（条件不同） | — | **1,747.0 tok/s**（108.23 s） |
| 短 decode 冷启动（重启后固定话题，20 轮） | — | 同题探针 **15.17 tok/s** | 第 1 轮 **22.95** → 第 10 轮 **49.19** → 第 11–20 轮均值 **49.53 tok/s**（CPU lane 25.5%→6.1%） |
| 热态短话题（5 条，temp 0.7） | — | — | **30.08–44.62 tok/s**（均值 38.86、中位 39.97） |
| 32K 上下文 decode（384 token） | — | — | **35.9–40.0 tok/s**平均，采样峰值 64.5–68.3 |
| 128K 上下文 decode（384 token） | — | — | **35.8 tok/s**平均，采样峰值 71.7 |
| 3000 字长文 decode | plain 20–23、DSpark 19–29 tok/s | — | **平均 36.1 tok/s、峰值 54.7 tok/s** |
| 精确重复同一长提示 | — | — | 128K：**72.59 s → 0.43 s**（KV 缓存命中 126,091 token） |

> 官方 V100‑32GB 数字取自官方文档已有记录（测试口径不同，仅作量级参照）。本机结果均为同一台 AC922 的实测；所有提示均为合成文本，不含任何私有语料。32K–189K prefill 与 decode 上下文表没有初始对照，单列当前值；完整数据与口径见 `docs/BENCHMARKS.md`。

---

## 特性概览

- **POWER9 VSX 量化内核（单 token + 多 token）**：`engine/src/quant/dot_generic.cpp` 新增 Power9 VSX 内核：
  - 多 token `dot_mt`：IQ1_S、IQ1_M、IQ2_XXS（1–8 token 共享同一行权重，同权重同时解量化并点积）；
  - 单 token VSX：IQ1_S、IQ1_M、IQ2_XS、IQ2_S（原先 IQ2 系列在 POWER9 上走标量 generic）；
  - 分发接入 `ppc_dot_mt_table()`（`dispatch.cpp` / `registry.hpp`），`ds4_gg_cpu.cpp` 在 `nt == 1` 时对 IQ1_M / IQ2_XXS 走 VSX 内核（IQ1_S 保留更快的原单 token VSX；`DS4_CPU_MT1=0` 回退旧路径）。
  - 真实引擎内核微基准（n=5120，4 行）：IQ2_XXS 单 token 0.024 → 0.005 ms（4.75×）；IQ2_S 0.025 → 0.006 ms；IQ2_XS 0.025 → 0.007 ms；数据见 `docs/BENCHMARKS.md`。
- **Prompt 阶段 CPU 分流（`DS4_PF_CPU`）**：prefill 时把原本每 chunk 经 PCIe 流给 GPU 的 CPU‑lane 专家交给 CPU 直接算——`cpu_list` 按哈希挑选，`prompt_cpu_offload()` 用 `cpu_experts_iq()`（多 token VSX 内核）批量算完后只回写结果行，不再搬运权重。25K 冷 prefill **534 → 1,368.5 tok/s（+156%，2.63×）**；`DS4_PF_CPU` 可在 0–1 之间调比例（0.2 → +19%、0.4 → +51%、0.6 → +77%、0.8 → +112%、1.0 → +163% 相对优化前同题 521 tok/s）。长短上下文实测：32K 提示 **1,356.3 tok/s**（23.25 s）、128K **1,753.3 tok/s**（71.90 s）、约 189K **1,747.0 tok/s**（108.23 s）。
- **Decode CPU‑lane 单 token 内核提速**：decode 落到 CPU 侧的专家同样用 VSX 内核；IQ2_XXS / IQ2_XS / IQ2_S 原先为标量路径，现走向量路径。重启后短 decode 冷启动实测：**第 1 轮 22.95 → 第 10 轮 49.19 → 第 11–20 轮均值 49.53 tok/s**（CPU lane 25.5%→6.1%；优化前同题探针 15.17 tok/s）；热态 5 个不同短话题（temp 0.7）均值 38.86（30.08–44.62，随题目与 DSpark 接受率波动）；32K 上下文 384 token 平均 35.9–40.0 tok/s；128K 上下文 384 token 平均 **35.8 tok/s**。
- **POWER9 NUMA 线程修复**：AC922 的两个 CPU socket 在节点 0 和 8（不连续）；`node_threads()` 对空 node 改为 `continue`，CPU lane 从 22 线程恢复到 **44 线程**（每物理核 1 线程，176 硬件线程未开 SMT）。
- **构建接入**：`engine/src/dsv41/CMakeLists.txt` 为 `strata_quant` 和 `strata_dsv41_host` 加 `-mcpu=power9 -maltivec -mvsx`，否则 `__POWER9_VECTOR__` 分支会被编译掉。
- **WebUI 监控修复**（`terminal/serve/`）：
  - Speed 卡运行中显示**本次请求从开始累计的平均速度**（`tok_s_mean` / 引擎从读取起点累计的 prefill 均值），不再只显示 2 秒滑动窗口；标签为 `Decode · request average` / `Prefill · request average`；空闲时仍显示整轮（自服务启动）平均。
  - PP 进度行解析只在进度前进且尚未出首 token 时更新 prefill 均值，避免同一 chunk 内重复进度把均值拉低、生成阶段被覆盖。
  - `--gpus` 列表（dsv41 用参数而非 `gpu` 字段）现在会被 monitor 识别，6 张卡全部显示（之前只显示 GPU0）。
- **Vision 改走 GPU（修正“prefill 卡死”）**：`--vision-mode cpu` 在 POWER9 上对 1428×882 截图做朴素 BF16 视觉编码需数分钟（无 PP 进度、GPU 0%，容易被误判为 prefill 卡死）；当前配置 `--vision-mode gpu --vision-resident`，视觉塔常驻 CUDA0（FP16 Tensor Core，319 MiB），同图编码 **1.04 s**、带图请求总墙钟 **4.3 s**。代价：CUDA0 专家槽 922→871，其余 5 卡不变。
- **Prompt 复用修复（thinking wrap-up / 省略历史思考）**：`drop_thinking=true` 时下一轮会在上轮 prompt 末尾的模板后缀（`便将` 后开/闭思考标签）处提前分叉；再加上 wrap-up 第二遍覆盖 prompt-end 检查点，`Prompt reused` 常归零并全量重读 70–80K。引擎现保留旧 prompt-end 为 mark，并在 prompt 末尾前 32 token 留稳定恢复点（`DS4_PROMPT_TAIL_KEEP`）。合成验证：强制 wrap-up 后下一轮 `4,130 = 4,066 reused + 64 read`，prefill 0.91 s（首轮全量 6.84 s），复用率 98.4%。
- **256K 上下文 + DSpark 投机解码**：`--max-context 262144`、DSpark‑3 MXFP4 drafter 默认开启、Vision 走 GPU（FP16 TC，常驻 CUDA0）；默认 top‑5（16 GB 卡上引擎默认值，权重重新归一化；如需 top‑6 可加 `--experts 6`，本仓库数字均为 top‑5）。

---

## 仓库结构

```
README.zh-CN.md                     本中文说明
README.md                           English version
docs/IMPLEMENTATION.md              每项改动的定位、原理、开关与回退方式
docs/BENCHMARKS.md                  全部实测：prefill 2K→189K、短 decode 冷启动、decode 4K→128K、3000 字长文、内核微基准
docs/NOTES.md                       部署注意、质量口径、已知限制
docs/bench_3000_chars.json          3000 字长文测试的机器可读结果
docs/bench_context_2026-12-24.json  上下文规模测试（prefill/decode/缓存）的机器可读结果
docs/bench_cold_start_2026-12-24.json 短 decode 冷启动/热态复测的机器可读结果
patches/README.md                   补丁应用说明、基线要求与变更索引
patches/0001-quant-power9-vsx-kernels.patch  quant 层 POWER9 VSX 单/多 token 内核与分发
patches/0002-dsv41-cpu-lane-prefill-and-decode.patch  dsv41 引擎 NUMA/Prompt CPU 分流/decode nt=1
patches/0003-terminal-serve-speed-average-monitor.patch  WebUI 平均速度与全卡监控修复
scripts/build-ac922.sh              ppc64le + CUDA 12.4 sm_70 构建脚本
scripts/download-assets.sh          ModelScope 模型资源下载脚本（需自行接受模型许可）
scripts/run-ac922-example.sh        单实例启动示例（256K、DSpark、Vision GPU、6 卡）
tools/bench_long_decode.py          长文 decode 测试脚本（记录采样 max/avg/分位数）
tools/bench_prefill_scaling.py      多长度 prefill 规模测试脚本
tools/bench_decode_scaling.py       话题/上下文 decode 测试脚本（含实时峰值采样）
tools/bench_cold_start.py           短 decode 冷启动序列测试脚本（逐轮记录 CPU lane/峰值/接受率）
LICENSE                             MIT（继承自 Strata）
```

---

## 环境要求

| 项目 | 本次使用的配置 |
|---|---|
| 硬件 | IBM Power System AC922，POWER9 `ppc64le`（2 socket / 44 物理核 / 128 GiB RAM），6× Tesla V100‑SXM2‑16GB（`sm_70`，总 96 GiB 显存） |
| 操作系统 / CUDA | Linux ppc64le，CUDA 12.4，NVIDIA 驱动 550 系列 |
| 工具链 | CMake ≥ 3.24、Ninja、GCC 11（C++20）、Python 3.10（serve.server） |
| 引擎 | `Niko1221/Strata`（含 `strata-dsv41` / `deepseek41`；固定快照：Terminal **0.2.40** / engine **0.1.92**） |
| 模型 | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`（ModelScope）：IQ1_M 主干 5 片（2.2 + 37 + 37 + 38 + 2.2 GiB，合计 112.7 GiB）、Engram IQ4_NL 103 GiB、DSpark‑3 MXFP4 7.92 GiB、mmproj Q8_0 0.48 GiB |
| 网络/存储 | 模型权重约 224 GiB；下载脚本走 ModelScope 镜像；单实例加载约 80 s |

> 本仓库**不包含模型权重**。模型和引擎权重的许可遵循各自上游仓库（Strata：MIT；DeepSeek‑V4.1‑Flash‑1214 权重：见其模型仓库）。

---

## 快速开始

### 1. 获取引擎

使用 `Niko1221/Strata` 的固定快照 **Terminal 0.2.40 / engine 0.1.92**（`deepseek41` / `strata-dsv41` 架构自 v0.2.39 引入；快照版本常量见 `terminal/strata_cli/__init__.py` 与 `engine/CMakeLists.txt`，补丁基线文件的字节数与 SHA‑256 见 `patches/README.md`）。本机改动涉及的文件与要点见 `docs/IMPLEMENTATION.md` 和 `patches/README.md`：

- `engine/src/quant/dot_generic.cpp`、`dispatch.cpp`、`registry.hpp`
- `engine/src/dsv41/ds4_model.cu`、`ds4_gg_cpu.cpp`、`CMakeLists.txt`
- `terminal/serve/server.py`、`dsv41_kind.py`、`web/app.js`
- `terminal/serve/test_speed_average.py`（对应前端断言）

### 2. 下载模型

```bash
MODEL_DIR=/path/to/models/dsv41-1214 scripts/download-assets.sh
# 至少包含：
#   DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001..00005-of-00005.gguf
#   DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf
#   dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
#   mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
```

### 3. 构建

```bash
CUDA_HOME=/usr/local/cuda-12.4 scripts/build-ac922.sh .
# 产物：build-dsv41/strata-dsv41
```

### 4. 运行（256K / DSpark / 6 卡 / Vision GPU）

先用 `scripts/run-ac922-example.sh` 里的配置模板准备 `strata-ds-1214.json`（`Serve.server` 的配置文件，`env` 中带 `DS4_PF_CPU`）：

```json
{
  "exe": "<repo>/build-dsv41/strata-dsv41",
  "model": "<MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
  "args": [
    "--model", "<MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
    "--engram", "<MODEL_DIR>/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
    "--dspark-gguf", "<MODEL_DIR>/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf",
    "--mmproj", "<MODEL_DIR>/mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
    "--gpus", "0,1,2,3,4,5",
    "--max-context", "262144",
    "--prefill-chunk", "4096",
    "--threads", "on",
    "--vision", "on",
    "--vision-mode", "gpu",
    "--vision-resident",
    "--reserve-mib", "1024"
  ],
  "model_name": "deepseek-v4.1-flash-1214",
  "arch": "deepseek41",
  "reasoning_budget_tokens": 1024,
  "tokenizer": "<TOKENIZER_DIR>",
  "host": "0.0.0.0",
  "env": { "DS4_PF_CPU": "1.0" }
}
```

```bash
cd terminal
python3 -m serve.server --engine strata \
  --config /path/to/strata-ds-1214.json \
  --tokenizer /path/to/tokenizer \
  --port 47832 --host 0.0.0.0
```

打开 `http://<host>:47832/` 即为自带 WebUI（Chat / Monitor / About），OpenAI 兼容接口为 `/v1/chat/completions`。

---

## 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `DS4_PF_CPU` | 未设置（0） | Prompt 阶段 CPU 分流比例（0–1）。`1.0` 把全部 CPU‑lane 专家留在 CPU 用多 token VSX 内核算；`0.2–0.8` 按比例降载（见 `docs/BENCHMARKS.md`）。 |
| `DS4_CPU_MT1` | 1（开启） | `0` 关闭 decode 单 token 的 `dot_mt` 路由，回退到原单 token 内核（对照/排障用）。 |
| `DS4_DSPARK_VRAM` | 默认开 | 设为 `0` 把 DSpark 移出显存：prefill +18%，但 decode 掉 10–15%，已放弃。 |
| `DS4_HAND_P2P` | 未设置 | NVLink P2P chunk 交接实验开关（实测与基线持平，未启用）。 |

---

## 实测结果摘要（详见 `docs/BENCHMARKS.md`）

测试平台：AC922（POWER9 2 socket / 44 核 / 176 线程），6× V100‑SXM2‑16GB；除注明外 `--prefill-chunk 4096`、`--reserve-mib 1024`、256K 上下文、DSpark 开启、top‑5；提示为合成文本。

**1. 25K 冷 prefill（合成提示 24,989 token）**

| 配置 | prefill tok/s | 墙钟 |
|---|---:|---:|
| 初始（NUMA 修复 + 单 token VSX，`DS4_PF_CPU` 未设） | 534（复测 521） | 46.8 s（48.0 s） |
| `DS4_PF_CPU=0.2` | 620.7 | 40.3 s |
| `DS4_PF_CPU=0.4` | 785.8 | 31.8 s |
| `DS4_PF_CPU=0.6` | 921.9 | 27.1 s |
| `DS4_PF_CPU=0.8` | 1,107.0 | 22.6 s |
| `DS4_PF_CPU=0.9` | 1,211.8 | 20.6 s |
| **`DS4_PF_CPU=1.0`（当前）** | **1,368.5** | **18.26 s**（2.63×） |

**2. Prefill 上下文规模（当前配置，`DS4_PF_CPU=1.0`；每次唯一随机前缀、`cache_n=0`）**

| 目标规模 | 实际 prompt token | prefill 耗时 / 吞吐（2 次均值） | 墙钟 |
|---|---:|---:|---:|
| 2K | 2,000 | 5.59 s · 357.7 tok/s | 5.68 s |
| 4K | 3,968 | 10.00 s · 397.0 tok/s | 10.09 s |
| 8K | 7,909 | 11.74 s · 673.7 tok/s | 11.83 s |
| 16K | 15,788 | 15.55 s · 1,015.4 tok/s | 15.66 s |
| 32K | 31,539 | 23.25 s · **1,356.3 tok/s** | 23.40 s |
| 64K | 63,048 | 38.92 s · **1,620.0 tok/s** | 39.15 s |
| 128K | 126,070 | 71.90 s · **1,753.3 tok/s** | 72.29 s |
| ~189K | 189,080（1 次） | 108.23 s · **1,747.0 tok/s** | 108.75 s |

读法：2K–4K 单 chunk 只有 ~0.36–0.40K tok/s；8K 起多 chunk 摊薄固定开销（每多一个 4K chunk 约 +1.7–2.3 s），到 128K–189K 稳定在 ~1.75K tok/s。128K 提示约 1.2 分钟读完，189K 约 1.8 分钟，仍在 256K 上下文上限内（约剩 73K 输出空间）。32K–189K 无初始对照，单列当前值。

**3. Decode 对照（冷启动/热态/上下文）**

| 场景 | 速度 | 备注 |
|---|---:|---|
| 优化前同题冷启探针 | 15.17 tok/s | 112 tok / 7,383 ms，CPU lane 37.8% |
| **冷启动固定话题 20 轮**（重启后连续） | 第 1 轮 **22.95** → 第 3 轮 31.83 → 第 10 轮 **49.19** → 第 11–20 轮均值 **49.53**（44.13–57.62） | CPU lane 25.5%→9.9%→6.1%；完整 20 轮见 `docs/BENCHMARKS.md` §3.1 |
| 冷启动 12 条不同话题（temp 0.7） | 第 1 轮 20.78 → 第 12 轮 46.95 | CPU lane 26.1%→13.6%（仍在收敛） |
| 热态短话题 5 条（temp 0.7，256 token） | **30.08–44.62 tok/s**（均值 38.86、中位 39.97） | CPU lane ~5.9%；随题目/接受率波动 |
| 32K 上下文（384 token） | **35.9–40.0 tok/s** | 采样峰值 64.5–68.3 |
| 128K 上下文（384 token） | **35.8 tok/s** | 采样峰值 71.7 |
| **3000 字长文 decode** | **平均 36.1 / 峰值 54.7 tok/s** | 见下 |

读法：重启后前 ~7–10 条短请求里 CPU lane 占比持续下降、decode 速度从 ~23 升到 ~49–50 tok/s，之后在热态平台波动（主要随 DSpark 接受率 56–80% 与题目内容变化）。短话题热态不是单一固定值：5 条随机话题均值 38.9（30–45），固定话题 greedy 平台 ~49.5，3000 字长文 36.1；比较时请固定题目与采样参数。

**4. Decode 上下文长度（当前配置，4K → 128K）**

| 上下文 | prompt token | 输出 token | decode 平均 | 采样峰值 | DSpark 接受 |
|---|---:|---:|---:|---:|---:|
| 4K | 3,976 | 128 | 29.25 tok/s | 48.0 | 58.0% |
| 16K | 15,798 | 139 | 32.96 tok/s | 53.0 | 67.7% |
| 32K | 31,544 | 127 | 34.30 tok/s | 45.1 | 76.9% |
| 64K | 63,057 | 81 | 30.32 tok/s | 35.3 | 50.9% |
| 128K | 126,077 | 80 | 29.54 tok/s | 44.0 | 55.3% |
| 32K（长输出 #1/#2） | 31,550 | 384 | 35.93 / 40.01 tok/s | 64.5 / 68.3 | 70.3 / 71.6% |
| 128K（长输出） | 126,080 | 384 | **35.83 tok/s** | 71.7 | 66.8% |

128K 上下文下的持续 decode 与 32K / 3000 字长文同一水平；80–140 token 的短输出均值略低（含预热、接受率波动）。峰值是 2 秒滑动窗口采样，不代表可持续速度。另测：**精确相同的长提示立即重发**命中 KV 缓存，128K（126,092 token）首次墙钟 72.59 s → 重发 **0.43 s**（命中 126,091 token）；改动内容后不命中。

**5. 3000 字长文 decode（`tools/bench_long_decode.py`）**

- 提示：中文长文，约/不少于 3000 汉字（合成提示，119 token）；`temperature 0.7`，`max_tokens 6000`；默认思考预算 1024 token。
- 结果：**正文 3,369 个汉字**（总字符 3,844）；完成 3,643 token（其中思考 952）；`finish_reason=stop`。
- 墙钟 **102.43 s**（prefill 1.43 s @ 83.4 tok/s；decode 100.89 s）。
- **平均速度 36.1 tok/s**（引擎 timings：3,643 token / 100.893 s；采样 2 秒窗口均值 36.67 tok/s）。
- **最高速度 54.7 tok/s**（服务端 2 秒窗口采样最大值，0.25 s 轮询；p95 45.4、p50 35.9 tok/s）。
- DSpark 草稿接受 1,272 / 1,896（67.1%）；各位置保留率 78% / 75% / 77% / 61% / 62%。

官方 V100‑32GB 参考（官方文档原值，不重测）：plain decode 20–23 tok/s、DSpark decode 19–29 tok/s、prefill 433 / 633 / 845 tok/s。

---

## 验证与质量

- 数值一致性：IQ1_S / IQ2_XXS 多 token 内核与引擎单 token 结果逐位一致（0 bad）；IQ1_M 1 ulp（38/192）；IQ2_XS 常见 1 ulp（maxrel 8.5e-8，2/例），IQ2_S 逐位一致。
- `DS4_PF_CPU=1.0`：确定性探针（计数 120 / ledger 类）输出一致；弱约束/代码类提示可能因 CPU 侧 Q8_K 激活量化与 GPU FP16 路径的舍入差异出现措辞分叉；需要严格一致时可设 `DS4_PF_CPU=0` 或降低比例。
- WebUI：`test_speed_average.py` 已按“请求平均”更新断言；服务端 PP 均值解析只在进度前进时更新。
- 监控：6 张卡全部采集（`gpu_count=6`，逐卡 util/VRAM/温度/功率/PCIe）。

---

## 已知限制

- 单引擎单请求（无并发批处理）；`--tp` 多卡切分对 1214 不成立/未采用，6 卡按层切分。
- 96 GiB 显存放不下全部 107.9 GiB 专家：约 7000 专家驻留主机 RAM（CPU lane），warm 时路由命中低所以 CPU 占比低，冷请求/新话题首几十 token CPU 占比 35–40%。
- 默认 top‑5（引擎针对 ≤16 GiB 卡自动选择的快速模式，权重重新归一化）；需要完整 top‑6 可加 `--experts 6`（未在本仓库测速）。
- `--reserve-mib` 低于 1024 会在长 prefill 时产生 scratch OOM 警告；保持 1024。`--prefill-chunk` 1024/2048/4096 初始实测约 294/398/534 tok/s，取 4096。
- 短提示 prefill 吞吐低于长提示：2K–4K 仅一个 chunk 时约 357–399 tok/s，8K 起多 chunk 流水摊薄固定开销，128K/189K 达 ~1.75K tok/s；短提示的 prefill 墙钟并不按比例缩短（4K 约 10 s，8K 约 11.7 s）。
- POWER9 SMT4（176 线程）未开启：`DS4_CPU_SMT` 当前只在 Windows 生效；44 线程按“专家×行块”已并行，VSX 为算力型，暂判断收益有限（未测）。
- 已尝试并回退：TP3 混合拓扑（prefill 164 tok/s）、`DS4_HAND_P2P=1`（持平、因接收 buffer 挤掉 202 个 GPU 专家）、`DS4_DSPARK_VRAM=0`（prefill +18% 但 decode −10–15%）、MMQ 预备内核接入未完成。

---

## 贡献者

- **DeepSeek‑V4.1‑Flash‑1214** —— 负责本次全部优化与实测：POWER9 NUMA 线程、VSX 单/多 token 量化内核、Prompt CPU 分流、Decode CPU‑lane 内核、256K + DSpark 配置、WebUI 均值与全卡监控修复、全部基准与文档。

---

## 致谢与许可

- 引擎：**Strata** © 2026 Niko1221 及贡献者，MIT 许可（见 `LICENSE`）。
- 模型：**DeepSeek‑V4.1‑Flash‑1214**（`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`；由 ISTA‑DASLab 转换，基于 DeepSeek 的模型）；不包含在本仓库中。
- 感谢 **DeepSeek** 与 **Qwen** 的模型与工具链工作；本仓库与二者官方无隶属关系。
- 补丁与文档按原样以 MIT 许可提供，不附带任何担保。
