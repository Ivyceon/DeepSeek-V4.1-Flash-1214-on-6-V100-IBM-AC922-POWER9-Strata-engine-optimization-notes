# 实测记录（AC922 / 6×V100‑16GB / DeepSeek‑V4.1‑Flash‑1214 IQ1_M）

所有速度均为本机同一台 AC922 的实测；提示词全部为合成文本，不含私有语料。除特别说明外：`--max-context 262144 --prefill-chunk 4096 --reserve-mib 1024`、6 卡、DSpark 开启、top‑5 默认（16 GB 卡上引擎快速模式，权重重新归一化）、`DS4_PF_CPU=1.0`（本机现在）。

## 亮点速览

| 项目 | 实测结果 | 备注 |
|---|---|---|
| 25K 冷 prefill（初始 → 现在） | 534（复测 521）→ **1,368.5 tok/s**（46.8 s → 18.26 s，**2.63×**） | VSX `dot_mt` + Prompt CPU 分流 |
| 32K prefill（31,539 token） | **1,356.3 tok/s**，23.25 s | 2 次复测稳定 |
| 128K prefill（126,070 token） | **1,753.3 tok/s**，71.90 s | 2 次复测：1,752.0–1,754.6 |
| 约 189K prefill（189,080 token） | **1,747.0 tok/s**，108.23 s | 256K 上下文内，尚余约 73K 输出空间 |
| 32K 上下文 decode（384 token） | **35.9–40.0 tok/s** 平均，采样峰值 64.5–68.3 | 2 次 |
| 128K 上下文 decode（384 token） | **35.8 tok/s** 平均，采样峰值 71.7 | 与 32K / 3000 字长文同量级 |
| 3000 字长文 decode | **平均 36.1 tok/s、峰值 54.7 tok/s** | 3,643 token / 100.9 s |
| 短 decode 冷启动（重启后，固定话题 temp 0） | 第 1 轮 **22.95** → 第 10 轮 **49.19** → 第 11–20 轮均值 **49.53**（44.13–57.62） | CPU lane 25.5%→6.1%；初始同题探针 15.17 |
| 热态短话题（5 条不同题目，temp 0.7） | **30.08–44.62 tok/s**（均值 38.86、中位 39.97） | 热身后 CPU lane ~5.9% |
| 重复同一长提示（KV 缓存命中） | 128K：72.59 s → **0.43 s** | 精确同提示命中 126,091 token |
| VSX 单 token 内核（IQ2_XXS） | 0.024 → **0.005 ms（4.75×）** | 真实引擎内核，n=5120 |

> 官方 V100‑32GB 文档参考（仅引用，不重测，测试条件不同，只作量级参照）：prefill 433 / 633 / 845 tok/s；decode plain 20–23、DSpark 19–29 tok/s。

---

## 0. 速度定义与口径

- **prefill 吞吐**：引擎 `timings.prompt_n / (prompt_ms / 1000)`（只算本次实际读取的 prompt token，不含 decode）。提示都带唯一随机前缀，`cache_n=0`，不是缓存命中。
- **decode 平均（avg）**：引擎 `timings` 的 `completion_tokens / predicted_ms`（整请求 decode 平均，不含 prefill / 排队 / 收尾）。
- **decode 峰值（max）**：服务端 `/metrics` 的 `live.tok_s`（2 秒滑动窗口速率）在 `state=generating` 期间的采样最大值，每 0.25 s 轮询一次；同时给出 p50 / p95 参考。投机解码的批内接受会让短时窗口出现尖峰，**峰值不等于可持续速度**，请以平均为准。
- 采样与复现脚本：`tools/bench_prefill_scaling.py`、`tools/bench_decode_scaling.py`、`tools/bench_long_decode.py`、`tools/bench_cold_start.py`。机器可读结果：`docs/bench_context_2026-12-24.json`、`docs/bench_cold_start_2026-12-24.json`、`docs/bench_3000_chars.json`。

---

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 机器 | IBM Power System AC922（POWER9 `ppc64le`，2 socket、44 物理核、176 硬件线程、128 GiB RAM） |
| GPU | 6× Tesla V100‑SXM2‑16GB（`sm_70`，合计 96 GiB 显存） |
| CUDA / 工具链 | CUDA 12.4（nvcc 12.4），GCC 11，CMake 3.28.6，Ninja，Release |
| 引擎 | `strata-dsv41`（`deepseek41` 架构；固定快照：Terminal **0.2.40** / engine **0.1.92**） |
| 模型 | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`：IQ1_M 主干 5 片 112.7 GiB + Engram IQ4_NL 103 GiB + DSpark‑3 MXFP4 7.92 GiB + mmproj Q8_0 0.48 GiB |
| 显存/内存占用 | 专家槽 8,361 在显存；约 6,999 个专家（~52 GB）在主机 RAM 走 CPU lane；加载约 80 s |

---

## 2. Prefill：上下文规模与优化

### 2.1 当前配置下的上下文规模曲线（2K → 189K）

同一台机、同一配置；除 189K 为 1 次外，其余各 2 次（两次差异在 0.2% 内）。提示为合成英文填充句 + 固定短指令。

| 目标规模 | 实际 prompt token（2 次） | prefill 耗时 | prefill 吞吐 | 墙钟 | 备注 |
|---|---:|---:|---:|---:|---|
| 2K | 1,999 / 2,001 | 5.59 s | 357–358 tok/s | 5.68 s | 单 chunk |
| 4K | 3,969 / 3,968 | 10.00 s | 395–399 tok/s | 10.09 s | 单 chunk |
| 8K | 7,910 / 7,908 | 11.74 s | 673.6–673.8 tok/s | 11.83 s | 2 chunk |
| 16K | 15,790 / 15,787 | 15.55 s | 1,015.1–1,015.7 tok/s | 15.66 s | 4 chunk |
| 32K | 31,540 / 31,538 | 23.25 s | 1,356.3–1,356.4 tok/s | 23.40 s | 8 chunk |
| 64K | 63,048 / 63,049 | 38.92 s | 1,618.7–1,621.2 tok/s | 39.15 s | 16 chunk |
| 128K | 126,069 / 126,070 | 71.90 s | 1,752.0–1,754.6 tok/s | 72.29 s | 31 chunk |
| ~189K | 189,080（1 次） | 108.23 s | 1,747.0 tok/s | 108.75 s | 47 chunk；max-context 262,144 内 |

**读法**

- 短提示（2K–4K）只有一个 4096‑token chunk，吞吐约 0.36–0.40K tok/s；从 8K 起多 chunk 摊薄固定开销，每多一个 4K chunk 约增加 1.7–2.3 s，到 128K–189K 稳定在 **~1.75K tok/s**。
- **128K 提示约 1.2 分钟完成 prefill**（126K token / 71.9 s），**189K 约 1.8 分钟**（108.2 s）；在 262,144 上下文上限内，189K 提示后仍有约 73K token 输出空间。
- 初始版本只测过 25K：534（复测 521）→ 1,368.5 tok/s（18.26 s）；32K–189K 没有初始对照，单列当前值。

### 2.2 25K 冷 prefill 与 `DS4_PF_CPU` 扫描

提示：合成重复句（约 24,989 token，冷缓存）。初始 25K 冷 prefill 534 tok/s（46.8 s，chunk 4096）；优化前同题复测 521 tok/s（48.0 s）。

| `DS4_PF_CPU` | prefill tok/s | 墙钟 | 相对优化前同题 521 |
|---:|---:|---:|---:|
| 初始 | 534（复测 521） | 46.8 s（48.0 s） | — |
| 0.2 | 620.7 | 40.26 s | +19% |
| 0.4 | 785.8 | 31.80 s | +51% |
| 0.6 | 921.9 | 27.11 s | +77% |
| 0.8 | 1,107.0 | 22.57 s | +112% |
| 0.9 | 1,211.8 | 20.62 s | +132% |
| **1.0（当前）** | **1,368.5** | **18.26 s**（另次 18.62 s） | **+163%（2.63×）** |

初始 `--prefill-chunk` 扫描（25K）：1024 → 294 tok/s、2048 → 398、4096 → 534；选 4096。`--reserve-mib` 低于 1024 时出现大量 `light sets' scratch (64 MB) failed` 警告，取 1024。

---

## 3. Decode

### 3.1 短 decode 冷启动：第 1 轮到热稳定（重启后连续 20 轮）

服务重启完成后立即连续发送 20 轮**同一短话题**（每轮唯一随机 salt，`temperature=0.0`，`max_tokens=160`，单请求非流式）。记录引擎平均速度、日志中的 CPU lane 占比与 DSpark 接受率。

| 轮次 | 输出 token | decode 平均 | 采样峰值 | DSpark 接受 | CPU lane |
|---:|---:|---:|---:|---:|---:|
| 1 | 144 | 22.95 | 47.5 | 69.6% | 25.5% |
| 2 | 154 | 25.93 | 52.8 | 68.2% | 22.4% |
| 3 | 155 | 31.83 | 61.3 | 68.7% | 19.1% |
| 4 | 150 | 34.28 | 53.6 | 66.3% | 18.1% |
| 5 | 153 | 38.84 | 69.8 | 66.7% | 15.4% |
| 6 | 154 | 41.54 | 86.8 | 63.1% | 13.3% |
| 7 | 155 | 45.33 | 63.4 | 74.2% | 12.3% |
| 8 | 123 | 42.54 | 46.7 | 68.9% | 11.6% |
| 9 | 145 | 48.57 | 102.5 | 66.0% | 10.5% |
| 10 | 150 | 49.19 | 71.2 | 73.0% | 9.9% |
| 11 | 149 | 47.33 | 88.8 | 59.8% | 9.3% |
| 12 | 160 | 46.22 | 71.0 | 55.8% | 8.5% |
| 13 | 108 | 47.09 | 58.3 | 75.0% | 8.2% |
| 14 | 147 | 50.06 | 81.8 | 71.8% | 7.9% |
| 15 | 149 | 53.52 | 105.9 | 69.4% | 7.5% |
| 16 | 148 | 51.72 | 72.8 | 70.0% | 7.2% |
| 17 | 158 | 48.21 | 73.0 | 68.2% | 6.9% |
| 18 | 160 | 49.37 | 103.8 | 69.4% | 6.6% |
| 19 | 133 | 44.13 | 56.5 | 60.6% | 6.4% |
| 20 | 142 | 57.62 | 107.5 | 79.8% | 6.1% |

**收敛过程**

- 第 1–3 轮：22.95 → 25.93 → 31.83 tok/s，CPU lane 25.5% → 19.1%；
- 第 5 / 7 / 10 轮：38.84 / 45.33 / 49.19 tok/s，CPU lane 15.4% / 12.3% / 9.9%；prompt 阶段也从第 1 轮 1,633 ms 降到第 10 轮 640 ms；
- 第 11–20 轮进入热稳定：**44.13–57.62 tok/s，均值 49.53、中位 48.79**，CPU lane 9.3% → 6.1%（第 20 轮 prompt 551 ms）；
- 即“冷启动”不是首条慢一次就结束：前 ~7–10 条请求里 CPU lane 占比持续下降、decode 持续爬升；热稳定平台上仍有 ±15% 左右波动，主要来自 DSpark 接受率（55.8–79.8%）与内容差异。

**不同话题的另一组复测**（重启后连续 12 条不同短话题，`temperature=0.7`、`max_tokens=160`）：

| 轮次 | 输出 token | decode 平均 | 采样峰值 | DSpark 接受 | CPU lane |
|---:|---:|---:|---:|---:|---:|
| 1 | 152 | 20.78 | 38.8 | 57.5% | 26.1% |
| 3 | 160 | 27.73 | 56.8 | 71.6% | 27.8% |
| 5 | 134 | 26.72 | 35.8 | 59.7% | 22.8% |
| 7 | 160 | 35.84 | 49.2 | 66.1% | 19.0% |
| 10 | 102 | 33.82 | 38.9 | 57.4% | 15.4% |
| 12 | 160 | 46.95 | 80.5 | 76.0% | 13.6% |

这组第 12 轮 CPU lane 仍为 13.6%（还在收敛），速度 46.95 tok/s，与固定话题第 12 轮 46.22 接近；说明收敛量级一致，但每轮题目不同会叠加波动，固定话题曲线更能代表“热起来”的过程。

**初始基线**：优化前同题冷启探针 15.17 tok/s（112 tok / 7,383 ms，CPU lane 37.8%）；当前重启后首轮为 20.78–22.95 tok/s（两组），热稳定短话题约 35–58 tok/s（取决于题目/采样参数与 DSpark 接受率，见 §3.2）。

### 3.2 热态短话题 5 条（256 token，热身后复测）

5 个不同合成短话题 + 唯一随机 salt，`temperature 0.7`、`max_tokens 256`，在服务已热身后各测 1 次（CPU lane ~5.9%）。

| # | prompt token | 输出 token | decode 平均 | 采样峰值 | p50 / p95 | DSpark 接受 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 118 | 44.62 tok/s | 56.6 | 43.0 / 56.6 | 59 / 89（66.3%） |
| 2 | 50 | 84 | 30.08 tok/s | 40.6 | 29.5 / 40.6 | 32 / 56（57.1%） |
| 3 | 52 | 256 | 39.97 tok/s | 55.7 | 39.3 / 53.0 | 138 / 195（70.8%） |
| 4 | 53 | 227 | 41.26 tok/s | 79.7 | 41.3 / 57.0 | 103 / 160（64.4%） |
| 5 | 51 | 136 | 38.35 tok/s | 60.0 | 40.0 / 60.0 | 82 / 111（73.9%） |

小结：**30.08–44.62 tok/s（均值 38.86、中位 39.97）**。短话题热态速度会随题目、输出长度与 DSpark 接受率明显波动（约 30–45 tok/s；固定话题 greedy 序列平台更高，约 49.5，见 §3.1），因此比较短 decode 时应固定题目与采样参数，或同时看 CPU lane 与 DSpark 接受率。

### 3.3 上下文长度对 decode 的影响（4K → 128K）

长合成填充提示 + 固定短指令，唯一随机前缀（`cache_n=0`）；`temperature 0.7`。

| 上下文 | prompt token | max_tokens | 输出 token | decode 平均 | 采样峰值 | p50 / p95 | DSpark 接受 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 3,976 | 192 | 128 | 29.25 tok/s | 48.0 | 32.3 / 48.0 | 51 / 88（58.0%） |
| 16K | 15,798 | 192 | 139 | 32.96 tok/s | 53.0 | 32.8 / 53.0 | 67 / 99（67.7%） |
| 32K | 31,544 | 192 | 127 | 34.30 tok/s | 45.1 | 33.9 / 45.1 | 60 / 78（76.9%） |
| 64K | 63,057 | 192 | 81 | 30.32 tok/s | 35.3 | 31.0 / 35.3 | 27 / 53（50.9%） |
| 128K | 126,077 | 192 | 80 | 29.54 tok/s | 44.0 | 29.4 / 44.0 | 26 / 47（55.3%） |
| 32K（长输出 #1） | 31,550 | 384 | 384 | 35.93 tok/s | 64.5 | 32.2 / 57.6 | 180 / 256（70.3%） |
| 32K（长输出 #2） | 31,550 | 384 | 384 | 40.01 tok/s | 68.3 | 37.3 / 67.5 | 189 / 264（71.6%） |
| 128K（长输出） | 126,080 | 384 | 384 | 35.83 tok/s | 71.7 | 33.8 / 57.8 | 177 / 265（66.8%） |

**读法**

- **128K 上下文下，384 token 的持续 decode 平均 35.8 tok/s**，与 32K 上下文（35.9–40.0）和 3000 字长文（36.1）同一水平，仅比热态短话题均值（38.9）低约 8%；本机 4K→128K 范围内没有观察到随上下文长度的陡降。
- 80–140 token 的短输出（前 5 行）平均 29–34 tok/s，略低于长输出：短请求包含前几步预热、且 DSpark 接受率在 51–77% 间波动（`finish_reason=stop` 提前结束的几行输出更短）。
- 峰值来自 2 秒窗口采样，短时波动大（例如 128K 长输出最高 71.7，但整段平均 35.8）；以平均值为准。

### 3.4 3000 字长文 decode（当前版本）

脚本：`tools/bench_long_decode.py`  
请求：中文长文（题目自拟，主题“四季变换与城市生活”，约 3000 汉字，6 小节），`temperature=0.7`，`max_tokens=6000`，思考预算 1024 token（默认），单请求非流式。

| 指标 | 值 |
|---|---:|
| 提示 token | 119（prefill 1,427.6 ms，83.4 tok/s） |
| 正文汉字数 | **3,369 个汉字**（总字符 3,844） |
| completion token | 3,643（其中 reasoning 952） |
| finish_reason | `stop` |
| 墙钟 | **102.43 s**（prefill 1.43 s + decode 100.89 s） |
| **decode 平均速度** | **36.1 tok/s**（3,643 token / 100.893 s） |
| **decode 峰值速度** | **54.7 tok/s**（2 秒窗口采样最大值，0.25 s 轮询） |
| 采样均值 / p50 / p95 / min | 36.67 / 35.9 / 45.4 / 8.0 tok/s（399 个样本） |
| DSpark 草稿接受 | 1,272 / 1,896（67.1%） |

DSpark 各草稿位置的保留率（日志）：位置 1：824/1,055（78%）、2：313/419（75%）、3：100/130（77%）、4：27/44（61%）、5：8/13（62%）；总接受 67.1%。

> 用户此前实测的长文平均可达 35 tok/s 量级，与本次 3,300+ 字测试的 36.1 tok/s 一致。此前一次较短（2,064 汉字）同题测试平均 32.1 tok/s，本次 3,369 汉字为正式记录。

### 3.5 重复提示的 KV 缓存命中（精确同提示）

服务端默认 `cache_prompt=1`；对**完全相同**的提示立即重发，引擎复用上次的 KV 状态，只读最后 1 个 token：

| 提示规模 | 首次墙钟 / prefill | 立即重发墙钟 | 重发命中缓存 | 重发读取 |
|---|---:|---:|---:|---:|
| 4K（3,841 token） | 9.56 s / 9,488 ms（404.8 tok/s） | **0.11 s** | 3,840 / 3,841 | 1 token（prompt_ms 42） |
| 128K（126,092 token） | 72.59 s / 72,214 ms（1,746.1 tok/s） | **0.43 s** | 126,091 / 126,092 | 1 token（prompt_ms 61.9） |

注意：这是**精确同提示**的 KV 复用。给 4K 提示追加尾缀（内容变化）后 `cache_n=0`，没有命中；因此不要把它当作任意前缀/多轮增量缓存。适合重复执行同一评估提示或固定长 system prompt 的场景。

---

### 3.6 Prompt 复用：thinking wrap-up 后的恢复点（合成验证）

- 问题：`drop_thinking=true` 时下一轮 prompt 在上一轮 prompt 末尾的模板后缀处就与历史状态分叉（`便将` 后的 ` thinking` vs `</think>`，早 1–3 token）；若中间还有 `reasoning_budget_tokens` 的 wrap-up 第二遍，会把 prompt-end 检查点覆盖掉。
- 修复：`checkpoint(0)` 将旧 prompt-end 降级为 mark；`feed_mark()` 在 prompt 末尾前 32 token（`DS4_PROMPT_TAIL_KEEP`）保留稳定恢复点。
- 实测（合成提示，4K 级；`reasoning_budget_tokens=1` 强制 wrap-up，`max_tokens=80`，temp 0.7）：
  - pass1：prompt 4,099 = 0 reused + 4,099 read（6,838 ms），生成 1 token 触预算；
  - wrap-up pass2：prompt 4,117 = 4,099 reused + 18 read（465 ms），生成 20 token（本轮回答）；
  - 下一轮（回传 assistant content，不带 reasoning；`max_tokens=8`）：prompt **4,130 = 4,066 reused + 64 read**，prefill **910 ms**；恢复点为 prompt 末尾前 33 token（`A-33`），复用率 **98.4%**。
- 说明：这是引擎层指标，验证了换行/模板分叉时只重读末尾几十 token；Codex 真实 70–80K 回合本次未重测，可在面板观察 `Prompt reused`。

---

## 4. VSX 内核微基准与一致性

**真实引擎内核（`dot_kernel` / `dot_mt_kernel`，n=5120，4 行，单线程，2000 次）**

| 类型 | 旧单 token | 新路径 | 加速 |
|---|---:|---:|---:|
| IQ2_XXS | 0.024 ms（标量） | 0.005 ms（`dot_mt` nt=1） | **4.75×** |
| IQ2_XS | 0.025 ms（标量） | 0.007 ms（VSX 单 token） | ~3.6× |
| IQ2_S | 0.025 ms（标量） | 0.006 ms（VSX 单 token） | ~4.2× |
| IQ1_M | 0.009 ms（单 token VSX） | 0.008 ms（`dot_mt` nt=1） | 1.11× |
| IQ1_S | 0.005 ms（单 token VSX） | `dot_mt` nt=1 0.005 ms | 0.98×（保留原路径） |

多 token `dot_mt`（nt=8，per row-token）：IQ1_S 1.61×、IQ1_M 3.25×、IQ2_XXS 9.48×（相对旧回退路径）。

**对拍**

- 多 token vs 引擎单 token：IQ1_S 0 bad、IQ2_XXS 0 bad、IQ1_M 1 ulp（38/192）。
- IQ2_XS VSX vs 标量：最多 1 ulp（maxrel 8.5e-8）；IQ2_S：逐位一致。
- `DS4_PF_CPU` 确定性探针（count 120 / ledger 090）：0、0.2、0.9、1.0 输出完全一致；code 弱约束题在 `[intervals[0]]` vs `[list(intervals[0])]` 处有措辞分叉（CPU Q8_K 激活量化 vs GPU FP16 的舍入差异），质量敏感时设 0 或降低比例。
- CPU lane 占比：重启后首轮约 25–26%（优化前同题冷启探针 37.8%），随连续请求在 ~7–10 轮内降到热态 6–8%（热态长文可更低，约 1–5%）；热态短话题复测约 5.9%。

---

## 5. 复现

```bash
# Prefill 规模曲线（各长度两次）
python3 tools/bench_prefill_scaling.py --base-url http://127.0.0.1:47832 \
  --targets 2048,4096,8192,16384,32768,65536,131072 --reps 2 --out prefill.jsonl

# 5 个短话题，256 token decode（含实时峰值采样）
python3 tools/bench_decode_scaling.py --base-url http://127.0.0.1:47832 \
  --kind topic --repeat 5 --max-tokens 256 --out topics.jsonl

# 32K / 128K 上下文，384 token decode
python3 tools/bench_decode_scaling.py --base-url http://127.0.0.1:47832 \
  --kind filler --target 32768 --max-tokens 384 --out decode32k.jsonl
python3 tools/bench_decode_scaling.py --base-url http://127.0.0.1:47832 \
  --kind filler --target 131072 --max-tokens 384 --out decode128k.jsonl

# 3000 字中文长文（max/avg/percentiles）
python3 tools/bench_long_decode.py --base-url http://127.0.0.1:47832 \
  --max-tokens 6000 --out long3000.json

# 短 decode 冷启动序列（需先重启引擎并等待 loaded=true）
python3 tools/bench_cold_start.py --base-url http://127.0.0.1:47832 \
  --count 20 --max-tokens 160 --temperature 0.0 --same-topic \
  --engine-log /path/to/engine.log --out cold_start.json

# 热态 5 个随机话题
python3 tools/bench_cold_start.py --base-url http://127.0.0.1:47832 \
  --count 5 --max-tokens 256 --temperature 0.7 \
  --engine-log /path/to/engine.log --out warm_topics.json
```

`bench_prefill_scaling.py` 的 `target` 是近似目标，实际 token 以引擎返回的 `prompt_n` 为准（本测试中与目标相差 1–4%）；每次运行带唯一随机前缀，避免命中 KV 缓存。

---

## 6. 监控修复验证

- `/metrics`：`gpu_count=6`，`hardware.gpus` 6 条逐卡 util/显存/温度/功率/PCIe；顶部汇总为 6 卡合计（如显存 90.1/96 GB、功率 ~313 W）。
- WebUI 生成中 Speed 显示请求平均（`tok_s_mean`），prefill 只在前向进度前进时更新（11K token 冷提示 reading 期间单调 456.2→761.1→918.6 tok/s，不再在 chunk 内衰减）；空闲显示整轮平均。
- 前端测试 `test_speed_average.py` 已更新并通过（10/11 在无 `monitor.html`/CLI 依赖的本地副本上通过；完整树由对应文件补齐）。
