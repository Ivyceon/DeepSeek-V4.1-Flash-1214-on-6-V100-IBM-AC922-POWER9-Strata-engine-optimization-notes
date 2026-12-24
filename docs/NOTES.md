# 部署与注意事项

## 硬件/预算

- 6× V100‑SXM2‑16GB 共 96 GiB 显存，但 1214 专家权重约 107.9 GiB，加上主干/Engram/DSpark/视觉，**全专家入卡不可能**。
- 当前显存分布（示例）：专家槽约 8,361 个在显存；其余约 6,999 个专家（~52 GB）在主机 RAM，由 CPU lane 计算；DSpark（7.2 GB）占 GPU0 部分显存，导致 GPU0 可用专家槽少于其他卡；GPU 满载功率约 300–360 W。
- 主机 128 GiB RAM 足够放下 52 GB CPU‑lane 专家 + 引擎工作内存。

## 关键配置

- `--max-context 262144`（256K）、`--prefill-chunk 4096`、`--reserve-mib 1024`、`--threads on`、`--vision on --vision-mode gpu --vision-resident`、`--gpus 0,1,2,3,4,5`。
- `DS4_PF_CPU=1.0`（Prompt CPU 分流，默认不设则关闭）。
- 顶部 `reasoning_budget_tokens=1024`；DSpark 开着（自动发现 `dspark-*.gguf` 或 `--dspark-gguf`）。
- 16 GB 卡上 `experts_per_word` 默认 5（top‑5）；加 `--experts 6` 可用完整 top‑6（本仓库未测）。
- **视觉编码必须用 GPU（`--vision-mode gpu --vision-resident`）**：POWER9 CPU 上 `--vision-mode cpu` 用朴素 BF16 循环逐层跑视觉塔，1428×882 截图会占满 16 线程数分钟，看起来像 prefill 卡死（无 PP 进度、GPU 0%）。GPU 模式视觉塔仅占 CUDA0 319 MiB（FP16 TC），同一张图编码 1.04 s；代价是 CUDA0 专家槽 922 → 871（51 个转到 CPU lane），其余 5 卡不变。
- **Prompt 复用 / thinking wrap-up**：默认 `reasoning_budget_tokens=1024` 触发的 wrap-up 第二遍与模板 `drop_thinking` 会让下一轮公共前缀比上一轮 prompt 末尾早几个 token；引擎保留旧 prompt-end mark + prompt 末尾前 32 token 的稳定恢复点（`DS4_PROMPT_TAIL_KEEP=0` 关闭）。合成 4K 验证：wrap-up 后下一轮 `reused 4,066 / 4,130`（读 64 token），prefill 0.91 s（全量 6.84 s）。面板 `Prompt reused` 应从 10–13% 明显升高；未在 70–80K 真实 Codex 上下文重测。
- `--reserve-mib` 不要调小：128/512 时长 prefill 会刷 `ds4 iq: the light sets' scratch (64 MB) failed`；1024 稳定。
- `--prefill-chunk`：越大 prefill 越快，但占用每个 stage 的激活/scratch 显存；本机 1024/2048/4096 初始测量 294/398/534 tok/s，选 4096。

## 质量口径

- `DS4_PF_CPU=0`：完全走原始 GPU 路径，输出与原版一致（速度 534 tok/s 25K）。
- `DS4_PF_CPU=1.0`：prompt 中 CPU 侧用 Q8_K 激活（CPU 量化）算 CPU‑lane 专家，GPU 侧用 FP16 激活；与 GPU 路径存在 1 ulp 级舍入差。计数/账本类确定性探针完全一致；弱约束或代码题可能个别措辞不同。介意时设 0 或 0.2–0.8（0.2 仍有 +19%）。
- 数值一致性：VSX kernel 对拍结果见 `BENCHMARKS.md` §4；IQ1_M/IQ2_XS 存在少量 1 ulp 差异（浮点累加顺序）。

## WebUI 监控

- `terminal/serve/dsv41_kind.py::monitor_gpus()` 从 `--gpus` 取卡列表，不再只显示 GPU0；若启动参数不是 `--gpus 0,1,2,...` 形式则回退单卡。
- Speed 卡：生成中显示请求从头累计平均（`Decode · request average`），空闲显示服务启动以来整轮平均（`Decode · run average`）；prefill 类似。历史 sparkline 仍是 1 s 采样的瞬时曲线（服务端保留 60 个点）。
- 服务端 PP 解析只在进度前进/首个 token 前更新 prefill 均值，避免 ds4 在同一 chunk 重复发 PP 时均值衰减。

## 加载与运维

- 首次加载/启动约 80 s（模型 224 GiB、权重映射与 CPU 专家复制约 15 s，CUDA 初始化 ~1 min）。
- 单引擎同一时间只服务一个请求（无并发批处理）；不要设置 `--parallel`（dsv41 忽略/不支持），`--tp` 在本模型不采用。
- 进程重启前先确认无活跃请求；单实例占满 6 卡显存与 ~70 GB RAM。
- 模型权重不放仓库；许可遵循 `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` / DeepSeek 上游条款。
- 文档/代码中不包含任何私有测试语料、内网地址、主机凭据或 SSH 信息；基准提示均为合成文本。

## 基准口径补充（2026-12-24 上下文测试）

- **短提示 prefill 较慢**：2K–4K 仅 1 个 chunk，约 357–399 tok/s；8K 起多 chunk 摊薄固定开销（每多一个 4K chunk 约 +1.7–2.3 s），32K 1,356 tok/s、128K 1,753 tok/s、~189K 1,747 tok/s。短提示墙钟不是线性缩短（4K 约 10 s，8K 约 11.7 s）。
- **decode 平均与峰值**：平均取引擎 timings（`predicted_n / predicted_ms`）；峰值取 `/metrics` 的 2 s 滑动窗口 `live.tok_s`（0.25 s 轮询）最大值。投机解码在个别窗口连续多接受会产生 60–77 tok/s 的短时尖峰，不可当作持续速度（例：128K 长输出平均 35.8、峰值 71.7）。
- **长上下文 decode**：4K→128K 的 384-token 持续生成约 35.8–40.0 tok/s，无明显上下文衰减；80–140 token 短输出（29–34 tok/s）略低，主要是预热与 DSpark 接受率波动。
- **KV 缓存**：服务端 `cache_prompt=1` 对“精确相同提示”立即重发可命中上次 KV 状态（4K 9.56 s→0.11 s；128K 72.59 s→0.43 s，命中 126,091/126,092 token）；改动提示内容（追加尾缀）未命中（`cache_n=0`）。不要把它描述为任意前缀或多轮增量缓存。
- **冷启动序列**：重启后固定话题连续 20 轮（唯一随机 salt、`temperature=0.0`、`max_tokens=160`）：第 1 轮 22.95 → 第 3 轮 31.83 → 第 10 轮 49.19 → 第 11–20 轮均值 **49.53 tok/s**（44.13–57.62，中位 48.79）；CPU lane 25.5% → 9.9% → 6.1%；prompt 阶段 1,633 ms → 551 ms。12 条不同话题（temp 0.7）第 1 轮 20.78 → 第 12 轮 46.95，CPU lane 26.1%→13.6%（尚未完全收敛）。冷启动不是只慢首条，而是前 ~7–10 条请求逐步热起来。
- **短 decode 热态会随题目/采样变化**：5 个不同话题（temp 0.7，256 token，热身后）30.08–44.62 tok/s（均值 38.86、中位 39.97，CPU lane ~5.9%）；固定话题 greedy 平台约 49.5；3000 字长文 36.1；比较短 decode 时应固定题目与采样参数，或同时记录 CPU lane 与 DSpark 接受率。
- 结果文件：`docs/bench_context_2026-12-24.json`、`docs/bench_cold_start_2026-12-24.json`。提示均为合成填充句/合成话题；每次运行带唯一随机前缀，避免缓存干扰。

## 已知限制

- 96 GiB 显存放不下全部专家（结构性上限），冷请求 CPU lane 占比高。
- 单流；无 SMT4（176 线程）测试；无以外部 tensor core 重写 prefill（官方引擎自带 V100 路径，本发布只做 CPU/VSX 侧优化）。
- 3000 字长文峰值来自 2 s 窗口采样，短时波动较大；平均以引擎 timings 的 token 加权值为准。
