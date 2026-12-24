# 实现说明（Strata-AC922-DeepSeek）

所有改动都在 `Niko1221/Strata` 的工作树上完成（`engine/src/quant`、`engine/src/dsv41`、`terminal/serve`），并随本机实测验证。下面按文件说明改了什么、为什么、开关和回退方式。

---

## 1. POWER9 NUMA 线程修复（`engine/src/dsv41/ds4_model.cu`）

**问题**：`node_threads()` 假设 CPU NUMA node 连续；IBM AC922 的两个 socket 在 node 0 和 8，中间 1–7 是空的。原逻辑遇到空 node 直接 `break`，CPU lane 只看到 22 个线程。

**改法**：空 `cl.empty()` 时 `continue`。CPU lane 线程数 22 → 44（每物理核 1 线程；`DS4_CPU_SMT` 仍只在 Windows 生效）。

---

## 2. POWER9 VSX 量化内核（`engine/src/quant/` + `dsv41/CMakeLists.txt`）

### 2.1 多 token `dot_mt`

在 `dot_generic.cpp` 的 `__POWER9_VECTOR__` 段新增 `ppc_mt` 命名空间：

- `iq1_s_row_mt_T<T>` / `iq1_m_row_mt_T<T>` / `iq2_xxs_row_mt_T<T>`（T = 1..8）
- `dot_iq1_s_q8_K_mt_p9` / `dot_iq1_m_q8_K_mt_p9` / `dot_iq2_xxs_q8_K_mt_p9`
- 通过 `ppc_dot_mt_table()` 暴露；`dispatch.cpp` 的 `dot_mt_kernel()` 在 `__POWER9_VECTOR__` 下查该表；`registry.hpp` 声明。

同一行权重在 1–8 个 token 之间共享解量化与加载；微基准（真实引擎内核、n=5120、4 行、单线程）：IQ1_S 1.61×（nt=8）、IQ1_M 3.25×、IQ2_XXS 9.48×（nt=8；nt=1 相对标量 4.75×）。

### 2.2 单 token VSX（IQ2_S / IQ2_XS）

`dot_iq2_xs_q8_K_generic` 与 `dot_iq2_s_q8_K_generic` 增加 `#if defined(__POWER9_VECTOR__)` 分支，与 IQ2_XXS 同思路（grid 向量加载、sign 位掩码转负、`vec_mule/vec_mulo` + `vec_msum` 按 ls1/ls2 加权），`#else` 保留原标量参考。IQ1_S / IQ1_M 的单 token VSX 也在该文件内（早期移植）。

### 2.3 Decode 单 token 分发（`engine/src/dsv41/ds4_gg_cpu.cpp`）

`dots()` 原先只在 `nt >= 2` 时调 `dot_mt`；decode 的 `nt == 1` 走 `c.dot`（IQ2_XXS / IQ2_S / IQ2_XS 没有 POWER9 实现，掉到标量 generic）。现在：

```cpp
#if defined(__POWER9_VECTOR__)
    static const bool ppc_mt1 = [] {
        const char* v = std::getenv("DS4_CPU_MT1");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (nt == 1 && ppc_mt1 && c.dot_mt && c.dot_mt->fn && type != (int) sq::Type::IQ1_S) {
        c.dot_mt->fn(n, w, rb, act, 1, out, r0, r1, 1.0f);
        return;
    }
#endif
```

- IQ1_S 保留原单 token VSX（微基准比 `dot_mt` nt=1 快约 2%）；
- IQ1_M（1.11×）、IQ2_XXS（4.75×）走 `dot_mt`；
- IQ2_S / IQ2_XS 走同文件 generic 里的 VSX 实现（`c.dot`），无需额外表项；
- `DS4_CPU_MT1=0` 回退旧路径。

### 2.4 构建选项（`engine/src/dsv41/CMakeLists.txt`）

`strata_quant` 早已在 ppc64le 加 `-mcpu=power9 -maltivec -mvsx`；**`strata_dsv41_host`**（包含 `ds4_gg_cpu.cpp`）补上同样选项——否则 `__POWER9_VECTOR__` 未定义，2.3 的分支会被编译掉：

```cmake
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ppc64le|powerpc64le|ppc64|powerpc64)$")
  target_compile_options(strata_dsv41_host PRIVATE -mcpu=power9 -maltivec -mvsx)
endif()
```

### 2.5 数值校验

- 多 token vs 单 token：IQ1_S 0 bad、IQ2_XXS 0 bad、IQ1_M 38/192 处 1 ulp。
- IQ2_XS VSX vs 标量参考：最多 1 ulp（maxrel 8.5e-8，2/例）；IQ2_S：逐位一致（maxrel 0）。

---

## 3. Prompt 阶段 CPU 分流：`DS4_PF_CPU`（`ds4_model.cu`）

**背景**：25K prefill 时，每个 4096-token chunk 都要把 CPU-lane 的 ~7,000 个专家（约 52 GB）经 1.6 GB/s PCIe（Gen3 x2）流给 GPU 做 FFN；profile 显示 72 s 专家时间中只有 12 s 是 GPU 实算，其余在等 PCIe 拷贝，且 GPU0 因 DSpark 占用显存槽更慢。

**改法**：

- `Layer` 增加 `std::vector<int> cpu_list`；`Chunk` 增加 `pf_xh` / `pf_yh` 缓冲；`Impl` 增加 `pfcpu_mu` / `pfcpu_st`。
- `plan_streams()` 用 `pf_hash(il, e)` 按比例 `DS4_PF_CPU`（0..1，上限 1）把 CPU-lane 专家划入 `cpu_list`，虚拟槽排在 `host_list` 之后，不再列入 streaming 计划；`n_vs` 计入 `cpu_list.size()`。
- `prompt_cpu_offload()`：GPU 专家 kernel 入队之后，把该 chunk 的行（`pf_xh`）和路由 `row_tok` 经 `pfcpu_st` 拷回，以 96 行为一批调用现有的 `cpu_experts_iq()`（内部走多 token `dot_mt`）在 CPU 上计算 `cpu_list` 的专家行，结果拷回 `pf_yh`，再按 `c.C` 分片 H2D 到 `c.y` 并调用 `moe_combine(..., c.rw, ..., c.acc)` 合并。
- 仅对 `L0.nm == 1 && !l.mtp` 生效；`DS4_PF_CPU` 未设置/0 时行为与原来一致。
- 锁串行化 CPU scratch，避免并发冲突。

**开关/回退**：清空环境变量（或设 `DS4_PF_CPU=0`）并重启即回原路径。`0.2–0.9` 可按比例降载。

**代价**：CPU 路径用 Q8_K 激活（CPU 量化），与 GPU 路径的 FP16 激活在舍入上不同。确定性探针（计数 120、ledger 090）在 0 / 0.2 / 0.9 / 1.0 下输出完全一致；弱约束或代码类提示可能出现措辞分叉。要严格保持 GPU 路径输出可设 `DS4_PF_CPU=0` 或调低比例（0.2 已 +19%）。

---

## 4. WebUI / 监控修复（`terminal/serve/`）

### 4.1 速度平均值从头累计

- `web/app.js` 的 `renderMonitor()`：
  - 生成中 Speed 卡主数字改用 `live.tok_s_mean`（从本次请求首个 token 起累计），无该字段才回退 `tok_s`；标签 `Decode · request average`；空闲仍用 `totals` 的整轮平均（`Decode · run average`）。
  - Prefill 在 reading/generating 时显示引擎从本次读取起点累计的均值，标签 `Prefill · request average`；空闲为 `Prefill · run average`。
  - 顶部状态 pill 与 `state-detail` 同步使用均值；背景 sparkline 仍画瞬时 `tok_s` / `prefill_tok_s_mean`。
- `server.py` 两处 PP 解析（`_control` 与 `generate`）：新增局部 `pp_done`、`saw_token`；只有“尚未出现首个 token 且 `done` 前进（或首次到 `total`）”时才更新 `prefill_tok_s_mean`。同一 chunk 运行时引擎重复发的 PP 行（done 不变、ms 增大）不再把均值往下拖，生成阶段也不会被后续 PP 行覆盖。
- `test_speed_average.py` 同步改断言（`Decode · request average` / `Prefill · request average`，并增加 `tok_s_mean` 优先用例）。

### 4.2 显示全部 6 张卡

- dsv41 引擎的配置用 `--gpus 0,1,2,3,4,5` 参数而非 `"gpu"` 字段，服务端 `gpu_list(cfg)` 返回空，Telemetry 只采 GPU0。
- `serve/dsv41_kind.py` 新增 `monitor_gpus(cfg)`：从合并后的 args 解析 `--gpus` / `--gpus=`，返回 nvidia-smi 编号列表。
- `serve/server.py` monitor 初始化：`monitor_cards = gpu_list(cfg)`，为空且 `is_dsv41(cfg)` 时用 `dsv41_kind.monitor_gpus(cfg)`，据此设置 `svc.gpu_index` / `svc.gpu_indices`。未改 `gpu_list()` 本体，避免影响引擎启动时的 `CUDA_VISIBLE_DEVICES`/layer-split 逻辑。

---

## 5. 运行配置（为什么是这些值）

```json
"--gpus", "0,1,2,3,4,5",
"--max-context", "262144",      // 256K
"--prefill-chunk", "4096",      // 初始 1024/2048/4096 = 294/398/534 tok/s；8192 在本机收益不明显
"--threads", "on",              // 开启 CPU 线程池（实测比 off 快）
"--vision", "on", "--vision-mode", "gpu", "--vision-resident",  // 视觉塔放 CUDA0（FP16 TC，319 MiB 常驻）
"--reserve-mib", "1024"         // 低于 1024 长时间 prefill 会大量报 light sets' scratch OOM
env: { "DS4_PF_CPU": "1.0" }
```

- DSpark‑3 MXFP4 drafter 保持开启（`--dspark-gguf ...`），用于投机解码；`reasoning_budget_tokens=1024`。
- 16 GB 卡上引擎默认 `experts_per_word=5`（权重重新归一化的快速模式）；config 未加 `--experts`，所以全部数字为 top‑5。需要完整 top‑6 可加 `--experts 6`（未测速）。
- 1214 没有独立 `mtp.*` 张量；MTP 即 DSpark（`architecture=dflash`，3 层 128 专家，target_layers [37,38,39]）。

---

## 6. Prompt 复用修复：`drop_thinking` / thinking wrap-up 后不再全量重读

- 现象：Codex 等每轮回放完整历史但省略上一轮 `reasoning_content` 的客户端，服务端 `prompt_tokens` 70–80K 时面板 `Prompt reused` 只有 ~10–13%，多轮 `reused=0`、prefill 40–50 s。
- 原因有两层：
  1. 服务端触发 `reasoning_budget_tokens=1024` 的 thinking wrap-up 后，第二轮 pass 的 `prompt_end` 会把引擎唯一可用的 prompt-end 检查点（第一遍的 prompt 末尾 A）覆盖到 wrap-up 之后的 B，上一轮 prompt 末尾 A 丢失；
  2. 该模型模板默认 `drop_thinking=true`：下一轮没有回放思考时，assistant 轮只渲染 content；上一轮 prompt 末尾的模板后缀（`便将` 后的 ` thinking` vs `</think>`）在最后几个 token 处不同，公共前缀 `c` 落在 A 之前（`A-k`，k 通常 1–3）。即使保留 A，`restorable(c)` 仍找不到 ≤ c 的检查点，只能从 0 全量重读。35 层之外还有 `ds4_model.cu` 的 `pin()` 只保 A-1，覆盖不了 k>1。
- 修改（`engine/src/dsv41/ds4_model.cu`）：
  - `Impl::checkpoint(0)`：调用时若旧 `ck[0]` 存在且位置不同，先把旧 prompt-end 检查点降级为 restore point（`mark_room()` + `std::move`，不额外拷贝），再写入新 prompt end；mark 按 LRU 最多 `marks_cap()`（默认 4）个；
  - `Impl::feed_mark()`（slot=1、带 logits 的 prompt 末尾调用）：在 prompt 末尾前 `tail_keep`（默认 **32**，`DS4_PROMPT_TAIL_KEEP` 可调，0 关闭）处额外保留一个 restore point；走 `feed_marks` 的 chunk/windows 路径，和最终 token 的 checkpoint 同一次读取，不改变计算值；
- 效果：下一轮即使在 prompt 末尾模板后缀处分叉，也会回退到最近恢复点（wrap-up 的下一轮实际落在 A-33），只重读末尾几十个 token + 新增轮次，而不是整个 70–80K 上下文。
- 验证（合成，非私有语料）：重启后发送 4,099 token 长提示 + `reasoning_budget_tokens=1` 强制 wrap-up：pass1 4,099 token（生成 1 token 触预算）；pass2 `4,117 = 4,099 reused + 18 read`（生成本轮回答）；下一轮（回传 assistant content、不带 reasoning）`4,130 = 4,066 reused + 64 read`，prefill **910 ms**（首轮全量 6,838 ms），复用率 98.4%。Codex 真实 70–80K 回合本轮未重跑，需在面板观察 `Prompt reused` 上升；若需回退可设 `DS4_PROMPT_TAIL_KEEP=0` 并在 `checkpoint()` 去掉降级逻辑（或使用旧 `ds4_model.cu.bak-pre-keepckpt`）。

---

## 7. 已尝试并回退的改动（不属于本发布）

| 尝试 | 结果 | 结论 |
|---|---|---|
| TP3 × PP2 / TP3+allreduce 拓扑 | 混合组 `1,3,1,1` prefill 451 vs TP2 945；TP3+AR_P2P 164 tok/s（多卡 all-reduce/同步开销 + DSpark 落 CPU）；纯 TP3 装不下 MTP | 回退，保持 6 卡层切分 |
| `DS4_HAND_P2P=1` NVLink chunk 交接 | 25K prefill 535 vs 534（持平）；每接收端 360 MB 缓冲挤掉 202 个 GPU 专家，流式字节增加抵消收益 | 回退 |
| `DS4_DSPARK_VRAM=0` | prefill +18%，decode −10–15% | 回退（保持 DSpark 在显存） |
| `DS4_DSPARK_HOT_EXP=32/64` | prefill 633/593 tok/s，但 decode 质量/速度无优势 | 未采用 |
| `DS4_PF_CPU` 中间档 | 0.2→620.7 / 0.4→785.8 / 0.6→921.9 / 0.8→1107.0 / 0.9→1211.8 tok/s | 提供可调；当前用 1.0 |
| MMQ prefill 预备内核接入 | 编译/链接成功，运行到 layer10 后 illegal memory access，未定位 | 回退，未包含 |
| POWER9 SMT4（176 线程） | 仍由 `DS4_CPU_SMT` 控制且仅 Windows 编译；44 线程按行块并行已满，VSX 为算力型；未做正式 A/B | 未启用 |
