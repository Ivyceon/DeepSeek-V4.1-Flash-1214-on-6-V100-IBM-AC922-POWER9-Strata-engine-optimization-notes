# 补丁与变更索引

本目录提供三组 unified diff（LF 换行规范化，`a/` / `b/` 路径相对于 Strata 仓库根目录），可配合 `git apply` 或 `patch -p1` 合入；同时保留按文件索引，方便上游版本漂移时手工对齐。上游 `Niko1221/Strata` 的 `dsv41` 引擎仍在快速更新，若目标文件已经变化，补丁可能需要用 `--3way` / 手工合并。

## 快照基线（Snapshot）

本次发布对应的上游源码快照版本（取自源码内的版本常量）：

| 项 | 值 | 来源 |
|---|---|---|
| Terminal / app（Strata 0.2.x） | **0.2.40** | `terminal/strata_cli/__init__.py`：`PRODUCT_VERSION = "0.2.40"` |
| Engine | **0.1.92** | `engine/CMakeLists.txt`：`project(strata VERSION 0.1.92 LANGUAGES CXX)` |
| DeepSeek 引擎 | `strata-dsv41` / `deepseek41` 架构 | `VERSION 0.1.92`（`deepseek41` 架构自 Strata v0.2.39 引入） |

本地源码目录没有 `.git`，因此没有可引用的上游 commit hash；复现时请使用同版本的 `Niko1221/Strata` 快照（v0.2.40 系列 / engine 0.1.92），并用下面的文件 SHA-256 核对。

**10 个补丁基线文件与打补丁后的 SHA-256**（均按 LF 换行归一化计算；`基线` 是补丁的 `a/` 侧，`打补丁后` 是 `b/` 侧）：

| 文件 | 基线字节 | 基线 SHA-256 | 打补丁后字节 | 打补丁后 SHA-256 |
|---|---:|---|---:|---|
| `engine/src/quant/dot_generic.cpp` | 36,519 | `400f27246dea7758e8e6c0f81b98e2c951eff4ef470baeac541dc88e37ddb6e4` | 68,394 | `f62f48b035314f169202eaeb1bd2a66a57c54669c12c5b043202821e613ce13b` |
| `engine/src/quant/dispatch.cpp` | 3,824 | `3234d234198048078896d64de06bb0243f493d392ce74e59be50a310118e16d4` | 4,216 | `89f522eff9fef0eed5b15baa02419abc84b848fe06266f8600fcb6172d05796c` |
| `engine/src/quant/registry.hpp` | 1,716 | `8b9158c437df514ba6182b5f154b0f77e5c89787471d9d449553679223cf6fff` | 1,869 | `f0110b74899e37bdada12fe26c38b4f6d8d4ec76046547be010076015f0229d1` |
| `engine/src/dsv41/ds4_model.cu` | 891,318 | `1ba2e04e86fb14b0e9a9200e8c721b0bc1eb060c827a4d619b4285702aab9baf` | 899,646 | `02ce377871f07a7d3446c746256b9d6d0228b76fdce630de30d1721fb894ef15` |
| `engine/src/dsv41/ds4_gg_cpu.cpp` | 7,357 | `1af2d49a5a868a21f933a2ecfed9287852c1adc14c5712be505a69acfd736ba9` | 8,119 | `a3c969e62ab0b08770f529d9d352c7855775fc3a62d846f70bd3dd7d3529da1e` |
| `engine/src/dsv41/CMakeLists.txt` | 19,768 | `41edf0003160777197ed801ea14a3115ea6c6d6a2b46b12bdeecca8f4e14d097` | 20,035 | `49c8c859247af96bacedc151afbde352eb035fabe8280a295f9b1ddc04b9262f` |
| `terminal/serve/server.py` | 797,314 | `a577016a34e246177ce49aa15fd130acc8278e42ac22bb1ba8146e35884846a7` | 798,783 | `025fe7adac8c0aedfb72e60a750275ed3b75fc712b183ddd9f5b0dee19cb379a` |
| `terminal/serve/dsv41_kind.py` | 5,750 | `d416db15f0da3fe21a97a6ffdd360485dd84b0db770788295860d824fe0cf4ca` | 6,911 | `2e3d2dfe17056fa61ec3db3a0f06938db4dc07013175489a4411c49c968fef3e` |
| `terminal/serve/web/app.js` | 117,256 | `8fbbd1603172bac6bd19c53e91b9b09b0a04a8cd39b2d3e757d8b9fba1f66f59` | 117,621 | `07458f077b56ec15ecc91b33ea9fe885fd5e402294f932014d5bdc725d291858` |
| `terminal/serve/test_speed_average.py` | 8,851 | `f8f5270719f85c9706048955b77af0fe168fa2f896049678d6923f2ceaca5864` | 9,398 | `4b5598e1d55b45a1919891986d8175f72a8066e6d32222e93a8978f77a8345bd` |

补丁文件自身的 SHA-256：

```text
bb88f25451e6fe54e74b0e918539b2e09ed3fa10d5be318f86cd0495e1d0ab3d  0001-quant-power9-vsx-kernels.patch
537b05b8d8edefc34e8acf14230d047701dea7848b1c91687acac801114a52d2  0002-dsv41-cpu-lane-prefill-and-decode.patch
9e16877b0e29be932a46cf2a2571e1fd65602bf2774c62a6b799bac2d31e3e49  0003-terminal-serve-speed-average-monitor.patch
```

## 补丁文件

| 补丁 | 涉及文件 | 内容 |
|---|---|---|
| `0001-quant-power9-vsx-kernels.patch`（40 KB） | `engine/src/quant/dot_generic.cpp`、`dispatch.cpp`、`registry.hpp` | POWER9 VSX 单/多 token 量化内核：单 token IQ1_S/IQ1_M（早期移植）、多 token `ppc_mt`（IQ1_S/IQ1_M/IQ2_XXS，T=1..8）、单 token IQ2_XS/IQ2_S VSX；`dot_mt_kernel()` 查 `ppc_dot_mt_table()` 与声明 |
| `0002-dsv41-cpu-lane-prefill-and-decode.patch`（15 KB） | `engine/src/dsv41/ds4_model.cu`、`ds4_gg_cpu.cpp`、`CMakeLists.txt` | `node_threads()` 空 NUMA node `continue`；`DS4_PF_CPU` Prompt CPU 分流（`cpu_list`、`pf_xh/pf_yh`、`pfcpu_mu/pfcpu_st`、`pf_hash()`、`plan_streams()` 虚拟槽重排、`prompt_cpu_offload()`）；decode `nt == 1` 对非 IQ1_S 走 `dot_mt`（`DS4_CPU_MT1=0` 回退）；`strata_dsv41_host` 加 `-mcpu=power9 -maltivec -mvsx`；Prompt 复用保留检查点（`checkpoint(0)` 把旧 prompt-end 降级为 mark、`feed_mark()` 在 prompt 末尾前 32 token 保留稳定恢复点，`DS4_PROMPT_TAIL_KEEP` 可调/关闭） |
| `0003-terminal-serve-speed-average-monitor.patch`（13 KB） | `terminal/serve/server.py`、`dsv41_kind.py`、`web/app.js`、`test_speed_average.py` | PP 解析仅在进度前进/首 token 前更新 prefill 均值；monitor 读取 `--gpus` 列表；Speed 卡显示本次请求平均并同步 pill/详情；更新前端测试断言 |

### 补丁基线说明

- `0001` 的 quant 基线是固定快照（Terminal 0.2.40 / engine 0.1.92）的 quant 文件（与上游 v0.2.40 快照的对应文件逐字节一致：`dot_generic.cpp` 36,519 字节、`dispatch.cpp` 3,824 字节、`registry.hpp` 1,716 字节，SHA-256 见上表）；它同时覆盖早期单 token IQ1_S/IQ1_M 的 VSX 移植和本轮的 `dot_mt` / IQ2 VSX 添加。
- `0002` / `0003` 的基线是本机固定快照在本次修改前的内容（`ds4_model.cu` 为全部改动前基线：NUMA 修复前，也不含 Prompt CPU 分流与 Prompt 复用检查点保留改动；`ds4_gg_cpu.cpp`/`CMakeLists.txt` 在 `nt==1`/host 编译选项前；`terminal/serve/*` 在平均速度/全卡监控修复前，字节数与 SHA-256 见上表）。其中 `CMakeLists.txt` 基线已含 `strata_quant` 的 `-mcpu=power9 -maltivec -mvsx`（约第 112 行）；若你的树里 `strata_quant` 还没有该选项，请一并补上。
- 补丁为 LF 规范化的纯内容差异；若工作树是 CRLF，可先转 LF 或用 `git apply --ignore-whitespace` / `patch -l`。
- 本地生成时已在干净基线副本上分别用 `patch -p1` 与 `git apply --check` / `git apply` 验证三份补丁可无冲突应用，并核对 10 个文件与改动后的运行树在 LF 归一化下逐字节一致；原运行树已成功编译并运行（`strata-dsv41` 构建通过），`serve/*.py` 通过 `py_compile`，前端断言 `test_speed_average.py` 已更新并通过本地可跑部分。

## 应用方法

```bash
cd /path/to/Strata
# 先检查（不写入）
git apply --check /path/to/patches/0001-quant-power9-vsx-kernels.patch \
                /path/to/patches/0002-dsv41-cpu-lane-prefill-and-decode.patch \
                /path/to/patches/0003-terminal-serve-speed-average-monitor.patch
# 合入
git apply /path/to/patches/0001-quant-power9-vsx-kernels.patch \
          /path/to/patches/0002-dsv41-cpu-lane-prefill-and-decode.patch \
          /path/to/patches/0003-terminal-serve-speed-average-monitor.patch
# 或不使用 git：
for p in /path/to/patches/000*.patch; do patch -p1 < "$p"; done
```

随后按 `scripts/build-ac922.sh` 重新构建（`CMakeLists.txt` 的 ppc 分支会自动加 `-mcpu=power9 -maltivec -mvsx`）。

## 文件级变更索引

| 文件 | 关键改动 |
|---|---|
| `engine/src/quant/dot_generic.cpp` | POWER9 VSX：单 token IQ1_S/IQ1_M；多 token `ppc_mt`（IQ1_S/IQ1_M/IQ2_XXS，T=1..8）；单 token VSX `dot_iq2_xs_q8_K_generic` / `dot_iq2_s_q8_K_generic`（`__POWER9_VECTOR__` 分支，`#else` 保留标量） |
| `engine/src/quant/dispatch.cpp` | `dot_mt_kernel()` 在 `__POWER9_VECTOR__` 下查 `ppc_dot_mt_table()` |
| `engine/src/quant/registry.hpp` | 声明 `DotMtTable ppc_dot_mt_table()` |
| `engine/src/dsv41/ds4_model.cu` | `node_threads()` 空 node `continue`（AC922 NUMA 0/8）；`DS4_PF_CPU` prompt CPU 分流：`cpu_list`、`pf_xh/pf_yh`、`pfcpu_mu/pfcpu_st`、`pf_hash()`、`plan_streams()` 虚拟槽重排、`prompt_cpu_offload()`（96 行一批调用 `cpu_experts_iq`，H2D 结果并 `moe_combine`）；`checkpoint(0)` 将旧 prompt-end 检查点降级为 mark，`feed_mark()` 末尾前 32 token 额外保留恢复点（`DS4_PROMPT_TAIL_KEEP`，默认 32，0 关闭），修复 thinking wrap-up 后下一轮 `Prompt reused` 归零 |
| `engine/src/dsv41/ds4_gg_cpu.cpp` | `dots()`：POWER9 `nt == 1` 时除 IQ1_S 外优先走 `dot_mt`（`DS4_CPU_MT1=0` 回退） |
| `engine/src/dsv41/CMakeLists.txt` | ppc64le 给 `strata_dsv41_host` 加 `-mcpu=power9 -maltivec -mvsx`（`strata_quant` 已有） |
| `terminal/serve/server.py` | PP 解析仅在进度前进/首 token 前更新 prefill 均值（防重复 PP 衰减/生成期覆盖）；monitor 初始化对 dsv41 读取 `--gpus` 卡片列表 |
| `terminal/serve/dsv41_kind.py` | 新增 `monitor_gpus(cfg)`（解析 `--gpus` / `--gpus=`） |
| `terminal/serve/web/app.js` | Speed 卡生成中显示请求平均（`tok_s_mean`）、标签 `Decode/Prefill · request average`；pill/状态详情同步 |
| `terminal/serve/test_speed_average.py` | 更新对应断言并加 `tok_s_mean` 优先用例（该测试文件不在本发布包内，补丁只改其断言） |

## 环境变量开关

- `DS4_PF_CPU`：0（默认关）/ 0.2–1.0（Prompt CPU 分流比例；本机 1.0）
- `DS4_CPU_MT1`：默认开；`0` 关闭 decode `nt==1` 的 `dot_mt` 路由（A/B 或回退）
- `DS4_DSPARK_VRAM`：默认开；`0` 为已否决的实验，不建议
- `DS4_PROMPT_TAIL_KEEP`：默认 `32`（prompt 末尾前保留恢复点的 token 数）；`0` 关闭（A/B 或回退；关闭后 wrap-up 回合的下一轮会重新全量 prefill）

## 验证基线（本机，当前数据）

- Prefill：25K 冷 prefill 初始 534 → `DS4_PF_CPU=1.0` **1,368.5 tok/s**（18.26 s）；32K **1,356.3 tok/s**（23.25 s）；128K **1,753.3 tok/s**（71.90 s）；~189K **1,747.0 tok/s**（108.23 s）。
- 短 decode 冷启动（重启后固定话题 20 轮，temp 0，160 token）：第 1 轮 **22.95** → 第 10 轮 **49.19** → 第 11–20 轮均值 **49.53 tok/s**（44.13–57.62），CPU lane 25.5%→6.1%；优化前同题探针 15.17 tok/s。
- 热态短话题（5 条，temp 0.7，256 token）：30.08–44.62 tok/s（均值 38.86）；3000 字长文 decode：平均 36.1 tok/s、峰值 54.7 tok/s；32K / 128K 上下文 384 token：35.9–40.0 / 35.8 tok/s。
- 完整数据与口径见 `docs/BENCHMARKS.md`、`docs/bench_context_2026-12-24.json`、`docs/bench_cold_start_2026-12-24.json`、`docs/bench_3000_chars.json`。
