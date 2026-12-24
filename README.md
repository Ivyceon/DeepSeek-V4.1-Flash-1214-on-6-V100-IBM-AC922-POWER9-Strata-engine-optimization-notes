# DeepSeek‑V4.1‑Flash‑1214 on 6×V100 (IBM AC922 / POWER9) — Strata engine optimization notes

**English** · [简体中文](README.zh-CN.md)

This repository documents the configuration, engine patches, tools and measurements for running **DeepSeek‑V4.1‑Flash‑1214 IQ1_M** on a **6× Tesla V100‑SXM2‑16GB** node (`sm_70`, `ppc64le`) with the **Strata** `deepseek41` / `strata-dsv41` engine (`Niko1221/Strata`; `deepseek41` introduced in v0.2.39; pinned snapshot: **Terminal 0.2.40 / engine 0.1.92**).

The node has only 96 GiB of VRAM, while the model's routed experts alone weigh 107.9 GiB: about 7,000 experts (~52 GB) stay in host RAM and are computed by the POWER9 CPU lane. Every optimization below targets that split.

| Workload | Official V100‑32GB reference | Initial on this node | Now |
|---|---:|---:|---:|
| 25K prefill (synthetic prompt) | 433 / 633 / 845 tok/s | **534 tok/s** (46.8 s) | **1,368.5 tok/s** (18.26 s, 2.63×) |
| 32K prefill (31,539 tokens) | same (different harness) | — | **1,356.3 tok/s** (23.25 s) |
| 128K prefill (126,070 tokens) | same (different harness) | — | **1,753.3 tok/s** (71.90 s) |
| ~189K prefill (189,080 tokens) | same (different harness) | — | **1,747.0 tok/s** (108.23 s) |
| Short-decode cold start (restarted, fixed topic, 20 rounds) | — | same-probe **15.17 tok/s** | round 1 **22.95** → round 10 **49.19** → last-10 mean **49.53 tok/s** (CPU lane 25.5%→6.1%) |
| Warm short topics (5 topics, temp 0.7) | — | — | **30.08–44.62 tok/s** (mean 38.86, median 39.97) |
| 32K-context decode (384 tokens) | — | — | **35.9–40.0 tok/s** avg, sampled peak 64.5–68.3 |
| 128K-context decode (384 tokens) | — | — | **35.8 tok/s** avg, sampled peak 71.7 |
| 3,000‑character long-form decode | plain 20–23, DSpark 19–29 tok/s | — | **avg 36.1 tok/s, max 54.7 tok/s** |
| Exact repeat of a long prompt | — | — | 128K: **72.59 s → 0.43 s** (126,091-token KV cache hit) |

> Official V100‑32GB figures are taken from existing upstream documentation (different harness; order-of-magnitude reference only). All local figures were measured on the same AC922 with synthetic prompts; no private corpus is used. 32K–189K prefill and context-decode rows have no initial baseline and are reported as current-only; full tables and definitions are in `docs/BENCHMARKS.md`.

---

## Highlights

- **POWER9 VSX quant kernels (single- and multi-token)** in `engine/src/quant/dot_generic.cpp`:
  - multi-token `dot_mt`: IQ1_S, IQ1_M, IQ2_XXS (1–8 tokens share one weight row; decode once for all tokens);
  - single-token VSX: IQ1_S, IQ1_M, IQ2_XS, IQ2_S (the IQ2 family previously fell back to scalar generic on POWER9);
  - dispatch via `ppc_dot_mt_table()` (`dispatch.cpp`, `registry.hpp`); `ds4_gg_cpu.cpp` routes `nt == 1` for IQ1_M / IQ2_XXS through the VSX kernel (IQ1_S keeps its faster existing single-token VSX; `DS4_CPU_MT1=0` restores the old path).
  - Measured with the real engine kernels (n=5120, 4 rows): IQ2_XXS 0.024 → 0.005 ms (4.75×); IQ2_S 0.025 → 0.006 ms; IQ2_XS 0.025 → 0.007 ms.
- **Prompt CPU offload (`DS4_PF_CPU`)**: during prefill, CPU-lane experts that used to be streamed to the GPU over PCIe for every chunk are computed directly on the CPU — `cpu_list` selects a hash fraction, `prompt_cpu_offload()` computes them in multi-token VSX batches and copies back result rows only. 25K cold prefill **534 → 1,368.5 tok/s (+156%, 2.63×)**. Fraction sweep vs. same-prompt 521 tok/s baseline: 0.2 → +19%, 0.4 → +51%, 0.6 → +77%, 0.8 → +112%, 1.0 → +163%. Context scaling: 32K **1,356.3 tok/s** (23.25 s), 128K **1,753.3 tok/s** (71.90 s), ~189K **1,747.0 tok/s** (108.23 s).
- **Decode CPU-lane single-token kernels**: IQ2_XXS / IQ2_XS / IQ2_S move from scalar to VSX. After a restart, the fixed-topic short-decode cold-start series rises from **round 1: 22.95 → round 10: 49.19 → rounds 11–20 mean: 49.53 tok/s** (CPU lane 25.5%→6.1%; pre-optimization same-probe 15.17 tok/s); warm 5-topic sample (temp 0.7) averages 38.86 (30.08–44.62, varying with prompt and DSpark acceptance); 384-token decode **35.9–40.0 tok/s** at 32K context and **35.8 tok/s** at 128K context.
- **POWER9 NUMA thread fix**: the two sockets are on nodes 0 and 8 (non-contiguous); `node_threads()` now `continue`s on empty nodes, restoring the CPU lane from 22 to **44 threads** (1 per physical core; SMT4/176 threads disabled).
- **Build flags**: `engine/src/dsv41/CMakeLists.txt` passes `-mcpu=power9 -maltivec -mvsx` to `strata_quant` and `strata_dsv41_host`, otherwise the `__POWER9_VECTOR__` branches are compiled out.
- **WebUI fixes** (`terminal/serve/`):
  - Speed card shows the request's running average since it started (`tok_s_mean`; engine's cumulative prompt-read mean) while active, instead of the 2‑second window; labels are `Decode · request average` / `Prefill · request average`; idle still shows the run average since server start.
  - PP progress parsing only advances the prefill mean when progress moves forward and before the first token, so repeated in-chunk reports cannot drag it down or overwrite it during generation.
  - The monitor reads the dsv41 `--gpus` card list (rather than a config `gpu` field), so all six cards are shown.
- **Vision on GPU (fix for the apparent "hung prefill")**: `--vision-mode cpu` ran the naive BF16 vision tower on POWER9 for minutes on a 1428×882 screenshot (no PP progress, GPU 0%, easily mistaken for a stuck prefill); the current config uses `--vision-mode gpu --vision-resident`, keeping the FP16-TC tower on CUDA0 (319 MiB): **1.04 s** encode, **4.3 s** total for the image request. Cost: CUDA0 expert slots 922→871; other five GPUs unchanged.
- **Prompt-reuse fix (thinking wrap-up / dropped historical reasoning)**: with `drop_thinking=true` the next turn diverges from the previous prompt inside the final template suffix (the opening vs closing thinking tag after `便将`); wrap-up also overwrote the prompt-end checkpoint, so `Prompt reused` often fell to 0 and the whole 70–80K context was re-read. The engine now demotes the old prompt end to a mark and keeps a stable restore point 32 tokens before each prompt end (`DS4_PROMPT_TAIL_KEEP`). Synthetic check: after a forced wrap-up, next turn `4,130 = 4,066 reused + 64 read`, prefill 0.91 s vs 6.84 s full read (98.4% reused).
- **256K context + DSpark speculative decoding**: `--max-context 262144`, DSpark‑3 MXFP4 drafter enabled, Vision on GPU (FP16 TC, resident on CUDA0); top‑5 is the engine default on ≤16 GiB cards (renormalised; add `--experts 6` for full top‑6 — not used in these numbers).

---

## Repository layout

```
README.md                           this file
README.zh-CN.md                     Chinese version
docs/IMPLEMENTATION.md              file-by-file changes, rationale, switches, rollback
docs/BENCHMARKS.md                  all measurements: prefill 2K→189K, short-decode cold start, decode 4K→128K, 3000-char run, kernel microbench
docs/NOTES.md                       deployment notes, quality caveats, limitations
docs/bench_3000_chars.json          machine-readable 3000-character run results
docs/bench_context_2026-12-24.json  machine-readable context-scaling results (prefill/decode/cache)
docs/bench_cold_start_2026-12-24.json machine-readable short-decode cold-start/warm results
patches/README.md                   patch apply instructions, base requirements, change index
patches/0001-quant-power9-vsx-kernels.patch  quant POWER9 single/multi-token VSX kernels and dispatch
patches/0002-dsv41-cpu-lane-prefill-and-decode.patch  dsv41 NUMA / prompt CPU offload / decode nt=1
patches/0003-terminal-serve-speed-average-monitor.patch  WebUI average speed and all-card monitor fixes
scripts/build-ac922.sh              ppc64le + CUDA 12.4 sm_70 build script
scripts/download-assets.sh          model asset download via ModelScope (accept model licenses first)
scripts/run-ac922-example.sh        single-instance run template (256K, DSpark, Vision GPU, 6 GPUs)
tools/bench_long_decode.py          long-form decode benchmark (max/avg/percentile samples)
tools/bench_prefill_scaling.py      multi-length prefill scaling benchmark
tools/bench_decode_scaling.py       topic/context decode benchmark (with live peak sampling)
tools/bench_cold_start.py           short-decode cold-start series (per-round CPU lane/peak/acceptance)
LICENSE                             MIT (inherited from Strata)
```

---

## Requirements

| Item | Configuration used |
|---|---|
| Hardware | IBM Power System AC922, POWER9 `ppc64le` (2 sockets / 44 cores / 128 GiB RAM), 6× Tesla V100‑SXM2‑16GB (`sm_70`, 96 GiB VRAM total) |
| OS / CUDA | Linux ppc64le, CUDA 12.4, NVIDIA 550-series driver |
| Toolchain | CMake ≥ 3.24, Ninja, GCC 11 (C++20), Python 3.10 (`serve.server`) |
| Engine | `Niko1221/Strata` (`strata-dsv41`, `deepseek41`; pinned snapshot: Terminal **0.2.40** / engine **0.1.92**) |
| Model | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (ModelScope): IQ1_M trunk 5 shards (112.7 GiB), Engram IQ4_NL (103 GiB), DSpark‑3 MXFP4 (7.92 GiB), mmproj Q8_0 (0.48 GiB); ~224 GiB total |

> No model weights are included. Engine code is MIT (Strata); model weights follow their upstream licenses.

---

## Quick start

```bash
# 1. Get Strata pinned snapshot Terminal 0.2.40 / engine 0.1.92 (deepseek41 introduced in v0.2.39; see docs/IMPLEMENTATION.md and patches/README.md for changed files and baseline SHA-256)
# 2. Model assets (~224 GiB)
MODEL_DIR=/path/to/models/dsv41-1214 scripts/download-assets.sh
# 3. Build (output: build-dsv41/strata-dsv41)
CUDA_HOME=/usr/local/cuda-12.4 scripts/build-ac922.sh .
# 4. Prepare a serve.server JSON config (see scripts/run-ac922-example.sh) and start:
cd terminal
python3 -m serve.server --engine strata \
  --config /path/to/strata-ds-1214.json \
  --tokenizer /path/to/tokenizer \
  --port 47832 --host 0.0.0.0
```

Key config: `--gpus 0,1,2,3,4,5 --max-context 262144 --prefill-chunk 4096 --threads on --vision on --vision-mode gpu --vision-resident --reserve-mib 1024`, `env: {"DS4_PF_CPU": "1.0"}`, `arch: "deepseek41"`, `reasoning_budget_tokens: 1024`. WebUI: `http://<host>:47832/`.

---

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `DS4_PF_CPU` | unset (0) | Prompt CPU-offload fraction (0–1). `1.0` keeps all CPU-lane experts on the CPU using the multi-token VSX kernels; `0.2–0.8` lower the share. |
| `DS4_CPU_MT1` | on (1) | `0` disables the single-token `dot_mt` routing for decode (old kernels, for A/B). |
| `DS4_DSPARK_VRAM` | default on | `0` moves DSpark out of VRAM: prefill +18% but decode −10–15%; rejected. |
| `DS4_HAND_P2P` | unset | NVLink P2P chunk handoff experiment (neutral; not enabled). |

---

## Benchmark summary (full tables in `docs/BENCHMARKS.md`)

**1. 25K cold prefill** (synthetic 24,989-token prompt, chunk 4096, reserve 1024):

| Setting | prefill tok/s | Wall time |
|---|---:|---:|
| Initial (NUMA fix + single-token VSX only) | 534 (retest 521) | 46.8 s (48.0 s) |
| `DS4_PF_CPU=0.4` | 785.8 | 31.8 s |
| `DS4_PF_CPU=0.8` | 1,107.0 | 22.6 s |
| **`DS4_PF_CPU=1.0` (current)** | **1,368.5** | **18.26 s** (2.63×) |

**2. Prefill context scaling** (current config `DS4_PF_CPU=1.0`; fresh salt per run, `cache_n=0`):

| Target | Actual prompt tokens | Prefill time · throughput (2-run mean) | Wall time |
|---|---:|---:|---:|
| 2K | 2,000 | 5.59 s · 357.7 tok/s | 5.68 s |
| 4K | 3,968 | 10.00 s · 397.0 tok/s | 10.09 s |
| 8K | 7,909 | 11.74 s · 673.7 tok/s | 11.83 s |
| 16K | 15,788 | 15.55 s · 1,015.4 tok/s | 15.66 s |
| 32K | 31,539 | 23.25 s · **1,356.3 tok/s** | 23.40 s |
| 64K | 63,048 | 38.92 s · **1,620.0 tok/s** | 39.15 s |
| 128K | 126,070 | 71.90 s · **1,753.3 tok/s** | 72.29 s |
| ~189K | 189,080 (1 run) | 108.23 s · **1,747.0 tok/s** | 108.75 s |

Short prompts (2K–4K, a single chunk) run at ~0.36–0.40K tok/s; from 8K on, extra 4K chunks add ~1.7–2.3 s each and throughput levels off at ~1.75K tok/s for 128K–189K. A 128K prompt is prefilled in ~1.2 min, 189K in ~1.8 min, still inside the 256K context limit (about 73K tokens left for output). 32K–189K have no initial baseline.

**3. Decode comparisons (cold start / warm / context)**:

| Case | Speed | Note |
|---|---:|---|
| Pre-optimization same-probe cold request | 15.17 tok/s | 112 tok / 7,383 ms, CPU lane 37.8% |
| **Cold-start fixed topic, 20 rounds** (after restart) | round 1 **22.95** → round 3 31.83 → round 10 **49.19** → rounds 11–20 mean **49.53** (44.13–57.62) | CPU lane 25.5%→9.9%→6.1%; full table in `docs/BENCHMARKS.md` §3.1 |
| Cold-start 12 distinct topics (temp 0.7) | round 1 20.78 → round 12 46.95 | CPU lane 26.1%→13.6% (still converging) |
| Warm short topics, 5 topics (temp 0.7, 256 tokens) | **30.08–44.62 tok/s** (mean 38.86, median 39.97) | CPU lane ~5.9%; varies with content/acceptance |
| 32K context (384 tokens) | **35.9–40.0 tok/s** | sampled peak 64.5–68.3 |
| 128K context (384 tokens) | **35.8 tok/s** | sampled peak 71.7 |
| **3,000-character long-form** | **avg 36.1, max 54.7 tok/s** | see below |

Reading: in the first ~7–10 short requests after a restart, CPU-lane share keeps falling and decode rises from ~23 to ~49–50 tok/s; afterwards it fluctuates on the warm plateau, mostly with DSpark acceptance (56–80%) and prompt content. A short warm topic is not one fixed number: 5 random topics average 38.9 (range 30–45), the fixed-topic greedy run plateaus near 49.5, and the 3,000-character run is 36.1 — compare under fixed prompt and sampling settings.

**4. Decode context length** (current config, 4K → 128K):

| Context | Prompt tokens | Output tokens | Decode avg | Sampled peak | DSpark acceptance |
|---|---:|---:|---:|---:|---:|
| 4K | 3,976 | 128 | 29.25 tok/s | 48.0 | 58.0% |
| 16K | 15,798 | 139 | 32.96 tok/s | 53.0 | 67.7% |
| 32K | 31,544 | 127 | 34.30 tok/s | 45.1 | 76.9% |
| 64K | 63,057 | 81 | 30.32 tok/s | 35.3 | 50.9% |
| 128K | 126,077 | 80 | 29.54 tok/s | 44.0 | 55.3% |
| 32K (long output #1/#2) | 31,550 | 384 | 35.93 / 40.01 tok/s | 64.5 / 68.3 | 70.3 / 71.6% |
| 128K (long output) | 126,080 | 384 | **35.83 tok/s** | 71.7 | 66.8% |

Sustained 384-token decode at 128K context matches 32K and the 3,000-character run; short 80–140-token outputs average slightly lower (warm-up steps, acceptance variance). Peaks come from 2 s-window sampling and are bursty — use averages. Also: an **exact repeat** of a long prompt hits the KV cache — 128K (126,092 tokens) goes from 72.59 s wall to **0.43 s** (126,091 tokens cached); changing the content does not hit.

**5. 3,000-character decode** (`tools/bench_long_decode.py`): synthetic Chinese long-form prompt (119 tokens), `temperature 0.7`, `max_tokens 6000`, default reasoning budget 1024. Result: **3,369 Chinese characters** (3,844 total chars), 3,643 completion tokens (952 reasoning), `finish_reason=stop`, wall **102.43 s** (prefill 1.43 s @ 83.4 tok/s; decode 100.89 s). **Average 36.1 tok/s** (engine timings; 2 s-window sampled mean 36.67 tok/s), **maximum 54.7 tok/s** (2 s-window max sampled every 0.25 s; p95 45.4, p50 35.9). DSpark drafts accepted 1,272/1,896 (67.1%); per-position keep rates 78% / 75% / 77% / 61% / 62%.

Official V100‑32GB reference (documented upstream values): plain 20–23 tok/s, DSpark 19–29 tok/s, prefill 433 / 633 / 845 tok/s.

---

## Validation & caveats

- Kernel parity: IQ1_S / IQ2_XXS multi-token match engine single-token bit-for-bit; IQ1_M 1 ulp (38/192); IQ2_XS common 1 ulp (maxrel 8.5e-8), IQ2_S bit-identical.
- `DS4_PF_CPU=1.0`: deterministic probes (count 120, ledger-style) match; weakly-constrained / code prompts can differ slightly in wording due to CPU Q8_K activation quantization vs GPU FP16 path. Set `DS4_PF_CPU=0` or a lower fraction for strict parity.
- WebUI: `test_speed_average.py` updated for the request-average labels; monitor reports `gpu_count=6` with per-card metrics.
- Limits: single request at a time (no concurrent batching); 96 GiB VRAM cannot hold all 107.9 GiB experts; top‑5 default (add `--experts 6` for top‑6, unmeasured); `--reserve-mib` must stay 1024; SMT4 (176 threads) not enabled/tested; rejected directions: TP3 hybrid, `DS4_HAND_P2P=1`, `DS4_DSPARK_VRAM=0`, unfinished MMQ experiment.
- Short-prompt prefill is slower per token than long-prompt prefill: at 2K–4K (one chunk) ~357–399 tok/s; from 8K on, chunk pipelining amortises the fixed cost and 128K/189K reaches ~1.75K tok/s. Wall time does not shrink proportionally for short prompts (4K ~10 s, 8K ~11.7 s).

---

## Contributor

- **DeepSeek‑V4.1‑Flash‑1214** — all optimization and measurements on this node: POWER9 NUMA threads, VSX single/multi-token kernels, prompt CPU offload, decode CPU-lane kernels, 256K + DSpark configuration, WebUI average/all-card fixes, benchmarks and documentation.

## Acknowledgements & license

- Engine: **Strata** © 2026 Niko1221 and contributors, MIT (see `LICENSE`).
- Model: **DeepSeek‑V4.1‑Flash‑1214** (`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`; converted by ISTA‑DASLab from DeepSeek's model); not included here.
- Thanks to **DeepSeek** and **Qwen** for their model and tooling work; this repository is not affiliated with or endorsed by either.
- Provided as-is under MIT for the patches and documentation, without warranty.
