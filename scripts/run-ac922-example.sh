#!/usr/bin/env bash
# Example launcher for the single-instance 256K DSpark/Vision/6-GPU config.
# Edit MODEL_DIR / TOKENIZER_DIR / REPO_DIR, then run (or adapt into a service unit).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/path/to/strata}"
MODEL_DIR="${MODEL_DIR:-/path/to/models/dsv41-1214}"
TOKENIZER_DIR="${TOKENIZER_DIR:-/path/to/tokenizer}"
CONFIG="${CONFIG:-/path/to/strata-ds-1214.json}"
PORT="${PORT:-47832}"

# Environment: prompt CPU offload (0 = old GPU-only path; 0.2..1.0 = share of CPU-lane experts)
export DS4_PF_CPU="${DS4_PF_CPU:-1.0}"

# Minimal config matching docs/IMPLEMENTATION.md (write it next to your service files)
if [ ! -f "$CONFIG" ]; then
  cat > "$CONFIG" <<EOF
{
  "exe": "$REPO_DIR/build-dsv41/strata-dsv41",
  "model": "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
  "args": [
    "--model", "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
    "--engram", "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
    "--dspark-gguf", "$MODEL_DIR/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf",
    "--mmproj", "$MODEL_DIR/mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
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
  "tokenizer": "$TOKENIZER_DIR",
  "host": "0.0.0.0",
  "env": { "DS4_PF_CPU": "$DS4_PF_CPU" }
}
EOF
fi

cd "$REPO_DIR/terminal"
exec /usr/bin/python3 -m serve.server --engine strata \
  --config "$CONFIG" --tokenizer "$TOKENIZER_DIR" \
  --port "$PORT" --host 0.0.0.0
