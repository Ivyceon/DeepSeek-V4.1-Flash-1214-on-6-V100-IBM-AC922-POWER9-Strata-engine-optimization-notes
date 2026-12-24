#!/usr/bin/env bash
# Download DeepSeek-V4.1-Flash-1214 assets from the public ModelScope mirror.
# No weights are included in this repository. Accept the model license upstream first.
# Usage: MODEL_DIR=/path/to/models/dsv41-1214 scripts/download-assets.sh
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-./models/dsv41-1214}"
REPO="ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
BASE="https://modelscope.cn/api/v1/models/${REPO}/repo?Revision=master&FilePath="
FILES=(
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf
  dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
  mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
  chat_template.jinja
  configuration.json
)

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"
for f in "${FILES[@]}"; do
  if [ -s "$f" ]; then echo "skip $f"; continue; fi
  echo "downloading $f"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -c -x16 -s16 -k4M -o "$f" "${BASE}${f}"
  else
    curl -L -C - -o "$f" "${BASE}${f}"
  fi
done
echo "Done. Total ~224 GiB: IQ1_M trunk 112.7 GiB + Engram 103 GiB + DSpark 7.92 GiB + mmproj 0.48 GiB."
