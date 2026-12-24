#!/usr/bin/env python3
"""Prefill scaling benchmark for a Strata/OpenAI-compatible server.

Sends synthetic, uniquely-salted prompts of several target token lengths and
reports the engine's prefill timings (prompt_n / prompt_ms / tok/s).  Each run
uses a fresh prefix salt so the server's KV cache cannot satisfy it.

Usage:
  python3 bench_prefill_scaling.py --base-url http://127.0.0.1:47832 \
      --targets 4096,16384,32768,65536,131072 --reps 2 --out prefill.jsonl

Column notes:
  target    requested approximate prompt size (tokens)
  prompt_n  actual prompt tokens reported by the engine
  prompt_ms prefill wall time reported by the engine
  tok_s     prompt_n / (prompt_ms / 1000)
"""
import argparse
import json
import time
import urllib.request
import uuid

FILLER = "The quick brown fox jumps over the lazy dog. "


def build_prompt(target_tokens):
    salt = uuid.uuid4().hex[:10]
    n = max(1, round((target_tokens - 16) / 10.4))
    text = f"[synthetic run {salt}]\n" + FILLER * n + "\n\nReply with the single word OK."
    return salt, n, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:47832")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--targets", required=True, help="comma-separated approximate token lengths")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", default="prefill_scaling.jsonl")
    a = ap.parse_args()

    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    out = open(a.out, "a", encoding="utf-8")
    for target in [int(x) for x in a.targets.split(",")]:
        for rep in range(a.reps):
            salt, nrep, text = build_prompt(target)
            body = json.dumps({
                "model": a.model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": a.max_tokens,
                "temperature": 0.0,
                "stream": False,
            }).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            resp = json.load(urllib.request.urlopen(req, timeout=a.timeout))
            wall = time.time() - t0
            t = resp.get("timings", {}) or {}
            rec = {
                "target": target, "rep": rep + 1, "salt": salt, "reps_sentence": nrep,
                "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                "prompt_tok_s": t.get("prompt_per_second"),
                "cache_n": t.get("cache_n"),
                "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
                "wall_s": round(wall, 3),
                "usage": resp.get("usage"),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(json.dumps({k: rec[k] for k in (
                "target", "rep", "prompt_n", "prompt_ms", "prompt_tok_s", "cache_n", "wall_s"
            )}, ensure_ascii=False), flush=True)
    out.close()


if __name__ == "__main__":
    main()
