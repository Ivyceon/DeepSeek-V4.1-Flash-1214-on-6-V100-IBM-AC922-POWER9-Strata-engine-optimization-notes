#!/usr/bin/env python3
"""Context-length decode benchmark for a Strata/OpenAI-compatible server.

Sends either a short synthetic topic prompt or a long synthetic filler prompt
(with a fresh salt so the KV cache cannot satisfy it), generates up to
--max-tokens, polls /metrics every --poll-s seconds during generation, and
reports engine-timings average decode speed plus sampled live.tok_s stats
(2 s sliding window) and DSpark draft acceptance.

Usage examples:
  # five distinct short topics, 256 output tokens
  python3 bench_decode_scaling.py --kind topic --repeat 5 --max-tokens 256

  # 128K-token context, 384 output tokens
  python3 bench_decode_scaling.py --kind filler --target 131072 --max-tokens 384

  # custom instruction appended after the filler
  python3 bench_decode_scaling.py --kind filler --target 32768 --max-tokens 384 \
      --instruction "Ignore the repeated sentences above. Write a short paragraph about the sea."
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request
import uuid

FILLER = "The quick brown fox jumps over the lazy dog. "
TOPICS = [
    "Write a short paragraph explaining how a bicycle works.",
    "Describe a rainy morning in a small town in three sentences.",
    "List four practical tips for keeping a houseplant healthy.",
    "Explain in a short paragraph why boats float.",
    "Write two sentences about the history of paper.",
]
DEFAULT_INSTR = "\n\nIgnore the repeated sentences above. Write a short paragraph about the sea."


def build_prompt(kind, target, instruction="", topic_idx=0):
    if kind == "topic":
        salt = uuid.uuid4().hex[:8]
        return salt, f"[synthetic topic run {salt}]\n" + TOPICS[topic_idx % len(TOPICS)]
    salt = uuid.uuid4().hex[:10]
    n = max(1, round((target - 16) / 10.4))
    text = f"[synthetic run {salt}]\n" + FILLER * n + (instruction or DEFAULT_INSTR)
    return salt, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:47832")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--kind", choices=["topic", "filler"], default="filler")
    ap.add_argument("--target", type=int, default=32768, help="approximate prompt tokens for kind=filler")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--instruction", default="")
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", default="decode_scaling.jsonl")
    ap.add_argument("--dump-samples", default="")
    a = ap.parse_args()

    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    met = a.base_url.rstrip("/") + "/metrics"
    out = open(a.out, "a", encoding="utf-8")

    for rep in range(a.repeat):
        salt, text = build_prompt(a.kind, a.target, a.instruction, rep)
        samples = []
        result = {}
        done = threading.Event()

        def post():
            body = json.dumps({
                "model": a.model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": a.max_tokens,
                "temperature": a.temperature,
                "stream": False,
            }).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            try:
                result["raw"] = urllib.request.urlopen(req, timeout=a.timeout).read()
            except Exception as e:  # noqa: BLE001
                result["error"] = repr(e)
            result["wall"] = time.time() - t0

        def poll():
            while not done.is_set():
                try:
                    d = json.load(urllib.request.urlopen(met, timeout=3))
                    l = d["live"]
                    samples.append({
                        "t": time.time(), "state": l.get("state"),
                        "generated": l.get("generated"), "tok_s": l.get("tok_s"),
                        "tok_s_mean": l.get("tok_s_mean"), "prefill": l.get("prefill_tok_s_mean"),
                    })
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(a.poll_s)

        th = threading.Thread(target=post)
        pt = threading.Thread(target=poll)
        t0 = time.time()
        th.start()
        pt.start()
        th.join()
        done.set()
        pt.join()
        wall = time.time() - t0
        if "raw" not in result:
            print("ERROR", result.get("error"), flush=True)
            continue
        resp = json.loads(result["raw"])
        tim = resp.get("timings", {}) or {}
        usage = resp.get("usage", {}) or {}
        msg = resp["choices"][0]["message"]
        gen = [s["tok_s"] for s in samples if s["state"] == "generating"
               and isinstance(s["tok_s"], (int, float)) and s["tok_s"] > 0]
        vals = sorted(gen)
        pct = (lambda p: vals[min(len(vals) - 1, int(p / 100 * len(vals)))]) if vals else (lambda p: None)
        pred_n = tim.get("predicted_n") or usage.get("completion_tokens") or 0
        pred_ms = tim.get("predicted_ms") or 0
        rec = {
            "kind": a.kind, "target": a.target, "salt": salt, "rep": rep + 1,
            "max_tokens": a.max_tokens, "temperature": a.temperature,
            "prompt_n": tim.get("prompt_n"), "prompt_ms": tim.get("prompt_ms"),
            "prompt_tok_s": tim.get("prompt_per_second"), "cache_n": tim.get("cache_n"),
            "predicted_n": pred_n, "predicted_ms": pred_ms,
            "decode_avg_tok_s": round(pred_n / (pred_ms / 1000), 2) if pred_ms else None,
            "wall_s": round(wall, 2),
            "finish_reason": resp["choices"][0].get("finish_reason"),
            "usage": usage,
            "content_chars": len(msg.get("content") or ""),
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "sample_count": len(gen),
            "sample_avg": round(statistics.mean(gen), 2) if gen else None,
            "sample_max": round(max(gen), 2) if gen else None,
            "sample_min": round(min(gen), 2) if gen else None,
            "sample_p50": pct(50), "sample_p95": pct(95), "sample_p99": pct(99),
            "tok_s_mean_final": next((s["tok_s_mean"] for s in reversed(samples) if s.get("tok_s_mean")), None),
            "draft_n": tim.get("draft_n"), "draft_accepted": tim.get("draft_n_accepted"),
        }
        if a.dump_samples:
            json.dump(samples, open(a.dump_samples, "w"))
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(json.dumps({k: rec[k] for k in (
            "kind", "target", "rep", "prompt_n", "prompt_ms", "prompt_tok_s",
            "predicted_n", "predicted_ms", "decode_avg_tok_s", "wall_s",
            "sample_avg", "sample_max", "sample_p50", "sample_p95",
            "draft_n", "draft_accepted", "finish_reason"
        )}, ensure_ascii=False), flush=True)
    out.close()


if __name__ == "__main__":
    main()
