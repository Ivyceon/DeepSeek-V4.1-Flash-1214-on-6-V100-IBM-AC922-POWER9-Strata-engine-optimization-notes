#!/usr/bin/env python3
"""Sequential short-decode cold-start benchmark for Strata/OpenAI-compatible servers.

Sends a sequence of distinct synthetic short prompts (unique salt each) from a
fresh engine start and reports per-request decode speed, sampled live peak and
optionally the engine's CPU-lane share parsed from its log.  Shows how quickly
the first cold requests converge to the warm steady-state rate.

Usage:
  # restart the engine first, then run immediately after /v1/status says loaded
  python3 bench_cold_start.py --base-url http://127.0.0.1:47832 \
      --count 10 --max-tokens 160 --engine-log /path/to/engine.log \
      --out cold_start.json
"""
import argparse
import json
import re
import statistics
import threading
import time
import urllib.request
import uuid

TOPICS = [
    "Write a short paragraph explaining how rain forms.",
    "Describe a quiet library in three sentences.",
    "List four tips for brewing tea at home.",
    "Explain in a short paragraph why leaves change color in autumn.",
    "Write two sentences about the game of chess.",
    "Describe a busy train station in three sentences.",
    "List three ways to save electricity at home.",
    "Explain in a short paragraph how a compass works.",
    "Write a short paragraph about the history of the bicycle.",
    "Describe a winter morning in the countryside in three sentences.",
    "Write two sentences about how honey is made.",
    "List four common mistakes when learning to cook.",
]
CPU_LINE = re.compile(r"maya ds4 serve: prompt .*?CPU lane ([0-9.]+)% of the experts")


def read_new_cpu_lane(path, offset, prompt_tokens, wait_s=1.5):
    """Return (cpu_lane_pct, new_offset), waiting briefly for the engine log line."""
    deadline = time.time() + wait_s
    while True:
        try:
            size = __import__("os").path.getsize(path)
            if size >= offset:
                with open(path, "r", errors="ignore") as f:
                    f.seek(offset)
                    text = f.read()
                    new_offset = f.tell()
                vals = CPU_LINE.findall(text)
                if vals:
                    return float(vals[-1]), new_offset
                # engine log line includes total prompt tokens; match by count if multiple
                lines = [l for l in text.splitlines() if "CPU lane" in l and "of the experts" in l]
                if lines:
                    m = re.search(r"CPU lane ([0-9.]+)%", lines[-1])
                    if m:
                        return float(m.group(1)), new_offset
        except OSError:
            pass
        if time.time() >= deadline:
            return None, offset
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:47832")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--same-topic", action="store_true", help="use one fixed topic every round (fresh salt each time)")
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--engine-log", default="", help="optional engine stderr log for CPU-lane %%")
    ap.add_argument("--out", default="cold_start.json")
    a = ap.parse_args()

    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    met = a.base_url.rstrip("/") + "/metrics"
    results = []
    log_offset = None
    if a.engine_log:
        try:
            import os
            log_offset = os.path.getsize(a.engine_log)
        except OSError:
            log_offset = 0

    for i in range(a.count):
        salt = uuid.uuid4().hex[:8]
        topic = TOPICS[0] if a.same_topic else TOPICS[i % len(TOPICS)]
        prompt = f"[short cold/warm run {salt}]\n{topic}"
        samples = []
        box = {}
        done = threading.Event()

        def post():
            body = json.dumps({
                "model": a.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": a.max_tokens,
                "temperature": a.temperature,
                "stream": False,
            }).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            try:
                box["raw"] = urllib.request.urlopen(req, timeout=a.timeout).read()
            except Exception as e:  # noqa: BLE001
                box["error"] = repr(e)
            box["wall"] = time.time() - t0

        def poll():
            while not done.is_set():
                try:
                    d = json.load(urllib.request.urlopen(met, timeout=3))
                    l = d["live"]
                    samples.append({
                        "t": time.time(), "state": l.get("state"),
                        "generated": l.get("generated"), "tok_s": l.get("tok_s"),
                        "tok_s_mean": l.get("tok_s_mean"),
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
        if "raw" not in box:
            print(f"round {i + 1}: ERROR {box.get('error')}", flush=True)
            continue
        resp = json.loads(box["raw"])
        tim = resp.get("timings", {}) or {}
        usage = resp.get("usage", {}) or {}
        pred_n = tim.get("predicted_n") or usage.get("completion_tokens") or 0
        pred_ms = tim.get("predicted_ms") or 0
        gen = [s["tok_s"] for s in samples if s["state"] == "generating"
               and isinstance(s["tok_s"], (int, float)) and s["tok_s"] > 0]
        vals = sorted(gen)
        pct = (lambda p: vals[min(len(vals) - 1, int(p / 100 * len(vals)))]) if vals else (lambda p: None)
        cpu_lane = None
        if a.engine_log and log_offset is not None:
            cpu_lane, log_offset = read_new_cpu_lane(a.engine_log, log_offset, tim.get("prompt_n"))
        rec = {
            "round": i + 1, "salt": salt, "prompt_n": tim.get("prompt_n"),
            "prompt_ms": tim.get("prompt_ms"), "cache_n": tim.get("cache_n"),
            "predicted_n": pred_n, "predicted_ms": pred_ms,
            "decode_avg_tok_s": round(pred_n / (pred_ms / 1000), 2) if pred_ms else None,
            "wall_s": round(wall, 2), "finish_reason": resp["choices"][0].get("finish_reason"),
            "sample_count": len(gen),
            "sample_avg": round(statistics.mean(gen), 2) if gen else None,
            "sample_max": round(max(gen), 2) if gen else None,
            "sample_p50": pct(50), "sample_p95": pct(95),
            "draft_n": tim.get("draft_n"), "draft_accepted": tim.get("draft_n_accepted"),
            "cpu_lane_pct": cpu_lane,
        }
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    if results:
        avgs = [r["decode_avg_tok_s"] for r in results if r.get("decode_avg_tok_s")]
        warm = [r["decode_avg_tok_s"] for r in results[-3:] if r.get("decode_avg_tok_s")]
        summary = {
            "rounds": len(results),
            "decode_avg_first": results[0]["decode_avg_tok_s"],
            "decode_avg_last3_mean": round(statistics.mean(warm), 2) if warm else None,
            "decode_avg_all_mean": round(statistics.mean(avgs), 2) if avgs else None,
            "results": results,
        }
        print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False))
        json.dump(summary, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
