#!/usr/bin/env python3
"""Long-form decode benchmark for a Strata/OpenAI-compatible server.

Starts a synthetic Chinese long-form completion, polls /metrics every 0.25 s and reports:
  - decode average from engine timings (completion_tokens / predicted_ms)
  - sampled mean / max / percentiles of live.tok_s (2 s sliding window rate)
  - Chinese character count of the answer, token/usage details.

Usage:
  python3 bench_long_decode.py --base-url http://127.0.0.1:47832 --model deepseek-v4.1-flash-1214
"""
import argparse
import json
import re
import statistics
import threading
import time
import urllib.request

PROMPT_ZH = ("请用中文写一篇完整的长文章，题目自拟，主题是「四季变换与城市生活」。"
             "全文正文必须不少于3000个汉字，分成6个小节，每个小节不少于500个汉字；"
             "每节都要有具体的场景、人物动作和细节描写，不要写提纲、不要写写作说明或注释，"
             "不要缩略、不要用省略号跳过内容，全部6个小节都写完后自然收尾。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:47832")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--prompt", default=PROMPT_ZH)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    met = a.base_url.rstrip("/") + "/metrics"
    result = {}

    def post():
        body = json.dumps({
            "model": a.model,
            "messages": [{"role": "user", "content": a.prompt}],
            "max_tokens": a.max_tokens,
            "temperature": a.temperature,
            "stream": False,
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            result["raw"] = urllib.request.urlopen(req, timeout=900).read()
        except Exception as e:  # noqa: BLE001
            result["error"] = repr(e)

    samples = []
    done = threading.Event()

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
        raise SystemExit("request failed: " + result.get("error", "unknown"))
    resp = json.loads(result["raw"])
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reason = msg.get("reasoning_content") or ""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", content))
    rcjk = len(re.findall(r"[\u4e00-\u9fff]", reason))
    gen = [s["tok_s"] for s in samples if s["state"] == "generating"
           and isinstance(s["tok_s"], (int, float)) and s["tok_s"] > 0]
    vals = sorted(gen)
    pct = (lambda p: vals[min(len(vals) - 1, int(p / 100 * len(vals)))]) if vals else (lambda p: None)
    tim = resp.get("timings", {}) or {}
    usage = resp.get("usage", {}) or {}
    pred_n = tim.get("predicted_n") or usage.get("completion_tokens") or 0
    pred_ms = tim.get("predicted_ms") or 0
    stats = {
        "model": a.model,
        "wall_s": round(wall, 2),
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "usage": usage,
        "timings": tim,
        "content_cjk_chars": cjk,
        "content_total_chars": len(content),
        "reasoning_cjk_chars": rcjk,
        "decode_avg_tok_s": round(pred_n / (pred_ms / 1000), 2) if pred_ms else None,
        "tok_s_sample_count": len(gen),
        "tok_s_sample_avg": round(statistics.mean(gen), 2) if gen else None,
        "tok_s_sample_max": round(max(gen), 2) if gen else None,
        "tok_s_p50": pct(50), "tok_s_p95": pct(95),
        "tok_s_mean_final": next((s["tok_s_mean"] for s in reversed(samples) if s.get("tok_s_mean")), None),
        "prompt_tok_s": tim.get("prompt_per_second"),
        "prompt_ms": tim.get("prompt_ms"),
        "draft_accepted": tim.get("draft_n_accepted"), "draft_n": tim.get("draft_n"),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if a.out:
        json.dump({"stats": stats, "samples": samples}, open(a.out, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
