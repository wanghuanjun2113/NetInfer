"""Measure small *development* batches from token-id JSONL, separate from acceptance."""

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path


def generate(url, case, limit, fixed):
    body = {"model": "netinfer", "prompt": case["prompt"], "temperature": 0,
            "max_tokens": limit, "stream": True, "ignore_eos": fixed,
            "stream_options": {"include_usage": True}, "return_token_ids": True}
    request = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    text, ids, times, token_times, reason, usage = [], [], [], [], None, {}
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if data.get("choices"):
                ch = data["choices"][0]
                now = time.perf_counter()
                if ch["text"]:
                    times.append(now)
                    text.append(ch["text"])
                if ch.get("token_ids"):
                    token_times.append(now)
                    ids.extend(ch["token_ids"])
                reason = ch.get("finish_reason") or reason
            if data.get("usage"):
                usage = data["usage"]
        else:
            raise ValueError("truncated event stream")
    n = usage["completion_tokens"]
    if usage["prompt_tokens"] != len(case["prompt"]) or (fixed and n != limit) or n != len(ids):
        raise ValueError(f"token accounting error: {usage} vs {len(ids)} IDs")
    if not reason or not n:
        raise ValueError("no termination reason or tokens")
    gaps = [(b - a) * 1000 for a, b in zip(token_times, token_times[1:])]
    return {"id": case["id"], "tokens": ids, "text": "".join(text), "finish": reason, "usage": usage,
            "ttft_ms": (times[0] - start) * 1000 if times else None,
            "tpot_ms": (times[-1] - times[0]) * 1000 / (n - 1) if times and n > 1 else None,
            "id_ttft_ms": (token_times[0] - start) * 1000,
            "id_tpot_ms": sum(gaps) / (n - 1) if n > 1 else None,
            "id_chunks": len(token_times), "max_chunk_gap_ms": max(gaps, default=None),
            "e2e_ms": (time.perf_counter() - start) * 1000}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18639")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--fixed", action="store_true")
    args = p.parse_args()
    cases = [json.loads(line) for line in args.cases.open()]
    with args.output.open("x") as f, concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        runs = pool.map(lambda case: generate(args.url, case, args.limit, args.fixed), cases)
        results = []
        for result in runs:
            print(json.dumps(result, ensure_ascii=False), file=f, flush=True)
            results.append(result)
    means = {}
    for name in ("ttft_ms", "tpot_ms", "e2e_ms"):
        sample = [r[name] for r in results if r[name] is not None]
        means[name] = round(statistics.fmean(sample), 3) if sample else None
    print(json.dumps({"requests": len(results), **means}), file=sys.stderr)


if __name__ == "__main__":
    main()
