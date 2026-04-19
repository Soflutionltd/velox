#!/usr/bin/env python3
"""Quick A/B Velox decode tok/s on a single port (assumed running)."""
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen3-0.6B-4bit"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 256
TRIALS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
WARMUP = int(sys.argv[5]) if len(sys.argv) > 5 else 2

URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def one(n_tok: int) -> tuple[float, int]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Write a short story about a curious robot."}],
        "max_tokens": n_tok,
        "temperature": 0.0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    dt = time.perf_counter() - t0
    completion = out.get("usage", {}).get("completion_tokens", n_tok)
    return dt, completion


def main():
    print(f"Bench: {URL} model={MODEL} N={N} warmup={WARMUP} trials={TRIALS}")
    for i in range(WARMUP):
        dt, ct = one(N)
        print(f"  warmup {i}: {ct}/{N} tok in {dt:.3f}s = {ct/dt:.2f} tok/s")
    rates = []
    for i in range(TRIALS):
        dt, ct = one(N)
        r = ct / dt
        rates.append(r)
        print(f"  trial  {i}: {ct}/{N} tok in {dt:.3f}s = {r:.2f} tok/s")
    rates.sort()
    print(f"== median: {rates[len(rates)//2]:.2f} tok/s   min={rates[0]:.2f}  max={rates[-1]:.2f}")


if __name__ == "__main__":
    main()
