"""Speed of an OpenAI-compatible server, the same way for every engine.

    python3 bench/speed.py --url http://127.0.0.1:18778 --model <id> --runs 3

Prints the median over the runs of:
  prefill   seconds to read a ~8,000-token prompt (a 1-token answer, so reading dominates)
  decode    tokens per second while writing a 512-token answer
Every prompt starts with a fresh number, so no engine can reuse a cached prefix.
"""

import argparse
import json
import os
import statistics
import time
import urllib.request

PARAGRAPH = (
    "Velox reads the prompt, then writes the answer one token at a time. "
    "This paragraph is repeated to build a long prompt of known size. "
)


def ask(url: str, model: str, prompt: str, max_tokens: int, key: str | None) -> tuple[float, int]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), headers)
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        reply = json.load(response)
    return time.perf_counter() - started, reply["usage"]["completion_tokens"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--key-env", help="environment variable holding the server's API key, if it needs one")
    args = parser.parse_args()
    key = os.environ[args.key_env] if args.key_env else None

    ask(args.url, args.model, "Warm up.", 8, key)
    prefill, decode = [], []
    for run in range(args.runs):
        long_prompt = f"Run {run} {time.time_ns()}.\n" + PARAGRAPH * 300 + "\nReply with one word."
        seconds, _ = ask(args.url, args.model, long_prompt, 1, key)
        prefill.append(seconds)

        short_prompt = f"Run {run} {time.time_ns()}. Write a long story about a lighthouse keeper."
        start_seconds, _ = ask(args.url, args.model, short_prompt, 1, key)
        seconds, tokens = ask(args.url, args.model, short_prompt + " ", 512, key)
        decode.append(tokens / max(seconds - start_seconds, 1e-6))

    print(json.dumps({
        "prefill_seconds_8k": round(statistics.median(prefill), 2),
        "decode_tokens_per_second": round(statistics.median(decode), 1),
        "runs": args.runs,
    }))


if __name__ == "__main__":
    main()
