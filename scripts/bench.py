#!/usr/bin/env python3
"""Quick TTFT / decode-throughput benchmark for the oi-kit model server.

Usage: scripts/bench.py [--base http://127.0.0.1:8080] [--prompt-tokens N] [--max-tokens N] [--repeat N]
"""
import argparse
import json
import time
import urllib.request

def build_prompt(n_tokens: int) -> str:
    # ~1 token per word for English filler; duplicated filler is intentionally
    # unchanging so repeated runs send an identical prompt.
    filler = (
        "The quick brown fox jumps over the lazy dog while the engineer reviews "
        "the inference pipeline for latency regressions in the batch scheduler. "
    )
    words = filler.split()
    out = []
    while len(" ".join(out).split()) < n_tokens:
        out.extend(words)
    return " ".join(out[:n_tokens])

def stream(base, model, prompt, max_tokens, suffix):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt + suffix}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"content-type": "application/json", "authorization": "Bearer dummy"},
    )
    t0 = time.time()
    ttft = None
    n_chunks = 0
    usage = None
    with urllib.request.urlopen(req) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choice = (obj.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                if ttft is None:
                    ttft = time.time() - t0
                n_chunks += 1
    total = time.time() - t0
    return ttft, total, usage, n_chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--prompt-tokens", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument(
        "--grow",
        type=int,
        default=0,
        help="tokens appended to the prompt on each repeat (append-only conversation)",
    )
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--suffix",
        default="\n\nWrite a long, detailed technical explanation of how memory bandwidth limits token generation. Do not stop early.",
    )
    args = ap.parse_args()

    for i in range(args.repeat):
        prompt = build_prompt(args.prompt_tokens + i * args.grow)
        ttft, total, usage, chunks = stream(args.base, args.model, prompt, args.max_tokens, args.suffix)
        if usage:
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens") or 0
            decode = ct / max(total - ttft, 1e-6) if ttft else float("nan")
            print(
                f"{args.label} run{i+1}: prompt_tokens={pt} completion_tokens={ct} "
                f"ttft={ttft:.2f}s total={total:.2f}s decode={decode:.1f} tok/s chunks={chunks}"
            )
        else:
            print(f"{args.label} run{i+1}: ttft={ttft:.2f}s total={total:.2f}s chunks={chunks}")

if __name__ == "__main__":
    main()
