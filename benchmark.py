"""Batch-one CPU inference. See README.md for the measurement protocol."""
import argparse
import csv
from statistics import median
from time import perf_counter

import numpy as np
import torch

from model import QwenModel
from weights import load


def generate(model, forward, prompt, tokens, cache, reference=None):
    """Optionally replay a fixed continuation and collect last-position logits."""
    model.reset_cache()
    ids = current = prompt
    times, scores = [], []
    start = perf_counter()
    for i in range(tokens):
        logits = forward(current)
        last = logits[:, -1, :]
        token = last.argmax(dim=-1, keepdim=True)
        times.append(perf_counter())
        if reference is not None:
            scores.append(last.clone())
            token = reference[:, i:i+1].contiguous()
        del logits, last
        if i + 1 == tokens:
            break
        ids = torch.cat([ids, token], dim=1)
        if cache:
            current = token
        else:
            model.reset_cache()
            current = ids
    model.reset_cache()
    return (times[0] - start) * 1000, np.diff(times) * 1000, scores


def check(model, compiled, prompt, continuation):
    # The same inputs isolate numerical differences from sampling drift.
    n = continuation.size(1)
    ref = generate(model, model.forward, prompt, n, False, continuation)[2]
    ref = torch.cat(ref).float()
    passed = True
    for name, fn, cache in [
        ("eager cached", model.forward, True),
        ("compiled recompute", compiled, False),
        ("compiled cached", compiled, True),
    ]:
        rows = generate(model, fn, prompt, n, cache, continuation)[2]
        actual = torch.cat(rows).float()
        delta = (ref - actual).abs()
        matches = (ref.argmax(-1) == actual.argmax(-1)).sum().item()
        finite = torch.isfinite(delta).all().item()
        print(f"{name}: max={delta.max():.6g} mean={delta.mean():.6g} "
              f"top1={matches}/{n} finite={finite}", flush=True)
        passed &= finite and matches == n
    return passed


def measure(model, compiled, prompt, tokens, runs):
    modes = [(name, fn, cache) for name, fn in
             [("eager", model.forward), ("compiled", compiled)] for cache in (False, True)]
    samples = {}
    for name, fn, cache in modes:
        print(f"Warm-up: {name} cache={cache}", flush=True)
        first, gaps, _ = generate(model, fn, prompt, tokens, cache)
        samples[name, cache] = (first, gaps.sum(), [], [])
    for r in range(runs):
        for name, fn, cache in (modes if r % 2 == 0 else reversed(modes)):
            first, gaps, _ = generate(model, fn, prompt, tokens, cache)
            _, _, ttfts, itls = samples[name, cache]
            ttfts.append(first)
            itls.append(gaps)

    tpot = {key: median(g.mean() for g in data[3]) for key, data in samples.items()}
    for key, (warm_ttft, warm_decode, ttfts, itls) in samples.items():
        name, cache = key
        ms = tpot[key]
        yield dict(context=prompt.size(1), mode=name, cache=cache, tokens=tokens,
                   runs=runs, warmup_ttft_ms=warm_ttft, warmup_decode_total_ms=warm_decode,
                   ttft_ms=median(ttfts), tpot_ms=ms, decode_tok_s=1000 / ms,
                   **{f"p{p}_ms": np.percentile(itls, p) for p in (50, 95, 99)},
                   kv_speedup=tpot[name, False] / ms,
                   vs_eager=tpot["eager", cache] / ms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128])
    parser.add_argument("--tokens", type=int, default=20)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", default="benchmark_results.csv")
    args = parser.parse_args()
    if min(args.lengths) < 1 or args.tokens < 2 or args.runs < 1:
        parser.error("Use positive lengths and runs, and at least two tokens.")
    weights, config = load("Qwen/Qwen2.5-0.5B")
    model = QwenModel(weights, config)
    compiled = torch.compile(model.forward)
    print("PyTorch", torch.__version__, "threads", torch.get_num_threads(),
          "dtype", weights["model.embed_tokens.weight"].dtype)
    torch.manual_seed(42)
    prompts = [torch.randint(config["vocab_size"], (1, length)) for length in args.lengths]
    if not args.check_only:
        with open(args.output, "w", newline="", encoding="utf-8") as file:
            writer = None
            for prompt in prompts:
                print("Context:", prompt.size(1), flush=True)
                for row in measure(model, compiled, prompt, args.tokens, args.runs):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print("{mode} cache={cache} TTFT={ttft_ms:.2f} ms TPOT={tpot_ms:.2f} ms "
                          "decode={decode_tok_s:.2f} tok/s KV={kv_speedup:.2f}x "
                          "vs eager={vs_eager:.2f}x".format(**row))
    ok = True
    for prompt in prompts:
        print("Parity context:", prompt.size(1))
        continuation = torch.randint(config["vocab_size"], (1, 4))
        ok &= check(model, compiled, prompt, continuation)
    if not ok:
        raise SystemExit("Non-finite logits or top-1 disagreement. Inspect errors above.")


if __name__ == "__main__":
    main()
