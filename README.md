# Mini Qwen Inference Engine

A CPU implementation of Qwen2.5-0.5B in PyTorch. The decoder loads the original checkpoint and generates one token at a time. The project asks two separate questions. How much work does a KV cache save? Does compiling the same forward pass improve CPU latency?

On one Windows laptop, KV reuse cut eager decode latency at a 2,048-token prompt from **6,163.96 to 104.73 ms/token**. At that length, compiled decode with reuse took **263.42 ms/token**. These are single-run observations from the original experiment.

## Run

Use 64-bit Python. The original measurements used Windows, Python 3.13.17, PyTorch 2.15.0+cpu and MSVC 19.52 x64. For compilation, install the Visual Studio C++ desktop workload with the Windows SDK and use the x64 Native Tools Command Prompt. The compiler banner should say x64.

```cmd
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy transformers huggingface_hub safetensors
hf download Qwen/Qwen2.5-0.5B
python main.py
```

Download the base model once before running the loader. The demo uses a text prompt and a hand-written greedy sampler. The benchmark uses seeded random token IDs and torch.argmax, with no tokenizer or EOS exit inside the timed loop.

## Follow one request

1. The embedding lookup maps token IDs to hidden states. Each decoder block applies RMSNorm, grouped-query attention with RoPE, a residual connection, then RMSNorm and a gated SiLU MLP with another residual.
2. During prefill, all prompt positions pass through the model. Each layer stores rotated keys and values before expanding KV heads for attention. The cache layout is [batch, KV heads, tokens, head dimension].
3. During cached decode, the next input is one token. The cached length sets its RoPE offset and mask position. Each layer appends its K and V with torch.cat. Attention still reads the prefix and concatenation copies old entries.
4. Final RMSNorm and the tied embedding projection produce logits. Greedy sampling selects the highest final-position logit. Call model.reset_cache() between independent requests.

The recompute baseline clears each layer's cache and forwards the whole growing prefix. Both paths construct K and V. Only the cached path carries them into the next step.

## Reproduce the comparison

```cmd
python test_benchmark.py
python test_benchmark.py --inductor
python benchmark.py --check-only --lengths 128
python benchmark.py --lengths 32 128 512 1024 2048 --tokens 20 --runs 3
```

The first two commands use a tiny random one-layer model without downloading weights. The first checks Dynamo capture with the eager backend. The second runs CPU Inductor. Both exercise the real decoder, compare logits, and check timing and cache reset behavior.

The full benchmark defaults to length 128. Start there before the full sweep, which can take many minutes. It overwrites benchmark_results.csv and flushes each row. Capture stdout separately to keep the parity report.

For each length the harness generates one prompt with seed 42, runs all four combinations of eager/compiled and recompute/reuse, then reverses their order on alternate repeats. Each combination gets one full warm-up generation before measurement. Its TTFT and total decode time are recorded separately. Compiled graphs can be shared across cases, so these warm-ups include any first-use costs encountered and do not isolate compiler time.

| CSV metric | Definition |
| --- | --- |
| ttft_ms | Median time from first forward start through first greedy selection |
| tpot_ms | Median of per-run mean intervals between consecutive outputs |
| decode_tok_s | 1,000 divided by TPOT in ms |
| p50_ms, p95_ms, p99_ms | Percentiles pooled over measured inter-token intervals |
| kv_speedup | Recompute TPOT divided by row TPOT within the same execution mode |
| vs_eager | Eager TPOT divided by row TPOT with the same cache policy |

A ratio above 1 indicates faster decode. Loading, input creation and parity checks are outside the measured loop. With 20 tokens and three repeats, even the pooled P99 has only 57 intervals.

### Numerical check

After timing, or with --check-only, each mode sees the same prompt and forced continuation. Four last-position logit vectors cover prefill and three decode steps. The reference is eager full-prefix recomputation. The script reports maximum and mean absolute errors and top-1 agreement. Nonfinite differences or a top-1 mismatch cause a nonzero exit. A top-1 match alone does not establish full numerical equivalence. The tiny test also checks FP32 logits with explicit tolerances. This checks internal consistency, not independent Hugging Face parity.

## Original laptop measurements

[Original measurements](windows_baseline.csv) include TTFT, ITL percentiles and decode rates. Batch size 1, 20 generated tokens, one run per case. All latency columns below are **TPOT in milliseconds**. The original scripts had no dedicated warm-up. The new harness above separates these costs and uses repeated trials.

| Prompt tokens | Eager recompute | Eager reuse | Eager KV speedup | Compiled recompute | Compiled reuse |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 125.91 | 58.07 | 2.17× | 8,957.21 | 11,646.08 |
| 128 | 232.22 | 59.53 | 3.90× | 385.95 | 67.12 |
| 512 | 712.64 | 62.42 | 11.42× | 1,406.84 | 150.72 |
| 1,024 | 2,187.46 | 86.76 | 25.21× | 3,227.94 | 123.48 |
| 2,048 | 6,163.96 | 104.73 | 58.85× | 7,633.75 | 263.42 |

At 32 tokens, compiled cached decode had a median interval of 61.98 ms and a mean of 11,646.08 ms. The first compiled recompute TTFT was 136.93 seconds. Treat this row as a startup observation. The log showed three recompilations as the input grew from 32 to 33, the cache changed from empty to populated, and the key tensor's head stride changed from 64 to 2,112 elements. No further recompilation appeared in that log.

To inspect recompilation in Windows CMD, run the following in a fresh process. Disable logging for timing runs.

```cmd
set TORCH_LOGS=recompiles,graph_breaks
python benchmark.py --lengths 32 --runs 1 2> compiler.log
set TORCH_LOGS=
```

The 58.85× result compares two decode policies on one CPU. It excludes prefill and says nothing about end-to-end serving throughput. The implementation handles one sequence at a time, materializes attention scores and projects all input positions to vocabulary logits. Those choices matter when comparing long-prefix recomputation with single-token decode.

## Warmed CPU smoke test

[Linux measurements](linux_smoke.csv) use the real Qwen2.5-0.5B weights, BF16, two CPU threads, Python 3.12 and PyTorch 2.5.1+cu124 running on CPU. The test loaded config.json and model.safetensors directly from disk in place of the Hub loader. The command equivalent after downloading the same checkpoint is:

```sh
OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 python benchmark.py --lengths 128 --tokens 5 --runs 2
```

| Execution | KV reuse | TTFT (ms) | TPOT (ms) | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| Eager | Off | 548.57 | 521.43 | 1.92 |
| Eager | On | 415.86 | 106.34 | 9.40 |
| Compiled | Off | 437.10 | 513.59 | 1.95 |
| Compiled | On | 529.34 | 74.30 | 13.46 |

Compiled cached decode ran 1.43× faster than eager cached decode here. Its TTFT increased by 113.48 ms. There were only eight measured intervals per mode, so treat this as a functional check. The two compiled warm-up requests took about 254 seconds combined. Hardware, software and protocol differ from the Windows run.

All four checked positions had finite differences and matching greedy predictions. Against eager recomputation, maximum / mean absolute logit errors were 0 / 0 for eager cached, 0.46875 / 0.062265 for compiled recomputation and 0.46875 / 0.060725 for compiled cached. Longer, free-running continuations can diverge.

Checkpoint SHA-256 (model.safetensors): 88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342
