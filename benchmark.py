import time
import numpy as np
import torch

from weights import load
from model import QwenModel


torch.manual_seed(42)

model_name = "Qwen/Qwen2.5-0.5B"
max_new_tokens = 20

weights, config = load(model_name)
model = QwenModel(weights, config)
compiled_forward = torch.compile(model.forward)

context_lengths = [32, 128, 512, 1024, 2048]

for length in context_lengths:

    prompt_ids = torch.randint(
        0, config["vocab_size"], (1, length)
    )

    print(f"\nContext length: {length}")

    for use_cache in [False, True]:

        model.reset_cache()

        input_ids = prompt_ids
        current_input = input_ids
        itl_list = []

        t_start = time.perf_counter()

        for i in range(max_new_tokens):

            logits = compiled_forward(current_input)
            last_logit = logits[:, -1, :]
            index = torch.argmax(last_logit[0]).item()
            next_token = torch.tensor([[index]])

            t_now = time.perf_counter()

            if i == 0:
                ttft = (t_now - t_start) * 1000
            else:
                itl_list.append((t_now - t_prev) * 1000)

            t_prev = t_now

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if use_cache:
                current_input = next_token
            else:
                model.reset_cache()
                current_input = input_ids

        tpot = np.mean(itl_list)

        print(f"\nKV Cache: {use_cache}")
        print(f"TTFT: {ttft:.2f} ms")
        print(f"TPOT: {tpot:.2f} ms")
        print(f"P50: {np.percentile(itl_list, 50):.2f} ms")
        print(f"P95: {np.percentile(itl_list, 95):.2f} ms")
        print(f"P99: {np.percentile(itl_list, 99):.2f} ms")
        print(f"Decode: {1000 / tpot:.2f} tok/s")

        if not use_cache:
            baseline = tpot
        else:
            print(f"Speedup: {baseline / tpot:.2f}x")