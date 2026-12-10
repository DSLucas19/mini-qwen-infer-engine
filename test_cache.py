import torch
from weights import load
from model import QwenModel
from tokenizer import Tokenizer

model_name = "Qwen/Qwen2.5-0.5B"

weights, config = load(model_name)
model = QwenModel(weights, config)
tokenizer = Tokenizer(model_name)

input_ids = tokenizer.encode("Artificial intelligence is interesting")

model.reset_cache()

with torch.inference_mode():
    full_logits = model.forward(input_ids)
    full_last_logits = full_logits[:,-1,:]

model.reset_cache()

prefill_input = input_ids[:,:-1]
decode_input = input_ids[:,-1:]

with torch.inference_mode():
    model.forward(prefill_input)
    cached_logits = model.forward(decode_input)
    cached_last_logits = cached_logits[:,-1,:]

    diff = (full_last_logits - cached_last_logits).abs()

    print("Max error:", diff.max().item())
    print("Mean error:", diff.mean().item())
    print("Full prediction:", full_last_logits.argmax(dim=-1))
    print("Cached prediction:", cached_last_logits.argmax(dim=-1))