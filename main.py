import torch
from weights import load
from model import QwenModel
from sampling import argmax
from tokenizer import Tokenizer

model_name = "Qwen/Qwen2.5-0.5B"
max_new_tokens = 20
weights, config = load(model_name)

model = QwenModel(weights, config)
tokenizer = Tokenizer(model_name)

prompt = """
Artificial intelligence has become an important part of modern
technology. Large language models can understand text, generate
code, and solve complex problems. However, running these models
requires significant computational resources and memory.

One of the most important challenges in language model inference
is reducing the cost of generating new tokens. Instead of
recomputing the entire sequence every time, modern inference
engines reuse previously computed information.

This technique is known as
"""
input_ids = tokenizer.encode(prompt)
current_input = input_ids

for _ in range(max_new_tokens):
    logits = model.forward(current_input)
    last_logit = logits[:,-1,:]
    index = argmax(last_logit[0])
    if index == tokenizer.eos_token_id:
        break
    next_token = torch.tensor([[index]])
    input_ids = torch.cat([input_ids, next_token], dim=1)
    current_input = next_token

output = tokenizer.decode(input_ids[0])
print(output)