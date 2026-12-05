import torch
from weights import load
from model import QwenModel
from sampling import argmax
from tokenizer import Tokenizer

model_name = "Qwen/Qwen2.5-0.5B"
max_new_tokens = 200
weights, config = load(model_name)

model = QwenModel(weights, config)
tokenizer = Tokenizer(model_name)

prompt = "Hello my name is"
input_ids = tokenizer.encode(prompt)

for _ in range(max_new_tokens):
    logits = model.forward(input_ids)
    last_logit = logits[:,-1,:]
    index = argmax(last_logit[0])
    if index == tokenizer.eos_token_id:
        break
    next_token = torch.tensor([[index]])
    input_ids = torch.cat([input_ids, next_token], dim=1)

output = tokenizer.decode(input_ids[0])
print(output)