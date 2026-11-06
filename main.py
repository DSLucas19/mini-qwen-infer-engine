import torch
from model import ModelRunner
from tokenizer import Tokenizer

model = ModelRunner("Qwen/Qwen2.5-0.5B")
tokenizer = Tokenizer("Qwen/Qwen2.5-0.5B")

max_new_token = 20
prompt = "Hello, my name is Lucas"
input_ids = tokenizer.encode(prompt)
new_token = 0

while new_token < max_new_token:
    new_token += 1
    batch_size = input_ids.shape[0]
    logits = model.forward(input_ids)
    last_logits = logits[:,-1,:]
    next_token_id = torch.argmax(last_logits, dim=-1).reshape(batch_size,1)
    if next_token_id[0][-1] == tokenizer.eos_token_id:
        break
    input_ids = torch.cat([input_ids, next_token_id], dim=1)


text = tokenizer.decode(input_ids[0])

print(text)