import torch

def argmax(x: torch.Tensor):
    max_value = x[0]
    max_index = 0
    for i, value in enumerate(x):
        if value > max_value:
            max_value = value
            max_index = i
    return max_index
        