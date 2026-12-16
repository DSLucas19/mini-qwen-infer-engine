import torch
import time

def forward(x):
    return torch.relu(x * 2 + 1)

x = torch.randn(1000, 1000)

compiled_forward = torch.compile(forward)

for i in range(5):
    start = time.perf_counter()
    y = compiled_forward(x)
    end = time.perf_counter()

    print(f"Run {i}: {(end - start) * 1000:.3f} ms")