import torch
from linear import Linear 

class MLP:
    def __init__(self, weights, layer=0):
        p = f"model.layers.{layer}.mlp."
        self.gate_proj = Linear(weights[p + "gate_proj.weight"])
        self.up_proj = Linear(weights[p + "up_proj.weight"])
        self.down_proj = Linear(weights[p + "down_proj.weight"])

    def forward(self, x: torch.Tensor):
        gate = self.gate_proj.forward(x)
        up = self.up_proj.forward(x)
        gate = torch.nn.functional.silu(gate)
        hidden = gate * up
        down = self.down_proj.forward(hidden)
        return down