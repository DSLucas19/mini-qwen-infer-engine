
import torch

class Linear:
    def __init__(self, weight: torch.Tensor, bias=None):
        self.weight = weight
        self.bias = bias

    def forward(self, hidden_states: torch.Tensor):
        output = hidden_states @ self.weight.T
        if self.bias is not None:
            output = output + self.bias
        return output
