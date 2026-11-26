import torch


class RMSNorm:
    def __init__(self, weight: torch.Tensor, eps: float):
        self.weight = weight
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        squared = hidden_states**2
        mean_squared = squared.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(mean_squared + self.eps)
        hidden_states = hidden_states/rms
        output = hidden_states * self.weight
        return output

norm = RMSNorm(torch.ones(2), 0.0)
x = torch.tensor([[3.0, 4.0]])
print(norm.forward(x))