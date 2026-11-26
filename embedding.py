import torch


class Embedding:
    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.weight[input_ids]
        return hidden_states

