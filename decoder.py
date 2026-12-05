import torch
from attention import Attention
from rmsnorm import RMSNorm
from mlp import MLP

class TransformerBlock:
    def __init__(self, weights, config, layer=0):
        p = f"model.layers.{layer}."

        self.input_norm = RMSNorm(
            weights[p + "input_layernorm.weight"],
            config["rms_norm_eps"]
        )

        self.attention = Attention(weights, config, layer)

        self.post_attention_norm = RMSNorm(
            weights[p + "post_attention_layernorm.weight"],
            config["rms_norm_eps"]
        )

        self.mlp = MLP(weights, layer)
    
    def forward(self, x: torch.Tensor):
        residual = x
        x = self.input_norm.forward(x)
        x = self.attention.forward(x)
        x = x + residual
        residual = x
        x = self.post_attention_norm.forward(x)
        x = self.mlp.forward(x)
        x = x + residual
        return x