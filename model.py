import torch
from embedding import Embedding
from decoder import TransformerBlock
from rmsnorm import RMSNorm
from linear import Linear

class QwenModel:
    def __init__(self, weights, config):
        self.embedding = Embedding(weights["model.embed_tokens.weight"])
        self.final_norm = RMSNorm(
            weights["model.norm.weight"],
            config["rms_norm_eps"]
        )
        self.lm_head = Linear(weights["model.embed_tokens.weight"])
        self.layers = []
        for i in range(config["num_hidden_layers"]):
            block = TransformerBlock(weights, config, i)
            self.layers.append(block)
    def forward(self, input_ids: torch.Tensor):
        x = self.embedding.forward(input_ids)
        for block in self.layers:
            x = block.forward(x)
        x = self.final_norm.forward(x)
        x = self.lm_head.forward(x)
        return x
    
    def reset_cache(self):
        for block in self.layers:
            block.attention.reset_cache()

