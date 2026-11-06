from transformers import AutoTokenizer
import torch

class Tokenizer:
    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.eos_token_id = self.tokenizer.eos_token_id

    def encode(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer(
            text,
            return_tensors = "pt"
        )

        input_ids = encoded["input_ids"]

        return input_ids


    def decode(self, token_ids: torch.Tensor) -> str:
        text = self.tokenizer.decode(token_ids)

        return text