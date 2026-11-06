from transformers import AutoModelForCausalLM
import torch

class ModelRunner:
    def __init__(self, model_name, dtype = "auto", device="cpu"):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype = dtype
        )

        self.device = device
        self.model.to(device)
        self.model.eval()


    def forward(self, input_ids):
        with torch.no_grad():
            input_ids = input_ids.to(self.device)
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits

        return logits