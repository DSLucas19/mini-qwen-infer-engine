import os
import json
from huggingface_hub import snapshot_download
from safetensors import safe_open

def load(model_name):
    os.environ["HF_HUB_OFFLINE"] = "1"
    path = snapshot_download(model_name)
    weight = {}
    with open(f"{path}/config.json", "r", encoding="utf-8") as f_cfg:
        config = json.load(f_cfg)
    
    with safe_open(f"{path}/model.safetensors", "pt") as f:
        tensor = f.keys()
        for key in tensor:
            t = f.get_tensor(key)
            weight[key] = t
            print(key, t.shape, t.dtype)
    return weight, config

if __name__ == "__main__":
    pass
