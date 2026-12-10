
import torch
from linear import Linear

class Attention:
    def __init__(self, weights, config, layer=0):
        p = f"model.layers.{layer}.self_attn."

        self.q_proj = Linear(weights[p + "q_proj.weight"], weights.get(p + "q_proj.bias"))
        self.k_proj = Linear(weights[p + "k_proj.weight"], weights.get(p + "k_proj.bias"))
        self.v_proj = Linear(weights[p + "v_proj.weight"], weights.get(p + "v_proj.bias"))
        self.o_proj = Linear(weights[p + "o_proj.weight"], weights.get(p + "o_proj.bias"))

        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        self.head_dim = config["hidden_size"] // self.num_heads
        self.rope_theta = config["rope_theta"]

        self.past_k = None
        self.past_v = None

    def _apply_rope(self, x, offset=0):  # CHANGED
        T, D = x.shape[2], x.shape[3]
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))

        # CHANGED
        t = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)

        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(x.dtype)[None, None, :, :]
        sin = emb.sin().to(x.dtype)[None, None, :, :]
        x1 = x[..., : D // 2]
        x2 = x[..., D // 2 :]
        rotated = torch.cat((-x2, x1), dim=-1)
        return x * cos + rotated * sin

    def reset_cache(self):
        self.past_k = None
        self.past_v = None

    def forward(self, hidden_states):
        B, T, _ = hidden_states.shape

        q = self.q_proj.forward(hidden_states)
        k = self.k_proj.forward(hidden_states)
        v = self.v_proj.forward(hidden_states)

        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        offset = 0 if self.past_k is None else self.past_k.size(2)

        q = self._apply_rope(q, offset)
        k = self._apply_rope(k, offset)

        if self.past_k is None:
            self.past_k = k
            self.past_v = v
        else:
            self.past_k = torch.cat([self.past_k, k], dim=2)
            self.past_v = torch.cat([self.past_v, v], dim=2)

        k = self.past_k
        v = self.past_v

        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        q_pos = torch.arange(offset, offset + T, device=scores.device)
        k_pos = torch.arange(k.size(2), device=scores.device)
        mask = q_pos[:, None] >= k_pos[None, :]

        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj.forward(out)
