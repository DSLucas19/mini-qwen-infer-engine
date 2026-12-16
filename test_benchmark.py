"""Exercise the real engine with small random weights, without a model download."""
import sys
import torch
from benchmark import QwenModel, check, generate, measure


def tiny_model():
    config = dict(num_hidden_layers=1, hidden_size=16, num_attention_heads=4,
                  num_key_value_heads=2, rope_theta=10000, rms_norm_eps=1e-6)
    weights = {"model.embed_tokens.weight": torch.randn(64, 16),
               "model.norm.weight": torch.ones(16)}
    shapes = {"input_layernorm": (16,), "post_attention_layernorm": (16,),
              "self_attn.q_proj": (16, 16), "self_attn.k_proj": (8, 16),
              "self_attn.v_proj": (8, 16), "self_attn.o_proj": (16, 16),
              "mlp.gate_proj": (32, 16), "mlp.up_proj": (32, 16),
              "mlp.down_proj": (16, 32)}
    for name, shape in shapes.items():
        weights[f"model.layers.0.{name}.weight"] = torch.randn(*shape) * 0.2
    return QwenModel(weights, config)


def test_benchmark(backend="eager"):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = tiny_model()
    prompt = torch.arange(8).view(1, 8)
    suffix = torch.tensor([[8, 9, 10, 11]])
    compiled = torch.compile(model.forward, backend=backend)
    assert check(model, compiled, prompt, suffix)
    outputs = []
    for fn, reuse in [(model.forward, False), (compiled, True)]:
        _, gaps, scores = generate(model, fn, prompt, 4, reuse, suffix)
        assert len(gaps) == 3 and model.layers[0].attention.past_k is None
        outputs.append(torch.cat(scores))
    torch.testing.assert_close(*outputs, atol=1e-5, rtol=1e-4)
    rows = list(measure(model, compiled, prompt, 4, 2))
    assert len(rows) == 4
    for row in rows:
        assert row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
        assert row["tpot_ms"] > 0 and row["ttft_ms"] > 0
        if not row["cache"]:
            assert row["kv_speedup"] == 1
        if row["mode"] == "eager":
            assert row["vs_eager"] == 1


if __name__ == "__main__":
    test_benchmark("inductor" if "--inductor" in sys.argv else "eager")
    print("PASS")
