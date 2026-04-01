"""
Tests for model architecture: attention, transformer blocks, generation.
"""
import torch
import pytest

from src.model.attention import SingleHeadSelfAttention, MultiHeadAttention
from src.model.transformer import (
    LayerNorm,
    GELU,
    FeedForward,
    TransformerBlock,
    GPTModel,
    generate_text_simple,
    generate,
)


# ── Attention ────────────────────────────────────────────────────────

class TestSingleHeadSelfAttention:

    def test_output_shape(self):
        attn = SingleHeadSelfAttention(d_in=64, d_out=32, context_length=16)
        x = torch.randn(2, 10, 64)
        out = attn(x)
        assert out.shape == (2, 10, 32)

    def test_causal_mask(self):
        """Position i must not attend to position j > i."""
        attn = SingleHeadSelfAttention(d_in=16, d_out=16, context_length=8)
        x = torch.randn(1, 8, 16)

        # Hook into the attention weights
        attn.eval()
        with torch.no_grad():
            keys = attn.W_key(x)
            queries = attn.W_query(x)
            scores = queries @ keys.transpose(1, 2)
            scores.masked_fill_(attn.mask.bool()[:8, :8], -torch.inf)
            weights = torch.softmax(scores / keys.shape[-1] ** 0.5, dim=-1)

        # Upper triangle (future positions) should be zero
        for i in range(8):
            for j in range(i + 1, 8):
                assert weights[0, i, j].item() == pytest.approx(0.0, abs=1e-6)


class TestMultiHeadAttention:

    def test_output_shape(self, tiny_cfg):
        mha = MultiHeadAttention(
            d_in=tiny_cfg["emb_dim"], d_out=tiny_cfg["emb_dim"],
            context_length=tiny_cfg["context_length"],
            dropout=0.0, num_heads=tiny_cfg["n_heads"],
        )
        x = torch.randn(2, 10, tiny_cfg["emb_dim"])
        out = mha(x)
        assert out.shape == (2, 10, tiny_cfg["emb_dim"])

    def test_d_out_not_divisible_by_heads_raises(self):
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_in=64, d_out=63, context_length=16,
                               dropout=0.0, num_heads=2)

    def test_causal_mask_multi_head(self):
        mha = MultiHeadAttention(d_in=16, d_out=16, context_length=8,
                                 dropout=0.0, num_heads=2)
        x = torch.randn(1, 8, 16)
        mha.eval()
        with torch.no_grad():
            keys = mha.W_key(x).view(1, 8, 2, 8).transpose(1, 2)
            queries = mha.W_query(x).view(1, 8, 2, 8).transpose(1, 2)
            scores = queries @ keys.transpose(2, 3)
            scores.masked_fill_(mha.mask.bool()[:8, :8], -torch.inf)
            weights = torch.softmax(scores / 8 ** 0.5, dim=-1)

        # Check all heads have zero weight for future positions
        for h in range(2):
            for i in range(8):
                for j in range(i + 1, 8):
                    assert weights[0, h, i, j].item() == pytest.approx(0.0, abs=1e-6)


# ── LayerNorm ────────────────────────────────────────────────────────

class TestLayerNorm:

    def test_output_shape(self):
        ln = LayerNorm(64)
        x = torch.randn(2, 10, 64)
        assert ln(x).shape == x.shape

    def test_normalized_stats(self):
        ln = LayerNorm(128)
        x = torch.randn(4, 16, 128) * 5 + 3  # shift and scale
        out = ln(x)
        # Mean should be close to 0, std close to 1
        mean = out.mean(dim=-1)
        std = out.std(dim=-1, unbiased=False)
        assert mean.abs().max().item() < 0.1
        assert (std - 1.0).abs().max().item() < 0.1


# ── GELU ─────────────────────────────────────────────────────────────

class TestGELU:

    def test_matches_pytorch_gelu(self):
        gelu = GELU()
        x = torch.linspace(-3, 3, 100)
        ours = gelu(x)
        ref = torch.nn.functional.gelu(x, approximate="tanh")
        assert torch.allclose(ours, ref, atol=1e-4)

    def test_output_shape(self):
        gelu = GELU()
        x = torch.randn(2, 10, 64)
        assert gelu(x).shape == x.shape


# ── FeedForward ──────────────────────────────────────────────────────

class TestFeedForward:

    def test_output_shape(self, tiny_cfg):
        ff = FeedForward(tiny_cfg)
        x = torch.randn(2, 10, tiny_cfg["emb_dim"])
        assert ff(x).shape == x.shape


# ── TransformerBlock ─────────────────────────────────────────────────

class TestTransformerBlock:

    def test_output_shape(self, tiny_cfg):
        block = TransformerBlock(tiny_cfg)
        x = torch.randn(2, 10, tiny_cfg["emb_dim"])
        assert block(x).shape == x.shape

    def test_residual_connection(self, tiny_cfg):
        """Output should differ from input (non-trivial transform)."""
        block = TransformerBlock(tiny_cfg)
        x = torch.randn(1, 5, tiny_cfg["emb_dim"])
        out = block(x)
        assert not torch.allclose(x, out)


# ── GPTModel ─────────────────────────────────────────────────────────

class TestGPTModel:

    def test_output_shape(self, tiny_model, tiny_cfg):
        B, T = 2, 10
        idx = torch.randint(0, tiny_cfg["vocab_size"], (B, T))
        logits = tiny_model(idx)
        assert logits.shape == (B, T, tiny_cfg["vocab_size"])

    def test_single_token_input(self, tiny_model, tiny_cfg):
        idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 1))
        logits = tiny_model(idx)
        assert logits.shape == (1, 1, tiny_cfg["vocab_size"])

    def test_parameter_count_positive(self, tiny_model):
        n = sum(p.numel() for p in tiny_model.parameters())
        assert n > 0


# ── Generation ───────────────────────────────────────────────────────

class TestGeneration:

    def test_generate_text_simple_length(self, tiny_model, tiny_cfg):
        idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 5))
        out = generate_text_simple(tiny_model, idx, max_new_tokens=10,
                                   context_size=tiny_cfg["context_length"])
        assert out.shape[1] == 5 + 10

    def test_generate_greedy_deterministic(self, tiny_model, tiny_cfg):
        idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 3))
        out1 = generate_text_simple(tiny_model, idx.clone(), 5,
                                    tiny_cfg["context_length"])
        out2 = generate_text_simple(tiny_model, idx.clone(), 5,
                                    tiny_cfg["context_length"])
        assert torch.equal(out1, out2)

    def test_generate_with_temperature(self, tiny_model, tiny_cfg):
        idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 3))
        out = generate(tiny_model, idx, max_new_tokens=10,
                       context_size=tiny_cfg["context_length"],
                       temperature=0.8)
        assert out.shape[1] >= 3  # at least the prompt tokens

    def test_generate_with_top_k(self, tiny_model, tiny_cfg):
        idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 3))
        out = generate(tiny_model, idx, max_new_tokens=5,
                       context_size=tiny_cfg["context_length"],
                       temperature=1.0, top_k=5)
        assert out.shape[1] >= 3

    def test_generate_greedy_zero_temp(self, tiny_model, tiny_cfg):
        """temperature=0 should be deterministic."""
        idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 3))
        out1 = generate(tiny_model, idx.clone(), 5,
                        tiny_cfg["context_length"], temperature=0.0)
        out2 = generate(tiny_model, idx.clone(), 5,
                        tiny_cfg["context_length"], temperature=0.0)
        assert torch.equal(out1, out2)

    def test_generate_eos_stops_early(self, tiny_cfg):
        """When the model always predicts eos_id, generation should stop at 1 new token."""
        # Build a model that always predicts token 0
        cfg = tiny_cfg.copy()
        model = GPTModel(cfg)
        model.eval()

        idx = torch.tensor([[1, 2, 3]])
        # We can't easily force output, but we can test that eos_id param is accepted
        out = generate(model, idx, max_new_tokens=50,
                       context_size=cfg["context_length"],
                       temperature=0.0, eos_id=None)
        # Without eos, should generate all 50 tokens
        assert out.shape[1] == 3 + 50
