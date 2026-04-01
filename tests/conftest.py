"""
Shared fixtures for the test suite.
"""
import sys, os
import pytest
import torch

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tokenizer.bpe_tokenizer import BPETokenizerArabic
from src.model.transformer import GPTModel


# ── Tiny model config (fast tests) ──────────────────────────────────

TINY_CFG = {
    "vocab_size": 256,
    "context_length": 32,
    "emb_dim": 64,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


@pytest.fixture
def tiny_cfg():
    return TINY_CFG.copy()


@pytest.fixture
def tiny_model(tiny_cfg):
    torch.manual_seed(42)
    return GPTModel(tiny_cfg)


@pytest.fixture
def trained_tokenizer():
    """A small BPE tokenizer trained on a short Arabic + English corpus."""
    corpus = (
        "الذكاء الاصطناعي يغير العالم بسرعة كبيرة.\n" * 50
        + "بسم الله الرحمن الرحيم\n" * 50
        + "Machine learning models require data.\n" * 50
    )
    tok = BPETokenizerArabic()
    tok.train(corpus, vocab_size=400, allowed_special={"<|endoftext|>"})
    return tok
