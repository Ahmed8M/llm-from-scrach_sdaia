"""
Tests for error analysis utilities and perplexity metric.
"""
import json
import math
import tempfile
import pytest
import torch
from torch.utils.data import DataLoader

from src.evaluation.error_analysis import detect_repetition, detect_language
from src.evaluation.metrics import calculate_perplexity
from src.training.pretrain import GPTDatasetV1
from src.model.transformer import GPTModel


# ── detect_repetition ────────────────────────────────────────────────

class TestDetectRepetition:

    def test_no_repetition(self):
        text = "one two three four five six"
        assert detect_repetition(text, n=3) == 0.0

    def test_full_repetition(self):
        text = "a b c a b c a b c"
        score = detect_repetition(text, n=3)
        assert score > 0.0

    def test_short_text_below_n(self):
        text = "one two"
        assert detect_repetition(text, n=3) == 0.0

    def test_empty_string(self):
        assert detect_repetition("", n=3) == 0.0

    def test_single_word(self):
        assert detect_repetition("hello", n=3) == 0.0

    def test_all_same_words(self):
        text = "the the the the the"
        score = detect_repetition(text, n=2)
        assert score > 0.0

    def test_bigram_repetition(self):
        text = "hello world hello world hello world"
        score = detect_repetition(text, n=2)
        assert score > 0.0


# ── detect_language ──────────────────────────────────────────────────

class TestDetectLanguage:

    def test_arabic_text(self):
        lang, ratio = detect_language("مرحبا بكم في العالم")
        assert lang == "arabic"
        assert ratio > 0.7

    def test_english_text(self):
        lang, ratio = detect_language("Hello World from Python")
        assert lang == "english"
        assert ratio < 0.3

    def test_mixed_text(self):
        lang, ratio = detect_language("Hello مرحبا World عالم")
        assert lang == "mixed"
        assert 0.3 <= ratio <= 0.7

    def test_empty_text(self):
        lang, ratio = detect_language("")
        assert lang == "empty"
        assert ratio == 0.0

    def test_numbers_only(self):
        lang, ratio = detect_language("12345 67890")
        assert lang == "empty"

    def test_pure_arabic(self):
        lang, ratio = detect_language("بسم الله الرحمن الرحيم")
        assert lang == "arabic"
        assert ratio == 1.0


# ── calculate_perplexity ─────────────────────────────────────────────

class TestCalculatePerplexity:

    def test_perplexity_is_exp_of_loss(self, tiny_model, tiny_cfg):
        token_ids = list(range(tiny_cfg["vocab_size"]))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=10)
        dl = DataLoader(ds, batch_size=2)

        ppl, loss = calculate_perplexity(tiny_model, dl, "cpu")
        assert pytest.approx(ppl, rel=1e-4) == math.exp(loss)

    def test_perplexity_positive(self, tiny_model, tiny_cfg):
        token_ids = list(range(tiny_cfg["vocab_size"]))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=10)
        dl = DataLoader(ds, batch_size=2)

        ppl, loss = calculate_perplexity(tiny_model, dl, "cpu")
        assert ppl > 0
        assert loss > 0
