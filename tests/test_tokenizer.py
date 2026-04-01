"""
Tests for BPE Tokenizer and Arabic normalization.
"""
import os
import json
import tempfile
import pytest

from src.tokenizer.bpe_tokenizer import (
    BPETokenizerArabic,
    normalize_arabic,
    ARABIC_DIACRITICS,
    ALEF_VARIANTS,
)


# ── normalize_arabic ─────────────────────────────────────────────────

class TestNormalizeArabic:

    def test_removes_diacritics(self):
        # fathah, dammah, kasrah on baa
        text = "\u0628\u064e\u0633\u064f\u0645\u0650"
        result = normalize_arabic(text, remove_diacritics=True)
        assert not ARABIC_DIACRITICS.search(result)
        assert "\u0628" in result  # base letter preserved

    def test_preserves_diacritics_when_disabled(self):
        text = "\u0628\u064e"
        result = normalize_arabic(text, remove_diacritics=False)
        assert "\u064e" in result

    def test_alef_unification(self):
        # alef with hamza above (أ), alef with hamza below (إ), alef madda (آ)
        text = "أحمد إبراهيم آمن"
        result = normalize_arabic(text, normalize_alef=True)
        for variant in ALEF_VARIANTS:
            assert variant not in result
        assert "ا" in result

    def test_alef_preserved_when_disabled(self):
        text = "أحمد"
        result = normalize_arabic(text, normalize_alef=False)
        assert "أ" in result

    def test_empty_string(self):
        assert normalize_arabic("") == ""

    def test_english_passthrough(self):
        text = "Hello World"
        assert normalize_arabic(text) == text

    def test_mixed_arabic_english(self):
        text = "Hello أحمد World"
        result = normalize_arabic(text)
        assert "Hello" in result
        assert "World" in result


# ── BPETokenizerArabic ───────────────────────────────────────────────

class TestBPETokenizer:

    def test_train_creates_vocab(self, trained_tokenizer):
        assert trained_tokenizer.vocab_size_total > 256
        assert trained_tokenizer.vocab_size_total <= 400 + 1  # +1 for special token

    def test_train_creates_merges(self, trained_tokenizer):
        assert len(trained_tokenizer.bpe_merges) > 0

    def test_special_token_registered(self, trained_tokenizer):
        assert "<|endoftext|>" in trained_tokenizer.special_tokens

    def test_encode_returns_list_of_ints(self, trained_tokenizer):
        ids = trained_tokenizer.encode("مرحبا")
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)

    def test_encode_decode_roundtrip_arabic(self, trained_tokenizer):
        text = "الذكاء الاصطناعي"
        # normalize first since the tokenizer normalizes internally
        normalized = normalize_arabic(text)
        ids = trained_tokenizer.encode(text)
        decoded = trained_tokenizer.decode(ids)
        assert decoded == normalized

    def test_encode_decode_roundtrip_english(self, trained_tokenizer):
        text = "Machine learning"
        ids = trained_tokenizer.encode(text)
        decoded = trained_tokenizer.decode(ids)
        assert decoded == text

    def test_encode_decode_roundtrip_mixed(self, trained_tokenizer):
        text = "AI الذكاء"
        normalized = normalize_arabic(text)
        ids = trained_tokenizer.encode(text)
        decoded = trained_tokenizer.decode(ids)
        assert decoded == normalized

    def test_encode_empty_string(self, trained_tokenizer):
        ids = trained_tokenizer.encode("")
        assert ids == []

    def test_encode_special_token(self, trained_tokenizer):
        eos_id = trained_tokenizer.special_tokens["<|endoftext|>"]
        ids = trained_tokenizer.encode("hello<|endoftext|>world")
        assert eos_id in ids

    def test_decode_empty_list(self, trained_tokenizer):
        assert trained_tokenizer.decode([]) == ""

    def test_decode_unknown_token_id(self, trained_tokenizer):
        # Should not crash; uses b"?" for unknown
        result = trained_tokenizer.decode([999999])
        assert isinstance(result, str)

    def test_merges_reduce_token_count(self, trained_tokenizer):
        text = "الذكاء الاصطناعي يغير العالم"
        ids = trained_tokenizer.encode(text)
        raw_bytes = list(normalize_arabic(text).encode("utf-8"))
        # BPE should produce fewer tokens than raw bytes
        assert len(ids) < len(raw_bytes)

    def test_save_and_load_roundtrip(self, trained_tokenizer):
        text = "الذكاء الاصطناعي"
        ids_before = trained_tokenizer.encode(text)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            trained_tokenizer.save(path)

            loaded = BPETokenizerArabic()
            loaded.load(path)

            ids_after = loaded.encode(text)
            assert ids_before == ids_after
            assert loaded.vocab_size_total == trained_tokenizer.vocab_size_total
            assert loaded.special_tokens == trained_tokenizer.special_tokens
        finally:
            os.unlink(path)

    def test_save_produces_valid_json(self, trained_tokenizer):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name
        try:
            trained_tokenizer.save(path)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert "vocab" in data
            assert "bpe_merges" in data
            assert "special_tokens" in data
        finally:
            os.unlink(path)

    def test_train_on_short_text(self):
        tok = BPETokenizerArabic()
        tok.train("ab", vocab_size=300)
        # Should not crash; vocab is at least 256 bytes
        assert tok.vocab_size_total >= 256

    def test_vocab_size_total_property(self, trained_tokenizer):
        assert trained_tokenizer.vocab_size_total == len(trained_tokenizer.vocab)
