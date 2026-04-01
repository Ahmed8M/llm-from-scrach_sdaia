"""
Tests for training utilities: datasets, loss functions, collation.
"""
import torch
import pytest
from functools import partial
from torch.utils.data import DataLoader

from src.training.pretrain import GPTDatasetV1, calc_loss_batch, calc_loss_loader
from src.training.finetune import (
    format_input,
    InstructionDataset,
    custom_collate_fn,
)
from src.model.transformer import GPTModel


# ── GPTDatasetV1 ─────────────────────────────────────────────────────

class TestGPTDatasetV1:

    def test_input_target_offset(self):
        """target[i] must equal the token at position input[i]+1 in the corpus."""
        token_ids = list(range(100))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=10)
        inp, tgt = ds[0]
        # target should be input shifted by 1
        assert torch.equal(inp[1:], tgt[:-1])
        assert tgt[-1].item() == token_ids[10]

    def test_length(self):
        token_ids = list(range(100))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=10)
        # (100 - 10) / 10 = 9 windows
        assert len(ds) == 9

    def test_length_with_stride(self):
        token_ids = list(range(100))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=5)
        expected = len(range(0, 100 - 10, 5))
        assert len(ds) == expected

    def test_shapes(self):
        token_ids = list(range(50))
        ds = GPTDatasetV1(token_ids, max_length=8, stride=4)
        inp, tgt = ds[0]
        assert inp.shape == (8,)
        assert tgt.shape == (8,)

    def test_empty_corpus_too_short(self):
        """Corpus shorter than max_length should produce empty dataset."""
        token_ids = list(range(5))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=5)
        assert len(ds) == 0

    def test_all_windows_cover_correct_spans(self):
        token_ids = list(range(30))
        ds = GPTDatasetV1(token_ids, max_length=10, stride=10)
        for i in range(len(ds)):
            inp, tgt = ds[i]
            start = i * 10
            assert inp[0].item() == start
            assert tgt[0].item() == start + 1


# ── calc_loss_batch / calc_loss_loader ───────────────────────────────

class TestLossFunctions:

    def test_calc_loss_batch_returns_scalar(self, tiny_model, tiny_cfg):
        B, T = 2, 10
        inp = torch.randint(0, tiny_cfg["vocab_size"], (B, T))
        tgt = torch.randint(0, tiny_cfg["vocab_size"], (B, T))
        loss = calc_loss_batch(inp, tgt, tiny_model, "cpu")
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_calc_loss_loader_empty(self, tiny_model):
        empty_dl = DataLoader([], batch_size=1)
        loss = calc_loss_loader(empty_dl, tiny_model, "cpu")
        assert loss != loss  # NaN check

    def test_calc_loss_loader_with_num_batches(self, tiny_model, tiny_cfg):
        token_ids = list(range(200))
        ds = GPTDatasetV1(token_ids[:tiny_cfg["vocab_size"]], max_length=10, stride=10)
        dl = DataLoader(ds, batch_size=2)
        loss = calc_loss_loader(dl, tiny_model, "cpu", num_batches=2)
        assert isinstance(loss, float)
        assert loss > 0


# ── format_input ─────────────────────────────────────────────────────

class TestFormatInput:

    def test_instruction_only(self):
        entry = {"instruction": "Write a poem", "input": ""}
        result = format_input(entry)
        assert "### Instruction:" in result
        assert "Write a poem" in result
        assert "### Input:" not in result

    def test_instruction_with_input(self):
        entry = {"instruction": "Translate", "input": "Hello"}
        result = format_input(entry)
        assert "### Instruction:" in result
        assert "### Input:" in result
        assert "Hello" in result

    def test_no_input_key(self):
        entry = {"instruction": "Write a poem"}
        result = format_input(entry)
        assert "### Instruction:" in result


# ── custom_collate_fn ────────────────────────────────────────────────

class TestCustomCollateFn:

    def test_output_shapes_match(self):
        batch = [[1, 2, 3, 4], [1, 2]]
        inputs, targets = custom_collate_fn(batch, pad_token_id=0)
        assert inputs.shape == targets.shape

    def test_padding_applied(self):
        batch = [[1, 2, 3], [1, 2, 3, 4, 5]]
        inputs, targets = custom_collate_fn(batch, pad_token_id=0)
        # Shorter sequence should be padded
        assert inputs.shape[1] == targets.shape[1]

    def test_ignore_index_in_targets(self):
        batch = [[1, 2], [1, 2, 3, 4]]
        _, targets = custom_collate_fn(batch, pad_token_id=0, ignore_index=-100)
        # Padded positions in the shorter item should have ignore_index
        assert (targets == -100).any()

    def test_allowed_max_length_truncates(self):
        batch = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
        inputs, targets = custom_collate_fn(batch, pad_token_id=0,
                                            allowed_max_length=5)
        assert inputs.shape[1] == 5
        assert targets.shape[1] == 5

    def test_device_parameter(self):
        batch = [[1, 2, 3]]
        inputs, targets = custom_collate_fn(batch, pad_token_id=0, device="cpu")
        assert inputs.device == torch.device("cpu")


# ── InstructionDataset ───────────────────────────────────────────────

class TestInstructionDataset:

    def test_length(self, trained_tokenizer):
        data = [
            {"instruction": "Write", "input": "", "output": "poem"},
            {"instruction": "Explain", "input": "", "output": "meaning"},
        ]
        ds = InstructionDataset(data, trained_tokenizer)
        assert len(ds) == 2

    def test_items_are_int_lists(self, trained_tokenizer):
        data = [{"instruction": "Write", "input": "", "output": "poem"}]
        ds = InstructionDataset(data, trained_tokenizer)
        item = ds[0]
        assert isinstance(item, list)
        assert all(isinstance(i, int) for i in item)
