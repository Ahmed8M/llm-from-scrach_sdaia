# Arabic GPT from Scratch

A decoder-only Transformer (GPT) implemented entirely from scratch in PyTorch,
pretrained on Arabic text and fine-tuned to follow instructions.

**Project:** Build Your Own GPT from Scratch, 
**by:** Ahmed Alkuraydis


## Architecture

| Parameter | Value |
|:----------|:------|
| Layers | 8 |
| Attention Heads | 8 |
| Embedding Dim | 512 |
| Context Length | 512 |
| Vocab Size | ~10,000 (BPE) |
| Parameters | ~35M |

Follows Raschka's GPTModel (ch04): Pre-LayerNorm blocks, GELU activation,
learned positional embeddings, causal attention masking.

## Datasets

### Pretraining Data (`data/pretrain/data.txt`)
- ~4.5 MB of classical Arabic poetry in plain text (UTF-8)
- ~600,000 tokens after BPE tokenization
- Used for next-token prediction (unsupervised pretraining)

### Fine-tuning Data (`data/finetune/sft_data.json`)
- 200 instruction-response pairs in Alpaca format (`instruction`, `input`, `output`)
- Tasks: writing Arabic poetry (love, parting, wisdom, praise, etc.) and explaining poetry verses
- Split: 85% train, 10% test, 5% validation

## Arabic-Specific Design Decisions

### Tokenization
- **Byte-level BPE**: 256 UTF-8 byte tokens as base (Arabic = 2 bytes/char)
- **Diacritics removal**: Tashkeel stripped to reduce sparsity
- **Alef normalization**: Hamza variants unified to bare alef (ا)
- **Vocab size ~10,000**: Balances Arabic morphological richness vs data scarcity

### Linguistic Rationale
Arabic's rich morphology (root + pattern system) generates many surface forms per root.
Byte-level BPE captures subword regularities across these forms without explicit
morphological analysis. Diacritics removal is pragmatic: modern Arabic text rarely
includes tashkeel, so including it would fragment the vocabulary.


## Known Limitations

- **Small model**: 35M parameters is tiny compared to production LLMs
- **Limited data**: ~4.5MB corpus leads to overfitting with longer training
- **No morphological awareness**: BPE treats Arabic as byte sequences
- **Repetition**: Common failure mode in small language models

## Future Work

- Fine-tune on Minimalist Program syntactic annotation data (MP derivation trees)
- Expand to Gulf Arabic dialect-specific corpora

## References

- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning.

