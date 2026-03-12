"""
Vocabulary Utilities
=====================
Helpers for inspecting and analyzing the BPE vocabulary.
"""
import json


def load_vocab(tokenizer_path):
    """Load vocab from saved tokenizer JSON."""
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    vocab = {}
    for k, v in data["vocab"].items():
        tid = int(k)
        if isinstance(v, list):
            try:
                token_str = bytes(v).decode("utf-8", errors="replace")
            except Exception:
                token_str = str(v)
        else:
            token_str = v
        vocab[tid] = token_str
    return vocab


def print_vocab_stats(tokenizer_path):
    """Print vocabulary statistics."""
    vocab = load_vocab(tokenizer_path)
    print(f"Total vocabulary size: {len(vocab)}")

    # Count byte-level vs merged tokens
    byte_tokens = sum(1 for tid in vocab if tid < 256)
    special = sum(1 for tid in vocab if tid >= 256 and len(vocab[tid]) > 4)
    merged = len(vocab) - byte_tokens

    print(f"  Byte-level tokens (0-255): {byte_tokens}")
    print(f"  Merged tokens:             {merged}")

    # Show some example merged tokens (Arabic ones)
    print("\nSample merged tokens:")
    count = 0
    for tid in sorted(vocab.keys()):
        if tid >= 256 and count < 20:
            print(f"  ID {tid:5d}: '{vocab[tid]}'")
            count += 1


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/tokenizer.json"
    print_vocab_stats(path)
