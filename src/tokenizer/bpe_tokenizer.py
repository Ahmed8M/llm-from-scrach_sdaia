"""
BPE Tokenizer from Scratch with Arabic Support
================================================
Based on Sebastian Raschka's BPE implementation (ch02/05_bpe-from-scratch).
Adapted for Arabic: UTF-8 byte-level encoding, diacritics normalization, alef unification.
"""
import re, json, unicodedata
from collections import Counter

ARABIC_DIACRITICS = re.compile("[\u0617-\u061A\u064B-\u0652\u0656-\u065F\u0670]")
ALEF_VARIANTS = {"\u0622":"\u0627","\u0623":"\u0627","\u0625":"\u0627","\u0671":"\u0627"}

def normalize_arabic(text, remove_diacritics=True, normalize_alef=True):
    """Normalize Arabic text: strip tashkeel, unify alef variants."""
    if remove_diacritics:
        text = ARABIC_DIACRITICS.sub("", text)
    if normalize_alef:
        for v, n in ALEF_VARIANTS.items():
            text = text.replace(v, n)
    return unicodedata.normalize("NFC", text)


class BPETokenizerArabic:
    """
    Byte-Pair Encoding tokenizer built from scratch.
    Follows Raschka's approach: start with 256 byte tokens,
    iteratively merge the most frequent adjacent pair.
    """

    def __init__(self):
        self.vocab = {}
        self.bpe_merges = {}
        self.special_tokens = {}
        self.remove_diacritics = True
        self.normalize_alef = True

    def train(self, text, vocab_size=5000, allowed_special=None):
        """Train BPE on text corpus."""
        if allowed_special is None:
            allowed_special = set()

        text = normalize_arabic(text, self.remove_diacritics, self.normalize_alef)
        for s in allowed_special:
            text = text.replace(s, "")

        # Convert to byte-level IDs (critical for Arabic: 2 bytes per char)
        ids = list(text.encode("utf-8"))

        # Initialize with 256 byte tokens
        self.vocab = {i: bytes([i]) for i in range(256)}

        # Add special tokens
        next_id = 256
        self.special_tokens = {}
        for s in sorted(allowed_special):
            self.special_tokens[s] = next_id
            self.vocab[next_id] = s.encode("utf-8")
            next_id += 1

        # Iterative pair merging
        self.bpe_merges = {}
        for _ in range(vocab_size - next_id):
            if len(ids) < 2:
                break
            pc = Counter()
            for j in range(len(ids) - 1):
                pc[(ids[j], ids[j + 1])] += 1
            if not pc:
                break
            top = pc.most_common(1)[0][0]
            if pc[top] < 2:
                break

            self.vocab[next_id] = self.vocab[top[0]] + self.vocab[top[1]]
            self.bpe_merges[top] = next_id

            new = []
            j = 0
            while j < len(ids):
                if j < len(ids) - 1 and (ids[j], ids[j + 1]) == top:
                    new.append(next_id)
                    j += 2
                else:
                    new.append(ids[j])
                    j += 1
            ids = new
            next_id += 1

        print(f"Tokenizer trained. Vocab size: {len(self.vocab)}")

    def encode(self, text, allowed_special=None):
        """Encode text string to list of token IDs."""
        if allowed_special is None:
            allowed_special = set(self.special_tokens.keys())

        text = normalize_arabic(text, self.remove_diacritics, self.normalize_alef)

        # Split around special tokens
        parts = [text]
        for s in sorted(allowed_special, key=len, reverse=True):
            new = []
            for p in parts:
                if isinstance(p, int):
                    new.append(p)
                    continue
                segs = p.split(s)
                for k, seg in enumerate(segs):
                    if seg:
                        new.append(seg)
                    if k < len(segs) - 1:
                        new.append(self.special_tokens[s])
            parts = new

        tids = []
        for p in parts:
            if isinstance(p, int):
                tids.append(p)
                continue
            bids = list(p.encode("utf-8"))
            # Apply merges iteratively
            while len(bids) >= 2:
                pairs = {}
                for j in range(len(bids) - 1):
                    pr = (bids[j], bids[j + 1])
                    if pr in self.bpe_merges and pr not in pairs:
                        pairs[pr] = self.bpe_merges[pr]
                if not pairs:
                    break
                best = min(pairs, key=lambda p: pairs[p])
                nid = pairs[best]
                nb = []
                j = 0
                while j < len(bids):
                    if j < len(bids) - 1 and (bids[j], bids[j + 1]) == best:
                        nb.append(nid)
                        j += 2
                    else:
                        nb.append(bids[j])
                        j += 1
                bids = nb
            tids.extend(bids)
        return tids

    def decode(self, tids):
        """Decode list of token IDs back to string."""
        bl = []
        for t in tids:
            bl.append(self.vocab[t] if t in self.vocab else b"?")
        return b"".join(bl).decode("utf-8", errors="replace")

    def save(self, path):
        """Save tokenizer state to JSON."""
        d = {
            "vocab": {str(k): list(v) if isinstance(v, bytes) else v
                      for k, v in self.vocab.items()},
            "bpe_merges": {f"{a},{b}": v for (a, b), v in self.bpe_merges.items()},
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)

    def load(self, path):
        """Load tokenizer state from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.vocab = {int(k): bytes(v) if isinstance(v, list) else v.encode("utf-8")
                      for k, v in d["vocab"].items()}
        self.bpe_merges = {}
        for k, v in d["bpe_merges"].items():
            a, b = k.split(",")
            self.bpe_merges[(int(a), int(b))] = v
        self.special_tokens = d.get("special_tokens", {})

    @property
    def vocab_size_total(self):
        return len(self.vocab)


if __name__ == "__main__":
    sample = "الذكاء الاصطناعي يغير العالم بسرعة كبيرة.\n" * 100
    sample += "Machine learning models require large datasets.\n" * 100
    tok = BPETokenizerArabic()
    tok.train(sample, vocab_size=500, allowed_special={"<|endoftext|>"})
    test = "الذكاء الاصطناعي"
    ids = tok.encode(test)
    print(f"Input: {test}  ->  {len(ids)} tokens  ->  roundtrip={test == tok.decode(ids)}")
