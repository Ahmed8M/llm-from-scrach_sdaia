"""
Error Analysis — Detects repetition, language mixing, and coherence issues.
"""
import json, re
from collections import Counter


def detect_repetition(text, n=3):
    """Detect repeated n-grams. Returns repetition ratio."""
    words = text.split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(len(ngrams), 1)


def detect_language(text):
    """Heuristic: ratio of Arabic chars to total alpha chars."""
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    en = len(re.findall(r"[a-zA-Z]", text))
    total = ar + en
    if total == 0:
        return "empty", 0.0
    r = ar / total
    if r > 0.7:
        return "arabic", r
    elif r < 0.3:
        return "english", r
    return "mixed", r


def analyze_responses(path, out_path=None):
    """Run full error analysis on generated responses."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    rep_total = 0
    lc = Counter()
    empty = 0

    for e in data:
        resp = e.get("model_response", "")
        if not resp.strip():
            empty += 1

        rs = detect_repetition(resp)
        rep_total += rs
        lang, ratio = detect_language(resp)
        lc[lang] += 1

        results.append({
            "instruction": e.get("instruction", "")[:80],
            "repetition_score": round(rs, 3),
            "language": lang,
            "arabic_ratio": round(ratio, 3),
            "response_preview": resp[:150],
        })

    n = max(len(data), 1)
    summary = {
        "total_samples": len(data),
        "empty_responses": empty,
        "avg_repetition_score": round(rep_total / n, 4),
        "language_distribution": dict(lc),
    }

    print("\n=== Error Analysis Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if out_path:
        report = {"summary": summary, "details": results}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nFull report saved to {out_path}")

    return summary


if __name__ == "__main__":
    analyze_responses(
        "results/sample_generations/sft_test_responses.json",
        "results/sample_generations/error_analysis.json",
    )
