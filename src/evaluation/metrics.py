"""
Evaluation Metrics — Perplexity calculation.
"""
import os, sys, json, math, torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.model.transformer import GPTModel
from src.tokenizer.bpe_tokenizer import BPETokenizerArabic
from src.training.pretrain import GPTDatasetV1, calc_loss_loader


def calculate_perplexity(model, dl, device):
    """Perplexity = exp(cross_entropy_loss). Lower is better."""
    model.eval()
    with torch.no_grad():
        loss = calc_loss_loader(dl, model, device)
    return math.exp(loss), loss


def main():
    tok = BPETokenizerArabic()
    tok.load("checkpoints/tokenizer.json")
    with open("checkpoints/pretrained/config.json") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(cfg)
    model.load_state_dict(
        torch.load("checkpoints/pretrained/model.pth", map_location=device, weights_only=True)
    )
    model.to(device)

    with open("data/pretrain/data.txt", "r", encoding="utf-8") as f:
        text = f.read()
    ids = tok.encode(text)
    test_ids = ids[int(len(ids) * 0.9):]
    dl = DataLoader(
        GPTDatasetV1(test_ids, cfg["context_length"], cfg["context_length"]),
        batch_size=8,
    )

    ppl, loss = calculate_perplexity(model, dl, device)
    print(f"Test Loss:     {loss:.4f}")
    print(f"Perplexity:    {ppl:.2f}")
    return ppl, loss


if __name__ == "__main__":
    main()
