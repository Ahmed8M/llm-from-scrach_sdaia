import os, sys, time, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.model.transformer import GPTModel, generate_text_simple
from src.tokenizer.bpe_tokenizer import BPETokenizerArabic


class GPTDatasetV1(Dataset):
    """Sliding-window dataset for next-token prediction (Raschka ch02)."""
    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    nb = min(num_batches or len(data_loader), len(data_loader))
    if nb == 0:
        return float("nan")
    for i, (ib, tb) in enumerate(data_loader):
        if i >= nb:
            break
        total_loss += calc_loss_batch(ib, tb, model, device).item()
    return total_loss / nb


def train_model(model, train_loader, val_loader, optimizer, device,
                num_epochs, eval_freq, eval_iter, tokenizer, context_size):
    """Training loop (Raschka ch05 train_model_simple pattern)."""
    train_losses, val_losses, tokens_seen_list = [], [], []
    tokens_seen, step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for ib, tb in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(ib, tb, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tokens_seen += ib.numel()
            step += 1

            if step % eval_freq == 0:
                tl = calc_loss_loader(train_loader, model, device, eval_iter)
                vl = calc_loss_loader(val_loader, model, device, eval_iter)
                train_losses.append(tl)
                val_losses.append(vl)
                tokens_seen_list.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {step:06d}): "
                      f"Train loss {tl:.3f}, Val loss {vl:.3f}")

        # Sample generation after each epoch
        model.eval()
        sample_ids = torch.tensor(
            tokenizer.encode("على قدر أهل العزم تأتي العزائم")
        ).unsqueeze(0).to(device)
        with torch.no_grad():
            out = generate_text_simple(model, sample_ids, 30, context_size)
        print(f"[Epoch {epoch+1} sample]: {tokenizer.decode(out.squeeze(0).tolist())}")
        model.train()

    return train_losses, val_losses, tokens_seen_list


def main():
    # ── Configuration ──
    GPT_CONFIG = {
        "vocab_size": 10000,
        "context_length": 512,
        "emb_dim": 512,
        "n_heads": 8,
        "n_layers": 8,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }
    TRAIN = {
        "lr": 3e-4,
        "epochs": 15,
        "batch_size": 8,
        "max_length": 512,
        "stride": 256,
        "weight_decay": 0.1,
        "eval_freq": 50,
        "eval_iter": 5,
    }

    # ── Load data ──
    data_path = "data/pretrain/data.txt"
    if not os.path.exists(data_path):
        print(f"ERROR: {data_path} not found!")
        print("Please place your Arabic pretraining corpus there.")
        sys.exit(1)

    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"Loaded {len(text):,} characters from {data_path}")

    # ── Train tokenizer ──
    print("\n--- Training BPE Tokenizer ---")
    tok = BPETokenizerArabic()
    tok.train(text, vocab_size=10000,
              allowed_special={"<|endoftext|>"})
    os.makedirs("checkpoints", exist_ok=True)
    tok.save("checkpoints/tokenizer.json")
    GPT_CONFIG["vocab_size"] = tok.vocab_size_total
    print(f"Final vocab size: {GPT_CONFIG['vocab_size']}")

    # ── Tokenize & split ──
    ids = tok.encode(text)
    print(f"Total tokens: {len(ids):,}")
    split = int(len(ids) * 0.9)

    train_ds = GPTDatasetV1(ids[:split], TRAIN["max_length"], TRAIN["stride"])
    val_ds = GPTDatasetV1(ids[split:], TRAIN["max_length"], TRAIN["stride"])
    train_dl = DataLoader(train_ds, batch_size=TRAIN["batch_size"],
                          shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=TRAIN["batch_size"],
                        shuffle=False, drop_last=False)
    print(f"Train batches: {len(train_dl)}, Val batches: {len(val_dl)}")

    # ── Initialize model ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Train ──
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"]
    )
    print(f"\n{'='*50}\nStarting Pretraining\n{'='*50}\n")

    t0 = time.time()
    tl, vl, ts = train_model(
        model, train_dl, val_dl, optimizer, device,
        TRAIN["epochs"], TRAIN["eval_freq"], TRAIN["eval_iter"],
        tok, GPT_CONFIG["context_length"],
    )
    print(f"\nPretraining completed in {(time.time()-t0)/60:.1f} minutes.")

    # ── Save ──
    os.makedirs("results/plots", exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(tl, label="Training loss")
    ax1.plot(vl, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Evaluation Steps")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Pretraining Loss Curve")
    ax2 = ax1.twiny()
    ax2.plot(ts, tl, alpha=0)
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    plt.savefig("results/plots/pretrain_loss.png", dpi=150)
    plt.close()

    os.makedirs("checkpoints/pretrained", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pretrained/model.pth")
    with open("checkpoints/pretrained/config.json", "w") as f:
        json.dump(GPT_CONFIG, f, indent=2)
    print("Model and config saved to checkpoints/pretrained/")


if __name__ == "__main__":
    main()
