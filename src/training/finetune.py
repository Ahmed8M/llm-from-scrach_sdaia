import os, sys, json, time
from functools import partial
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.model.transformer import GPTModel, generate
from src.tokenizer.bpe_tokenizer import BPETokenizerArabic


def format_input(entry):
    """Format an instruction entry into the Alpaca-style prompt template."""
    t = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    if entry.get("input"):
        t += f"\n\n### Input:\n{entry['input']}"
    return t


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded = []
        for e in data:
            full = format_input(e) + f"\n\n### Response:\n{e['output']}"
            self.encoded.append(tokenizer.encode(full))

    def __getitem__(self, i):
        return self.encoded[i]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(batch, pad_token_id=0, ignore_index=-100,
                      allowed_max_length=None, device="cpu"):
   
    mx = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new = item + [pad_token_id]
        padded = new + [pad_token_id] * (mx - len(new))
        inp = torch.tensor(padded[:-1])
        tgt = torch.tensor(padded[1:])

        # Mask padding tokens in targets
        mask = tgt == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            tgt[indices[1:]] = ignore_index

        if allowed_max_length:
            inp = inp[:allowed_max_length]
            tgt = tgt[:allowed_max_length]

        inputs_lst.append(inp)
        targets_lst.append(tgt)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


def calc_loss_batch(ib, tb, model, device):
    return torch.nn.functional.cross_entropy(
        model(ib.to(device)).flatten(0, 1), tb.to(device).flatten()
    )


def calc_loss_loader(dl, model, device, num_batches=None):
    total, nb = 0.0, min(num_batches or len(dl), len(dl))
    if nb == 0:
        return float("nan")
    for i, (ib, tb) in enumerate(dl):
        if i >= nb:
            break
        total += calc_loss_batch(ib, tb, model, device).item()
    return total / nb


def main():
    # ── Load tokenizer & model ──
    tok = BPETokenizerArabic()
    tok.load("checkpoints/tokenizer.json")
    with open("checkpoints/pretrained/config.json") as f:
        CFG = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(CFG)
    model.load_state_dict(
        torch.load("checkpoints/pretrained/model.pth", map_location=device, weights_only=True)
    )
    model.to(device)
    print(f"Loaded pretrained model. Device: {device}")

    # ── Load SFT data ──
    sft_path = "data/finetune/sft_data.json"
    if not os.path.exists(sft_path):
        print(f"ERROR: {sft_path} not found!")
        sys.exit(1)
    with open(sft_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} instruction-response pairs.")

    # ── Split ──
    tp = int(len(data) * 0.85)
    testp = int(len(data) * 0.10)
    train_data = data[:tp]
    test_data = data[tp:tp + testp]
    val_data = data[tp + testp:]
    print(f"Train: {len(train_data)}, Test: {len(test_data)}, Val: {len(val_data)}")

    # ── Dataloaders ──
    eos = tok.special_tokens.get("<|endoftext|>", 0)
    collate = partial(
        custom_collate_fn, pad_token_id=eos,
        allowed_max_length=CFG["context_length"], device=device,
    )
    torch.manual_seed(123)
    train_dl = DataLoader(
        InstructionDataset(train_data, tok), batch_size=4,
        collate_fn=collate, shuffle=True, drop_last=True,
    )
    val_dl = DataLoader(
        InstructionDataset(val_data, tok), batch_size=4,
        collate_fn=collate, shuffle=False, drop_last=False,
    )

    # ── Fine-tune ──
    print("\nInitial losses:")
    model.eval()
    with torch.no_grad():
        print(f"  Train: {calc_loss_loader(train_dl, model, device, 5):.3f}")
        print(f"  Val:   {calc_loss_loader(val_dl, model, device, 5):.3f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.1)
    num_epochs = 5
    tl_list, vl_list = [], []

    t0 = time.time()
    for epoch in range(num_epochs):
        model.train()
        for ib, tb in train_dl:
            optimizer.zero_grad()
            loss = calc_loss_batch(ib, tb, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        tl = calc_loss_loader(train_dl, model, device, 5)
        vl = calc_loss_loader(val_dl, model, device, 5)
        tl_list.append(tl)
        vl_list.append(vl)
        print(f"Epoch {epoch+1}: Train {tl:.3f}, Val {vl:.3f}")
    print(f"Fine-tuning completed in {(time.time()-t0)/60:.1f} minutes.")

    # ── Loss plot ──
    os.makedirs("results/plots", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, num_epochs+1), tl_list, "o-", label="Train")
    ax.plot(range(1, num_epochs+1), vl_list, "s-.", label="Val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
    ax.set_title("SFT Loss Curve")
    fig.tight_layout()
    plt.savefig("results/plots/sft_loss.png", dpi=150)
    plt.close()

    # ── Generate on test set ──
    print("\nGenerating test responses...")
    model.eval()
    for i, e in tqdm(enumerate(test_data), total=len(test_data)):
        inp_text = format_input(e)
        ids = torch.tensor(tok.encode(inp_text)).unsqueeze(0).to(device)
        out = generate(model, ids, 128, CFG["context_length"], eos_id=eos)
        resp = tok.decode(out.squeeze(0).tolist())
        resp = resp[len(inp_text):].replace("### Response:", "").strip()
        test_data[i]["model_response"] = resp

    os.makedirs("results/sample_generations", exist_ok=True)
    with open("results/sample_generations/sft_test_responses.json", "w",
              encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    os.makedirs("checkpoints/finetuned", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/finetuned/model_sft.pth")
    print("Fine-tuned model saved.")


if __name__ == "__main__":
    main()
