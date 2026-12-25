import argparse
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.common import ART, GRU_LEN, LABELS, ROOT, BiGRU, clean, encode_gru


def load_datasets(sample: int | None):
    train_df = pd.read_csv(ROOT / "data" / "train.csv")
    test_txt = pd.read_csv(ROOT / "data" / "test.csv")
    test_lbl = pd.read_csv(ROOT / "data" / "test_labels.csv")

    valid_mask = (test_lbl[LABELS] != -1).all(axis=1)
    test_df = test_txt.merge(test_lbl[valid_mask], on="id", how="inner")

    if sample:
        train_df = train_df.sample(n=min(sample, len(train_df)), random_state=42)
        test_df = test_df.sample(n=min(max(sample // 4, 500), len(test_df)), random_state=42)

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    per_label = {
        lbl: round(float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)), 4)
        for i, lbl in enumerate(LABELS)
    }
    return {
        "exact_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "label_accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "per_label_f1": per_label,
    }


def train_gru(train_df, test_df, epochs: int = 3, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BiGRU] Training di {device}...")

    counter = Counter()
    for text in train_df["comment_text"]:
        counter.update(clean(text).split())

    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, _ in counter.most_common(19998):
        vocab[tok] = len(vocab)

    x_train = encode_gru(train_df["comment_text"], vocab, GRU_LEN)
    y_train = torch.tensor(train_df[LABELS].values, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)

    model = BiGRU(len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"[BiGRU] Epoch {ep}/{epochs} - loss: {total_loss / len(loader):.4f}")

    model.eval()
    x_test = encode_gru(test_df["comment_text"], vocab, GRU_LEN)
    probs = []
    with torch.no_grad():
        for i in range(0, len(x_test), batch_size):
            probs.append(torch.sigmoid(model(x_test[i:i + batch_size].to(device))).cpu().numpy())
    y_prob = np.vstack(probs)

    out_dir = ART / "bigru"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "gru.pt")

    metrics = evaluate(test_df[LABELS].values, y_prob)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[BiGRU] Selesai:", metrics)


def train_bert(train_df, test_df, epochs: int = 2, batch_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "distilbert-base-uncased"
    print(f"[DistilBERT] Training di {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), problem_type="multi_label_classification"
    ).to(device)

    train_texts = [clean(t) for t in train_df["comment_text"]]
    test_texts = [clean(t) for t in test_df["comment_text"]]
    y_train = torch.tensor(train_df[LABELS].values, dtype=torch.float32)

    train_enc = tokenizer(train_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    loader = DataLoader(
        TensorDataset(train_enc["input_ids"], train_enc["attention_mask"], y_train),
        batch_size=batch_size, shuffle=True
    )

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = nn.BCEWithLogitsLoss()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, by in loader:
            ids, mask, by = ids.to(device), mask.to(device), by.to(device)
            opt.zero_grad()
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"[DistilBERT] Epoch {ep}/{epochs} - loss: {total_loss / len(loader):.4f}")

    model.eval()
    test_enc = tokenizer(test_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    probs = []
    with torch.no_grad():
        for i in range(0, len(test_texts), batch_size):
            ids = test_enc["input_ids"][i:i + batch_size].to(device)
            mask = test_enc["attention_mask"][i:i + batch_size].to(device)
            probs.append(torch.sigmoid(model(input_ids=ids, attention_mask=mask).logits).cpu().numpy())
    y_prob = np.vstack(probs)

    out_dir = ART / "distilbert"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    metrics = evaluate(test_df[LABELS].values, y_prob)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[DistilBERT] Selesai:", metrics)


def save_report():
    (ART / "bigru").mkdir(parents=True, exist_ok=True)
    (ROOT / "assets").mkdir(exist_ok=True)

    results = {}
    for key, label in [("bigru", "BiGRU"), ("distilbert", "DistilBERT")]:
        mpath = ART / key / "metrics.json"
        if mpath.exists():
            results[label] = json.loads(mpath.read_text(encoding="utf-8"))

    if not results:
        return

    lines = [
        "| Model | Label Accuracy | Exact Match | Macro F1 | Micro F1 |",
        "|---|---|---|---|---|",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['label_accuracy']:.4f} | {m['exact_accuracy']:.4f} | "
            f"{m['macro_f1']:.4f} | {m['micro_f1']:.4f} |"
        )
    lines.append("\n### F1-Score per Label\n")
    lines.append("| Label | " + " | ".join(results.keys()) + " |")
    lines.append("|---|" + "|".join(["---"] * len(results)) + "|")
    for lbl in LABELS:
        vals = " | ".join(f"{results[m]['per_label_f1'][lbl]:.4f}" for m in results)
        lines.append(f"| {lbl} | {vals} |")

    (ART / "hasil.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    x = np.arange(len(LABELS))
    width = 0.35 if len(results) > 1 else 0.5
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for idx, (name, m) in enumerate(results.items()):
        offset = (idx - (len(results) - 1) / 2) * width
        scores = [m["per_label_f1"][lbl] for lbl in LABELS]
        ax.bar(x + offset, scores, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=15)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1-Score")
    ax.set_title("Perbandingan F1-Score per Label")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "assets" / "perbandingan.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "gru", "bert"], default="all")
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    train_df, test_df = load_datasets(args.sample)
    if args.model in ("all", "gru"):
        train_gru(train_df, test_df, batch_size=max(args.batch, 64))
    if args.model in ("all", "bert"):
        train_bert(train_df, test_df, batch_size=args.batch)
    save_report()


if __name__ == "__main__":
    main()