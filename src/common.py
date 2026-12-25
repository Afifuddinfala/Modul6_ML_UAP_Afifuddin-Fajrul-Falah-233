import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
GRU_LEN = 128

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "model"


def clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "url", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def encode_gru(texts, vocab: dict, max_len: int = GRU_LEN) -> torch.Tensor:
    rows = []
    for t in texts:
        tokens = clean(t).split()[:max_len]
        ids = [vocab.get(tok, 1) for tok in tokens]
        ids += [0] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


class BiGRU(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64,
                 num_labels: int = len(LABELS), dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1).float()
        out, _ = self.gru(self.emb(x))
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


def ensure_model(repo_id: str | None = None):
    gru_ok = (ART / "bigru" / "gru.pt").exists() and (ART / "bigru" / "vocab.json").exists()
    bert_ok = (ART / "distilbert" / "config.json").exists()
    if gru_ok and bert_ok:
        return
    repo_id = repo_id or os.environ.get("HF_REPO")
    if repo_id:
        ART.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo_id, local_dir=str(ART))


def load_model(name: str, repo_id: str | None = None):
    ensure_model(repo_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if name == "gru":
        vocab_path = ART / "bigru" / "vocab.json"
        pt_path = ART / "bigru" / "gru.pt"
        if not pt_path.exists():
            raise FileNotFoundError("Model BiGRU belum ada. Jalankan training terlebih dahulu.")
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        model = BiGRU(len(vocab)).to(device)
        model.load_state_dict(torch.load(pt_path, map_location=device, weights_only=True))
        model.eval()

        def predict(texts, batch_size: int = 64) -> np.ndarray:
            if isinstance(texts, str):
                texts = [texts]
            probs = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    x = encode_gru(texts[i:i + batch_size], vocab).to(device)
                    probs.append(torch.sigmoid(model(x)).cpu().numpy())
            return np.vstack(probs)

        return predict

    if name == "bert":
        bert_dir = ART / "distilbert"
        if not (bert_dir / "config.json").exists():
            raise FileNotFoundError("Model DistilBERT belum ada. Jalankan training terlebih dahulu.")
        tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        model = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device)
        model.eval()

        def predict(texts, batch_size: int = 32) -> np.ndarray:
            if isinstance(texts, str):
                texts = [texts]
            probs = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    enc = tokenizer(
                        [clean(t) for t in texts[i:i + batch_size]],
                        padding=True, truncation=True, max_length=128, return_tensors="pt"
                    ).to(device)
                    logits = model(**enc).logits
                    probs.append(torch.sigmoid(logits).cpu().numpy())
            return np.vstack(probs)

        return predict

    raise ValueError(f"Model tidak dikenal: {name}")