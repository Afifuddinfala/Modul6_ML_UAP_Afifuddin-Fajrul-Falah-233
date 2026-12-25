# 🛡️ ToxiGuard — Multi-Label Toxic Comment Classifier

### BiGRU vs DistilBERT with LIME Explainability on the Jigsaw Dataset

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://modul6mluapafifuddin-fajrul-falah-233-fwck9kag7g7bskqsarjbaf.streamlit.app/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Model%20Weights-yellow.svg)](https://huggingface.co/Affalah/toxiguard-uap-models)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-ffad00.svg)](https://huggingface.co/docs/transformers)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20Macro%20F1-0.6067-brightgreen" alt="Best Macro F1">
  <img src="https://img.shields.io/badge/Best%20Micro%20F1-0.6697-success" alt="Best Micro F1">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="2 Models">
  <img src="https://img.shields.io/badge/Labels-6-purple" alt="6 Labels">
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [References](#-references)
- [Contributors](#-contributors)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**ToxiGuard** is a multi-label toxic comment classifier for English text. It detects six types of toxicity and compares a **BiGRU** trained from scratch with a fine-tuned **DistilBERT**. **LIME** shows which words drive a prediction.

### 🎓 Academic Context

- **Course:** Machine Learning (Pembelajaran Mesin), Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project:** Final Exam (UAP), Modul 6

### 🌟 Project Highlights

- ✅ Two approaches: recurrent network from scratch vs transfer learning
- ✅ Six independent labels using Sigmoid and `BCEWithLogitsLoss`
- ✅ Word-level explanations with LIME
- ✅ Interactive Streamlit app with side-by-side model comparison
- ✅ Model weights downloaded from Hugging Face Hub

---

## 📊 Dataset

**Source:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (Wikipedia talk page comments)

| Split | Samples |
|---|---|
| Training (`train.csv`) | 159,571 |
| Labeled test (rows with `-1` labels removed) | 63,978 |

### Label Distribution (Training Set)

| Label | Meaning | Positive Samples | Share |
|---|---|---:|---:|
| `toxic` | Toksik | 15,294 | 9.58% |
| `obscene` | Kata Kasar | 8,449 | 5.29% |
| `insult` | Penghinaan | 7,877 | 4.94% |
| `severe_toxic` | Sangat Toksik | 1,595 | 1.00% |
| `identity_hate` | Ujaran Kebencian | 1,405 | 0.88% |
| `threat` | Ancaman | 478 | 0.30% |

A comment can carry several labels at once, so the label counts overlap.

### ⚖️ Class Imbalance

- **Clean comments:** 143,346 (89.83%)
- **Comments with at least one label:** 16,225 (10.17%)

Because most label values are 0, accuracy looks high even when rare classes are missed. **Macro F1** is therefore the most informative metric here.

---

## 🧠 Models Architecture

### Shared Preprocessing

Lowercase → replace URLs with `url` → collapse extra whitespace (`clean()` in `src/common.py`).

### 1️⃣ BiGRU (From Scratch)

```text
Input Text
    ↓
clean()
    ↓
Whitespace Tokenization (max_len = 128, <pad> = 0, <unk> = 1)
    ↓
Embedding (vocab ≤ 20,000 → 64)
    ↓
Bidirectional GRU (hidden = 64 per direction)
    ↓
Masked Mean Pooling (128)
    ↓
Dropout (0.3)
    ↓
Linear (128 → 6)
    ↓
Sigmoid → 6 probabilities
```

| Hyperparameter | Value |
|---|---|
| Vocabulary | Up to 20,000, built from training data |
| Max sequence length | 128 |
| Embedding / hidden dim | 64 / 64 |
| Dropout | 0.3 |
| Optimizer | Adam, lr = 1e-3 |
| Loss | `BCEWithLogitsLoss` |
| Epochs | 3 |
| Batch size | 64 |

### 2️⃣ DistilBERT (Transfer Learning)

```text
Input Text
    ↓
clean()
    ↓
WordPiece Tokenizer (max_length = 128)
    ↓
DistilBERT Encoder (distilbert-base-uncased)
    ↓
Classification Head (6 logits)
    ↓
Sigmoid → 6 probabilities
```

| Hyperparameter | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Problem type | `multi_label_classification` |
| Max sequence length | 128 |
| Optimizer | AdamW, lr = 2e-5 |
| Loss | `BCEWithLogitsLoss` |
| Epochs | 2 |
| Batch size | 32 |

Training runs on GPU (Google Colab) using `src/train.py`.

### 3️⃣ LIME (Explainable AI)

```text
Input Comment
    ↓
Perturbed samples (default 120, range 50–300)
    ↓
Model probabilities
    ↓
Local surrogate model for the top-scoring label
    ↓
Top 8 words with positive / negative weights
```

The app explains DistilBERT when it is active, otherwise BiGRU.

---

## 📈 Performance Comparison

### 🏆 Overall Test Results (threshold = 0.5)

| Model | Label Accuracy | Exact Match | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|
| BiGRU | **0.9714** | **0.8842** | 0.4567 | 0.6206 |
| DistilBERT | 0.9702 | 0.8661 | **0.6067** | **0.6697** |

```text
Macro F1
BiGRU       ███████████████████████         0.4567
DistilBERT  ██████████████████████████████  0.6067

Micro F1
BiGRU       ███████████████████████████████    0.6206
DistilBERT  █████████████████████████████████  0.6697
```

### 🏷️ F1-Score per Label

| Label | BiGRU | DistilBERT | Difference |
|---|---:|---:|---:|
| `toxic` | 0.6525 | **0.6663** | +0.0138 |
| `severe_toxic` | 0.3666 | **0.4117** | +0.0451 |
| `obscene` | 0.6669 | **0.7093** | +0.0424 |
| `threat` | 0.2353 | **0.5455** | +0.3102 |
| `insult` | 0.5933 | **0.6963** | +0.1030 |
| `identity_hate` | 0.2256 | **0.6110** | +0.3854 |

![F1-Score per Label](assets/perbandingan.png)

### 💡 Analysis

DistilBERT scores higher on F1 for all six labels. The largest gains are on the rare labels `identity_hate` and `threat`. BiGRU has slightly higher label accuracy and exact match, which does not reflect better detection of rare classes.

| Model | ✅ Strengths | ⚠️ Weaknesses | 💡 Best Use Case |
|---|---|---|---|
| **BiGRU** | Small and fast; higher exact match | Weak on `threat` and `identity_hate`; unknown words become `<unk>` | Lightweight baseline filtering |
| **DistilBERT** | Higher Macro and Micro F1; uses sentence context | Larger and slower on CPU | Moderation where detecting rare toxicity matters |

---

## 🎨 Key Features

**🔍 Analysis & XAI tab**
- Model choice: compare both, DistilBERT, or BiGRU
- Presets: *Komentar Aman*, *Kritik Sopan*, *Penghinaan*, *Ancaman*, *Tulis Sendiri*
- Probability bars for all six labels and a comparison table with score differences
- Color-highlighted LIME words (red raises the score, green lowers it), bar chart, and weight table

**🎚️ Sidebar controls**
- Decision threshold from 0.10 to 0.90 (default 0.50)
- LIME on/off and sample count

**📊 Other tabs**
- *Evaluasi Model:* test metrics and comparison chart
- *Tentang Proyek:* model and dataset summary

---

## 🚀 Installation

### Prerequisites

- Python **3.12**
- PDM or pip
- Internet connection on first run to download the models

### 1. Clone

```bash
git clone https://github.com/Afifuddinfala/Modul6_ML_UAP_Afifuddin-Fajrul-Falah-233.git
cd Modul6_ML_UAP_Afifuddin-Fajrul-Falah-233
```

### 2. Install Dependencies

**PDM (recommended):**

```bash
pip install pdm
pdm install
```

**pip:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure the Models

Weights are not stored in Git. They are downloaded into `model/` from [Affalah/toxiguard-uap-models](https://huggingface.co/Affalah/toxiguard-uap-models).

For the Streamlit app (local or Cloud secrets), create `.streamlit/secrets.toml`:

```toml
HF_REPO = "Affalah/toxiguard-uap-models"
```

For scripts, set an environment variable:

```bash
export HF_REPO="Affalah/toxiguard-uap-models"    # Linux / macOS
$env:HF_REPO="Affalah/toxiguard-uap-models"      # Windows PowerShell
```

---

## 💻 Usage

### Run the App

```bash
pdm run streamlit run app.py     # PDM
streamlit run app.py             # pip
```

Open `http://localhost:8501`.

### Run Tests

```bash
pdm run python -m pytest         # PDM
pip install pytest && python -m pytest    # pip
```

### Retrain (Optional)

Place `train.csv`, `test.csv`, and `test_labels.csv` from Kaggle in `data/`, then:

```bash
pdm run python -m src.train                              # both models
pdm run python -m src.train --model gru                  # gru | bert | all
pdm run python -m src.train --sample 2000                # quick trial run
```

> Training overwrites the model files. After each run, `model/hasil.md` and `assets/perbandingan.png` are regenerated, so do not commit results from a `--sample` run.

### Python Inference Example

```python
from src.common import LABELS, load_model

predict = load_model("bert", repo_id="Affalah/toxiguard-uap-models")  # or "gru"

probs = predict(["Shut up, nobody asked for your stupid comments here."])[0]

for label, score in zip(LABELS, probs):
    status = "DETECTED" if score >= 0.5 else "-"
    print(f"{label:15s} {score:.4f} {status}")
```

### Sample Predictions (from the Notebook)

| Comment | Label | BiGRU | DistilBERT |
|---|---|---:|---:|
| "Shut up, nobody asked for your stupid comments here." | `toxic` | 0.9802 | 0.9916 |
| "If you touch my article again I will hunt you down and ruin everything you have." | `threat` | 0.2746 | 0.7383 |

---

## 🌐 Live Demo

**👉 [Open ToxiGuard on Streamlit Cloud](https://modul6mluapafifuddin-fajrul-falah-233-fwck9kag7g7bskqsarjbaf.streamlit.app/)**

Enter an English comment, choose a model, and click **Analisis Komentar**.

---

## 📁 Project Structure

```text
Modul6_ML_UAP_Afifuddin-Fajrul-Falah-233/
├── .devcontainer/
│   └── devcontainer.json
├── .streamlit/
│   └── config.toml
├── assets/
│   └── perbandingan.png
├── model/
│   └── hasil.md                 # bigru/ and distilbert/ are downloaded at runtime
├── source_code/
│   └── Final_Exam_of_Machine_Learning.ipynb
├── src/
│   ├── common.py                # preprocessing, BiGRU class, model loader
│   └── train.py                 # training, evaluation, report generation
├── tests/
│   └── test_common.py
├── .gitattributes
├── .gitignore
├── app.py
├── pdm.lock
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🧰 Technologies Used

![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-ffad00?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-ff4b4b?logo=streamlit&logoColor=white)
![LIME](https://img.shields.io/badge/LIME-XAI-32cd32)
![scikit-learn](https://img.shields.io/badge/scikit--learn-f7931e?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c)
![PDM](https://img.shields.io/badge/PDM-blueviolet)
![pytest](https://img.shields.io/badge/pytest-0a9edc?logo=pytest&logoColor=white)

---

## 📚 References

- Jigsaw/Conversation AI. [*Toxic Comment Classification Challenge*](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge). Kaggle.
- Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP.
- Sanh, V., et al. (2019). [*DistilBERT, a distilled version of BERT*](https://arxiv.org/abs/1910.01108). arXiv:1910.01108.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). [*"Why Should I Trust You?": Explaining the Predictions of Any Classifier*](https://arxiv.org/abs/1602.04938). KDD.

---

## 👥 Contributors

**Afifuddin Fajrul Falah**, NIM 202310370311233
Data exploration, model training and evaluation, LIME integration, Streamlit app, and deployment.

---

## 🙏 Acknowledgments

- Universitas Muhammadiyah Malang, Informatics, Machine Learning course
- Kaggle and Jigsaw for the dataset
- Hugging Face and Streamlit for model hosting and deployment

---

## 📞 Contact

- 📧 Email: afifuddinfajrulfalah@webmail.umm.ac.id
- 🐱 GitHub: [@Afifuddinfala](https://github.com/Afifuddinfala)
- 🤗 Hugging Face: [@Affalah](https://huggingface.co/Affalah)

---

## 📊 Quick Stats

<div align="center">

| Metric | Value |
|---|---|
| 🏆 Best Macro F1 | 0.6067 (DistilBERT) |
| 📈 Best Micro F1 | 0.6697 (DistilBERT) |
| 📦 Models | 2 |
| 🏷️ Labels | 6 |
| 📚 Training samples | 159,571 |
| 🧪 Test samples | 63,978 |

**Made for UAP Machine Learning, Semester 7**

</div>
