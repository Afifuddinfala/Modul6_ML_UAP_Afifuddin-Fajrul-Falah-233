# 🛡️ ToxiGuard — Multi-Label Toxic Comment Classifier

### BiGRU vs DistilBERT dengan Explainability LIME pada Dataset Jigsaw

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

## 📋 Daftar Isi

- [Ringkasan](#-ringkasan)
- [Dataset](#-dataset)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Fitur Utama](#-fitur-utama)
- [Instalasi](#-instalasi)
- [Penggunaan](#-penggunaan)
- [Demo Langsung](#-demo-langsung)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Referensi](#-referensi)
- [Kontributor](#-kontributor)
- [Ucapan Terima Kasih](#-ucapan-terima-kasih)
- [Kontak](#-kontak)
- [Statistik Singkat](#-statistik-singkat)

---

## 🎯 Ringkasan

**ToxiGuard** adalah sistem klasifikasi multi-label komentar toksik berbahasa Inggris. Sistem ini mendeteksi enam jenis toksisitas dan membandingkan **BiGRU** yang dilatih dari nol dengan **DistilBERT** hasil fine-tuning. **LIME** menunjukkan kata-kata yang memengaruhi prediksi.

### 🎓 Konteks Akademik

- **Mata Kuliah:** Machine Learning (Pembelajaran Mesin), Semester 7
- **Institusi:** Universitas Muhammadiyah Malang
- **Proyek:** Ujian Akhir Praktikum (UAP), Modul 6

### 🌟 Sorotan Proyek

- ✅ Dua pendekatan: jaringan rekuren dari nol dan transfer learning
- ✅ Enam label independen menggunakan Sigmoid dan `BCEWithLogitsLoss`
- ✅ Penjelasan tingkat kata dengan LIME
- ✅ Aplikasi Streamlit interaktif dengan perbandingan model berdampingan
- ✅ Bobot model diunduh dari Hugging Face Hub

---

## 📊 Dataset

**Sumber:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (komentar halaman diskusi Wikipedia)

| Bagian Data | Jumlah Sampel |
|---|---|
| Data latih (`train.csv`) | 159.571 |
| Data uji berlabel (baris berlabel `-1` dibuang) | 63.978 |

### Distribusi Label (Data Latih)

| Label | Arti | Sampel Positif | Persentase |
|---|---|---:|---:|
| `toxic` | Toksik | 15.294 | 9,58% |
| `obscene` | Kata Kasar | 8.449 | 5,29% |
| `insult` | Penghinaan | 7.877 | 4,94% |
| `severe_toxic` | Sangat Toksik | 1.595 | 1,00% |
| `identity_hate` | Ujaran Kebencian | 1.405 | 0,88% |
| `threat` | Ancaman | 478 | 0,30% |

Satu komentar dapat memiliki beberapa label sekaligus, sehingga jumlah antar label saling tumpang tindih.

### ⚖️ Ketidakseimbangan Kelas

- **Komentar bersih:** 143.346 (89,83%)
- **Komentar dengan minimal satu label:** 16.225 (10,17%)

Karena sebagian besar nilai label adalah 0, akurasi tetap terlihat tinggi walaupun kelas langka terlewat. Oleh karena itu, **Macro F1** menjadi metrik yang paling informatif.

---

## 🧠 Arsitektur Model

### Praproses Bersama

Ubah ke huruf kecil → ganti URL dengan `url` → rapikan spasi berlebih (`clean()` di `src/common.py`).

### 1️⃣ BiGRU (Dari Nol)

```text
Teks Masukan
    ↓
clean()
    ↓
Tokenisasi Spasi (max_len = 128, <pad> = 0, <unk> = 1)
    ↓
Embedding (vocab ≤ 20,000 → 64)
    ↓
Bidirectional GRU (hidden = 64 per arah)
    ↓
Masked Mean Pooling (128)
    ↓
Dropout (0.3)
    ↓
Linear (128 → 6)
    ↓
Sigmoid → 6 probabilitas
```

| Hyperparameter | Nilai |
|---|---|
| Kosakata | Maksimal 20.000, dibangun dari data latih |
| Panjang sekuens maksimum | 128 |
| Embedding / hidden dim | 64 / 64 |
| Dropout | 0.3 |
| Optimizer | Adam, lr = 1e-3 |
| Loss | `BCEWithLogitsLoss` |
| Epochs | 3 |
| Batch size | 64 |

### 2️⃣ DistilBERT (Transfer Learning)

```text
Teks Masukan
    ↓
clean()
    ↓
WordPiece Tokenizer (max_length = 128)
    ↓
DistilBERT Encoder (distilbert-base-uncased)
    ↓
Classification Head (6 logits)
    ↓
Sigmoid → 6 probabilitas
```

| Hyperparameter | Nilai |
|---|---|
| Model dasar | `distilbert-base-uncased` |
| Tipe masalah | `multi_label_classification` |
| Panjang sekuens maksimum | 128 |
| Optimizer | AdamW, lr = 2e-5 |
| Loss | `BCEWithLogitsLoss` |
| Epochs | 2 |
| Batch size | 32 |

Pelatihan dijalankan di GPU (Google Colab) menggunakan `src/train.py`.

### 3️⃣ LIME (Explainable AI)

```text
Komentar Masukan
    ↓
Sampel perturbasi (default 120, rentang 50–300)
    ↓
Probabilitas model
    ↓
Model surrogate lokal untuk label berskor tertinggi
    ↓
8 kata teratas dengan bobot positif / negatif
```

Aplikasi menjelaskan DistilBERT jika aktif, jika tidak maka BiGRU.

---

## 📈 Perbandingan Performa

### 🏆 Hasil Keseluruhan pada Data Uji (threshold = 0.5)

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

| Label | BiGRU | DistilBERT | Selisih |
|---|---:|---:|---:|
| `toxic` | 0.6525 | **0.6663** | +0.0138 |
| `severe_toxic` | 0.3666 | **0.4117** | +0.0451 |
| `obscene` | 0.6669 | **0.7093** | +0.0424 |
| `threat` | 0.2353 | **0.5455** | +0.3102 |
| `insult` | 0.5933 | **0.6963** | +0.1030 |
| `identity_hate` | 0.2256 | **0.6110** | +0.3854 |

![F1-Score per Label](assets/perbandingan.png)

### 💡 Analisis

F1 DistilBERT lebih tinggi pada keenam label. Peningkatan terbesar terjadi pada label langka `identity_hate` dan `threat`. Label accuracy dan exact match BiGRU sedikit lebih tinggi, tetapi hal ini tidak berarti deteksi kelas langkanya lebih baik.

| Model | ✅ Kelebihan | ⚠️ Kekurangan | 💡 Penggunaan Terbaik |
|---|---|---|---|
| **BiGRU** | Kecil dan cepat; exact match lebih tinggi | Lemah pada `threat` dan `identity_hate`; kata tak dikenal menjadi `<unk>` | Penyaringan dasar yang ringan |
| **DistilBERT** | Macro dan Micro F1 lebih tinggi; memanfaatkan konteks kalimat | Lebih besar dan lebih lambat di CPU | Moderasi yang mementingkan deteksi toksisitas langka |

---

## 🎨 Fitur Utama

**🔍 Tab Analisis & XAI**
- Pilihan model: bandingkan keduanya, DistilBERT, atau BiGRU
- Contoh teks: *Komentar Aman*, *Kritik Sopan*, *Penghinaan*, *Ancaman*, *Tulis Sendiri*
- Bar probabilitas keenam label dan tabel perbandingan beserta selisih skor
- Sorotan warna kata dari LIME (merah menaikkan skor, hijau menurunkan), grafik batang, dan tabel bobot

**🎚️ Kontrol di sidebar**
- Ambang keputusan 0.10 sampai 0.90 (default 0.50)
- Aktif/nonaktifkan LIME dan atur jumlah sampel

**📊 Tab lainnya**
- *Evaluasi Model:* metrik uji dan grafik perbandingan
- *Tentang Proyek:* ringkasan model dan dataset

---

## 🚀 Instalasi

### Prasyarat

- Python **3.12**
- PDM atau pip
- Koneksi internet saat pertama kali dijalankan untuk mengunduh model

### 1. Clone

```bash
git clone https://github.com/Afifuddinfala/Modul6_ML_UAP_Afifuddin-Fajrul-Falah-233.git
cd Modul6_ML_UAP_Afifuddin-Fajrul-Falah-233
```

### 2. Pasang Dependensi

**PDM (disarankan):**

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

### 3. Konfigurasi Model

Bobot model tidak disimpan di Git, melainkan diunduh ke folder `model/` dari [Affalah/toxiguard-uap-models](https://huggingface.co/Affalah/toxiguard-uap-models).

Untuk aplikasi Streamlit (lokal atau secrets di Cloud), buat `.streamlit/secrets.toml`:

```toml
HF_REPO = "Affalah/toxiguard-uap-models"
```

Untuk skrip, atur environment variable:

```bash
export HF_REPO="Affalah/toxiguard-uap-models"    # Linux / macOS
$env:HF_REPO="Affalah/toxiguard-uap-models"      # Windows PowerShell
```

---

## 💻 Penggunaan

### Menjalankan Aplikasi

```bash
pdm run streamlit run app.py     # PDM
streamlit run app.py             # pip
```

Buka `http://localhost:8501`.

### Menjalankan Tes

```bash
pdm run python -m pytest         # PDM
pip install pytest && python -m pytest    # pip
```

### Melatih Ulang (Opsional)

Letakkan `train.csv`, `test.csv`, dan `test_labels.csv` dari Kaggle di folder `data/`, lalu:

```bash
pdm run python -m src.train                              # kedua model
pdm run python -m src.train --model gru                  # gru | bert | all
pdm run python -m src.train --sample 2000                # uji coba cepat
```

> Pelatihan akan menimpa file model. `model/hasil.md` dan `assets/perbandingan.png` juga dibuat ulang, jadi jangan commit hasil dari mode `--sample`.

### Contoh Inferensi Python

```python
from src.common import LABELS, load_model

predict = load_model("bert", repo_id="Affalah/toxiguard-uap-models")  # or "gru"

probs = predict(["Shut up, nobody asked for your stupid comments here."])[0]

for label, score in zip(LABELS, probs):
    status = "DETECTED" if score >= 0.5 else "-"
    print(f"{label:15s} {score:.4f} {status}")
```

### Contoh Prediksi (dari Notebook)

| Komentar | Label | BiGRU | DistilBERT |
|---|---|---:|---:|
| "Shut up, nobody asked for your stupid comments here." | `toxic` | 0.9802 | 0.9916 |
| "If you touch my article again I will hunt you down and ruin everything you have." | `threat` | 0.2746 | 0.7383 |

---

## 🌐 Demo Langsung

**👉 [Buka ToxiGuard di Streamlit Cloud](https://modul6mluapafifuddin-fajrul-falah-233-fwck9kag7g7bskqsarjbaf.streamlit.app/)**

Masukkan komentar berbahasa Inggris, pilih model, lalu klik **Analisis Komentar**.

---

## 📁 Struktur Proyek

```text
Modul6_ML_UAP_Afifuddin-Fajrul-Falah-233/
├── .devcontainer/
│   └── devcontainer.json
├── .streamlit/
│   └── config.toml
├── assets/
│   └── perbandingan.png
├── model/
│   └── hasil.md                 # bigru/ dan distilbert/ diunduh saat runtime
├── source_code/
│   └── Final_Exam_of_Machine_Learning.ipynb
├── src/
│   ├── common.py                # praproses, kelas BiGRU, pemuat model
│   └── train.py                 # pelatihan, evaluasi, pembuatan laporan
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

## 🧰 Teknologi yang Digunakan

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

## 📚 Referensi

- Jigsaw/Conversation AI. [*Toxic Comment Classification Challenge*](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge). Kaggle.
- Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP.
- Sanh, V., et al. (2019). [*DistilBERT, a distilled version of BERT*](https://arxiv.org/abs/1910.01108). arXiv:1910.01108.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). [*"Why Should I Trust You?": Explaining the Predictions of Any Classifier*](https://arxiv.org/abs/1602.04938). KDD.

---

## 👥 Kontributor

**Afifuddin Fajrul Falah**, NIM 202310370311233
Eksplorasi data, pelatihan dan evaluasi model, integrasi LIME, aplikasi Streamlit, dan deployment.

---

## 🙏 Ucapan Terima Kasih

- Universitas Muhammadiyah Malang, Informatika, mata kuliah Machine Learning
- Kaggle dan Jigsaw atas dataset
- Hugging Face dan Streamlit atas hosting model dan deployment

---

## 📞 Kontak

- 📧 Email: afifuddinfajrulfalah@webmail.umm.ac.id
- 🐱 GitHub: [@Afifuddinfala](https://github.com/Afifuddinfala)
- 🤗 Hugging Face: [@Affalah](https://huggingface.co/Affalah)

---

## 📊 Statistik Singkat

<div align="center">

| Metrik | Nilai |
|---|---|
| 🏆 Best Macro F1 | 0.6067 (DistilBERT) |
| 📈 Best Micro F1 | 0.6697 (DistilBERT) |
| 📦 Jumlah model | 2 |
| 🏷️ Jumlah label | 6 |
| 📚 Data latih | 159.571 |
| 🧪 Data uji | 63.978 |

**Dibuat untuk UAP Machine Learning, Semester 7**

</div>
