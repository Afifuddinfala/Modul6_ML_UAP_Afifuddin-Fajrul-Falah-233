import html
import re

import pandas as pd
import streamlit as st
from lime.lime_text import LimeTextExplainer

from src.common import ART, LABELS, ROOT, load_model

st.set_page_config(
    page_title="ToxiGuard — Deteksi Komentar Toksik",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    .app-header {
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
        padding-bottom: 1.1rem;
        margin-bottom: 1.4rem;
    }
    .app-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin: 0 0 0.3rem 0;
        line-height: 1.25;
    }
    .app-subtitle {
        font-size: 0.96rem;
        opacity: 0.78;
        margin: 0 0 0.65rem 0;
        line-height: 1.5;
    }
    .app-meta {
        font-size: 0.82rem;
        opacity: 0.62;
    }
    .status-box {
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 1rem;
        font-size: 0.88rem;
        line-height: 1.5;
    }
    .status-safe {
        background: rgba(22, 163, 74, 0.08);
        border: 1px solid rgba(22, 163, 74, 0.25);
        border-left: 3px solid #16a34a;
    }
    .status-warn {
        background: rgba(220, 38, 38, 0.08);
        border: 1px solid rgba(220, 38, 38, 0.25);
        border-left: 3px solid #dc2626;
    }
    .toxic-tag {
        display: inline-block;
        background: rgba(220, 38, 38, 0.12);
        border: 1px solid rgba(220, 38, 38, 0.32);
        border-radius: 6px;
        padding: 0.12rem 0.5rem;
        margin: 0.28rem 0.3rem 0 0;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .bar-row {
        margin-bottom: 0.65rem;
    }
    .bar-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.84rem;
        margin-bottom: 0.22rem;
        font-variant-numeric: tabular-nums;
    }
    .bar-track {
        background: rgba(128, 128, 128, 0.16);
        border-radius: 999px;
        height: 7px;
        overflow: hidden;
    }
    .bar-fill-toxic {
        background: #dc2626;
        height: 100%;
        border-radius: 999px;
    }
    .bar-fill-safe {
        background: rgba(100, 116, 139, 0.45);
        height: 100%;
        border-radius: 999px;
    }
    .lime-text-box {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 8px;
        padding: 1rem 1.15rem;
        line-height: 2.0;
        font-size: 1rem;
    }
    .lime-legend {
        display: flex;
        gap: 1.2rem;
        font-size: 0.8rem;
        opacity: 0.78;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .legend-dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 2px;
        margin-right: 0.35rem;
        vertical-align: middle;
    }
    /* Rapikan tabel markdown pada tab Evaluasi */
    [data-testid="stMarkdownContainer"] table {
        width: 100%;
        border-collapse: collapse;
        margin: 0.75rem 0 1.4rem 0;
        font-size: 0.9rem;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        border: 1px solid rgba(128, 128, 128, 0.24);
        padding: 0.55rem 0.8rem;
        text-align: left;
    }
    [data-testid="stMarkdownContainer"] th {
        background: rgba(128, 128, 128, 0.08);
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LABEL_ID = {
    "toxic": "Toksik",
    "severe_toxic": "Sangat Toksik",
    "obscene": "Kata Kasar",
    "threat": "Ancaman",
    "insult": "Penghinaan",
    "identity_hate": "Ujaran Kebencian",
}

try:
    hf_repo = st.secrets["HF_REPO"]
except Exception:
    hf_repo = None


@st.cache_resource
def get_predictor(key: str, repo_id: str | None):
    return load_model(key, repo_id=repo_id)


def render_highlighted_lime(text: str, word_weights: list[tuple[str, float]]) -> str:
    w_map = {w.lower(): val for w, val in word_weights}
    parts = re.split(r"(\w+)", text)
    rendered = []
    for part in parts:
        w = w_map.get(part.lower(), 0.0)
        safe_part = html.escape(part)
        if w > 0.01:
            alpha = min(0.14 + abs(w) * 1.2, 0.42)
            rendered.append(
                f'<span style="background:rgba(220,38,38,{alpha:.2f});'
                f'border-bottom:2px solid #dc2626;padding:1px 4px;border-radius:4px;" '
                f'title="Pengaruh toksik: +{w:.3f}">{safe_part}</span>'
            )
        elif w < -0.01:
            alpha = min(0.14 + abs(w) * 1.2, 0.42)
            rendered.append(
                f'<span style="background:rgba(22,163,74,{alpha:.2f});'
                f'border-bottom:2px solid #16a34a;padding:1px 4px;border-radius:4px;" '
                f'title="Menurunkan skor toksik: {w:.3f}">{safe_part}</span>'
            )
        else:
            rendered.append(safe_part)
    return '<div class="lime-text-box">' + "".join(rendered) + "</div>"


def render_model_card(nama: str, probs, threshold: float):
    with st.container(border=True):
        max_score = float(probs.max())
        top_lbl = LABELS[int(probs.argmax())]
        c1, c2 = st.columns([2, 1])
        c1.subheader(nama)
        c2.metric("Skor Tertinggi", f"{max_score * 100:.1f}%", help=f"Label tertinggi: {top_lbl}")

        terdeteksi = [lbl for lbl, p in zip(LABELS, probs) if p >= threshold]
        if terdeteksi:
            tags = "".join(
                f'<span class="toxic-tag">{lbl} ({LABEL_ID[lbl]})</span>' for lbl in terdeteksi
            )
            st.markdown(
                f'<div class="status-box status-warn"><strong>Terdeteksi Toksik ({len(terdeteksi)} label)</strong><br>{tags}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-box status-safe"><strong>Non-Toksik</strong> — Tidak ada label yang melewati ambang batas.</div>',
                unsafe_allow_html=True,
            )

        for lbl, p in zip(LABELS, probs):
            pct = float(p) * 100
            is_toxic = p >= threshold
            fill_cls = "bar-fill-toxic" if is_toxic else "bar-fill-safe"
            weight = "600" if is_toxic else "400"
            opacity = "1" if is_toxic else "0.78"
            st.markdown(
                f"""
                <div class="bar-row">
                    <div class="bar-head">
                        <span style="font-weight:{weight};opacity:{opacity}">{lbl} <span style="opacity:0.65">({LABEL_ID[lbl]})</span></span>
                        <span style="font-weight:{weight};opacity:{opacity}">{pct:.1f}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="{fill_cls}" style="width:{min(max(pct, 0.8), 100.0):.1f}%"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# Header
st.markdown(
    """
    <div class="app-header">
        <div class="app-title">ToxiGuard — Klasifikasi Komentar Toksik Multi-Label</div>
        <div class="app-subtitle">
            Perbandingan arsitektur <b>BiGRU</b> dan <b>DistilBERT</b> untuk deteksi toksisitas teks dengan interpretabilitas <b>LIME</b>.
        </div>
        <div class="app-meta">
            Model: BiGRU &amp; DistilBERT &nbsp;&middot;&nbsp; 6 Label Toksik &nbsp;&middot;&nbsp; Dataset: Jigsaw (159K+ data latih)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

CONTOH = {
    "Komentar Aman": "Thank you very much for improving this article and explaining the sources clearly!",
    "Kritik Sopan": "I disagree with your argument here, could you provide stronger evidence for this claim?",
    "Penghinaan": "Shut up, nobody asked for your stupid comments here.",
    "Ancaman": "If you touch my article again I will hunt you down and ruin everything you have.",
    "Tulis Sendiri": "",
}

with st.sidebar:
    st.subheader("Pengaturan")
    pilihan_model = st.selectbox("Pilih Model", ["Bandingkan Keduanya", "DistilBERT", "BiGRU"])
    threshold = st.slider("Ambang Batas Probabilitas", 0.1, 0.9, 0.5, 0.05)
    st.divider()
    pakai_lime = st.toggle("Aktifkan Penjelasan XAI (LIME)", value=True)
    num_samples_lime = st.slider("Jumlah Sampel LIME", 50, 300, 120, 10) if pakai_lime else 0
    st.divider()
    st.caption(
        "Ambang batas standar adalah **0.50**. Turunkan untuk deteksi lebih sensitif, atau naikkan agar lebih ketat."
    )

tab_pred, tab_eval, tab_info = st.tabs(["Analisis & XAI", "Evaluasi Model", "Tentang Proyek"])

with tab_pred:
    preset = st.radio("Contoh teks:", list(CONTOH.keys()), horizontal=True)
    teks = st.text_area(
        "Masukkan komentar berbahasa Inggris:",
        value=CONTOH[preset],
        height=115,
        placeholder="Ketik atau tempel komentar berbahasa Inggris di sini...",
    )

    col_btn, col_len = st.columns([1, 3], vertical_alignment="center")
    analisis_klik = col_btn.button("Analisis Komentar", type="primary", width="stretch")
    col_len.caption(f"Panjang input: **{len(teks.split())} kata** · Model aktif: **{pilihan_model}**")

    if analisis_klik:
        if not teks.strip():
            st.warning("Silakan masukkan komentar terlebih dahulu.")
        else:
            models_to_run = (
                [("BiGRU", "gru"), ("DistilBERT", "bert")]
                if pilihan_model == "Bandingkan Keduanya"
                else [(pilihan_model, "gru" if pilihan_model == "BiGRU" else "bert")]
            )

            hasil = {}
            predictors = {}
            with st.spinner("Menjalankan inferensi model..."):
                for label_nama, key in models_to_run:
                    try:
                        pred_fn = get_predictor(key, hf_repo)
                        predictors[label_nama] = pred_fn
                        hasil[label_nama] = pred_fn([teks])[0]
                    except FileNotFoundError as e:
                        st.error(f"{label_nama}: {e}")

            if hasil:
                cols = st.columns(len(hasil))
                for col, (nama, probs) in zip(cols, hasil.items()):
                    with col:
                        render_model_card(nama, probs, threshold)

                if len(hasil) == 2:
                    with st.expander("Tabel Perbandingan Probabilitas"):
                        df_cmp = pd.DataFrame(
                            {
                                "Label": LABELS,
                                "BiGRU": hasil["BiGRU"],
                                "DistilBERT": hasil["DistilBERT"],
                                "Selisih (DistilBERT - BiGRU)": hasil["DistilBERT"] - hasil["BiGRU"],
                            }
                        ).set_index("Label")
                        st.dataframe(df_cmp.style.format("{:.3f}"), width="stretch")

                if pakai_lime and predictors:
                    st.divider()
                    target_model = "DistilBERT" if "DistilBERT" in predictors else list(predictors.keys())[0]
                    probs_target = hasil[target_model]
                    top_idx = int(probs_target.argmax())
                    st.subheader(f"Penjelasan XAI (LIME) — {target_model}")
                    st.caption(f"Fokus label: `{LABELS[top_idx]}` ({LABEL_ID[LABELS[top_idx]]})")

                    with st.spinner("Menganalisis kontribusi kata dengan LIME..."):
                        explainer = LimeTextExplainer(class_names=LABELS)
                        exp = explainer.explain_instance(
                            teks,
                            predictors[target_model],
                            labels=[top_idx],
                            num_features=8,
                            num_samples=num_samples_lime,
                        )
                        kata_list = exp.as_list(label=top_idx)

                    st.markdown(render_highlighted_lime(teks, kata_list), unsafe_allow_html=True)
                    st.markdown(
                        """
                        <div class="lime-legend">
                            <span><span class="legend-dot" style="background:#dc2626"></span>Mendorong skor toksik</span>
                            <span><span class="legend-dot" style="background:#16a34a"></span>Menurunkan skor toksik</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    df_lime = pd.DataFrame(kata_list, columns=["Kata", "Pengaruh"]).sort_values(
                        "Pengaruh", ascending=False
                    )
                    c_chart, c_tbl = st.columns([2, 1])
                    with c_chart:
                        st.bar_chart(df_lime.set_index("Kata"))
                    with c_tbl:
                        st.dataframe(
                            df_lime.style.format({"Pengaruh": "{:+.4f}"}),
                            width="stretch",
                            hide_index=True,
                        )

with tab_eval:
    st.subheader("Perbandingan Performa Model pada Data Uji")
    hasil_md = ART / "hasil.md"
    grafik_png = ROOT / "assets" / "perbandingan.png"
    if hasil_md.exists():
        st.markdown(hasil_md.read_text(encoding="utf-8"))
    else:
        st.info("File `model/hasil.md` belum tersedia (jalankan training terlebih dahulu).")
    if grafik_png.exists():
        st.image(
            str(grafik_png),
            caption="Perbandingan F1-Score per Label (BiGRU vs DistilBERT)",
            width="stretch",
        )

with tab_info:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("BiGRU (Bidirectional GRU)")
            st.write(
                "- Arsitektur **RNN** yang membaca urutan kata dari dua arah (maju & mundur).\n"
                "- Dilatih **dari nol** pada dataset Jigsaw dengan *Embedding Layer* dan *Mean Pooling*.\n"
                "- Keunggulan: ukuran sangat ringan & waktu inferensi cepat."
            )
    with c2:
        with st.container(border=True):
            st.subheader("DistilBERT (`distilbert-base-uncased`)")
            st.write(
                "- Arsitektur **Transformer** berbasis *Self-Attention* (versi ringan dari BERT).\n"
                "- Menggunakan **Transfer Learning / Fine-Tuning** dari bobot *pre-trained* bahasa Inggris.\n"
                "- Keunggulan: memahami konteks kalimat kompleks dan menghasilkan skor F1 lebih tinggi."
            )
    with st.container(border=True):
        st.subheader("Dataset & Metodologi")
        st.write(
            "- **Dataset:** Jigsaw Toxic Comment Classification Challenge (Kaggle) — 159.571 data latih & 63.978 data uji berlabel.\n"
            "- **Tugas:** Klasifikasi Teks **Multi-Label** (6 kelas) menggunakan aktivasi **Sigmoid** & loss `BCEWithLogitsLoss`.\n"
            "- **Explainable AI:** Menggunakan **LIME** untuk mengidentifikasi kata-kata pemicu prediksi."
        )