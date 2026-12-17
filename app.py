import numpy as np
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="Klasifikasi Email CEAS-08", page_icon="📧")

class EmailClassifierNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

@st.cache_resource
def load_model(path="best_ceas08_model.pth"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = EmailClassifierNet(input_dim=ckpt["input_dim"], num_classes=2)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, ckpt["vectorizer"], ckpt.get("label_map", {0: "Kelas 0", 1: "Kelas 1"})

st.title("📧 Klasifikasi Email CEAS-08 (PyTorch)")
st.write("Masukkan subjek dan isi email untuk melakukan prediksi menggunakan model `.pth`.")

try:
    model, vectorizer, label_map = load_model()
except FileNotFoundError:
    st.error(
        "File `best_ceas08_model.pth` tidak ditemukan! "
        "Jalankan `train_colab.py` di Google Colab terlebih dahulu, lalu letakkan file `.pth` "
        "di folder yang sama dengan `app.py`."
    )
    st.stop()

subject = st.text_input("Subject Email")
body = st.text_area("Body Email", height=180)
has_url = st.selectbox("Apakah mengandung URL (`urls`)?", options=[0, 1], index=0)

if st.button("Prediksi"):
    text = f"{subject} {body}".strip()
    if not text:
        st.warning("Mohon isi subject atau body email terlebih dahulu.")
    else:
        tfidf_feat = vectorizer.transform([text]).toarray().astype(np.float32)
        url_feat = np.array([[float(has_url)]], dtype=np.float32)
        features = torch.tensor(np.hstack([tfidf_feat, url_feat]))

        with torch.no_grad():
            probs = torch.softmax(model(features), dim=1).numpy()[0]
            pred_idx = int(np.argmax(probs))

        st.success(f"Hasil Prediksi: **{label_map[pred_idx]}** (Label: `{pred_idx}`)")
        st.write(f"Probabilitas Kelas 0: `{probs[0]:.4f}` | Kelas 1: `{probs[1]:.4f}`")
