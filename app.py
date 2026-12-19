"""Aplikasi Streamlit: perkiraan harga penawaran rumah di Kota Bandung.

Model dilatih di notebook (prediksi_harga_rumah_bandung.ipynb) dan disimpan sebagai
model_harga_rumah_bandung.joblib. File ini hanya memuat model itu dan menyusun input.
"""
import numpy as np
import pandas as pd
import streamlit as st
import joblib

MODEL_PATH = "model_harga_rumah_bandung.joblib"

# Angka dari evaluasi data uji di notebook. Ganti dengan angka hasil lari Anda sendiri.
MDAPE_TEST = 18.2          # median persentase kesalahan model final (%)
MAE_TEST_MILIAR = 1.13     # rata-rata meleset (miliar rupiah)
MAE_BASELINE_MILIAR = 3.09
MDAPE_BASELINE = 65.5
R2_LOG_TEST = 0.894

# Rentang data latih setelah pembersihan (lihat langkah 2 di notebook)
BATAS = {
    "luas_tanah": (20, 3000),
    "luas_bangunan": (20, 2000),
    "kamar": (1, 15),
    "carport": (0, 10),
}

FEATURES = [
    "kamar_tidur", "kamar_mandi", "carport", "luas_tanah", "luas_bangunan",
    "log_luas_tanah", "log_luas_bangunan", "rasio_bangunan_tanah", "lantai_di_judul",
    "ada_shm", "di_cluster", "untuk_usaha", "ada_kolam", "kecamatan",
]

st.set_page_config(page_title="Prediksi Harga Rumah Bandung", page_icon="🏠", layout="centered")


def rupiah(x: float) -> str:
    if abs(x) >= 1e9:
        return f"Rp {x / 1e9:,.2f} miliar"
    return f"Rp {x / 1e6:,.0f} juta"


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


def daftar_kecamatan(model):
    enc = model.named_steps["pre"].named_transformers_["cat"]
    return sorted(str(k) for k in enc.categories_[0])


def prediksi(model, kecamatan, luas_tanah, luas_bangunan, kamar_tidur, kamar_mandi,
             carport, lantai, shm, cluster, usaha, kolam):
    baris = pd.DataFrame([{
        "kamar_tidur": kamar_tidur,
        "kamar_mandi": kamar_mandi,
        "carport": carport,
        "luas_tanah": luas_tanah,
        "luas_bangunan": luas_bangunan,
        "log_luas_tanah": np.log1p(luas_tanah),
        "log_luas_bangunan": np.log1p(luas_bangunan),
        "rasio_bangunan_tanah": min(luas_bangunan / luas_tanah, 5),
        "lantai_di_judul": lantai,
        "ada_shm": int(shm),
        "di_cluster": int(cluster),
        "untuk_usaha": int(usaha),
        "ada_kolam": int(kolam),
        "kecamatan": kecamatan,
    }])[FEATURES]
    return float(np.expm1(model.predict(baris))[0])


st.title("🏠 Prediksi Harga Rumah di Kota Bandung")
st.caption(
    "Perkiraan **harga penawaran** (harga iklan), bukan harga transaksi. "
    "Model dilatih dari data iklan rumah dijual di Kota Bandung (sekitar April 2024)."
)

try:
    model = muat_model()
except Exception as e:  # file hilang atau versi scikit-learn tidak cocok
    st.error(
        "Model tidak bisa dimuat. Pastikan `model_harga_rumah_bandung.joblib` ada di folder yang sama "
        "dan versi scikit-learn di `requirements.txt` sama dengan versi yang dipakai saat melatih model."
    )
    st.exception(e)
    st.stop()

kecamatan_list = daftar_kecamatan(model)

with st.form("form_rumah"):
    kecamatan = st.selectbox("Kecamatan", kecamatan_list)

    c1, c2 = st.columns(2)
    luas_tanah = c1.number_input(
        "Luas tanah (m²)", min_value=1, max_value=20000, value=120, step=5
    )
    luas_bangunan = c2.number_input(
        "Luas bangunan (m²)", min_value=1, max_value=20000, value=100, step=5
    )

    c3, c4, c5 = st.columns(3)
    kamar_tidur = c3.number_input("Kamar tidur", min_value=1, max_value=50, value=3)
    kamar_mandi = c4.number_input("Kamar mandi", min_value=1, max_value=50, value=2)
    carport = c5.number_input("Carport", min_value=0, max_value=50, value=1)

    with st.expander("Fitur tambahan (opsional)"):
        lantai_txt = st.selectbox("Jumlah lantai", ["Tidak diketahui", "1", "1,5", "2", "2,5", "3", "4"])
        shm = st.checkbox("Sertifikat SHM", value=True)
        cluster = st.checkbox("Di cluster / perumahan / komplek", value=False)
        usaha = st.checkbox("Cocok untuk usaha / ruko", value=False)
        kolam = st.checkbox("Ada kolam renang", value=False)

    kirim = st.form_submit_button("Perkirakan harga", type="primary")

if kirim:
    lantai = np.nan if lantai_txt == "Tidak diketahui" else float(lantai_txt.replace(",", "."))

    peringatan = []
    if not BATAS["luas_tanah"][0] <= luas_tanah <= BATAS["luas_tanah"][1]:
        peringatan.append(f"Luas tanah di luar rentang data latih ({BATAS['luas_tanah'][0]}–{BATAS['luas_tanah'][1]} m²).")
    if not BATAS["luas_bangunan"][0] <= luas_bangunan <= BATAS["luas_bangunan"][1]:
        peringatan.append(f"Luas bangunan di luar rentang data latih ({BATAS['luas_bangunan'][0]}–{BATAS['luas_bangunan'][1]} m²).")
    if kamar_tidur > BATAS["kamar"][1] or kamar_mandi > BATAS["kamar"][1]:
        peringatan.append(f"Jumlah kamar di atas {BATAS['kamar'][1]} (data latih membuang rumah kost sebesar itu).")
    if carport > BATAS["carport"][1]:
        peringatan.append(f"Carport di atas {BATAS['carport'][1]} di luar rentang data latih.")
    if luas_bangunan / luas_tanah > 5:
        peringatan.append("Luas bangunan lebih dari 5 kali luas tanah, tidak lazim.")

    harga = prediksi(
        model, kecamatan, luas_tanah, luas_bangunan, kamar_tidur, kamar_mandi,
        carport, lantai, shm, cluster, usaha, kolam,
    )
    rendah = harga * (1 - MDAPE_TEST / 100)
    tinggi = harga * (1 + MDAPE_TEST / 100)

    st.subheader("Perkiraan harga penawaran")
    st.metric("Estimasi", rupiah(harga))
    st.write(f"Kisaran indikatif: **{rupiah(rendah)} – {rupiah(tinggi)}**")
    st.caption(
        f"Kisaran ini memakai median kesalahan model pada data uji (±{MDAPE_TEST:.0f}%). "
        "Artinya kira-kira separuh prediksi model meleset kurang dari angka itu, "
        "jadi harga sebenarnya bisa di luar kisaran."
    )
    for p in peringatan:
        st.warning(p)

with st.expander("Tentang model dan keterbatasannya"):
    st.markdown(
        f"""
**Hasil pada data uji (tidak dipakai saat melatih):**

| Metrik | Model | Baseline (tebak rata-rata) |
|---|---|---|
| Rata-rata meleset (MAE) | Rp {MAE_TEST_MILIAR:.2f} miliar | Rp {MAE_BASELINE_MILIAR:.2f} miliar |
| Median persentase kesalahan | {MDAPE_TEST:.1f}% | {MDAPE_BASELINE:.1f}% |
| R² (skala log) | {R2_LOG_TEST:.3f} | sekitar 0 |

**Keterbatasan:**
- Data adalah harga penawaran di iklan, bukan harga transaksi, dan diambil sekitar April 2024.
- Tidak ada koordinat, tahun bangun, atau kondisi rumah, sehingga kesalahan sekitar {MDAPE_TEST:.0f}% masih wajar.
- Model cenderung kemahalan untuk rumah termurah dan kemurahan untuk rumah termahal.
- Rumah di luar rentang data latih (lihat peringatan di atas) tidak bisa diprediksi dengan andal.
- Aplikasi ini untuk demonstrasi, bukan untuk penilaian properti resmi.
"""
    )
