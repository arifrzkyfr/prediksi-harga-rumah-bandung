# Prediksi Harga Rumah di Kota Bandung

Proyek machine learning (regresi) untuk memperkirakan **harga penawaran** rumah dijual di Kota Bandung
dari luas tanah, luas bangunan, jumlah kamar, dan kecamatan, lengkap dengan aplikasi demo Streamlit.

**Demo:** https://prediksi-harga-rumah-bandung-nzyntndcpkmwcque9pdkse.streamlit.app/

## Pertanyaan proyek
Seberapa akurat harga penawaran rumah di Kota Bandung bisa diprediksi dari spesifikasi dasar dan lokasi,
dan faktor mana yang paling berpengaruh?

## Data
- Daftar harga rumah dijual di Kota Bandung (8 kolom: judul iklan, lokasi, kamar tidur, kamar mandi, carport, harga, luas tanah, luas bangunan).
- Sumber: https://www.kaggle.com/datasets/khaleeel347/harga-rumah-seluruh-kecamatan-di-kota-bandung. File CSV tidak disertakan di repo ini; unduh dari sumber aslinya.
- **7.609 baris awal menjadi 5.946 baris** setelah pembersihan.
- Data diambil sekitar April 2024 dan berisi **harga penawaran**, bukan harga transaksi.

## Metode
1. **Pembersihan:** hapus iklan duplikat (spesifikasi dan harga sama), buang iklan sewa/kontrak, harga per m² tanah yang mustahil, luas tanah/bangunan di luar rentang 20–3.000 / 20–2.000 m², dan rumah dengan lebih dari 15 kamar (kost atau salah input). Kamar bernilai 0 dianggap tidak diisi. Semua batas adalah keputusan penulis (lihat notebook).
2. **Fitur:** spesifikasi rumah, kecamatan (one-hot), rasio bangunan/tanah, dan fitur dari judul iklan (jumlah lantai, SHM, cluster/komplek, untuk usaha, kolam renang). Harga tidak dipakai untuk membuat fitur apa pun.
3. **Target:** log(harga), karena harga sangat miring ke kanan.
4. **Evaluasi:** 80% data latih dan 20% data uji. Perbandingan model dengan 5-fold cross-validation pada data latih, lalu data uji dipakai sekali untuk model final.
5. **Model:** baseline (rata-rata), Ridge, Random Forest, dan HistGradientBoosting (dituning dengan RandomizedSearchCV).

## Hasil

Cross-validation 5-fold (rata-rata, data latih):

| Model | R² (log) | RMSE (log) | MAE | Median % kesalahan |
|---|---|---|---|---|
| Random Forest | 0,876 | 0,374 | Rp 1,31 miliar | 19,0% |
| Gradient Boosting (HistGB) | 0,879 | 0,371 | Rp 1,36 miliar | 21,2% |
| Ridge | 0,862 | 0,396 | Rp 1,49 miliar | 23,5% |
| Baseline (rata-rata) | -0,001 | 1,067 | Rp 3,34 miliar | 64,5% |

Data uji (model final HistGB hasil tuning):

| | R² (log) | RMSE (log) | MAE | Median % kesalahan |
|---|---|---|---|---|
| Baseline | -0,002 | 1,048 | Rp 3,09 miliar | 65,5% |
| **Model final** | **0,894** | **0,341** | **Rp 1,13 miliar** | **18,2%** |

**Faktor paling berpengaruh** (permutation importance): luas tanah (0,442), luas bangunan (0,176), dan kecamatan (0,135). Fitur lain jauh lebih kecil.

**Analisis error:**
- Kecamatan dengan error terbesar: Cicendo (26,3%), Rancasari (23,2%), Bandung Kulon (23,1%).
- Model cenderung **kemahalan di rumah termurah** (bias median +8,4%) dan **kemurahan di rumah termahal** (-8,7%).

## Keterbatasan
- Harga penawaran, bukan harga transaksi; data sekitar April 2024.
- Tidak ada koordinat, tahun bangun, atau kondisi rumah. Median kesalahan sekitar 18% masih terlalu besar untuk penilaian properti resmi.
- Pada cross-validation, Random Forest sedikit lebih baik daripada HistGB sebelum tuning (MAE Rp 1,31 vs 1,36 miliar). Hanya HistGB yang dituning, jadi perbandingan akhir antar model belum sepenuhnya adil.
- Fitur dari judul iklan dibuat dengan pencocokan teks sederhana dan bisa meleset.
- Rumah di luar rentang data latih tidak bisa diprediksi dengan andal.

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Model (`model_harga_rumah_bandung.joblib`) dihasilkan oleh notebook `prediksi_harga_rumah_bandung.ipynb`.
Versi scikit-learn di `requirements.txt` harus sama dengan versi yang dipakai saat menyimpan model.

## Struktur repo
- `prediksi_harga_rumah_bandung.ipynb`: pembersihan, EDA, pemodelan, evaluasi
- `app.py`: aplikasi Streamlit
- `model_harga_rumah_bandung.joblib`: model terlatih
- `figures/`: grafik dari notebook
- `requirements.txt`
