# 🥇 Gold Price Prediction App
## Analisis & Prediksi Harga Emas — Time Series Multivariat

Aplikasi Streamlit lengkap untuk prediksi harga emas (IDR/gram) menggunakan  
**SVR (RBF kernel)** dan **Random Forest** dengan **Bayesian Optimization**.

---

## 📦 Struktur Proyek

```
gold_predictor/
│
├── app.py              ← Entry point Streamlit (7 halaman)
├── preprocessing.py    ← Cleaning, outlier, feature engineering, split, scaling
├── modeling.py         ← SVR + RF + Bayesian Opt + recursive forecast
├── evaluation.py       ← MAE/RMSE/MAPE, perbandingan model, auto-insight
├── visualization.py    ← Semua grafik Plotly
├── utils.py            ← Logger, session state, build_prediction_dataframe()
├── requirements.txt
│
├── data/
│   └── sample_data.csv         ← Dataset harga emas 2018–2025 (mingguan)
├── models/
│   ├── best_model.joblib        ← Model terbaik (auto-save)
│   ├── svr_model.joblib
│   └── rf_model.joblib
└── outputs/
    ├── prediction.csv           ← Hasil prediksi lengkap
    └── report.html              ← Laporan evaluasi
```

---

## ⚙️ Instalasi

```bash
# 1. Masuk ke folder proyek
cd gold_predictor

# 2. Buat virtual environment (direkomendasikan)
python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows

# 3. Install dependensi
pip install -r requirements.txt
```

---

## 🚀 Menjalankan Aplikasi

```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

---

## 📊 Alur Penggunaan

| Langkah | Halaman | Aksi |
|---------|---------|------|
| 1 | 📂 Upload Dataset | Upload CSV/Excel atau pakai sample data bawaan |
| 2 | ⚙️ Preprocessing | Pilih strategi missing value, outlier, rasio split |
| 3 | 📊 EDA | Eksplorasi data, korelasi, distribusi, filter tanggal |
| 4 | 🤖 Modeling | Jalankan Bayesian Opt + training SVR & Random Forest |
| 5 | 📈 Prediction Result | Lihat prediksi, residual, recursive forecast |
| 6 | 📋 Evaluation | Bandingkan model, cek overfitting |
| 7 | ⬇️ Download | Download prediction.csv + report.html |

---

## 📋 Format Dataset

| Kolom | Keterangan |
|-------|-----------|
| `date` | Tanggal (datetime) |
| `gold_price_idr_gram` | Harga emas IDR/gram **(target)** |
| `gold_usd_oz` | Harga emas global USD/troy oz |
| `usd_idr` | Kurs USD/IDR |
| `inflation_pct` | Inflasi Indonesia (%) |
| `oil_price_usd` | Harga minyak Brent (USD/barrel) |

> Nama kolom berbeda? Tidak masalah — kolom dipilih melalui UI.

---

## 📄 Format Output Prediksi

```
datetime            ← Index (DatetimeIndex, ascending)
actual              ← Harga aktual (IDR/gram)
prediction          ← Hasil prediksi model (IDR/gram)
error               ← actual − prediction
abs_error           ← |error|
percentage_error    ← (error / actual) × 100 %
rolling_error       ← Rolling MAE (window=7)
moving_avg          ← Rolling mean prediksi (window=7)
flag_error          ← True jika |%error| > 5%
```

---

## 🔧 Ketentuan Teknis (Anti-Leakage)

- Data **selalu diurutkan ascending** sebelum pemrosesan
- Lag & MA dihitung dengan `shift()` — **tidak ada future data yang bocor**
- `MinMaxScaler` di-**fit hanya pada data train**, lalu di-transform ke test
- Bayesian Optimization menggunakan validasi pada **test set saja**
- Recursive forecast menggunakan **hasil prediksi sebelumnya** sebagai input lag

---

## 📦 Dependensi Utama

```
streamlit    >= 1.32
pandas       >= 2.0
scikit-learn >= 1.3
scikit-optimize >= 0.9
plotly       >= 5.18
joblib       >= 1.3
openpyxl     >= 3.1   (untuk file Excel)
```
