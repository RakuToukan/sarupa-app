# SaRuPa – Survey Harga Rumah Portland

Aplikasi Streamlit untuk survei harga rumah di Portland, Oregon. Pengguna memilih lokasi di peta, lalu aplikasi menampilkan perkiraan harga jual, rentang harga, segmen, alasan harga, profil area, dan rumah terjual terdekat.

Data: [Portland Housing Prices/Sales Jul 2020 – Jul 2021](https://www.kaggle.com/datasets/threnjen/portland-housing-prices-sales-jul-2020-jul-2021) (Kaggle, CC0).

## Struktur

```
app.py                      entry point, navigasi atas
views/                      halaman: survei, perbandingan_model, eksplorasi_data, tentang
src/features.py             konstanta segmen + fitur model (dipakai training dan app)
src/predictor.py            muat model, prediksi, rentang harga, alasan harga (kontribusi XGBoost)
src/area.py                 rumah dalam radius, profil area, pencarian alamat/kode pos
src/photos.py               thumbnail rumah: Street View, Mapillary, cadangan satelit Esri
src/ui.py                   CSS dan komponen HTML
scripts/train_model.py      latih ulang model dari CSV mentah
models/                     xgb_model.json, meta.json, metrics.csv, test_predictions.parquet
data/houses.parquet         rumah terjual yang sudah dibersihkan (±1 MB)
tests/test_app.py           uji model dan logika area
```

## Jalankan lokal

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest tests
streamlit run app.py
```

## Latih ulang model

CSV mentah (78 MB) tidak masuk repo. Taruh `portland_housing.csv` di luar folder ini, lalu:

```
python scripts/train_model.py ..\portland_housing.csv
```

Skrip mereplikasi notebook `UAS ML.ipynb`: cleaning, split 80/20, 20 fitur hasil seleksi RF importance, dan hyperparameter hasil tuning untuk Decision Tree, Random Forest, dan XGBoost (target `log(harga)`). XGBoost disimpan sebagai model aplikasi. Jika notebook dijalankan ulang dan fitur atau hyperparameter terpilih berubah, perbarui `MODEL_FEATURES` di `src/features.py` dan `MODELS` di skrip ini.

## Foto rumah

Urutan sumber foto: Google Street View (jika `GOOGLE_MAPS_API_KEY` diisi), lalu foto Mapillary terdekat dalam 40 m (jika `MAPILLARY_TOKEN` diisi). Jika tidak ada key atau tidak ada foto, aplikasi memakai foto satelit Esri World Imagery dengan titik oranye di lokasi rumah. Esri tidak butuh key.

1. Daftar gratis di mapillary.com, buka Dashboard > Developers > Register application, lalu salin **Client Token**.
2. Lokal: salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, lalu isi token. File ini sudah ada di `.gitignore`.
3. Streamlit Community Cloud: isi token di Settings > Secrets dengan format yang sama.

Gambar diambil di server dan dikirim sebagai base64, jadi token tidak terlihat di browser. Atribusi Mapillary (CC BY-SA) dan Esri tampil di bawah daftar rumah.

## Deploy ke Streamlit Community Cloud

1. Push folder ini sebagai repo GitHub.
2. Di share.streamlit.io: Create app → pilih repo, branch `main`, file `app.py`.
3. Advanced settings: pilih Python 3.13 (sama dengan lokal).
4. Isi secret `GOOGLE_MAPS_API_KEY` dan/atau `MAPILLARY_TOKEN` jika memakai foto jalanan.

Disclaimer: prediksi berdasarkan transaksi Juli 2020 – Juli 2021, bukan harga pasar saat ini.
