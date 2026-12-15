import streamlit as st

from src.features import SEGMENT_RANGES
from src.ui import page_header

page_header("Tentang", "Tentang SaRuPa",
            "Aplikasi survei harga rumah Portland untuk tugas UAS Machine Learning.")

st.markdown("""
**Cara pakai**

1. Klik titik di peta atau cari alamat / kode pos.
2. Lihat perkiraan harga, rentang harga, dan alasannya.
3. Ubah spesifikasi rumah di kartu *Sesuaikan Rumah* untuk prediksi baru.
4. Simpan hingga 3 lokasi untuk dibandingkan.

**Data**

- [Portland Housing Prices/Sales Jul 2020 – Jul 2021](https://www.kaggle.com/datasets/threnjen/portland-housing-prices-sales-jul-2020-jul-2021), Kaggle (threnjen), lisensi CC0.
- Hanya rumah berstatus terjual dengan harga ≥ $50.000.
- Foto rumah dari Google Street View atau Mapillary. Jika tidak ada, dipakai foto satelit Esri World Imagery.

**Model**

- XGBoost Regressor, target log(harga jual), 15 fitur: lokasi, jarak ke pusat kota, kamar,
  luas, tahun dibangun, luas tanah, tipe rumah, fasilitas, rating sekolah, dan bulan transaksi.
- Prediksi memakai kondisi pasar bulan terakhir data (Juli 2021).
- Rentang harga adalah persentil 10–90 rasio harga aktual / prediksi di data test.
- Alasan harga dihitung dari kontribusi fitur XGBoost (SHAP), dikonversi ke perkiraan USD.
""")

st.markdown("**Segmen harga**")
st.table({"Segmen": list(SEGMENT_RANGES), "Rentang": list(SEGMENT_RANGES.values())})

st.warning("Prediksi berdasarkan transaksi Juli 2020 – Juli 2021, bukan harga pasar saat ini, "
           "dan bukan nasihat keuangan atau penilaian properti.")
