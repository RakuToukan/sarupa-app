from pathlib import Path

import streamlit as st

from src.ui import footer, inject_css

st.set_page_config(page_title="SaRuPa – Survey Harga Rumah Portland", page_icon="🏠",
                   layout="wide")
inject_css()
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")

page = st.navigation(
    [
        st.Page("views/survei.py", title="Survei Lokasi", default=True),
        st.Page("views/perbandingan_model.py", title="Perbandingan Model"),
        st.Page("views/eksplorasi_data.py", title="Eksplorasi Data"),
        st.Page("views/tentang.py", title="Tentang"),
    ],
    position="top",
)
page.run()
footer()
