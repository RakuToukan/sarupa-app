import altair as alt
import numpy as np
import streamlit as st

from src.features import SEGMENT_COLORS, SEGMENTS
from src.predictor import load_houses, load_meta
from src.ui import number, page_header

houses = load_houses()
summary = load_meta()["data_summary"]

page_header("Eksplorasi data", "Eksplorasi Data",
            "Transaksi rumah terjual di Portland metro, Juli 2020 – Juli 2021 (Zillow, via Kaggle).")

cols = st.columns(4)
cols[0].metric("Baris mentah", number(summary["raw_rows"]))
cols[1].metric("Kolom mentah", number(summary["raw_columns"]))
cols[2].metric("Rumah terjual bersih", number(summary["clean_rows"]))
cols[3].metric("Fitur model", f"{summary['model_features']} dari {summary['cleaned_features']}")

left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Distribusi harga jual (skala log)**")
    st.altair_chart(
        alt.Chart(houses.assign(log_price=np.log10(houses["price"]))).mark_bar(color="#1B4D3E")
        .encode(x=alt.X("log_price:Q", bin=alt.Bin(maxbins=60), title="log10(harga USD)"),
                y=alt.Y("count():Q", title="Jumlah rumah")),
        width="stretch")
with right:
    st.markdown("**Jumlah rumah per segmen**")
    counts = houses["segment"].value_counts().reindex(SEGMENTS).reset_index()
    st.altair_chart(
        alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("count:Q", title="Jumlah rumah"),
            y=alt.Y("segment:N", sort=SEGMENTS, title=None),
            color=alt.Color("segment:N", scale=alt.Scale(
                domain=SEGMENTS, range=[SEGMENT_COLORS[s] for s in SEGMENTS]), legend=None)),
        width="stretch")

st.markdown("**Sebaran segmen harga**")
sample = houses.sample(6000, random_state=3)
st.map(sample.assign(color=sample["segment"].map(SEGMENT_COLORS)),
       latitude="latitude", longitude="longitude", color="color", size=40, zoom=9)

st.markdown("**Median harga per kota (minimal 100 transaksi)**")
cities = (houses.groupby("city")["price"].agg(jumlah="count", median="median")
          .query("jumlah >= 100").reset_index())
st.altair_chart(
    alt.Chart(cities).mark_bar(color="#4A86C5", cornerRadiusEnd=4).encode(
        x=alt.X("median:Q", title="Median harga (USD)", axis=alt.Axis(format="$,.0f")),
        y=alt.Y("city:N", sort="-x", title=None),
        tooltip=["city", "jumlah", alt.Tooltip("median:Q", format="$,.0f")]),
    width="stretch")
