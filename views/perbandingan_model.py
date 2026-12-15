import altair as alt
import pandas as pd
import streamlit as st

from src.features import SEGMENTS
from src.predictor import ROOT, load_meta
from src.ui import html, page_header, usd

meta = load_meta()
metrics = pd.read_csv(ROOT / "models" / "metrics.csv")
test = pd.read_parquet(ROOT / "models" / "test_predictions.parquet")

page_header("Perbandingan model", "Perbandingan Model Regresi",
            "Decision Tree, Random Forest, dan XGBoost memprediksi harga jual rumah. "
            "Semua metrik dihitung di data test, dalam USD.")

best = metrics.loc[metrics["MAE"].idxmin()]
cols = st.columns(4)
cols[0].metric("Model terbaik", best["algoritma"])
cols[1].metric("MAE", usd(best["MAE"]))
cols[2].metric("MAPE", f"{best['MAPE']:.1%}")
cols[3].metric("Akurasi segmen", f"{best['akurasi_segmen']:.1%}")

st.subheader("Metrik di data test")
st.dataframe(
    metrics.assign(
        MAE=metrics["MAE"].map(usd), RMSE=metrics["RMSE"].map(usd),
        MAPE=metrics["MAPE"].map("{:.1%}".format), R2=metrics["R2"].round(3),
        akurasi_segmen=metrics["akurasi_segmen"].map("{:.1%}".format),
        detik_training=metrics["detik_training"].round(1),
    ).rename(columns={"algoritma": "Algoritma", "akurasi_segmen": "Akurasi segmen",
                      "detik_training": "Waktu training (detik)", "R2": "R²"}),
    hide_index=True, width="stretch")

left, right = st.columns(2, gap="large")
with left:
    st.markdown("**MAE per algoritma (semakin kecil semakin baik)**")
    st.altair_chart(
        alt.Chart(metrics).mark_bar(color="#1B4D3E", cornerRadiusEnd=4).encode(
            x=alt.X("MAE:Q", title="MAE (USD)", axis=alt.Axis(format="$,.0f")),
            y=alt.Y("algoritma:N", title=None, sort="-x")),
        width="stretch")
with right:
    st.markdown("**Error per segmen harga, XGBoost**")
    errors = pd.DataFrame([{"Segmen": s, "MAPE": meta["per_segment_error"][s]["MAPE"]}
                           for s in SEGMENTS])
    st.altair_chart(
        alt.Chart(errors).mark_bar(color="#E08A2E", cornerRadiusEnd=4).encode(
            x=alt.X("MAPE:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Segmen:N", sort=SEGMENTS, title=None)),
        width="stretch")

st.markdown("**Harga prediksi vs harga aktual, XGBoost (data test)**")
sample = test.sample(min(2500, len(test)), random_state=1)
line = pd.DataFrame({"x": [50_000, 5_000_000], "y": [50_000, 5_000_000]})
scale = alt.Scale(type="log", domain=[50_000, 5_000_000])
st.altair_chart(
    alt.Chart(sample).mark_circle(size=12, opacity=0.4, color="#4A86C5").encode(
        x=alt.X("price:Q", title="Harga aktual (USD)", scale=scale, axis=alt.Axis(format="$~s")),
        y=alt.Y("predicted:Q", title="Harga prediksi (USD)", scale=scale,
                axis=alt.Axis(format="$~s")))
    + alt.Chart(line).mark_line(color="#1B4D3E", strokeDash=[4, 4]).encode(x="x", y="y"),
    width="stretch")

html('<p class="muted">Model yang dipakai aplikasi: XGBoost dengan 15 fitur, target '
     "log(harga). Titik di garis putus-putus berarti prediksi tepat.</p>")
