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
            "Decision Tree, Random Forest, dan XGBoost memprediksi log harga jual dengan 20 fitur "
            "hasil seleksi RF importance dan hyperparameter hasil tuning. Metrik dihitung di data test.")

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
        rmse_log=metrics["rmse_log"].round(4),
        akurasi_segmen=metrics["akurasi_segmen"].map("{:.1%}".format),
        detik_training=metrics["detik_training"].round(1),
    ).rename(columns={"algoritma": "Algoritma", "akurasi_segmen": "Akurasi segmen",
                      "detik_training": "Waktu training (detik)", "R2": "R²",
                      "rmse_log": "RMSE log"}),
    hide_index=True, width="stretch")

st.subheader("Seleksi fitur (5-fold CV, RMSE log harga)")
selection = pd.read_csv(ROOT / "models" / "feature_selection.csv")
selection["rata_rata"] = selection[["DecisionTree", "RandomForest", "XGBoost"]].mean(axis=1)
sel_left, sel_right = st.columns([3, 2], gap="large")
with sel_left:
    long = selection[selection["seleksi"] != "Tanpa seleksi"].melt(
        id_vars=["seleksi", "n_fitur"], value_vars=["DecisionTree", "RandomForest", "XGBoost"],
        var_name="algoritma", value_name="rmse_log")
    st.altair_chart(
        alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("n_fitur:O", title="Jumlah fitur"),
            y=alt.Y("rmse_log:Q", title="RMSE log (CV)", scale=alt.Scale(zero=False)),
            color=alt.Color("seleksi:N", title="Metode"),
            column=alt.Column("algoritma:N", title=None)).properties(width=150, height=220)
        .configure_legend(orient="bottom"))
with sel_right:
    st.dataframe(selection.round(4).rename(columns={"seleksi": "Metode", "n_fitur": "Fitur",
                                                    "rata_rata": "Rata-rata"}),
                 hide_index=True, width="stretch")
html('<p class="muted">Aturan pilih: set dengan fitur paling sedikit yang rata-rata RMSE-nya '
     "≤ 0,005 dari yang terbaik. Terpilih: <b>RF importance, 20 fitur</b> (rata-rata 0,2419, "
     "terbaik 0,2372). Sumber: notebook UAS ML.ipynb.</p>")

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

html('<p class="muted">Model yang dipakai aplikasi: XGBoost dengan 20 fitur, target '
     "log(harga). Titik di garis putus-putus berarti prediksi tepat.</p>")
