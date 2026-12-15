"""Latih ulang model aplikasi dengan setup yang sama seperti notebook "UAS ML.ipynb".

Pemakaian (dari folder sarupa-app):
    python scripts/train_model.py ../portland_housing.csv

Yang direplikasi dari notebook:
- filter RECENTLY_SOLD, harga >= $50.000, buang duplikat zpid dan alamat+tanggal+harga
- target log(harga), split 80/20 random_state=42 (tanpa stratify)
- 20 fitur hasil seleksi RF importance, imputasi median dan frequency encoding dari data train
- hyperparameter hasil RandomizedSearchCV untuk ketiga algoritma

Hasil:
    models/xgb_model.json          model XGBoost final (model terbaik notebook)
    models/meta.json               fitur, median, encoding kode pos, rentang residual, ringkasan
    models/metrics.csv             metrik ketiga algoritma di data test
    models/feature_selection.csv   hasil seleksi fitur dari notebook (CV RMSE log)
    models/test_predictions.parquet
    data/houses.parquet            rumah terjual untuk peta, profil area, dan isi form
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import BINS, MODEL_FEATURES, RAW_FEATURES, SEGMENTS, model_frame, segment_of  # noqa: E402

RANDOM_STATE = 42
MIN_PRICE = 50_000

# Hyperparameter terbaik dari RandomizedSearchCV di notebook (bagian 9).
MODELS = {
    "DecisionTree": lambda: DecisionTreeRegressor(
        criterion="friedman_mse", max_depth=28, min_samples_leaf=22, random_state=RANDOM_STATE),
    "RandomForest": lambda: RandomForestRegressor(
        n_estimators=199, max_depth=20, max_features=0.3, min_samples_leaf=1,
        n_jobs=-1, random_state=RANDOM_STATE),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=338, learning_rate=0.05827022533669681, max_depth=9,
        subsample=0.679536961635522, colsample_bytree=0.7117007403531848,
        tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE),
}

# Rata-rata CV RMSE log harga per metode seleksi (notebook bagian 8, hyperparameter default).
FEATURE_SELECTION = [
    ("MI", 10, 0.2847, 0.2508, 0.2475), ("MI", 20, 0.2765, 0.2345, 0.2342),
    ("MI", 50, 0.2724, 0.2253, 0.2240), ("RF", 10, 0.2777, 0.2408, 0.2387),
    ("RF", 20, 0.2741, 0.2277, 0.2240), ("RF", 50, 0.2718, 0.2226, 0.2172),
    ("RFE-XGB", 10, 0.2791, 0.2709, 0.2628), ("RFE-XGB", 20, 0.2757, 0.2568, 0.2515),
    ("RFE-XGB", 50, 0.2715, 0.2232, 0.2205), ("Tanpa seleksi", 345, 0.2749, 0.2227, 0.2160),
]


def to_slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def to_binary(series):
    return series.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)


def load_houses(csv_path):
    raw = pd.read_csv(csv_path, low_memory=False)
    df = raw[raw["homeStatus"] == "RECENTLY_SOLD"]
    df = df.dropna(subset=["lastSoldPrice", "latitude", "longitude"])
    df = df[df["lastSoldPrice"] >= MIN_PRICE]
    df = df.drop_duplicates(subset="zpid")
    df = df.drop_duplicates(subset=["abbreviatedAddress", "address/zipcode", "dateSold", "lastSoldPrice"])
    df = df.reset_index(drop=True)

    sold = pd.to_datetime(df["dateSold"], unit="ms")
    appliance_cols = [c for c in df.columns if re.fullmatch(r"resoFacts/appliances/\d+", c)]
    appliances = df[appliance_cols]
    zipcode = df["address/zipcode"].astype("Int64").astype(str).replace("<NA>", "Unknown")

    houses = pd.DataFrame({
        "address": df["abbreviatedAddress"],
        "city": df["address/city"],
        "zipcode": zipcode,
        "date_sold": sold.dt.date.astype(str),
        "sale_year": sold.dt.year.astype(float),
        "price": df["lastSoldPrice"].astype(float),
        "bedrooms": df["bedrooms"],
        "home_type": df["homeType"],
        "appliances__built_in_refrigerator": appliances.apply(
            lambda col: col.map(to_slug, na_action="ignore")).eq("built_in_refrigerator").any(axis=1).astype(float),
        "appliances__count": appliances.notna().sum(axis=1).astype(float),
        "resoFacts/hasAssociation": to_binary(df["resoFacts/hasAssociation"]),
        "sale_month": sold.dt.month.astype(float),
    })
    for col in RAW_FEATURES:
        if col not in houses:
            houses[col] = df[col].astype(float)
    houses["segment"] = pd.cut(houses["price"], BINS, labels=SEGMENTS, right=False).astype(str)
    return raw.shape, houses


def main(csv_path):
    raw_shape, houses = load_houses(csv_path)
    print(f"Data mentah {raw_shape}, rumah terjual bersih {len(houses)}")

    y = np.log(houses["price"].to_numpy())
    idx_train, idx_test = train_test_split(np.arange(len(houses)), test_size=0.2,
                                           random_state=RANDOM_STATE)
    train, test = houses.iloc[idx_train], houses.iloc[idx_test]

    # Statistik encoding dari data train saja, seperti encode() di notebook.
    meta = {"zipcode_freq": train["zipcode"].value_counts(normalize=True).to_dict(), "medians": {}}
    unfilled = model_frame(train, {**meta, "medians": {}})
    meta["medians"] = unfilled.median().drop("address/zipcode").to_dict()
    X_train, X_test = model_frame(train, meta), model_frame(test, meta)
    y_train, y_test = y[idx_train], y[idx_test]
    actual = np.exp(y_test)

    rows, predictions, fitted = [], {}, {}
    for name, build in MODELS.items():
        model = build()
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        log_pred = model.predict(X_test)
        pred = np.exp(log_pred)
        predictions[name], fitted[name] = pred, model
        rows.append({
            "algoritma": name,
            "rmse_log": mean_squared_error(y_test, log_pred) ** 0.5,
            "R2": r2_score(actual, pred),
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": mean_squared_error(actual, pred) ** 0.5,
            "MAPE": mean_absolute_percentage_error(actual, pred),
            "akurasi_segmen": float(np.mean([segment_of(p) for p in pred] == test["segment"].to_numpy())),
            "detik_training": seconds,
        })
        r = rows[-1]
        print(f"{name:13s} RMSE log {r['rmse_log']:.4f}  R2 {r['R2']:.4f}  MAE ${r['MAE']:,.0f}  "
              f"MAPE {r['MAPE']:.1%}  segmen {r['akurasi_segmen']:.1%}  {seconds:.1f} dtk")

    metrics = pd.DataFrame(rows)
    pred = predictions["XGBoost"]
    result = test[["price", "segment"]].assign(
        predicted=pred, predicted_segment=[segment_of(p) for p in pred])

    # Rentang harga: kuantil rasio aktual / prediksi, per segmen hasil prediksi.
    ratio = result["price"] / result["predicted"]
    intervals = {"Semua": [float(ratio.quantile(0.1)), float(ratio.quantile(0.9))]}
    for segment, group in ratio.groupby(result["predicted_segment"]):
        if len(group) >= 50:
            intervals[segment] = [float(group.quantile(0.1)), float(group.quantile(0.9))]

    error = (result["predicted"] - result["price"]).abs()
    per_segment = pd.DataFrame({"MAE": error, "MAPE": error / result["price"]}) \
        .groupby(result["segment"]).mean().reindex(SEGMENTS)

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    fitted["XGBoost"].save_model(ROOT / "models" / "xgb_model.json")
    metrics.to_csv(ROOT / "models" / "metrics.csv", index=False)
    pd.DataFrame(FEATURE_SELECTION, columns=["seleksi", "n_fitur", "DecisionTree", "RandomForest", "XGBoost"]) \
        .to_csv(ROOT / "models" / "feature_selection.csv", index=False)
    result.to_parquet(ROOT / "models" / "test_predictions.parquet", index=False)
    houses.to_parquet(ROOT / "data" / "houses.parquet", index=False)

    meta.update({
        "deployed_model": "XGBoost",
        "target": "log(lastSoldPrice)",
        "feature_selection": "RF importance, 20 fitur",
        "features": MODEL_FEATURES,
        "price_intervals": intervals,
        "per_segment_error": {seg: {"MAE": float(r.MAE), "MAPE": float(r.MAPE)} for seg, r in per_segment.iterrows()},
        "median_ape": float((error / result["price"]).median()),
        "data_summary": {
            "raw_rows": int(raw_shape[0]), "raw_columns": int(raw_shape[1]),
            "clean_rows": int(len(houses)), "train_rows": int(len(idx_train)),
            "test_rows": int(len(idx_test)), "cleaned_features": 345,
            "model_features": len(MODEL_FEATURES),
        },
    })
    (ROOT / "models" / "meta.json").write_text(json.dumps(meta, indent=1))
    print("Artefak tersimpan di models/ dan data/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "portland_housing.csv")
