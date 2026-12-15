"""Latih model regresi harga rumah dan ekspor artefak untuk aplikasi.

Pemakaian (dari folder sarupa-app):
    python scripts/train_model.py ../portland_housing.csv

Hasil:
    models/xgb_model.json        model XGBoost final (target log1p harga)
    models/meta.json             fitur, rentang residual, ringkasan data
    models/metrics.csv           metrik 3 algoritma di data test
    models/test_predictions.parquet
    data/houses.parquet          rumah terjual yang sudah dibersihkan, dipakai peta dan profil area
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import BINS, HOME_TYPES, SEGMENTS, model_frame, segment_of  # noqa: E402

RANDOM_STATE = 42
MIN_PRICE = 50_000  # di bawah ini bukan transaksi wajar


def to_float(series):
    return series.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)


def load_houses(csv_path):
    raw = pd.read_csv(csv_path, low_memory=False)
    sold = raw[raw["homeStatus"] == "RECENTLY_SOLD"]
    sold = sold.dropna(subset=["lastSoldPrice", "latitude", "longitude"])
    sold = sold[(sold["lastSoldPrice"] >= MIN_PRICE) & sold["homeType"].isin(HOME_TYPES)]

    date_sold = pd.to_datetime(sold["dateSold"], unit="ms")
    lot = sold["lotSize"].where(sold["lotSize"] > 0)
    school_cols = [f"schools/{i}/rating" for i in range(3)]

    houses = pd.DataFrame({
        "address": sold["abbreviatedAddress"],
        "city": sold["address/city"],
        "zipcode": sold["address/zipcode"].astype("Int64").astype(str),
        "date_sold": date_sold.dt.date.astype(str),
        "price": sold["lastSoldPrice"].astype(float),
        "latitude": sold["latitude"],
        "longitude": sold["longitude"],
        "bedrooms": sold["bedrooms"],
        "bathrooms": sold["bathrooms"],
        "living_area": sold["livingArea"].where(sold["livingArea"] > 0),
        "year_built": sold["yearBuilt"].where(sold["yearBuilt"] > 1800),
        "lot_size": lot,
        "home_type": sold["homeType"],
        "stories": sold["resoFacts/stories"],
        "garage": to_float(sold["resoFacts/hasAttachedGarage"]),
        "fireplace": to_float(sold["resoFacts/hasFireplace"]),
        "cooling": to_float(sold["resoFacts/hasCooling"]),
        "school_rating": sold[school_cols].mean(axis=1),
        "sold_month": ((date_sold.dt.year - 2020) * 12 + date_sold.dt.month - 6).astype(float),
    }).reset_index(drop=True)
    houses["segment"] = pd.cut(houses["price"], BINS, labels=SEGMENTS, right=False).astype(str)
    return raw.shape, houses


def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(np.mean(np.abs(y_pred - y_true) / y_true)),
        "R2": r2_score(y_true, y_pred),
    }


def main(csv_path):
    raw_shape, houses = load_houses(csv_path)
    print(f"Data mentah {raw_shape}, rumah terjual bersih {len(houses)}")

    X = model_frame(houses)
    y = np.log1p(houses["price"].to_numpy())
    idx_train, idx_test = train_test_split(
        np.arange(len(houses)), test_size=0.2, stratify=houses["segment"],
        random_state=RANDOM_STATE)
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, price_test = y[idx_train], houses["price"].to_numpy()[idx_test]

    models = {
        "DecisionTree": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeRegressor(max_depth=14, min_samples_leaf=8, random_state=RANDOM_STATE)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=300, max_features=0.5, min_samples_leaf=2,
                                  n_jobs=-1, random_state=RANDOM_STATE)),
        "XGBoost": XGBRegressor(n_estimators=900, learning_rate=0.04, max_depth=7,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                                n_jobs=-1, random_state=RANDOM_STATE),
    }

    rows, predictions = [], {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        pred = np.expm1(model.predict(X_test))
        predictions[name] = pred
        metrics = evaluate(price_test, pred)
        segment_hit = np.mean([segment_of(p) for p in pred] == houses["segment"].iloc[idx_test])
        rows.append({"algoritma": name, **metrics, "akurasi_segmen": segment_hit,
                     "detik_training": seconds})
        print(f"{name:13s} MAE ${metrics['MAE']:,.0f}  MAPE {metrics['MAPE']:.1%}  "
              f"R2 {metrics['R2']:.3f}  segmen {segment_hit:.1%}")

    metrics = pd.DataFrame(rows)
    pred = predictions["XGBoost"]
    test = houses.iloc[idx_test][["price", "segment"]].assign(
        predicted=pred, predicted_segment=[segment_of(p) for p in pred])

    # Rentang harga: kuantil rasio aktual / prediksi, per segmen hasil prediksi.
    ratio = test["price"] / test["predicted"]
    intervals = {"Semua": [float(ratio.quantile(0.1)), float(ratio.quantile(0.9))]}
    for segment, group in ratio.groupby(test["predicted_segment"]):
        if len(group) >= 50:
            intervals[segment] = [float(group.quantile(0.1)), float(group.quantile(0.9))]

    per_segment = (test.assign(abs_error=(test["predicted"] - test["price"]).abs(),
                               pct_error=(test["predicted"] - test["price"]).abs() / test["price"])
                   .groupby("segment")[["abs_error", "pct_error"]].mean()
                   .reindex(SEGMENTS))

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    models["XGBoost"].save_model(ROOT / "models" / "xgb_model.json")
    metrics.to_csv(ROOT / "models" / "metrics.csv", index=False)
    test.to_parquet(ROOT / "models" / "test_predictions.parquet", index=False)
    houses.to_parquet(ROOT / "data" / "houses.parquet", index=False)

    meta = {
        "deployed_model": "XGBoost",
        "target": "log1p(lastSoldPrice)",
        "latest_sold_month": float(houses["sold_month"].max()),
        "price_intervals": intervals,
        "per_segment_error": {
            seg: {"MAE": float(r.abs_error), "MAPE": float(r.pct_error)}
            for seg, r in per_segment.iterrows()},
        "data_summary": {
            "raw_rows": int(raw_shape[0]), "raw_columns": int(raw_shape[1]),
            "clean_rows": int(len(houses)), "train_rows": int(len(idx_train)),
            "test_rows": int(len(idx_test)), "model_features": int(X.shape[1]),
        },
    }
    (ROOT / "models" / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Artefak tersimpan di models/ dan data/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "portland_housing.csv")
