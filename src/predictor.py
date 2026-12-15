"""Memuat model dan data, menghitung prediksi, rentang harga, dan alasan harga."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from src.features import MODEL_FEATURES, model_frame, segment_of

ROOT = Path(__file__).resolve().parents[1]

# Fitur yang digabung jadi satu baris "alasan harga".
REASON_GROUPS = {
    "lokasi": ["latitude", "longitude", "dist_downtown_km"],
    "luas": ["living_area"],
    "kamar_tidur": ["bedrooms"],
    "kamar_mandi": ["bathrooms"],
    "tahun": ["year_built"],
    "tanah": ["lot_size"],
    "tipe": ["home_type_code"],
    "sekolah": ["school_rating"],
    "fasilitas": ["garage", "fireplace", "cooling", "stories"],
    "waktu": ["sold_month"],
}


@st.cache_resource
def load_model():
    model = xgb.XGBRegressor()
    model.load_model(ROOT / "models" / "xgb_model.json")
    return model


@st.cache_data
def load_meta():
    return json.loads((ROOT / "models" / "meta.json").read_text())


@st.cache_data
def load_houses():
    return pd.read_parquet(ROOT / "data" / "houses.parquet")


def predict(inputs: dict):
    """Kembalikan harga prediksi (USD), rentang, segmen, dan dampak tiap kelompok fitur."""
    meta = load_meta()
    frame = model_frame(pd.DataFrame([inputs]))
    booster = load_model().get_booster()
    matrix = xgb.DMatrix(frame, feature_names=MODEL_FEATURES)
    log_price = float(booster.predict(matrix)[0])
    contributions = booster.predict(matrix, pred_contribs=True)[0][:-1]  # kolom terakhir = bias

    price = float(np.expm1(log_price))
    segment = segment_of(price)
    low, high = meta["price_intervals"].get(segment, meta["price_intervals"]["Semua"])

    by_feature = dict(zip(MODEL_FEATURES, contributions))
    impacts = {}
    for group, features in REASON_GROUPS.items():
        shift = sum(by_feature[f] for f in features)
        # Perkiraan dampak dalam USD: harga sekarang dikurangi harga jika kontribusi kelompok ini nol.
        impacts[group] = price - float(np.expm1(log_price - shift))

    return {
        "price": price,
        "low": price * low,
        "high": price * high,
        "segment": segment,
        "impacts": impacts,
    }
