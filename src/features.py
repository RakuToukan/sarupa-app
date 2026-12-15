"""Konstanta dan fitur yang dipakai bersama oleh skrip training dan aplikasi."""

import numpy as np
import pandas as pd

PORTLAND_CENTER = (45.5189, -122.6793)  # Pioneer Courthouse Square

SEGMENTS = ["Terjangkau", "Menengah", "Mahal", "Premium"]
BINS = [0, 400_000, 600_000, 900_000, np.inf]
SEGMENT_RANGES = {
    "Terjangkau": "<$400rb",
    "Menengah": "$400–600rb",
    "Mahal": "$600–900rb",
    "Premium": "≥$900rb",
}
SEGMENT_COLORS = {
    "Terjangkau": "#2F7A5B",
    "Menengah": "#4A86C5",
    "Mahal": "#E08A2E",
    "Premium": "#8E63B8",
}

HOME_TYPES = ["SINGLE_FAMILY", "TOWNHOUSE", "CONDO", "APARTMENT"]
HOME_TYPE_LABELS = {
    "SINGLE_FAMILY": "Rumah tapak",
    "TOWNHOUSE": "Townhouse",
    "CONDO": "Kondominium",
    "APARTMENT": "Apartemen",
}

# Kolom di data/houses.parquet yang menjadi input model.
INPUT_COLUMNS = [
    "latitude", "longitude", "bedrooms", "bathrooms", "living_area", "year_built",
    "lot_size", "home_type", "stories", "garage", "fireplace", "cooling", "school_rating",
    "sold_month",
]
# Fitur akhir yang masuk ke XGBoost, urutannya harus sama saat training dan prediksi.
MODEL_FEATURES = [
    "latitude", "longitude", "dist_downtown_km", "bedrooms", "bathrooms", "living_area",
    "year_built", "lot_size", "home_type_code", "stories", "garage", "fireplace", "cooling",
    "school_rating", "sold_month",
]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def segment_of(price):
    index = int(np.searchsorted(BINS, price, side="right")) - 1
    return SEGMENTS[min(max(index, 0), len(SEGMENTS) - 1)]


def model_frame(inputs: pd.DataFrame) -> pd.DataFrame:
    frame = inputs[INPUT_COLUMNS].copy()
    frame["dist_downtown_km"] = haversine_km(
        frame["latitude"], frame["longitude"], *PORTLAND_CENTER)
    codes = {name: i for i, name in enumerate(HOME_TYPES)}
    frame["home_type_code"] = frame["home_type"].map(codes).astype(float)
    return frame[MODEL_FEATURES].astype(float)
