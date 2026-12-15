"""Konstanta dan fitur yang dipakai bersama oleh skrip training dan aplikasi.

Fitur dan preprocessing mengikuti notebook "UAS ML.ipynb": seleksi RF importance, 20 fitur.
"""

import numpy as np
import pandas as pd

PORTLAND_CENTER = (45.5189, -122.6793)  # Pioneer Courthouse Square
LATEST_SALE_MONTH = 7  # Juli: bulan terakhir data, dipakai untuk semua prediksi di aplikasi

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

HOME_TYPE_LABELS = {
    "SINGLE_FAMILY": "Rumah tapak",
    "TOWNHOUSE": "Townhouse",
    "CONDO": "Kondominium",
    "APARTMENT": "Apartemen",
}

# BEST_FEATURES dari notebook (RF importance, 20 fitur). Urutan harus sama saat training dan prediksi.
MODEL_FEATURES = [
    "livingArea", "dist_downtown_km", "lotSize", "longitude", "schools/1/rating",
    "appliances__built_in_refrigerator", "latitude", "resoFacts/hasAssociation", "sale_month",
    "schools/1/distance", "yearBuilt", "schools/0/distance", "address/zipcode", "schools/2/size",
    "schools/2/distance", "house_age", "solarPotential/buildFactor", "bathrooms",
    "appliances__count", "schools/0/size",
]
# Fitur yang tersimpan apa adanya di data/houses.parquet (sisanya dihitung di model_frame).
RAW_FEATURES = [f for f in MODEL_FEATURES if f not in ("dist_downtown_km", "house_age", "address/zipcode")]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def segment_of(price):
    index = int(np.searchsorted(BINS, price, side="right")) - 1
    return SEGMENTS[min(max(index, 0), len(SEGMENTS) - 1)]


def model_frame(inputs: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Ubah input mentah menjadi 20 fitur model, persis seperti encode() di notebook.

    inputs butuh kolom RAW_FEATURES, "zipcode" (teks 5 digit) dan "sale_year".
    meta berisi "medians" dan "zipcode_freq" yang dihitung dari data train.
    """
    frame = inputs.copy()
    frame["dist_downtown_km"] = haversine_km(
        frame["latitude"], frame["longitude"], *PORTLAND_CENTER)
    year_built = frame["yearBuilt"].where(frame["yearBuilt"].between(1850, 2022))
    frame["house_age"] = (frame["sale_year"] - year_built).clip(lower=0)
    frame["address/zipcode"] = frame["zipcode"].map(meta["zipcode_freq"]).fillna(0)
    frame = frame[MODEL_FEATURES].astype(float)
    return frame.fillna(pd.Series(meta["medians"]))
