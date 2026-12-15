"""Pencarian rumah di sekitar titik, profil area, dan pencarian alamat."""

import numpy as np
import pandas as pd

from src.features import LATEST_SALE_MONTH, RAW_FEATURES, haversine_km

OUT_OF_AREA_KM = 1.5  # titik tanpa transaksi sejauh ini dianggap di luar wilayah data
LIMITED_DATA = 10


def with_distance(houses, lat, lon):
    distance = haversine_km(houses["latitude"].to_numpy(), houses["longitude"].to_numpy(), lat, lon)
    return houses.assign(distance_km=distance)


def nearby(houses, lat, lon, radius_km):
    houses = with_distance(houses, lat, lon)
    return houses[houses["distance_km"] <= radius_km].sort_values("distance_km")


def is_out_of_area(houses, lat, lon):
    return with_distance(houses, lat, lon)["distance_km"].min() > OUT_OF_AREA_KM


def nearest_house(houses, lat, lon):
    return with_distance(houses, lat, lon).nsmallest(1, "distance_km").iloc[0]


def place_label(houses, lat, lon):
    nearest = nearest_house(houses, lat, lon)
    return f"{nearest['city']} {nearest['zipcode']}, Oregon"


# Fitur yang dibulatkan supaya form mudah dibaca.
ROUNDING = {"bathrooms": 0.5, "livingArea": 10, "lotSize": 10, "yearBuilt": 1}


def default_inputs(area, houses, lat, lon):
    """Input model: median area untuk tiap fitur, kode pos dari rumah terdekat.

    Jika area kosong, median diambil dari seluruh data.
    """
    source = area if len(area) else houses
    inputs = {"latitude": lat, "longitude": lon, "sale_month": float(LATEST_SALE_MONTH),
              "sale_year": 2021.0, "zipcode": nearest_house(houses, lat, lon)["zipcode"]}
    for column in RAW_FEATURES:
        if column in inputs:
            continue
        value = source[column].median()
        if pd.isna(value):
            value = houses[column].median()
        step = ROUNDING.get(column)
        inputs[column] = float(np.round(value / step) * step) if step else float(value)
    return inputs


def area_profile(area):
    return {
        "count": len(area),
        "median_price": area["price"].median(),
        "bedrooms": area["bedrooms"].median(),
        "bathrooms": area["bathrooms"].median(),
        "livingArea": area["livingArea"].median(),
        "yearBuilt": area["yearBuilt"].median(),
        "segments": area["segment"].value_counts(normalize=True).to_dict(),
    }


def search(houses, query):
    """Cari kode pos (5 digit) atau potongan alamat. Kembalikan (lat, lon) atau None."""
    query = query.strip()
    if not query:
        return None
    if query.isdigit():
        match = houses[houses["zipcode"] == query]
    else:
        text = houses["address"].str.lower() + " " + houses["city"].str.lower()
        match = houses[text.str.contains(query.lower(), regex=False, na=False)]
    if match.empty:
        return None
    if query.isdigit():
        return float(match["latitude"].median()), float(match["longitude"].median())
    first = match.iloc[0]
    return float(first["latitude"]), float(first["longitude"])
