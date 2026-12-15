"""Pencarian rumah di sekitar titik, profil area, dan pencarian alamat."""

import numpy as np
import pandas as pd

from src.features import HOME_TYPES, haversine_km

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


def place_label(houses, lat, lon):
    nearest = with_distance(houses, lat, lon).nsmallest(1, "distance_km").iloc[0]
    return f"{nearest['city']} {nearest['zipcode']}, Oregon"


def default_inputs(area, houses, lat, lon, latest_month):
    """Isi form dengan median area; jika area kosong, pakai median seluruh data."""
    source = area if len(area) else houses

    def median(column, step=1.0):
        value = source[column].median()
        if pd.isna(value):
            value = houses[column].median()
        return float(np.round(value / step) * step)

    home_type = source["home_type"].mode()
    return {
        "latitude": lat,
        "longitude": lon,
        "bedrooms": median("bedrooms"),
        "bathrooms": median("bathrooms", 0.5),
        "living_area": median("living_area", 10),
        "year_built": median("year_built"),
        "lot_size": median("lot_size", 10),
        "home_type": home_type.iloc[0] if len(home_type) else HOME_TYPES[0],
        "stories": median("stories"),
        "garage": median("garage"),
        "fireplace": median("fireplace"),
        "cooling": median("cooling"),
        "school_rating": median("school_rating", 0.1),
        "sold_month": latest_month,
    }


def area_profile(area):
    return {
        "count": len(area),
        "median_price": area["price"].median(),
        "bedrooms": area["bedrooms"].median(),
        "bathrooms": area["bathrooms"].median(),
        "living_area": area["living_area"].median(),
        "year_built": area["year_built"].median(),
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
