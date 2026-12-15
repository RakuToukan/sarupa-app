"""Thumbnail rumah. Urutan sumber: Google Street View, Mapillary, satelit Esri.

Street View butuh GOOGLE_MAPS_API_KEY (Street View Static API). Mapillary butuh access token gratis (mapillary.com/dashboard/developers), dibaca dari
st.secrets["MAPILLARY_TOKEN"] atau variabel lingkungan dengan nama sama. Tanpa token,
atau jika tidak ada foto Mapillary di dekat rumah, aplikasi memakai foto satelit Esri
yang tidak butuh key.

Gambar diambil di server lalu dikirim sebagai base64: token tidak muncul di browser dan
URL CDN Mapillary yang kedaluwarsa tidak jadi masalah.
"""

import base64
import math
import os

import requests
import streamlit as st

STREETVIEW_API = "https://maps.googleapis.com/maps/api/streetview"
MAPILLARY_API = "https://graph.mapillary.com/images"
ESRI_EXPORT = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
               "MapServer/export")
SEARCH_METERS = 40   # radius pencarian foto Mapillary di sekitar rumah
SATELLITE_WIDTH_M = 70

ATTRIBUTION = ("Foto jalanan © Google Street View / Mapillary contributors (CC BY-SA) · "
               "Satelit © Esri, Maxar, Earthstar Geographics")


def secret(name):
    try:
        value = st.secrets.get(name)
    except Exception:  # tidak ada secrets.toml
        value = None
    return value or os.environ.get(name)


def _streetview(lat, lon, key, size=(240, 150)):
    params = {"location": f"{lat:.6f},{lon:.6f}", "source": "outdoor", "key": key}
    meta = requests.get(f"{STREETVIEW_API}/metadata", params=params, timeout=5).json()
    if meta.get("status") != "OK":  # gratis, tidak memotong kuota gambar
        return None
    image = requests.get(STREETVIEW_API, timeout=8,
                         params={**params, "size": f"{size[0]}x{size[1]}", "fov": 80})
    image.raise_for_status()
    return _data_uri(image.content)


def _bbox(lat, lon, half_width_m, half_height_m):
    dlat = half_height_m / 111_320
    dlon = half_width_m / (111_320 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def _data_uri(content):
    return "data:image/jpeg;base64," + base64.b64encode(content).decode()


def _mapillary(lat, lon, token):
    bbox = _bbox(lat, lon, SEARCH_METERS, SEARCH_METERS)
    response = requests.get(MAPILLARY_API, timeout=6, params={
        "access_token": token,
        "fields": "id,thumb_256_url,computed_geometry,geometry",
        "bbox": ",".join(f"{v:.6f}" for v in bbox),
        "limit": 25,
    })
    response.raise_for_status()
    images = response.json().get("data", [])
    if not images:
        return None

    def distance(image):
        geometry = image.get("computed_geometry") or image.get("geometry")
        img_lon, img_lat = geometry["coordinates"]
        return (img_lat - lat) ** 2 + ((img_lon - lon) * math.cos(math.radians(lat))) ** 2

    nearest = min(images, key=distance)
    image = requests.get(nearest["thumb_256_url"], timeout=8)
    image.raise_for_status()
    return _data_uri(image.content)


def _satellite(lat, lon, size=(240, 150)):
    half_w = SATELLITE_WIDTH_M / 2
    bbox = _bbox(lat, lon, half_w, half_w * size[1] / size[0])
    response = requests.get(ESRI_EXPORT, timeout=8, params={
        "bbox": ",".join(f"{v:.6f}" for v in bbox), "bboxSR": 4326, "imageSR": 3857,
        "size": f"{size[0]},{size[1]}", "format": "jpg", "f": "image",
    })
    response.raise_for_status()
    if not response.headers.get("content-type", "").startswith("image/"):
        return None
    return _data_uri(response.content)


@st.cache_data(ttl=3 * 24 * 3600, show_spinner=False)
def _photo(lat, lon, google_key, mapillary_token):
    sources = [("Street View", _streetview, google_key), ("Mapillary", _mapillary, mapillary_token)]
    for name, fetch, credential in sources:
        if not credential:
            continue
        try:
            image = fetch(lat, lon, credential)
            if image:
                return image, name
        except (requests.RequestException, KeyError, ValueError):
            pass
    try:
        image = _satellite(lat, lon)
        if image:
            return image, "Satelit"
    except requests.RequestException:
        pass
    return None, None


def house_photo(lat, lon):
    """Kembalikan (data URI, sumber), sumber = "Street View", "Mapillary" atau "Satelit"."""
    # Key ikut jadi cache key, jadi hasil lama tidak terpakai setelah key diganti.
    return _photo(lat, lon, secret("GOOGLE_MAPS_API_KEY"), secret("MAPILLARY_TOKEN"))
