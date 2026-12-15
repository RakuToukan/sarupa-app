"""Thumbnail rumah dari Google Street View Static API.

Key dibaca dari st.secrets["GOOGLE_MAPS_API_KEY"] atau variabel lingkungan dengan nama sama.
Gambar diambil di server lalu dikirim sebagai base64, sehingga key tidak muncul di browser.
Tanpa key, aplikasi menampilkan placeholder.
"""

import base64
import os

import requests
import streamlit as st

API = "https://maps.googleapis.com/maps/api/streetview"


def api_key():
    try:
        key = st.secrets.get("GOOGLE_MAPS_API_KEY")
    except Exception:  # tidak ada secrets.toml
        key = None
    return key or os.environ.get("GOOGLE_MAPS_API_KEY")


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def thumbnail(lat, lon, size="240x150"):
    """Kembalikan data URI JPEG, atau None jika tidak ada key atau foto."""
    key = api_key()
    if not key:
        return None
    params = {"location": f"{lat:.6f},{lon:.6f}", "source": "outdoor", "key": key}
    try:
        meta = requests.get(f"{API}/metadata", params=params, timeout=5).json()
        if meta.get("status") != "OK":
            return None
        image = requests.get(API, params={**params, "size": size, "fov": 80}, timeout=8)
        image.raise_for_status()
    except requests.RequestException:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(image.content).decode()
