from html import escape

import folium
import streamlit as st
from streamlit_folium import st_folium

from src import area as area_lib
from src.features import (HOME_TYPE_LABELS, PORTLAND_CENTER, SEGMENT_COLORS, SEGMENTS,
                          haversine_km)
from src.predictor import load_houses, load_meta, predict
from src.photos import ATTRIBUTION, house_photo
from src.ui import GREEN, badge, html, legend, number, page_header, usd, usd_k

RADIUS_OPTIONS = {"0,5 km": 0.5, "1 km": 1.0, "2 km": 2.0}
MAP_SAMPLE = 1000

houses = load_houses()
meta = load_meta()
state = st.session_state
state.setdefault("selected", None)      # (lat, lon) lokasi terpilih
state.setdefault("last_click", None)
state.setdefault("overrides", {})       # nilai form yang diubah pengguna, per lokasi
state.setdefault("saved", [])


@st.cache_data
def map_sample():
    return houses.sample(min(MAP_SAMPLE, len(houses)), random_state=7)


def location_id(point):
    return f"{point[0]:.5f},{point[1]:.5f}"


def select(point):
    state.selected = point


def build_map(selected, radius_km, area):
    center, zoom = (selected, 14 if radius_km <= 1 else 13) if selected else (PORTLAND_CENTER, 11)
    fmap = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap",
                      control_scale=True)
    # Redupkan peta dasar supaya titik segmen lebih menonjol.
    fmap.get_root().header.add_child(folium.Element(
        "<style>.leaflet-tile-pane{filter:grayscale(0.85) brightness(1.04) contrast(0.9)}</style>"))
    # Lingkaran radius digambar paling bawah dan tidak menangkap mouse, supaya titik di
    # dalamnya tetap bisa di-hover dan klik di dalam radius tetap memilih lokasi baru.
    if selected:
        folium.Circle(selected, radius=radius_km * 1000, color=GREEN, weight=1.5,
                      fill=True, fill_color=GREEN, fill_opacity=0.08,
                      interactive=False).add_to(fmap)
    points = map_sample()
    if len(area):
        points = points.drop(index=area.index, errors="ignore")
    for frame, size in ((points, 3), (area.head(400), 4.5)):
        for row in frame.itertuples():
            color = SEGMENT_COLORS[row.segment]
            folium.CircleMarker((row.latitude, row.longitude), radius=size, color=color, weight=1,
                                fill=True, fill_color=color, fill_opacity=0.85,
                                tooltip=f"{usd_k(row.price)} · {row.segment}").add_to(fmap)
    if selected:
        folium.Marker(selected, icon=folium.Icon(color="darkgreen", icon="home", prefix="fa"),
                      tooltip="Lokasi terpilih").add_to(fmap)
    return fmap


# ---------------------------------------------------------------- kolom kiri
left, right = st.columns([1.12, 0.78], gap="large")

with left:
    page_header("Survei lokasi", "Survei Harga Rumah",
                "Jelajahi transaksi dan perkiraan harga rumah di Portland, Oregon.")

    with st.form("search", border=False):
        query_col, button_col = st.columns([5, 1], vertical_alignment="bottom")
        query = query_col.text_input("Cari", placeholder="Cari alamat atau kode pos di Portland",
                                     label_visibility="collapsed")
        if button_col.form_submit_button("Cari", width="stretch"):
            found = area_lib.search(houses, query)
            if found:
                select(found)
            else:
                st.warning("Alamat atau kode pos tidak ditemukan di data.")

    radius_label = state.get("radius") or "1 km"
    radius_km = RADIUS_OPTIONS[radius_label]
    selected = state.selected
    area = area_lib.nearby(houses, *selected, radius_km) if selected else houses.iloc[0:0]

    with st.container(key="mapbox"):
        result = st_folium(build_map(selected, radius_km, area), height=560,
                           use_container_width=True, returned_objects=["last_clicked"],
                           key="map")
    click = (result or {}).get("last_clicked")
    if click:
        point = (round(click["lat"], 6), round(click["lng"], 6))
        if point != state.last_click:
            state.last_click = point
            select(point)
            st.rerun()

    radius_col, _ = st.columns([3, 2], vertical_alignment="center")
    with radius_col:
        st.segmented_control("Radius pencarian", list(RADIUS_OPTIONS), key="radius",
                             default="1 km")
    legend()

    if state.saved:
        html('<div class="card-title" style="margin-top:28px">Lokasi tersimpan</div>'
             '<div class="card-sub">Bandingkan hingga 3 lokasi.</div>')
        st.dataframe(
            [{"Lokasi": s["label"], "Harga prediksi": usd(s["price"]), "Segmen": s["segment"],
              "Median area": usd_k(s["median"]) if s["median"] else "-",
              "Transaksi": s["count"], "Ke pusat kota": f"{number(s['dist'], 1)} km"}
             for s in state.saved],
            hide_index=True, width="stretch")
        if st.button("Hapus perbandingan"):
            state.saved = []
            st.rerun()

    html('<hr style="margin:28px 0 14px;border-color:#E3E7E4">'
         '<div class="card-title" style="font-size:0.95rem">Tentang peta</div>'
         '<p class="muted">Titik menunjukkan sampel transaksi rumah Jul 2020 – Jul 2021. '
         "Klik peta atau cari alamat untuk melihat profil area di sekitarnya.</p>")


# ---------------------------------------------------------------- kolom kanan
def empty_card(icon, icon_bg, title, text, notice=None):
    with st.container(key="card_empty"):
        notice_html = f'<div class="notice error">{escape(notice)}</div>' if notice else ""
        html(f'<div class="empty-state"><div class="empty-icon" style="background:{icon_bg}">'
             f'{icon}</div><div class="card-title">{escape(title)}</div>'
             f'<p class="muted" style="max-width:300px;margin:8px auto 18px">{escape(text)}</p>'
             f"</div>{notice_html}")
        st.button("Simpan untuk dibandingkan", disabled=True, width="stretch", key="save_off")
    html('<p class="small" style="margin-top:10px">Berdasarkan transaksi Jul 2020 – Jul 2021, '
         "bukan harga pasar saat ini.</p>")


def reason_rows(inputs, impacts):
    dist = haversine_km(inputs["latitude"], inputs["longitude"], *PORTLAND_CENTER)
    labels = {
        "lokasi": f"Jarak {number(dist, 0)} km dari pusat kota",
        "luas": f"Luas {number(inputs['living_area'])} sqft",
        "kamar_tidur": f"{number(inputs['bedrooms'])} kamar tidur",
        "kamar_mandi": f"{number(inputs['bathrooms'], 1).removesuffix(',0')} kamar mandi",
        "tahun": f"Dibangun tahun {inputs['year_built']:.0f}",
        "tanah": f"Tanah {number(inputs['lot_size'])} sqft",
        "tipe": HOME_TYPE_LABELS.get(inputs["home_type"], inputs["home_type"]),
        "sekolah": f"Rating sekolah sekitar {number(inputs['school_rating'], 1)}/10",
        "fasilitas": "Garasi, perapian, AC, jumlah lantai",
    }
    top = sorted((k for k in impacts if k != "waktu"), key=lambda k: -abs(impacts[k]))[:5]
    scale = max(abs(impacts[k]) for k in top) or 1
    rows = ""
    for key in top:
        value = impacts[key]
        width = abs(value) / scale * 50
        positive = value >= 0
        color = "#2F7A5B" if positive else "#E08A2E"
        position = f"left:50%;width:{width:.1f}%" if positive else f"right:50%;width:{width:.1f}%"
        sign = "+" if positive else "−"
        rows += (f'<div class="reason"><span>{escape(labels[key])}</span>'
                 f'<div class="axis"><div class="bar" style="{position};background:{color}"></div></div>'
                 f'<span class="value" style="color:{color}">{sign}{usd_k(abs(value))}</span></div>')
    return rows


def house_cards(area):
    cards = ""
    for row in area.head(5).itertuples():
        image, source = house_photo(round(row.latitude, 6), round(row.longitude, 6))
        if image:
            pin = '<span class="thumb-pin"></span>' if source == "Satelit" else ""
            thumb = (f'<div class="thumb-wrap"><img class="thumb" src="{image}" alt="Foto {source}">'
                     f'{pin}<span class="thumb-tag">{source}</span></div>')
        else:
            thumb = '<div class="thumb empty">Foto tidak<br>tersedia</div>'
        details = []
        if row.bedrooms > 0:
            details.append(f"{row.bedrooms:.0f} tidur")
        if row.bathrooms > 0:
            details.append(f"{number(row.bathrooms, 1).removesuffix(',0')} mandi")
        if row.living_area > 0:
            details.append(f"{number(row.living_area)} sqft")
        cards += (f'<div class="house">{thumb}<div>'
                  f'<div><span class="house-price">{usd_k(row.price)}</span> &nbsp;{badge(row.segment)}</div>'
                  f'<div class="house-meta">{escape(str(row.address))}</div>'
                  f'<div class="house-meta">{" · ".join(details)}</div></div>'
                  f'<div class="house-meta" style="text-align:right">{number(row.distance_km, 1)} km'
                  f"<br>{row.date_sold}</div></div>")
    return cards


with right:
    if not selected:
        empty_card("⌖", "#E8F0EC", "Klik peta untuk memilih lokasi",
                   "Pilih titik di wilayah Portland untuk melihat harga, profil area, "
                   "dan rumah terjual.")
    elif area_lib.is_out_of_area(houses, *selected):
        empty_card('<span style="color:#C8741F;font-weight:700">!</span>', "#FDF0E1",
                   "Lokasi di luar wilayah",
                   "Pilih lokasi di wilayah Portland, Oregon untuk melihat perkiraan harga rumah.",
                   notice="Prediksi tidak tersedia di lokasi ini.")
    else:
        loc_id = location_id(selected)
        defaults = area_lib.default_inputs(area, houses, *selected, meta["latest_sold_month"])
        inputs = {**defaults, **state.overrides.get(loc_id, {})}
        result = predict(inputs)
        profile = area_lib.area_profile(area)
        label = area_lib.place_label(houses, *selected)

        # Hasil prediksi
        with st.container(key="card_result"):
            notice = ""
            if profile["count"] == 0:
                notice = ('<div class="notice warn">Belum ada transaksi di radius ini, perbesar '
                          "radius. Form diisi median seluruh data.</div>")
            elif profile["count"] < area_lib.LIMITED_DATA:
                notice = (f'<div class="notice warn">⚠ Data terbatas: {profile["count"]} '
                          "transaksi</div>")
            compare = ""
            if profile["count"]:
                share = (area["price"] < result["price"]).mean() * 100
                compare = (f"Lebih mahal dari {share:.0f}% transaksi di area ini" if share >= 50
                           else f"Lebih murah dari {100 - share:.0f}% transaksi di area ini")
            html(f'<div class="eyebrow">Hasil prediksi</div>'
                 f'<div class="card-title" style="font-size:1rem">Perkiraan harga rumah</div>'
                 f'{notice}<div class="price-row"><span class="price">{usd(round(result["price"], -3))}</span>'
                 f'{badge(result["segment"])}</div>'
                 f'<p class="muted" style="margin:6px 0 2px">Rentang {usd(round(result["low"], -3))} – '
                 f'{usd(round(result["high"], -3))}</p>'
                 f'<p style="font-size:0.88rem;font-weight:500;margin-bottom:14px">{compare}</p>')
            already = any(s["id"] == loc_id for s in state.saved)
            if st.button("Tersimpan" if already else "Simpan untuk dibandingkan", type="primary",
                         width="stretch", disabled=already or len(state.saved) >= 3):
                state.saved.append({
                    "id": loc_id, "label": label, "price": round(result["price"], -3),
                    "segment": result["segment"], "median": profile["median_price"],
                    "count": profile["count"],
                    "dist": haversine_km(*selected, *PORTLAND_CENTER)})
                st.rerun()
        html('<p class="small" style="margin:8px 0 18px">Berdasarkan transaksi Jul 2020 – '
             "Jul 2021, bukan harga pasar saat ini.</p>")

        # Alasan harga
        with st.container(key="card_reasons"):
            html('<div class="card-title">Alasan Harga</div>'
                 '<div class="card-sub">Perkiraan dampak terhadap harga</div>'
                 + reason_rows(inputs, result["impacts"]))

        # Profil area
        radius_text = radius_label.replace(" ", "")
        with st.container(key="card_profile"):
            sub = ('<div class="card-sub">Data terbatas — interpretasikan dengan hati-hati.</div>'
                   if profile["count"] < area_lib.LIMITED_DATA
                   else f'<div class="card-sub">{escape(label)}</div>')

            def stat(value, fmt):
                return fmt(value) if profile["count"] and value == value else "-"

            stats = [
                ("Transaksi", str(profile["count"])),
                ("Median harga", stat(profile["median_price"], usd_k)),
                ("Kamar tidur", stat(profile["bedrooms"], lambda v: number(v))),
                ("Kamar mandi", stat(profile["bathrooms"], lambda v: number(v, 1).removesuffix(",0"))),
                ("Luas", stat(profile["living_area"], lambda v: f"{number(v)} sqft")),
                ("Tahun dibangun", stat(profile["year_built"], lambda v: f"{v:.0f}")),
            ]
            grid = "".join(f'<div><div class="stat-label">{n}</div><div class="stat-value">{v}</div></div>'
                           for n, v in stats)
            composition = ""
            if profile["count"]:
                shares = [(s, profile["segments"].get(s, 0) * 100) for s in SEGMENTS]
                bars = "".join(f'<div style="width:{p:.1f}%;background:{SEGMENT_COLORS[s]}"></div>'
                               for s, p in shares if p)
                labels = "".join(f'<div style="width:{p:.1f}%">{p:.0f}%</div>' for s, p in shares if p)
                composition = ('<hr style="border-color:#E3E7E4;margin:18px 0 12px">'
                               '<div style="font-size:0.85rem;font-weight:500">Komposisi segmen</div>'
                               f'<div class="stack">{bars}</div><div class="stack-labels">{labels}</div>')
            html(f'<div class="card-title">Profil Area ({radius_text})</div>{sub}'
                 f'<div class="stats">{grid}</div>{composition}')

        # Sesuaikan rumah
        with st.container(key="card_adjust"):
            html('<div class="card-title">Sesuaikan Rumah</div>'
                 '<div class="card-sub">Ubah karakteristik untuk prediksi baru</div>')
            with st.form(f"adjust_{loc_id}", border=False):
                c1, c2 = st.columns(2)
                bedrooms = c1.number_input("Kamar tidur", 0, 12, int(inputs["bedrooms"]))
                bathrooms = c2.number_input("Kamar mandi", 0.0, 10.0, float(inputs["bathrooms"]), 0.5,
                                       format="%.1f")
                living = c1.number_input("Luas (sqft)", 200, 20000, int(inputs["living_area"]), 50)
                year = c2.number_input("Tahun dibangun", 1850, 2021, int(inputs["year_built"]))
                home_type = st.selectbox("Tipe rumah", list(HOME_TYPE_LABELS),
                                         index=list(HOME_TYPE_LABELS).index(inputs["home_type"]),
                                         format_func=HOME_TYPE_LABELS.get)
                if st.form_submit_button("Hitung Ulang", type="primary", width="stretch"):
                    state.overrides[loc_id] = {
                        "bedrooms": float(bedrooms), "bathrooms": float(bathrooms),
                        "living_area": float(living), "year_built": float(year),
                        "home_type": home_type}
                    st.rerun()

        # Rumah terjual terdekat
        with st.container(key="card_houses"):
            shown = min(5, len(area))
            html('<div class="card-title">Rumah terjual terdekat</div>'
                 f'<div class="card-sub">{shown} dari {len(area)} transaksi dalam radius '
                 f"{radius_label}</div>"
                 + (house_cards(area) + f'<p class="small" style="margin:4px 0 0">{ATTRIBUTION}</p>'
                    if shown else '<p class="muted">Tidak ada transaksi dalam radius ini.</p>'))
