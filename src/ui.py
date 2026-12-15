"""Gaya visual dan potongan HTML yang dipakai semua halaman."""

from html import escape

import streamlit as st

from src.features import SEGMENT_COLORS, SEGMENT_RANGES, SEGMENTS

GREEN = "#1B4D3E"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body { font-family: 'Poppins', sans-serif; }
.block-container { max-width: 1320px; padding-top: 2.5rem; }
h1, h2, h3 { color: #1F2A24; letter-spacing: -0.01em; }

.eyebrow { color: #1B4D3E; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em;
           text-transform: uppercase; margin-bottom: 0.25rem; }
.page-title { font-size: 2.1rem; font-weight: 600; color: #1F2A24; margin: 0; line-height: 1.2; }
.page-sub { color: #5F6B64; margin: 0.4rem 0 1.2rem; }
.muted { color: #6B7570; font-size: 0.85rem; }
.small { color: #7A847F; font-size: 0.75rem; }

[class*="st-key-card_"] { border: 1px solid #E3E7E4; border-radius: 16px; padding: 22px 24px;
                          background: #FFFFFF; }
.card-title { font-size: 1.15rem; font-weight: 600; color: #1F2A24; margin: 0; }
.card-sub { color: #6B7570; font-size: 0.82rem; margin: 0.15rem 0 0.9rem; }

.st-key-mapbox iframe { border-radius: 16px; }

.price { font-size: 2.3rem; font-weight: 700; color: #1F2A24; line-height: 1.1; }
.price-row { display: flex; justify-content: space-between; align-items: center; margin-top: 0.4rem; }
.badge { display: inline-block; padding: 4px 14px; border-radius: 999px; font-size: 0.78rem;
         font-weight: 600; white-space: nowrap; }
.notice { border-radius: 10px; padding: 10px 14px; font-size: 0.82rem; margin: 0.6rem 0; }
.notice.warn { background: #FFF3CC; color: #7A5A00; }
.notice.error { background: #FDF0E1; color: #9A4F0C; }

.reason { display: grid; grid-template-columns: 1.6fr 1fr 64px; align-items: center;
          gap: 10px; padding: 8px 0; font-size: 0.85rem; color: #1F2A24; }
.axis { position: relative; height: 10px; }
.axis::before { content: ""; position: absolute; left: 50%; top: -8px; bottom: -8px;
                border-left: 1px solid #D5DBD7; }
.bar { position: absolute; top: 2px; height: 6px; border-radius: 4px; }
.reason .value { text-align: right; font-weight: 600; font-size: 0.8rem; }

.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px 12px; }
.stat-label { font-size: 0.66rem; color: #6B7570; text-transform: uppercase; letter-spacing: 0.04em; }
.stat-value { font-size: 1.15rem; font-weight: 600; color: #1F2A24; }
.stack { display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: 6px 0 4px; }
.stack-labels { display: flex; font-size: 0.7rem; color: #6B7570; }

.house { display: grid; grid-template-columns: 112px 1fr auto; gap: 14px; align-items: center;
         background: #F5F7F5; border-radius: 12px; padding: 10px; margin-bottom: 8px; }
.thumb-wrap { position: relative; width: 112px; height: 70px; }
.thumb-tag { position: absolute; left: 4px; bottom: 4px; background: rgba(0,0,0,0.55); color: #fff;
             font-size: 0.58rem; padding: 1px 6px; border-radius: 4px; }
.thumb-pin { position: absolute; left: 50%; top: 50%; width: 10px; height: 10px; margin: -5px 0 0 -5px;
             border-radius: 50%; background: #E08A2E; border: 2px solid #fff; }
.thumb { width: 112px; height: 70px; border-radius: 8px; object-fit: cover; display: block; }
.thumb.empty { background: #E3E7E4; color: #7A847F; font-size: 0.65rem; display: flex;
               align-items: center; justify-content: center; text-align: center; }
.house-price { font-weight: 600; color: #1F2A24; }
.house-meta { font-size: 0.72rem; color: #6B7570; }

.empty-state { text-align: center; padding: 18px 8px 8px; }
.empty-icon { width: 72px; height: 72px; border-radius: 50%; margin: 0 auto 18px;
              display: flex; align-items: center; justify-content: center; font-size: 1.6rem; }

.legend { display: flex; flex-wrap: wrap; gap: 8px 36px; margin-top: 6px; }
.legend-item { font-size: 0.82rem; color: #1F2A24; font-weight: 500; }
.legend-item span.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                        margin-right: 8px; }
.legend-item div { font-size: 0.7rem; color: #6B7570; font-weight: 400; margin-left: 18px; }
.pill { display: inline-block; background: #F5F7F5; border-radius: 10px; padding: 8px 14px;
        font-size: 0.8rem; margin-top: 10px; }
.pill b { color: #1F2A24; }
.footer { display: flex; justify-content: space-between; color: #6B7570; font-size: 0.75rem;
          border-top: 1px solid #E3E7E4; margin-top: 3rem; padding-top: 1rem; }

div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
    background: #1B4D3E; border-color: #1B4D3E; border-radius: 8px; font-weight: 600; }
div.stButton > button:disabled { background: #E8ECE9; color: #9AA39E; border-color: #E8ECE9; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def usd(value):
    return "$" + f"{value:,.0f}".replace(",", ".")


def usd_k(value):
    if abs(value) >= 1_000_000:
        return "$" + f"{value / 1_000_000:.2f}".replace(".", ",") + "jt"
    return "$" + f"{value / 1000:,.0f}".replace(",", ".") + "rb"


def number(value, decimals=0):
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def badge(segment):
    color = SEGMENT_COLORS[segment]
    return (f'<span class="badge" style="background:{color}1F;color:{color}">'
            f"{escape(segment)}</span>")


def page_header(eyebrow, title, subtitle):
    html(f'<div class="eyebrow">{escape(eyebrow)}</div>'
         f'<h1 class="page-title">{escape(title)}</h1>'
         f'<p class="page-sub">{escape(subtitle)}</p>')


def legend():
    items = "".join(
        f'<div class="legend-item"><span class="dot" style="background:{SEGMENT_COLORS[s]}"></span>'
        f"{s}<div>{SEGMENT_RANGES[s]}</div></div>"
        for s in SEGMENTS)
    html(f'<div class="eyebrow" style="color:#6B7570;margin-top:14px">Segmen harga</div>'
         f'<div class="legend">{items}</div>')


def footer():
    html('<div class="footer"><span>SaRuPa / Portland, Oregon</span>'
         "<span>Data historis untuk eksplorasi, bukan penilaian properti.</span></div>")
