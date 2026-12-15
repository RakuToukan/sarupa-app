import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.area import default_inputs, nearby
from src.features import PORTLAND_CENTER, model_frame, segment_of

ROOT = Path(__file__).resolve().parents[1]
houses = pd.read_parquet(ROOT / "data" / "houses.parquet")
meta = json.loads((ROOT / "models" / "meta.json").read_text())
model = xgb.XGBRegressor()
model.load_model(ROOT / "models" / "xgb_model.json")


def predict(frame):
    return np.expm1(model.predict(model_frame(frame)))


def test_predictions_in_sane_range():
    prices = predict(houses.sample(200, random_state=0))
    assert ((prices > 50_000) & (prices < 10_000_000)).all()


def test_bigger_house_costs_more():
    area = nearby(houses, *PORTLAND_CENTER, 1.0)
    base = default_inputs(area, houses, *PORTLAND_CENTER, meta["latest_sold_month"])
    small, big = predict(pd.DataFrame([{**base, "living_area": 1200}, {**base, "living_area": 3500}]))
    assert big > small


def test_downtown_has_transactions():
    assert len(nearby(houses, *PORTLAND_CENTER, 1.0)) > 0


def test_segment_bins():
    assert segment_of(399_999) == "Terjangkau"
    assert segment_of(400_000) == "Menengah"
    assert segment_of(900_000) == "Premium"
