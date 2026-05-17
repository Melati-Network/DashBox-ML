"""D11 — order-book extractor + maker-fill band.

DEVELOPER_DEBT.md D11/D11.5. Synthetic correctness for the book math +
the honest fill BAND, plus a real-nyc extraction invariant (no raw JSON
ever leaves the extractor). Fast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.datasets.orderbook_features import (
    _levels, slippage_for_notional, depth_within, size_to_move,
    microprice, book_imbalance, maker_fill_band, extract_city,
)

NYC = Path("D:/DashBox-ML/data/raw/nyc.db")


def test_levels_sorted_best_first():
    raw = '[{"price":0.01,"size":5},{"price":0.50,"size":9},' \
          '{"price":0.20,"size":7}]'
    bids = _levels(raw, "bid")
    asks = _levels(raw, "ask")
    assert bids[0][0] == 0.50          # best bid = highest price
    assert asks[0][0] == 0.01          # best ask = lowest price
    assert _levels(None, "bid") == [] and _levels("garbage", "ask") == []


def test_slippage_zero_when_deep_then_positive():
    deep = [(0.20, 100000.0)]                       # 1 huge level
    vwap, slip, frac = slippage_for_notional(deep, 100.0, "ask")
    assert vwap == pytest.approx(0.20) and slip == 0.0 and frac == 1.0

    thin = [(0.20, 100.0), (0.21, 100.0), (0.22, 100.0)]   # $20,$21,$22
    vwap, slip, frac = slippage_for_notional(thin, 30.0, "ask")
    # $20 @0.20 (100 sh) + $10 @0.21 (47.619 sh) → vwap 30/147.619
    assert vwap == pytest.approx(30.0 / (100 + 10 / 0.21), rel=1e-6)
    assert slip == pytest.approx(vwap - 0.20) and slip > 0
    assert frac == 1.0

    # un-fillable book → partial, slippage still >= 0, frac < 1
    _, slip2, frac2 = slippage_for_notional([(0.20, 10.0)], 100.0, "ask")
    assert frac2 < 1.0 and slip2 >= 0.0


def test_microprice_depth_imbalance_move():
    assert microprice(0.18, 0.20, 100, 300) == pytest.approx(
        (0.18 * 300 + 0.20 * 100) / 400)               # = 0.185
    assert depth_within([(0.2, 100.0), (0.21, 50.0)], 1) == pytest.approx(20.0)
    bids = [(0.2, 100.0), (0.19, 50.0)]
    asks = [(0.21, 30.0), (0.22, 20.0)]
    assert book_imbalance(bids, asks, 2) == pytest.approx(
        (150 - 50) / 200)                              # 0.5
    asks_m = [(0.20, 100.0), (0.201, 50.0), (0.21, 80.0)]
    # 1% from 0.20 → limit 0.202; eat 0.20 & 0.201, stop at 0.21
    assert size_to_move(asks_m, 100.0, "ask") == pytest.approx(150.0)


def test_maker_fill_band_is_a_band_not_a_proof():
    # buy bid @0.30: ask falls to 0.30 (touch) then through 0.29 twice
    p_through = pd.DataFrame({"best_bid": [0.34, 0.31, 0.29, 0.28, 0.27],
                              "best_ask": [0.35, 0.32, 0.30, 0.29, 0.28]})
    band = maker_fill_band(p_through, 0.30, "buy", cross_ticks_required=2)
    assert band["optimistic"] is True and band["pessimistic"] is True
    assert "ASSUMPTION" in band["assumption"] or "BAND" in band["assumption"]

    # only a single touch, never clearly through → optimistic only
    p_touch = pd.DataFrame({"best_bid": [0.34, 0.31, 0.30, 0.33, 0.34],
                            "best_ask": [0.35, 0.32, 0.30, 0.34, 0.35]})
    b2 = maker_fill_band(p_touch, 0.30, "buy", cross_ticks_required=2)
    assert b2["optimistic"] is True and b2["pessimistic"] is False

    # never reaches → neither
    p_no = pd.DataFrame({"best_bid": [0.5, 0.5], "best_ask": [0.52, 0.52]})
    b3 = maker_fill_band(p_no, 0.30, "buy")
    assert b3["optimistic"] is False and b3["pessimistic"] is False


@pytest.fixture(scope="module")
def nyc_ob():
    if not NYC.exists():
        pytest.skip("D11: data/raw/nyc.db absent")
    df = extract_city(NYC, notional_usd=100.0)
    if df.empty:
        pytest.skip("D11: nyc extract empty")
    return df


def test_extract_no_raw_json_and_scalars_sane(nyc_ob):
    # the core D11 contract: raw JSON NEVER leaves the extractor
    assert not ({"bids_json", "asks_json"} & set(nyc_ob.columns))
    for c in ("microprice", "slip_buy_$100", "slip_sell_$100",
              "depth_bid_5", "depth_ask_5", "imbalance_5",
              "n_bid_levels", "n_ask_levels"):
        assert c in nyc_ob.columns, f"missing {c}"
    s = nyc_ob["slip_buy_$100"].dropna()
    assert (s >= 0).all(), "slippage must be non-negative"
    assert nyc_ob["imbalance_5"].dropna().between(-1, 1).all()
    assert (nyc_ob["n_bid_levels"] >= 0).all()
    # bounded width — scalars only, no per-level explosion
    assert nyc_ob.shape[1] < 25


def test_extract_reproducible(nyc_ob):
    again = extract_city(NYC, notional_usd=100.0)
    pd.testing.assert_frame_equal(
        nyc_ob.reset_index(drop=True), again.reset_index(drop=True))
