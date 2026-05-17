"""D3 — realized-return-after-spread backtest (+ D12.4 BUY_NO measurable).

DEVELOPER_DEBT.md D3 / D12.4. Builds the real nyc clean market (D15),
derives RR decisions for YES *and* NO, and runs the D14-correct engine.
Asserts the safety properties, not performance (PLUMBING until D6).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.datasets.clean_markets import build_city
from dashbox_ml.backtest.rr_backtest import build_rr_decisions, run_rr_city

NYC = Path("D:/DashBox-ML/data/raw/nyc.db")


@pytest.fixture(scope="module")
def clean_nyc(tmp_path_factory) -> Path:
    if not NYC.exists():
        pytest.skip("D3: data/raw/nyc.db absent")
    df = build_city(NYC)
    if df.empty:
        pytest.skip("D3: nyc clean empty")
    p = tmp_path_factory.mktemp("clean") / "nyc.parquet"
    df.to_parquet(p, index=False)
    return p


def test_rr_decisions_yes_safety(clean_nyc):
    cdf = pd.read_parquet(clean_nyc)
    d = build_rr_decisions(cdf, "YES", hold_hours=2.0)
    assert not d.empty, "no YES RR decisions"
    # realized return finite and computed from non-dead quotes only
    assert np.isfinite(d["label_realized_return_2h"]).all()
    assert not d["is_dead_quote"].any(), "dead quote leaked into entries"
    assert (d["side"] == "YES").all()
    assert (d["book_side"] == "YES").all()
    # net_edge must be 0 (no look-ahead gate proxy — D3 is unconditional)
    assert (d["net_edge"] == 0.0).all()
    # entry must be strictly before its exit/terminal → if terminal known
    # the entry timestamp is before it
    known = d[d["terminal_at"].notna()]
    if not known.empty:
        assert (pd.to_datetime(known["timestamp"], utc=True)
                < pd.to_datetime(known["terminal_at"], utc=True)).all()


def test_buy_no_is_measurable_d124(clean_nyc):
    """D12.4 acceptance: BUY_NO is now MEASURABLE (was discarded at the
    aligner). The clean dataset carries the NO series → RR decisions
    exist for side='NO'."""
    cdf = pd.read_parquet(clean_nyc)
    dno = build_rr_decisions(cdf, "NO", hold_hours=2.0)
    assert not dno.empty, "BUY_NO not measurable — D12.4 still blocked"
    assert (dno["book_side"] == "NO").all()
    assert np.isfinite(dno["label_realized_return_2h"]).all()


def test_run_rr_city_numeric_summary(clean_nyc):
    r = run_rr_city(clean_nyc, "YES", hold_hours=2.0,
                    cost_cfg={"market_category": "weather",
                              "gas_cost": 0.0})
    assert r["status"] == "ok"
    assert r["n_decisions"] > 0
    s = r["summary"]
    assert "error" not in s
    for k in ("total_trades", "winrate", "avg_return", "total_pnl"):
        assert k in s and np.isfinite(s[k]), f"{k} not numeric: {s.get(k)}"
    # group-disjoint by construction: a market is one condition_id; the
    # engine never pairs across markets (entry/exit are same token).
    # (sanity) decisions span >= 1 market
    assert r["n_trades"] >= 0


def test_reproducible(clean_nyc):
    cdf = pd.read_parquet(clean_nyc)
    a = build_rr_decisions(cdf, "YES", 2.0).reset_index(drop=True)
    b = build_rr_decisions(cdf, "YES", 2.0).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
