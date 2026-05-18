"""D17 — STALE_COLLECTOR detector (deterministic).

DEVELOPER_DEBT.md D17. A dead/never-redeployed collector produced data
but NEVER emitted the post-redeploy schema (obs_valid_time AND
forecast_content_hash both all-NULL while obs>0). Calibration-free —
isolates lagos (0/178 & 0/6) without false-flagging healthy cities.
Keyed on obs/forecast freshness, NOT ticks (a daily no-tick MARKET_GAP
is normal). Fast, no network.
"""

from __future__ import annotations

import sqlite3
import sys as _sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(REPO / "scripts"))
import analyze_ingestion as ai  # noqa: E402

_sys.path.insert(0, str(Path(__file__).parent))
from test_features_duckdb import _make_rich_city_db  # noqa: E402
_sys.path.pop(0)


def test_frac_num():
    assert ai._frac_num("0/178") == 0
    assert ai._frac_num("178/448") == 178
    assert ai._frac_num("ABSENT") is None
    assert ai._frac_num(None) is None


def _build(tmp: Path, ovt_null: bool, fch_null: bool) -> Path:
    db = tmp / "c.db"
    _make_rich_city_db(db, n_ticks=120)
    con = sqlite3.connect(db)
    # control the two post-redeploy schema columns explicitly
    con.execute("UPDATE observations SET obs_valid_time = "
                + ("NULL" if ovt_null else "'2026-05-18T00:00:00+00:00'"))
    con.execute("UPDATE forecast_snapshots SET forecast_content_hash = "
                + ("NULL" if fch_null else "'deadbeef'"))
    con.commit()
    con.close()
    return db


def test_stale_when_ovt_and_fchash_all_null():
    """lagos mode: obs>0 but oVT AND fcHash all-NULL → STALE_COLLECTOR."""
    with tempfile.TemporaryDirectory() as t:
        db = _build(Path(t), ovt_null=True, fch_null=True)
        d = ai.analyze_city(db)
        assert d["status"] == "STALE_COLLECTOR", d
        assert d["obs"] > 0
        assert d["issues"], "STALE_COLLECTOR must carry a diagnostic"


def test_not_stale_when_post_redeploy_schema_present():
    """Healthy collector (oVT & fcHash populated) is NEVER STALE."""
    with tempfile.TemporaryDirectory() as t:
        db = _build(Path(t), ovt_null=False, fch_null=False)
        d = ai.analyze_city(db)
        assert d["status"] != "STALE_COLLECTOR", d


def test_not_stale_when_only_one_side_null():
    """Only obs_valid_time NULL (forecast hash present) → NOT stale.
    Both must be all-NULL for the dead-collector signature."""
    with tempfile.TemporaryDirectory() as t:
        db = _build(Path(t), ovt_null=True, fch_null=False)
        d = ai.analyze_city(db)
        assert d["status"] != "STALE_COLLECTOR", d


# ── recency cross-city STALE_COLLECTOR (pure, deterministic) ──────────
def test_parse_ts():
    assert ai._parse_ts("2026-05-18T10:00:00+00:00") is not None
    assert ai._parse_ts("2026-05-18T10:00:00Z") is not None
    assert ai._parse_ts(None) is None and ai._parse_ts("nope") is None


def test_recency_flags_only_the_stale_cohort():
    # cohort newest ≈ 12:00; one city 10 h behind on BOTH obs & fc.
    fresh = lambda c, h: {"city": c, "status": "OK", "issues": [],
                          "obs_max": f"2026-05-18T{h}:00:00+00:00",
                          "fc_max": f"2026-05-18T{h}:00:00+00:00"}
    results = [fresh("eu1", "12"), fresh("eu2", "11"),
               fresh("asia1", "12"),
               {"city": "americas1", "status": "OK", "issues": [],
                "obs_max": "2026-05-18T02:00:00+00:00",     # 10 h behind
                "fc_max": "2026-05-18T02:00:00+00:00"}]
    ai.apply_recency_stale(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["americas1"] == "STALE_COLLECTOR"
    assert by["eu1"] == by["eu2"] == by["asia1"] == "OK"   # no false flags
    amer = next(r for r in results if r["city"] == "americas1")
    assert any("recency" in i for i in amer["issues"])


def test_recency_one_side_fresh_is_not_stale():
    # obs is 10 h behind but forecast is current → NOT stale (need BOTH).
    results = [
        {"city": "ref", "status": "OK", "issues": [],
         "obs_max": "2026-05-18T12:00:00+00:00",
         "fc_max": "2026-05-18T12:00:00+00:00"},
        {"city": "x", "status": "OK", "issues": [],
         "obs_max": "2026-05-18T02:00:00+00:00",   # 10 h behind
         "fc_max": "2026-05-18T12:00:00+00:00"},    # fresh
    ]
    ai.apply_recency_stale(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results}["x"] == "OK"


def test_recency_never_overrides_corrupt():
    results = [
        {"city": "ok", "status": "OK", "issues": [],
         "obs_max": "2026-05-18T12:00:00+00:00",
         "fc_max": "2026-05-18T12:00:00+00:00"},
        {"city": "bad", "status": "CORRUPT", "issues": ["x"]},  # no maxes
    ]
    ai.apply_recency_stale(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results}["bad"] == "CORRUPT"
