"""D19 — market-gap conjunction guard (deterministic).

DEVELOPER_DEBT.md D19. Self-correction of the D17 over-flag
(`f73d228`): a `STALE_COLLECTOR` is a GATE-failing fault ONLY if weather
is stale AND the city had an active market / recent ticks. With no
recent market the staleness is the expected consequence of the
collector intentionally not collecting weather (collector C1) →
benign `MARKET_GAP`, the GATE must NOT fail. Fast, no network.

Acceptance checked here:
  * no-market + stale            → MARKET_GAP (benign)
  * recent ticks + stale         → STALE_COLLECTOR kept (real fault)
  * applies to BOTH D17 rules (per-city oVT/fcHash + cross-city recency)
  * never overrides CORRUPT / OPEN_ERROR
"""

from __future__ import annotations

import datetime as dt
import sqlite3
import sys as _sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(REPO / "scripts"))
import analyze_ingestion as ai  # noqa: E402

_sys.path.insert(0, str(Path(__file__).parent))
from test_features_duckdb import _make_rich_city_db  # noqa: E402
_sys.path.pop(0)


def _iso(h):  # 2026-05-18T{h}:00 helper
    return f"2026-05-18T{h:02d}:00:00+00:00"


# ── shared predicate ──────────────────────────────────────────────────
def test_has_recent_market_activity():
    cohort = ai._parse_ts(_iso(12))
    recent = {"tick_max": _iso(11)}                 # 1 h behind
    old = {"tick_max": _iso(2)}                      # 10 h behind
    assert ai._has_recent_market_activity(recent, cohort, 6.0) is True
    assert ai._has_recent_market_activity(old, cohort, 6.0) is False
    assert ai._has_recent_market_activity({"tick_max": None},
                                          cohort, 6.0) is False
    assert ai._has_recent_market_activity(recent, None, 6.0) is False


# ── guard downgrades a no-market STALE → MARKET_GAP ───────────────────
def test_no_market_stale_downgraded_to_market_gap():
    results = [
        {"city": "fresh", "status": "OK", "issues": [],
         "tick_max": _iso(12)},
        # stale (any D17 rule) but NO recent ticks → benign
        {"city": "lagos", "status": "STALE_COLLECTOR", "issues": ["x"],
         "tick_max": _iso(1), "mkt_target_max": None},
    ]
    ai.apply_market_gap_guard(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["lagos"] == "MARKET_GAP", results
    lg = next(r for r in results if r["city"] == "lagos")
    assert any("D19" in i and "MARKET_GAP" in i for i in lg["issues"])
    assert by["fresh"] == "OK"


def test_no_ticks_at_all_is_benign_market_gap():
    results = [{"city": "x", "status": "STALE_COLLECTOR", "issues": [],
                "tick_max": None}]
    ai.apply_market_gap_guard(results, lag_h=6.0)
    assert results[0]["status"] == "MARKET_GAP"


# ── guard KEEPS a genuine dead collector (recent ticks + stale) ───────
def test_recent_ticks_plus_stale_kept_as_fault():
    results = [
        {"city": "fresh", "status": "OK", "issues": [],
         "tick_max": _iso(12)},
        # market WAS active (ticks current) yet weather stalled → real
        {"city": "dead", "status": "STALE_COLLECTOR", "issues": ["x"],
         "tick_max": _iso(11), "mkt_target_max": "2026-05-18"},
    ]
    ai.apply_market_gap_guard(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["dead"] == "STALE_COLLECTOR", results
    dd = next(r for r in results if r["city"] == "dead")
    assert any("GENUINE" in i for i in dd["issues"])


# ── never overrides CORRUPT / OPEN_ERROR ──────────────────────────────
def test_guard_never_overrides_corrupt():
    results = [
        {"city": "ok", "status": "OK", "issues": [], "tick_max": _iso(12)},
        {"city": "bad", "status": "CORRUPT", "issues": ["img"]},
        {"city": "ope", "status": "OPEN_ERROR", "issues": ["e"]},
    ]
    ai.apply_market_gap_guard(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["bad"] == "CORRUPT" and by["ope"] == "OPEN_ERROR"


# ── interaction with the D17 recency rule (rule 2) ────────────────────
def test_recency_then_guard_no_market_is_market_gap():
    # recency flags it (obs & fc 10 h behind) but it has NO recent ticks
    # → guard turns the candidate into benign MARKET_GAP.
    results = [
        {"city": "ref", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(12)},
        {"city": "nomarket", "status": "OK", "issues": [],
         "obs_max": _iso(2), "fc_max": _iso(2), "tick_max": _iso(1)},
    ]
    ai.apply_recency_stale(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results}["nomarket"] == \
        "STALE_COLLECTOR"                      # candidate set by rule 2
    ai.apply_market_gap_guard(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results}["nomarket"] == \
        "MARKET_GAP"                           # …downgraded by D19


def test_recency_then_guard_active_market_stays_fault():
    # obs/fc 10 h behind BUT ticks current → genuine dead collector.
    results = [
        {"city": "ref", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(12)},
        {"city": "dead", "status": "OK", "issues": [],
         "obs_max": _iso(2), "fc_max": _iso(2), "tick_max": _iso(11)},
    ]
    ai.apply_recency_stale(results, lag_h=6.0)
    ai.apply_market_gap_guard(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results}["dead"] == \
        "STALE_COLLECTOR"


# ── end-to-end: D17 rule 1 (oVT/fcHash) + guard on a real DB ──────────
def test_rule1_stale_no_market_becomes_market_gap():
    """lagos-mode DB (oVT & fcHash all-NULL) is STALE by rule 1; with no
    recent market relative to the cohort the D19 guard → MARKET_GAP."""
    with tempfile.TemporaryDirectory() as t:
        db = Path(t) / "lagos.db"
        _make_rich_city_db(db, n_ticks=120)
        con = sqlite3.connect(db)
        con.execute("UPDATE observations SET obs_valid_time = NULL")
        con.execute(
            "UPDATE forecast_snapshots SET forecast_content_hash = NULL")
        con.commit()
        con.close()

        d = ai.analyze_city(db)
        assert d["status"] == "STALE_COLLECTOR"      # rule 1 candidate
        assert d.get("tick_max")                     # captured for D19

        tm = ai._parse_ts(d["tick_max"])
        # a sibling whose newest tick is 24 h AHEAD → 'lagos' has no
        # recent market relative to the cohort → benign MARKET_GAP.
        sib = {"city": "fresh", "status": "OK", "issues": [],
               "tick_max": (tm + dt.timedelta(hours=24)).isoformat()}
        results = [d, sib]
        ai.apply_market_gap_guard(results, lag_h=6.0)
        assert d["status"] == "MARKET_GAP", d["issues"]

        # …but if its OWN ticks define the cohort (a market was active),
        # rule-1 staleness is a GENUINE dead collector → stays.
        d2 = ai.analyze_city(db)
        ai.apply_market_gap_guard([d2], lag_h=6.0)
        assert d2["status"] == "STALE_COLLECTOR", d2["issues"]
