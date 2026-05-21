"""D17.V.1 — explicit `MARKET_GAP` as a first-class verdict.

`DEVELOPER_DEBT.md` D17.V.1, `DEVELOPER_DEBT_PLAN.md` Phase 1.5.

Extends the D19 conjunction guard. D19 emerges `MARKET_GAP` only when a
`STALE_COLLECTOR` candidate exists (stale weather + no recent ticks).
D17.V.1 also flags cities with **fresh weather** that have no recent
market activity — without it those cities silently keep status `OK` and
operators cannot see the no-market gap.

Invariants preserved:
  * D19 downgrade path unchanged (test_d19_market_gap_guard.py covers it).
  * `CORRUPT` / `OPEN_ERROR` / `STALE_COLLECTOR` never touched here.
  * A city that **never traded** (`tick_max is None`) stays `NO_TICKS`,
    never `MARKET_GAP`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(REPO / "scripts"))
import analyze_ingestion as ai  # noqa: E402


def _iso(h):
    return f"2026-05-21T{h:02d}:00:00+00:00"


# ── core relabel: OK + no recent market + fresh weather → MARKET_GAP ──
def test_ok_with_no_recent_market_becomes_market_gap():
    results = [
        {"city": "active", "status": "OK", "issues": [],
         "tick_max": _iso(12)},                     # defines cohort
        {"city": "quiet",  "status": "OK", "issues": [],
         "tick_max": _iso(2)},                      # 10 h behind, was traded
    ]
    ai.apply_market_gap_detection(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["active"] == "OK", results
    assert by["quiet"]  == "MARKET_GAP", results
    quiet = next(r for r in results if r["city"] == "quiet")
    assert any("D17.V.1" in i for i in quiet["issues"])


def test_ok_with_recent_market_stays_ok():
    results = [
        {"city": "a", "status": "OK", "issues": [], "tick_max": _iso(12)},
        {"city": "b", "status": "OK", "issues": [], "tick_max": _iso(11)},
    ]
    ai.apply_market_gap_detection(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results} == {"a": "OK", "b": "OK"}


# ── NO_TICKS (never traded) must NOT become MARKET_GAP ────────────────
def test_no_ticks_never_traded_stays_no_ticks():
    results = [
        {"city": "live",  "status": "OK", "issues": [], "tick_max": _iso(12)},
        {"city": "newbie", "status": "NO_TICKS", "issues": [],
         "tick_max": None},                       # never traded
    ]
    ai.apply_market_gap_detection(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["newbie"] == "NO_TICKS", results    # MUST stay NO_TICKS


# ── must never touch faults / hard errors ────────────────────────────
def test_does_not_override_stale_collector_corrupt_open_error():
    results = [
        {"city": "ref",   "status": "OK", "issues": [], "tick_max": _iso(12)},
        {"city": "stale", "status": "STALE_COLLECTOR", "issues": ["x"],
         "tick_max": _iso(1)},                    # would qualify if eligible
        {"city": "bad",   "status": "CORRUPT", "issues": ["img"]},
        {"city": "ope",   "status": "OPEN_ERROR", "issues": ["e"]},
    ]
    ai.apply_market_gap_detection(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["stale"] == "STALE_COLLECTOR"        # D19's job, not ours
    assert by["bad"]   == "CORRUPT"
    assert by["ope"]   == "OPEN_ERROR"


def test_does_not_override_other_quality_verdicts():
    """JOIN_FAIL / PRICE_WARN / THIN carry their own meaning — they are
    data-quality issues, NOT market-activity gaps. Leave them alone."""
    results = [
        {"city": "ref",  "status": "OK", "issues": [], "tick_max": _iso(12)},
        {"city": "jf",   "status": "JOIN_FAIL",  "issues": [],
         "tick_max": _iso(1)},
        {"city": "pw",   "status": "PRICE_WARN", "issues": [],
         "tick_max": _iso(1)},
        {"city": "thin", "status": "THIN",       "issues": [],
         "tick_max": _iso(1)},
    ]
    ai.apply_market_gap_detection(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["jf"]   == "JOIN_FAIL"
    assert by["pw"]   == "PRICE_WARN"
    assert by["thin"] == "THIN"


# ── degenerate cohort (no cohort signal) → no-op ─────────────────────
def test_empty_cohort_is_noop():
    """If no city has tick_max, there is no cohort baseline → leave
    everything alone (don't fabricate MARKET_GAP from nothing)."""
    results = [
        {"city": "a", "status": "OK", "issues": [], "tick_max": None},
        {"city": "b", "status": "OK", "issues": [], "tick_max": None},
    ]
    ai.apply_market_gap_detection(results, lag_h=6.0)
    assert all(r["status"] == "OK" for r in results)


# ── threshold sensitivity (lag_h is the operator knob) ───────────────
def test_lag_h_threshold_controls_boundary():
    results = [
        {"city": "ref", "status": "OK", "issues": [], "tick_max": _iso(12)},
        {"city": "mid", "status": "OK", "issues": [], "tick_max": _iso(7)},
    ]
    # 5 h lag: 6 h threshold ⇒ within, stays OK
    ai.apply_market_gap_detection(results, lag_h=6.0)
    assert {r["city"]: r["status"] for r in results}["mid"] == "OK"
    # 5 h lag: 3 h threshold ⇒ beyond, flagged
    ai.apply_market_gap_detection(results, lag_h=3.0)
    assert {r["city"]: r["status"] for r in results}["mid"] == "MARKET_GAP"


# ── interaction with D19: D19 runs first → guard's no-tick downgrade
#    happens; D17.V.1 catches the residual OK-with-no-market cases ────
def test_d19_then_d17v1_pipeline_order_main_uses():
    """End-to-end ordering exactly like main():
        D17 recency → D19 conjunction → D17.V.1 first-class.
    Stale + no-tick is downgraded by D19 to MARKET_GAP; a separate
    OK-but-quiet city is flagged by D17.V.1."""
    results = [
        # cohort anchor
        {"city": "active", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(12)},
        # stale weather + no recent ticks → D19 downgrades to MARKET_GAP
        {"city": "lagos_like", "status": "STALE_COLLECTOR",
         "issues": ["rule1"], "tick_max": _iso(1), "mkt_target_max": None,
         "obs_max": _iso(1), "fc_max": _iso(1)},
        # fresh weather + no recent ticks → D17.V.1 catches this
        {"city": "quiet_but_fresh", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(2)},
    ]
    ai.apply_recency_stale(results, lag_h=6.0)
    ai.apply_market_gap_guard(results, lag_h=6.0)
    ai.apply_market_gap_detection(results, lag_h=6.0)
    by = {r["city"]: r["status"] for r in results}
    assert by["active"]           == "OK"
    assert by["lagos_like"]       == "MARKET_GAP", results  # D19 downgrade
    assert by["quiet_but_fresh"]  == "MARKET_GAP", results  # D17.V.1 detect
