"""D18 — gated scaffold: wire D11/D15 derived signals into the feature matrix.

DEVELOPER_DEBT.md D18. The deepest collected signals — D11 L2 order-book
scalars (`data/orderbook_features/*`), D15 NO-side / midday-timing
(`data/clean_markets/*`), observation provenance — currently reach
**zero** models (verified by grep: the training pipeline has no
reference to either parquet store). This module is the join PLUMBING
that brings them in.

**DEFAULT OFF — by design.** Adding feature breadth on < D6 data is an
overfit / zero-validated-value move (audit standing rule); D18's own
Acceptance is explicitly *post-D6*. So this is only the
CALENDAR-DECOUPLED half — the join plumbing + the column contract
(declared in `feature_policy.py`) — built now so the day D6 matures,
enabling the breadth is **one config switch**, not a month of
engineering (DEVELOPER_DEBT_PLAN.md governing principle).

Invariants (enforced by `tests/test_d18_derived_signals_scaffold.py`):

* ``enabled=False`` → **identity**: the SAME frame object is returned,
  untouched, before any mutation. The featured matrix is therefore
  byte-identical to pre-D18 whenever the flag is off (the default).
* ``enabled=True`` → only the STABLE-named D18 columns declared in
  ``feature_policy.DERIVED_SIGNAL_GROUPS`` are added, joined **1:1**
  (``merge_asof`` / deduped left-merge — never multiplies rows nor
  changes the ``(city,target_date)`` grouping the group-disjoint split
  depends on). The firewall in ``feature_policy.py`` then keeps
  L2 / NO / midday OFF the price-exogenous outcome models (D4); only
  obs-provenance is leak-safe for every role.
* Every sub-attach is **defensive**: a missing dir / column / parquet
  is skipped silently — the scaffold can never crash the pipeline.

The exact asof tolerance / aggregation semantics are intentionally a
**D6-era tuning knob**; the CONTRACT (which columns, which model roles)
and the no-op guarantee are LOCKED now.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashbox_ml.training.feature_policy import derived_signal_columns

logger = logging.getLogger(__name__)

# D11 emits notional/level-parametric column names (e.g. ``slip_buy_$100``,
# ``depth_bid_5``). The contract in feature_policy is parameter-independent,
# so the loader renames the first matching column of each family to a
# stable name. Prefix match keeps the firewall exact regardless of knobs.
_L2_RENAME_PREFIX = {
    "microprice": "l2_microprice",
    "slip_buy_$": "l2_slip_buy",
    "slip_sell_$": "l2_slip_sell",
    "buy_filled_frac": "l2_buy_filled_frac",
    "sell_filled_frac": "l2_sell_filled_frac",
    "depth_bid_": "l2_depth_bid",
    "depth_ask_": "l2_depth_ask",
    "imbalance_": "l2_imbalance",
    "size_to_move_": "l2_size_to_move_ask",
    "n_bid_levels": "l2_n_bid_levels",
    "n_ask_levels": "l2_n_ask_levels",
}


def attach_derived_signals(
    df: pd.DataFrame,
    *,
    enabled: bool = False,
    orderbook_dir: Optional[str] = None,
    clean_markets_dir: Optional[str] = None,
    groups: Optional[Dict[str, bool]] = None,
) -> pd.DataFrame:
    """Attach the D18 derived-signal columns to a featured frame.

    ``enabled=False`` (default) returns ``df`` UNCHANGED (same object) —
    the breadth is deliberately D6-gated. Only when explicitly enabled
    are the D11/D15-derived columns 1:1-joined on.

    ``groups`` lets the caller flip individual sub-groups independently
    (per-feature exploration on top of the master switch). Keys:
    ``l2_microstructure``, ``no_side``, ``midday_timing``,
    ``obs_provenance``. Unspecified keys default to True (i.e. backward
    compatible with the pre-control-center single-switch behaviour).
    """
    if not enabled:
        return df  # D18 OFF — identity; featured matrix byte-identical

    g = dict(groups or {})
    do_l2 = g.get("l2_microstructure", True)
    do_no = g.get("no_side", True)
    do_midday = g.get("midday_timing", True)
    do_obs = g.get("obs_provenance", True)

    logger.warning(
        "D18: derived_signals_enabled=True — wiring D11/D15 signals into "
        "the feature matrix. Breadth on < D6 data is NOT validated (audit "
        "standing rule); this must only be on post-D6. Sub-groups: "
        "l2=%s no=%s midday=%s obs=%s",
        do_l2, do_no, do_midday, do_obs)

    n0 = len(df)
    out = df.copy()
    cities = (set(out["city"].astype(str).unique())
              if "city" in out.columns else None)

    if do_l2:
        out = _attach_l2(out, orderbook_dir, cities)
    if do_no:
        out = _attach_no(out, clean_markets_dir, cities)
    if do_midday:
        out = _attach_midday(out, clean_markets_dir, cities)
    if do_obs:
        out = _attach_obs_provenance(out)

    # Hard 1:1 guarantee — a derived join must NEVER multiply rows or it
    # would corrupt the (city,target_date) group-disjoint split.
    if len(out) != n0:
        raise RuntimeError(
            f"D18 attach changed row count {n0} -> {len(out)} "
            f"(join not 1:1) — DEVELOPER_DEBT.md D18 invariant violated")
    # Only declared, contract columns may have been added.
    added = set(out.columns) - set(df.columns)
    illegal = added - derived_signal_columns()
    if illegal:
        raise RuntimeError(
            f"D18 attach added undeclared columns {sorted(illegal)} — "
            f"not in feature_policy.DERIVED_SIGNAL_GROUPS")
    logger.info("D18: attached %d derived columns: %s",
                len(added), sorted(added))
    return out


# ───────────────────────── helpers ───────────────────────────────────
def _read_city_parquets(
    directory: Optional[str],
    cities: Optional[set],
) -> pd.DataFrame:
    """Read only the per-city parquets we need (memory-bounded)."""
    if not directory:
        return pd.DataFrame()
    d = Path(directory)
    if not d.exists():
        logger.info("D18: %s absent — skipping", d)
        return pd.DataFrame()
    parts: List[pd.DataFrame] = []
    for pq in sorted(d.glob("*.parquet")):
        if cities is not None and pq.stem not in cities:
            continue
        try:
            parts.append(pd.read_parquet(pq))
        except Exception as exc:  # noqa: BLE001 — defensive, never fatal
            logger.warning("D18: could not read %s (%s)", pq, exc)
    return (pd.concat(parts, ignore_index=True)
            if parts else pd.DataFrame())


def _asof_1to1(
    left: pd.DataFrame,
    right: pd.DataFrame,
    add_cols: List[str],
    by: List[str],
) -> pd.DataFrame:
    """Backward ``merge_asof`` on ``timestamp`` within ``by`` groups.

    ``merge_asof`` returns EXACTLY ``len(left)`` rows (each left row gets
    ≤1 match) → the 1:1 / no-row-multiplication guarantee is structural.
    Returns ``left`` unchanged on any problem (defensive).
    """
    add_cols = [c for c in add_cols if c in right.columns]
    if right.empty or not add_cols or "timestamp" not in right.columns:
        return left
    if not all(c in left.columns for c in by):
        return left
    try:
        L = left.reset_index(drop=False).rename(columns={"index": "_d18_i"})
        L["timestamp"] = pd.to_datetime(L["timestamp"], utc=True)
        R = right[by + ["timestamp"] + add_cols].copy()
        R["timestamp"] = pd.to_datetime(R["timestamp"], utc=True)
        for k in by:
            L[k] = L[k].astype(str)
            R[k] = R[k].astype(str)
        L = L.sort_values("timestamp")
        R = R.sort_values("timestamp").dropna(subset=["timestamp"])
        merged = pd.merge_asof(
            L, R, on="timestamp", by=by, direction="backward")
        merged = merged.sort_values("_d18_i").drop(columns="_d18_i")
        merged.index = left.index
        return merged
    except Exception as exc:  # noqa: BLE001 — never break the pipeline
        logger.warning("D18: asof join skipped (%s)", exc)
        return left


def _attach_l2(df, orderbook_dir, cities) -> pd.DataFrame:
    """D11 L2 scalars → stable ``l2_*`` columns (return models only)."""
    ob = _read_city_parquets(orderbook_dir, cities)
    if ob.empty:
        return df
    if "side" in ob.columns:                     # featured frame is YES grain
        ob = ob[ob["side"].astype(str).str.upper() == "YES"]
    ren = {}
    for col in ob.columns:
        for pref, stable in _L2_RENAME_PREFIX.items():
            if col.startswith(pref) and stable not in ren.values():
                ren[col] = stable
                break
    ob = ob.rename(columns=ren)
    want = derived_signal_columns("l2_microstructure")
    return _asof_1to1(df, ob, sorted(want), by=["city", "bin"])


def _attach_no(df, clean_markets_dir, cities) -> pd.DataFrame:
    """D15 NO-side series → ``no_mid``/``no_spread``/``no_is_dead_quote``."""
    cm = _read_city_parquets(clean_markets_dir, cities)
    if cm.empty or "side" not in cm.columns:
        return df
    no = cm[cm["side"].astype(str).str.upper() == "NO"].copy()
    if no.empty:
        return df
    bb = pd.to_numeric(no.get("best_bid"), errors="coerce")
    ba = pd.to_numeric(no.get("best_ask"), errors="coerce")
    no["no_mid"] = no["mid"] if "mid" in no.columns else (bb + ba) / 2.0
    no["no_spread"] = ba - bb
    no["no_is_dead_quote"] = (
        no["is_dead_quote"].astype(float)
        if "is_dead_quote" in no.columns else np.nan)
    want = derived_signal_columns("no_side")
    return _asof_1to1(df, no, sorted(want), by=["city", "bin"])


def _attach_midday(df, clean_markets_dir, cities) -> pd.DataFrame:
    """D15 early-elimination MARKET-STATE timing (NOT the row's own bin).

    ``midday_other_bins_elim`` / ``midday_minutes_since_first_elim`` count
    only OTHER bins eliminated in the same market by the row's time, so
    this is strictly pre-resolution and excludes the row's own outcome
    (which stays ``post_resolution_truth``). Defensive: best-effort —
    skipped on any shape problem (the numbers are D6-era anyway).
    """
    need = {"city", "target_date", "bin", "timestamp"}
    if not need.issubset(df.columns):
        return df
    cm = _read_city_parquets(clean_markets_dir, cities)
    if cm.empty or "midday_resolved_at" not in cm.columns:
        return df
    try:
        elim = cm[cm.get("midday_eliminated", False) == True].copy()  # noqa: E712
        if elim.empty:
            return df
        elim = elim[["city", "target_date", "bin",
                     "midday_resolved_at"]].dropna()
        elim["midday_resolved_at"] = pd.to_datetime(
            elim["midday_resolved_at"], utc=True, errors="coerce")
        elim = elim.dropna(subset=["midday_resolved_at"])
        elim = elim.drop_duplicates(["city", "target_date", "bin"])

        key = ["city", "target_date"]
        L = df.copy()
        L["_ts"] = pd.to_datetime(L["timestamp"], utc=True)
        for k in key:
            L[k] = L[k].astype(str)
            elim[k] = elim[k].astype(str)

        # group elimination events per market
        ev = elim.groupby(key, group_keys=False)

        def _per_row(row):
            try:
                g = ev.get_group((row["city"], row["target_date"]))
            except (KeyError, ValueError):
                return (0.0, np.nan)
            past = g[g["midday_resolved_at"] <= row["_ts"]]
            past = past[past["bin"].astype(str) != str(row["bin"])]
            if past.empty:
                return (0.0, np.nan)
            mins = (row["_ts"] - past["midday_resolved_at"].min())
            return (float(len(past)),
                    float(mins.total_seconds() / 60.0))

        vals = L.apply(_per_row, axis=1, result_type="expand")
        df = df.copy()
        df["midday_other_bins_elim"] = vals[0].values
        df["midday_minutes_since_first_elim"] = vals[1].values
        return df
    except Exception as exc:  # noqa: BLE001 — never break the pipeline
        logger.warning("D18: midday timing skipped (%s)", exc)
        return df


def _attach_obs_provenance(df) -> pd.DataFrame:
    """Sensor-source one-hot + observation recency (leak-safe, all roles).

    Derived from columns already on the aligned frame (``obs_source``,
    ``obs_valid_time``); both are dropped before training today (D18 §4).
    Skipped silently if neither is present.
    """
    df = df.copy()
    if "obs_source" in df.columns:
        src = df["obs_source"].astype(str).str.lower()
        df["obs_src_noaa"] = src.str.contains("noaa").astype(float)
        df["obs_src_openmeteo"] = (
            src.str.contains("open") | src.str.contains("meteo")
        ).astype(float)
        df["obs_src_other"] = (
            (df["obs_src_noaa"] + df["obs_src_openmeteo"]) == 0
        ).astype(float)
    if {"obs_valid_time", "timestamp"}.issubset(df.columns):
        vt = pd.to_datetime(df["obs_valid_time"], utc=True, errors="coerce")
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["obs_valid_recency_min"] = (
            (ts - vt).dt.total_seconds() / 60.0).clip(lower=0.0)
    return df
