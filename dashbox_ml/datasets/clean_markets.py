"""D15 — clean per-market resolution-joined dataset builder.

DEVELOPER_DEBT.md D15. **Prerequisite for measuring ANY NO /
impossible-bin / resolution-timing strategy.** A naive query CANNOT
measure it because:

* bin integers repeat across the HIGH and LOW market of each
  `(city, target_date)` and across dates → grouping by `bin` alone
  mixes markets. The correct market identity is
  `bin_tokens.condition_id` (one per `market_type,target_date`).
* `market_info.market_type` is lower-case (`high`/`low`) while
  `resolutions`/`midday_resolutions.market_type` is UPPER-case
  (`HIGH`/`LOW`) — a naive join silently JOIN-FAILs.
* ~48 % of ticks are **dead placeholder quotes**
  (`best_bid≈0.001 / best_ask≈0.999`, observed) emitted after a token
  resolves/stops trading; they fabricate edge if treated as live.

This builder is **read-only, per-city (memory-bounded — one city at a
time, never all 51), incremental** (skips a city whose output is newer
than its source DB). It joins `ticks → bin_tokens (YES & NO) →
market_info → resolutions / midday_resolutions`, carries **both** the
YES and NO series (un-drops NO — the aligner discards it, D12.4), flags
dead quotes, and derives the per-(market,bin,side) terminal outcome
from the resolution TABLES (ground truth — never inferred from price),
so "buy NO at X → resolves 1.0, time-to-resolve" is measurable without
fabricating anything.

Output (one row per tick, both sides):
  city, condition_id, market_type, target_date, bin, side,
  timestamp, best_bid, best_ask, bid_depth, ask_depth, mid,
  is_dead_quote, market_resolved, winning_bin, actual_temp_c,
  resolved_at, midday_eliminated, midday_resolved_at,
  terminal_kind {final|midday|unresolved},
  terminal_outcome {won|lost|impossible|unresolved},
  terminal_at, hours_to_terminal.

terminal_outcome semantics (from tables, NOT price):
  * market resolved, bin == winning_bin:  YES=won  NO=lost
  * market resolved, bin != winning_bin:  YES=lost NO=won
  * bin midday-eliminated (outcome=0, early): YES=impossible NO=won,
    terminal_at = the EARLY midday timestamp (timing signal)
  * market not yet resolved:               unresolved (NOT fabricated)
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashbox_ml.utils.tick_filter import filter_quote_rows

logger = logging.getLogger(__name__)

DEAD_BID_MAX = 0.005   # observed placeholder: best_bid ≈ 0.001
DEAD_ASK_MIN = 0.995   # observed placeholder: best_ask ≈ 0.999
OUTPUT_DIRNAME = "clean_markets"


def _read(conn, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn)


def build_city(
    db_path,
    dead_bid_max: float = DEAD_BID_MAX,
    dead_ask_min: float = DEAD_ASK_MIN,
) -> pd.DataFrame:
    """Build the clean joined frame for ONE city DB (read-only)."""
    db_path = Path(db_path)
    city = db_path.stem
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        # D33 (2026-05-26): include `source` so downstream callers can filter
        # by C42 quote/trade discrimination. Pull all rows; do the filter in
        # Python via filter_quote_rows for one canonical filter implementation.
        ticks = _read(conn, "SELECT timestamp, token_id, bin, side, "
                      "best_bid, best_ask, bid_depth, ask_depth, "
                      "source FROM ticks")
        bt = _read(conn, "SELECT condition_id, bin, token_id_yes, "
                   "token_id_no FROM bin_tokens")
        mi = _read(conn, "SELECT condition_id, market_type, target_date "
                   "FROM market_info")
        res = _read(conn, "SELECT market_type, target_date, winning_bin, "
                    "actual_temp_c, resolved_at FROM resolutions")
        mid = _read(conn, "SELECT market_type, target_date, bin, outcome, "
                    "resolved_at AS midday_resolved_at "
                    "FROM midday_resolutions")
    finally:
        conn.close()

    if ticks.empty or bt.empty:
        logger.warning(f"{city}: empty ticks/bin_tokens — skipping")
        return pd.DataFrame()

    # D33 (2026-05-26): drop last_trade_price ghost rows and price_change
    # partials BEFORE the dead-quote logic below. Otherwise trade-tape prints
    # (where bid == ask) would get flagged as `is_dead_quote = False` even
    # though they aren't quotes at all.
    ticks = filter_quote_rows(ticks, city=city)
    if ticks.empty:
        logger.warning(f"{city}: no ticks after quote-row filter — skipping")
        return pd.DataFrame()

    # tick.token_id matches token_id_yes (side YES) or token_id_no (NO).
    # Build a (token_id, bin) -> (condition_id, side) map from bin_tokens
    # so `condition_id` is authoritative, not inferred.
    yes = bt[["condition_id", "bin", "token_id_yes"]].rename(
        columns={"token_id_yes": "token_id"})
    yes["bt_side"] = "YES"
    no = bt[["condition_id", "bin", "token_id_no"]].rename(
        columns={"token_id_no": "token_id"})
    no["bt_side"] = "NO"
    tok = pd.concat([yes, no], ignore_index=True)
    tok["token_id"] = tok["token_id"].astype(str)
    ticks["token_id"] = ticks["token_id"].astype(str)

    df = ticks.merge(tok, on=["token_id", "bin"], how="inner")
    if df.empty:
        logger.warning(f"{city}: no ticks survived the bin_tokens join")
        return pd.DataFrame()
    # tick.side should agree with the bin_tokens side; trust bin_tokens.
    df["side"] = df["bt_side"]
    df = df.drop(columns=["bt_side"])

    mi = mi.copy()
    mi["mt"] = mi["market_type"].astype(str).str.upper().str.strip()
    df = df.merge(mi[["condition_id", "mt", "target_date"]],
                  on="condition_id", how="left")

    # resolutions / midday keyed by (UPPER market_type, target_date)
    res = res.copy()
    res["mt"] = res["market_type"].astype(str).str.upper().str.strip()
    df = df.merge(res[["mt", "target_date", "winning_bin",
                       "actual_temp_c", "resolved_at"]],
                  on=["mt", "target_date"], how="left")

    mid = mid.copy()
    mid["mt"] = mid["market_type"].astype(str).str.upper().str.strip()
    mid = mid[mid["outcome"] == 0]                  # eliminated-early only
    df = df.merge(mid[["mt", "target_date", "bin", "midday_resolved_at"]],
                  on=["mt", "target_date", "bin"], how="left")

    df = df.rename(columns={"mt": "market_type"})
    df["city"] = city

    bb = pd.to_numeric(df["best_bid"], errors="coerce")
    ba = pd.to_numeric(df["best_ask"], errors="coerce")
    df["mid"] = (bb + ba) / 2.0
    # Dead placeholder: loser book bid→0 & ask→1. The WINNER terminal is
    # bid≈ask≈1 (with depth) → correctly NOT flagged by this AND-rule.
    df["is_dead_quote"] = (bb <= dead_bid_max) & (ba >= dead_ask_min)

    df["market_resolved"] = df["winning_bin"].notna()
    df["midday_eliminated"] = df["midday_resolved_at"].notna()
    is_win_bin = df["market_resolved"] & (df["bin"] == df["winning_bin"])

    # terminal_kind / terminal_at
    df["terminal_kind"] = np.where(
        df["midday_eliminated"], "midday",
        np.where(df["market_resolved"], "final", "unresolved"))
    term_at = np.where(df["midday_eliminated"],
                       df["midday_resolved_at"], df["resolved_at"])
    df["terminal_at"] = pd.to_datetime(pd.Series(term_at, index=df.index),
                                       utc=True, errors="coerce")

    yes_out = np.where(
        df["midday_eliminated"], "impossible",
        np.where(df["market_resolved"],
                 np.where(is_win_bin, "won", "lost"), "unresolved"))
    no_out = np.where(
        df["midday_eliminated"], "won",
        np.where(df["market_resolved"],
                 np.where(is_win_bin, "lost", "won"), "unresolved"))
    df["terminal_outcome"] = np.where(df["side"] == "YES", yes_out, no_out)

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["timestamp"] = ts
    dt_h = (df["terminal_at"] - ts).dt.total_seconds() / 3600.0
    # entry must be BEFORE the terminal event to be tradeable
    df["hours_to_terminal"] = dt_h.where(dt_h > 0)

    cols = [
        "city", "condition_id", "market_type", "target_date", "bin",
        "side", "timestamp", "best_bid", "best_ask", "bid_depth",
        "ask_depth", "mid", "is_dead_quote", "market_resolved",
        "winning_bin", "actual_temp_c", "resolved_at",
        "midday_eliminated", "midday_resolved_at", "terminal_kind",
        "terminal_outcome", "terminal_at", "hours_to_terminal",
    ]
    return df[cols].sort_values(
        ["condition_id", "bin", "side", "timestamp"]).reset_index(drop=True)


def build_all(
    raw_dir,
    out_dir=None,
    cities: Optional[List[str]] = None,
    force: bool = False,
) -> Dict[str, dict]:
    """Incremental, memory-bounded loop over per-city DBs.

    Skips a city whose `<out_dir>/<city>.parquet` is newer than its
    source DB unless `force`. One city in memory at a time. Returns a
    per-city manifest. A `CORRUPT`/unreadable DB is recorded, not fatal.
    """
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir) if out_dir else raw_dir.parent / OUTPUT_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    dbs = sorted(raw_dir.glob("*.db"))
    if cities:
        want = set(cities)
        dbs = [p for p in dbs if p.stem in want]

    manifest: Dict[str, dict] = {}
    for db in dbs:
        city = db.stem
        out = out_dir / f"{city}.parquet"
        if (not force and out.exists()
                and out.stat().st_mtime >= db.stat().st_mtime):
            manifest[city] = {"status": "up_to_date", "rows": None}
            continue
        try:
            frame = build_city(db)
        except Exception as exc:  # corrupt DB (D7) etc. — record, continue
            logger.error(f"{city}: build failed ({exc})")
            manifest[city] = {"status": "error", "detail": str(exc)}
            continue
        if frame.empty:
            manifest[city] = {"status": "empty", "rows": 0}
            continue
        frame.to_parquet(out, index=False)
        manifest[city] = {
            "status": "built", "rows": len(frame),
            "live_rows": int((~frame["is_dead_quote"]).sum()),
            "markets": int(frame["condition_id"].nunique()),
        }
        logger.info(f"{city}: {manifest[city]}")
    return manifest
