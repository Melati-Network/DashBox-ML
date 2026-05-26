"""D11 — order-book compact-scalar extractor + maker-fill band.

DEVELOPER_DEBT.md D11. The collector stores the full L2 book per tick
(`bids_json`/`asks_json`). At 51 cities × thousands of bins × 15-min
ticks × a year the raw JSON is huge — a RAM/cost risk if anyone loads
it naively.

**Order-book feature contract**
  1. Raw `bids_json`/`asks_json` live ONLY in the append-only archive.
     They MUST NEVER enter DuckDB, parquet feature stores, or any model
     input.
  2. This extractor STREAMS the archive row-by-row (one book parsed,
     reduced to scalars, then discarded — never all books in RAM) and
     emits a BOUNDED-WIDTH set of compact scalars per tick:
       microprice, realized slippage for a $Y order (book walked),
       depth at N levels, cumulative size to move price X bps,
       book imbalance beyond top-of-book.
  3. Training/inference consume ONLY these derived columns.
  4. Incremental + memory-bounded like the DuckDB ingest.

`slippage_for_notional` is the function the cost-aware net_edge / Kelly
path (D14/D2) should consume for real slippage — wiring it in is left
to that work; D11 only provides the contract + values.

**D11.5 — maker-fill band (honest stance).** The collector stores book
SNAPSHOTS (~3 min), NOT a trade tape: there is NO last-trade/print, so
whether a resting limit order *would have filled* CANNOT be proven from
this data — only that the price moved. `maker_fill_band` therefore
returns an explicit **optimistic / pessimistic band**, labelled an
ASSUMPTION, never a single fill flag. Any maker-fill PnL must report
the band; the only rigorous fix is collecting trade-level data going
forward.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUTPUT_DIRNAME = "orderbook_features"
DEFAULT_NOTIONAL_USD = 100.0
DEFAULT_DEPTH_LEVELS = 5
DEFAULT_MOVE_BPS = 100.0  # 1%


def _levels(raw: Optional[str], side: str) -> List[Tuple[float, float]]:
    """Parse a book side → [(price,size)] sorted BEST-first.

    bids: best = highest price (sort desc). asks: best = lowest (asc).
    The stored JSON order is not trusted (bids asc / asks desc observed)
    so we always re-sort.
    """
    if not raw:
        return []
    try:
        lv = json.loads(raw)
    except (TypeError, ValueError):
        return []
    out = []
    for e in lv:
        try:
            p = float(e["price"]); s = float(e["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if p > 0 and s > 0:
            out.append((p, s))
    out.sort(key=lambda x: x[0], reverse=(side == "bid"))
    return out


def slippage_for_notional(
    levels: List[Tuple[float, float]],
    notional_usd: float,
    side: str,
) -> Tuple[float, float, float]:
    """Walk the book for a $`notional_usd` order.

    side='ask' → a taker BUY consuming asks (entry);
    side='bid' → a taker SELL consuming bids (exit).
    Returns (vwap_fill_price, slippage_vs_best, filled_fraction).
    `slippage_vs_best` is in PRICE POINTS, always >= 0. If the visible
    book cannot absorb the order, filled_fraction < 1 and the VWAP is
    over whatever was available (still informative, flagged partial).
    """
    if not levels or notional_usd <= 0:
        return (np.nan, np.nan, 0.0)
    best = levels[0][0]
    spent = 0.0
    shares = 0.0
    for price, size in levels:
        lvl_notional = price * size
        take = min(lvl_notional, notional_usd - spent)
        if take <= 0:
            break
        shares += take / price
        spent += take
        if spent >= notional_usd - 1e-9:
            break
    if shares <= 0:
        return (np.nan, np.nan, 0.0)
    vwap = spent / shares
    slip = (vwap - best) if side == "ask" else (best - vwap)
    return (vwap, max(slip, 0.0), min(spent / notional_usd, 1.0))


def depth_within(levels: List[Tuple[float, float]], n_levels: int) -> float:
    """Cumulative size over the best `n_levels` (USD-notional)."""
    return float(sum(p * s for p, s in levels[:n_levels]))


def size_to_move(levels: List[Tuple[float, float]], bps: float,
                  side: str) -> float:
    """Cumulative SHARE size needed before the price moves `bps` from
    best (how much you must eat to push the book by X bps)."""
    if not levels:
        return np.nan
    best = levels[0][0]
    limit = best * (1 + bps / 1e4) if side == "ask" else best * (1 - bps / 1e4)
    cum = 0.0
    for price, size in levels:
        beyond = price > limit if side == "ask" else price < limit
        if beyond:
            break
        cum += size
    return float(cum)


def microprice(bb: float, ba: float, bid_sz: float, ask_sz: float) -> float:
    tot = bid_sz + ask_sz
    if tot <= 0 or not np.isfinite(bb) or not np.isfinite(ba):
        return np.nan
    # weight toward the side with LESS size (likelier to be hit)
    return (bb * ask_sz + ba * bid_sz) / tot


def book_imbalance(bids: List[Tuple[float, float]],
                   asks: List[Tuple[float, float]], n: int) -> float:
    b = sum(s for _, s in bids[:n])
    a = sum(s for _, s in asks[:n])
    tot = a + b
    return float((b - a) / tot) if tot > 0 else np.nan


# ───────────────────── D11.5 maker-fill band ─────────────────────────
def maker_fill_band(
    price_path: pd.DataFrame,
    limit_price: float,
    side: str,
    cross_ticks_required: int = 2,
    tick: float = 0.01,
) -> Dict[str, object]:
    """Optimistic / pessimistic fill band for a resting limit order.

    **ASSUMPTION, NOT PROOF (D11.5).** Snapshots ~every 3 min, no trade
    tape → a fill cannot be proven, only bounded:
      * optimistic — fills if the market ever TOUCHES the limit
        (assumes front-of-queue / any touch fills);
      * pessimistic — fills only if the market trades clearly THROUGH
        the limit (by ≥1 tick) for ≥ `cross_ticks_required` consecutive
        snapshots (assumes back-of-queue).
    `side='buy'` posts a bid at `limit_price` (fills as price falls to
    it); `side='sell'` posts an ask (fills as price rises to it).
    `price_path` needs `best_bid`/`best_ask` columns, time-ordered.
    Returns both bounds — callers MUST report the band, never one.
    """
    if price_path.empty:
        return {"optimistic": False, "pessimistic": False,
                "assumption": "D11.5: no path", "n_snapshots": 0}
    bb = pd.to_numeric(price_path["best_bid"], errors="coerce")
    ba = pd.to_numeric(price_path["best_ask"], errors="coerce")
    if side == "buy":
        touch = ba <= limit_price                       # ask reached our bid
        through = ba <= (limit_price - tick)
    elif side == "sell":
        touch = bb >= limit_price                       # bid reached our ask
        through = bb >= (limit_price + tick)
    else:
        raise ValueError("side must be 'buy' or 'sell'")
    optimistic = bool(touch.any())
    run = through.astype(int).groupby((~through).cumsum()).cumsum()
    pessimistic = bool((run >= cross_ticks_required).any())
    return {
        "optimistic": optimistic,
        "pessimistic": pessimistic,
        "assumption": ("D11.5 microstructure assumption — snapshots only, "
                       "no trade tape; this is a BAND not a proven fill"),
        "n_snapshots": int(len(price_path)),
    }


# ───────────────────── memory-bounded extractor ──────────────────────
def extract_city(
    db_path,
    notional_usd: float = DEFAULT_NOTIONAL_USD,
    depth_levels: int = DEFAULT_DEPTH_LEVELS,
    move_bps: float = DEFAULT_MOVE_BPS,
    chunk: int = 5000,
) -> pd.DataFrame:
    """Stream one city's ticks, emit compact scalars (NO raw JSON out).

    Row-by-row: each book is parsed, reduced, discarded — peak memory is
    one book + the (bounded-width) scalar accumulator, never all books.
    """
    db_path = Path(db_path)
    city = db_path.stem
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows: List[dict] = []
    try:
        # D33 (2026-05-26): filter at SQL WHERE to avoid wasting per-row JSON
        # parse on trade ghosts and level partials. Probe for the C42 `source`
        # column and include the label filter only if it exists; the
        # structural filter (bid != ask in normal range) catches the legacy
        # case where the column was never added.
        cols = [r[1] for r in conn.execute("PRAGMA table_info(ticks)")]
        source_clause = (
            "AND (source IS NULL OR source = 'book')"
            if "source" in cols else ""
        )
        cur = conn.execute(
            "SELECT timestamp, token_id, bin, side, best_bid, best_ask, "
            "bids_json, asks_json FROM ticks "
            "WHERE best_bid IS NOT NULL "
            "  AND best_ask IS NOT NULL "
            "  AND NOT (best_bid = best_ask "
            "           AND best_bid > 0.001 AND best_bid < 0.999) "
            f"  {source_clause}"
        )
        while True:
            batch = cur.fetchmany(chunk)
            if not batch:
                break
            for (ts, tok, b, sd, bb, ba, bj, aj) in batch:
                bids = _levels(bj, "bid")
                asks = _levels(aj, "ask")
                bsz = bids[0][1] if bids else np.nan
                asz = asks[0][1] if asks else np.nan
                _, slip_buy, fb = slippage_for_notional(
                    asks, notional_usd, "ask")
                _, slip_sell, fs = slippage_for_notional(
                    bids, notional_usd, "bid")
                rows.append({
                    "city": city, "timestamp": ts, "token_id": str(tok),
                    "bin": b, "side": sd,
                    "best_bid": bb, "best_ask": ba,
                    "microprice": microprice(
                        bids[0][0] if bids else np.nan,
                        asks[0][0] if asks else np.nan, bsz, asz),
                    f"slip_buy_${int(notional_usd)}": slip_buy,
                    f"slip_sell_${int(notional_usd)}": slip_sell,
                    "buy_filled_frac": fb, "sell_filled_frac": fs,
                    f"depth_bid_{depth_levels}": depth_within(
                        bids, depth_levels),
                    f"depth_ask_{depth_levels}": depth_within(
                        asks, depth_levels),
                    f"imbalance_{depth_levels}": book_imbalance(
                        bids, asks, depth_levels),
                    f"size_to_move_{int(move_bps)}bps_ask": size_to_move(
                        asks, move_bps, "ask"),
                    "n_bid_levels": len(bids),
                    "n_ask_levels": len(asks),
                })
    finally:
        conn.close()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True,
                                     errors="coerce")
    # invariant: NO raw-JSON column ever leaves this function
    assert not ({"bids_json", "asks_json"} & set(df.columns))
    return df.sort_values(["token_id", "timestamp"]).reset_index(drop=True)


def build_all(raw_dir, out_dir=None, cities: Optional[List[str]] = None,
              force: bool = False, **kw) -> Dict[str, dict]:
    """Incremental, memory-bounded loop (one city at a time)."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir) if out_dir else raw_dir.parent / OUTPUT_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    dbs = sorted(raw_dir.glob("*.db"))
    if cities:
        dbs = [p for p in dbs if p.stem in set(cities)]
    manifest: Dict[str, dict] = {}
    for db in dbs:
        city = db.stem
        out = out_dir / f"{city}.parquet"
        if (not force and out.exists()
                and out.stat().st_mtime >= db.stat().st_mtime):
            manifest[city] = {"status": "up_to_date"}
            continue
        try:
            frame = extract_city(db, **kw)
        except Exception as exc:  # noqa: BLE001
            logger.error(f"{city}: extract failed ({exc})")
            manifest[city] = {"status": "error", "detail": str(exc)}
            continue
        if frame.empty:
            manifest[city] = {"status": "empty"}
            continue
        frame.to_parquet(out, index=False)
        manifest[city] = {"status": "built", "rows": len(frame)}
        logger.info(f"{city}: {manifest[city]}")
    return manifest
