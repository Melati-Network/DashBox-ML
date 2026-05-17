"""D3 — realized-return-after-spread backtest on the D15 clean dataset.

DEVELOPER_DEBT.md D3 (+ delivers D12.4's *measurement* acceptance:
BUY_NO is now measurable). Consumes the D15 clean per-market dataset
(`data/clean_markets/*.parquet` — both YES & NO series, dead quotes
flagged, terminal_outcome from the resolution TABLES) and runs the
existing **D14-correct** `BacktestEngine` (price-point fee
`feeRate*p*(1-p)`, D13.5 return-space gate) on it.

Why this is leak-/fabrication-safe:
  * one isolated `condition_id` market per token → entries/exits never
    straddle markets (group-disjoint BY CONSTRUCTION, audit §7);
  * **realized-return-after-spread**: entry = `best_ask` at t0, exit =
    `best_bid` of the SAME token at the last non-dead quote within the
    hold window AND not after `terminal_at` (can't exit post-resolution)
    — if no such exit exists the candidate is SKIPPED, never fabricated;
  * dead placeholder quotes (`is_dead_quote`) excluded from entry & exit;
  * works for `side='YES'` and `side='NO'` → BUY_NO measurable (D12.4).

m3-centric note: WHICH bins to enter is the m3 return signal's job;
m3 is not trustworthy pre-D6, so this harness enters every eligible
bin (the engine's return-space gate still applies). The PnL machinery
is what D3 delivers; hooking m3 as the entry selector is D6-era
(D12.5). **Every number here is PLUMBING ONLY until D6** (audit rule).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashbox_ml.backtest.engine import BacktestEngine
from dashbox_ml.utils.cost_model import resolve_rates

logger = logging.getLogger(__name__)


def build_rr_decisions(
    clean_df: pd.DataFrame,
    side: str,
    hold_hours: float = 2.0,
) -> pd.DataFrame:
    """Realized-return-after-spread decisions for one side.

    For every eligible entry (non-dead quote, before terminal) on a
    token `(condition_id, bin, side)`, pair it with the LAST non-dead
    quote of the SAME token in `(t0, t0+hold_hours]` that is also
    `<= terminal_at`. realized_return = (exit_bid - entry_ask)/entry_ask
    (already net of bid-ask spread). Rows with no valid exit are
    dropped (honest — no biased fallback).
    """
    if side not in ("YES", "NO"):
        raise ValueError("side must be 'YES' or 'NO'")
    df = clean_df[clean_df["side"] == side].copy()
    df = df[~df["is_dead_quote"]].copy()
    if df.empty:
        return pd.DataFrame()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["terminal_at"] = pd.to_datetime(df["terminal_at"], utc=True,
                                       errors="coerce")
    hold = pd.Timedelta(hours=hold_hours)

    out: List[pd.DataFrame] = []
    # per token = one isolated market-bin-side series (group-disjoint)
    for _, g in df.groupby(["condition_id", "bin"], sort=False):
        g = g.sort_values("timestamp").reset_index(drop=True)
        ts = g["timestamp"].values
        bid = pd.to_numeric(g["best_bid"], errors="coerce").values
        ask = pd.to_numeric(g["best_ask"], errors="coerce").values
        term = g["terminal_at"].values
        n = len(g)
        ex_ret = np.full(n, np.nan)
        for i in range(n):
            t0 = ts[i]
            hi = t0 + hold.to_timedelta64()
            # exit window: (t0, t0+hold], not after terminal
            j_hi = np.searchsorted(ts, hi, side="right") - 1
            if j_hi <= i:
                continue
            tcap = term[i]
            j = j_hi
            if not np.isnat(tcap):
                # walk back to the last quote at/*before* terminal
                while j > i and ts[j] > tcap:
                    j -= 1
            if j <= i:
                continue
            entry_ask = ask[i]
            exit_bid = bid[j]
            if not (entry_ask > 0) or not np.isfinite(exit_bid):
                continue
            ex_ret[i] = (exit_bid - entry_ask) / entry_ask
        g = g.assign(label_realized_return_2h=ex_ret)
        out.append(g[np.isfinite(g["label_realized_return_2h"])])

    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    # shape into what BacktestEngine consumes (it treats BUY_YES as the
    # generic long; `book_side` records which token we actually bought)
    d["signal"] = "BUY_YES"
    d["book_side"] = side
    d["spread_pct"] = ((pd.to_numeric(d["best_ask"], errors="coerce")
                        - pd.to_numeric(d["best_bid"], errors="coerce"))
                       / pd.to_numeric(d["mid"], errors="coerce")).clip(lower=0)
    # net_edge = 0: D3 measures the UNCONDITIONAL realized-return
    # distribution (enter every eligible bin). Using `realized` as the
    # gate input would be look-ahead that inflates PnL — forbidden. The
    # return-space gate itself is validated in the D14 tests, not
    # re-imposed here with a peeking proxy. run_rr_city disables the
    # gate (min_net_return very low) accordingly.
    d["net_edge"] = 0.0
    return d


def run_rr_city(
    clean_path,
    side: str,
    hold_hours: float = 2.0,
    cost_cfg: Optional[Dict] = None,
) -> Dict:
    """Build RR decisions for one city's clean parquet and backtest them
    with the D14-correct engine. Memory-bounded (one city)."""
    clean_path = Path(clean_path)
    cdf = pd.read_parquet(clean_path)
    dec = build_rr_decisions(cdf, side, hold_hours)
    if dec.empty:
        return {"city": clean_path.stem, "side": side,
                "status": "no_decisions"}
    cost_cfg = cost_cfg or {}
    fee_rate, rebate = resolve_rates(cost_cfg)
    eng = BacktestEngine(
        gas_cost_pct=float(cost_cfg.get("gas_cost", 0.0)),
        fee_rate=fee_rate,
        entry_is_taker=bool(cost_cfg.get("entry_is_taker", True)),
        exit_is_maker=bool(cost_cfg.get("exit_is_maker", True)),
        maker_rebate=rebate,
        count_maker_rebate=bool(cost_cfg.get("count_maker_rebate", False)),
        # Gate DISABLED unconditionally (NOT read from cost_cfg): D3
        # measures the UNCONDITIONAL realized-return distribution by
        # design. Inheriting config's min_net_return (a placeholder
        # 0.12) here would silently reject every row (net_edge≡0) and
        # report a false "0 trades". D14 still applies the fee /
        # liquidity / spread filters. The return-space gate itself is
        # validated in the D14 tests, not here.
        min_net_return=-1.0,
    )
    trades = eng.run(dec)
    summary = eng.summarize(trades)
    return {"city": clean_path.stem, "side": side,
            "status": "ok", "n_decisions": int(len(dec)),
            "n_trades": int(len(trades)), "summary": summary}


def run_rr_all(
    clean_dir,
    side: str,
    hold_hours: float = 2.0,
    cost_cfg: Optional[Dict] = None,
    cities: Optional[List[str]] = None,
) -> Dict[str, Dict]:
    """Per-city loop (memory-bounded). PLUMBING ONLY until D6."""
    clean_dir = Path(clean_dir)
    files = sorted(clean_dir.glob("*.parquet"))
    if cities:
        files = [f for f in files if f.stem in set(cities)]
    return {f.stem: run_rr_city(f, side, hold_hours, cost_cfg)
            for f in files}
