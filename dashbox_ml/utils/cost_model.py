"""D14 — single source-of-truth venue cost model (price-point space).

DEVELOPER_DEBT.md D14 + D13.5. Used IDENTICALLY by `fusion.py`
(inference) and `backtest/engine.py` so live and backtest costs can
never silently diverge (D14 acceptance).

Unit contract (D13.5): every quantity here is **price-point** — USDC
per $1 share, same units as `gross_edge = model_prob - market_prob`.
The decision GATE is applied in *return* space by the caller via
`net_return = net_edge / entry_price` — NOT here.

Official Polymarket fee (docs.polymarket.com/trading/fees, no-exponent
era):  `fee_usdc_per_share = feeRate * p * (1 - p)`  — taker only;
makers pay 0 (a 20-25%/category rebate exists but is fill-dependent and
UNVALIDATED on our snapshot data, D11.5 — so it is NOT credited unless
`count_maker_rebate=True`). Gas ≈ 0 on the sponsored proxy/email flow
(D14 evidence #1).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# Official taker feeRate / maker rebate by Polymarket category
# (verified 2026-05-17; weather = our temperature markets).
_FEE_RATE = {
    "weather": 0.05, "economics": 0.05, "culture": 0.05, "other": 0.05,
    "crypto": 0.07, "sports": 0.03,
    "finance": 0.04, "politics": 0.04, "tech": 0.04, "mentions": 0.04,
    "geopolitics": 0.0,
}
_MAKER_REBATE = {
    "weather": 0.25, "economics": 0.25, "culture": 0.25, "other": 0.25,
    "crypto": 0.20, "sports": 0.25,
    "finance": 0.25, "politics": 0.25, "tech": 0.25, "mentions": 0.25,
    "geopolitics": 0.0,
}


def resolve_rates(cfg: Dict) -> Tuple[float, float]:
    """(taker_fee_rate, maker_rebate) for the configured market category.

    `cfg` is the `inference:` config dict. Explicit per-category maps in
    config override the official defaults.
    """
    cat = str(cfg.get("market_category", "weather")).lower()
    fee_map = {**_FEE_RATE, **(cfg.get("fee_rate_by_category") or {})}
    reb_map = {**_MAKER_REBATE, **(cfg.get("maker_rebate_by_category") or {})}
    return float(fee_map.get(cat, _FEE_RATE["weather"])), \
        float(reb_map.get(cat, _MAKER_REBATE["weather"]))


def trading_fee(price, fee_rate: float, is_taker: bool,
                maker_rebate: float = 0.0, count_maker_rebate: bool = False):
    """Per-share fee in PRICE-POINT space (USDC per $1 share).

    Vectorised (accepts a scalar / ndarray / Series). Taker pays
    `feeRate*p*(1-p)`. Maker pays 0; only if `count_maker_rebate` is
    explicitly enabled does it return a small NEGATIVE cost (a rebate
    credit) — off by default because maker fill is unvalidated (D11.5).
    """
    p = np.clip(np.asarray(price, dtype=float), 0.0, 1.0)
    base = fee_rate * p * (1.0 - p)
    if is_taker:
        return base
    if count_maker_rebate:
        return -maker_rebate * base
    return np.zeros_like(p)


def round_trip_fee(entry_price, exit_price, fee_rate: float,
                    entry_is_taker: bool, exit_is_maker: bool,
                    maker_rebate: float = 0.0,
                    count_maker_rebate: bool = False):
    """fee_entry + fee_exit in price-point space.

    Entry crosses the book (taker by default); exit posts a limit
    (maker by default). Both sides overridable.
    """
    fe = trading_fee(entry_price, fee_rate, is_taker=entry_is_taker,
                     maker_rebate=maker_rebate,
                     count_maker_rebate=count_maker_rebate)
    fx = trading_fee(exit_price, fee_rate, is_taker=not exit_is_maker,
                     maker_rebate=maker_rebate,
                     count_maker_rebate=count_maker_rebate)
    return fe, fx
