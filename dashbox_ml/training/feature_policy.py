"""D4 — single declarative feature-group policy (one source of truth).

DEVELOPER_DEBT.md D4. Replaces the hardcoded `LEAK_COLS` /
`PRICE_FEATURE_COLS` sets that lived inline in `trainer.py`. Everything
about *which class of model may consume which group of columns* is
declared HERE; `trainer.py` only enforces it. A single typed contract
prevents the recurring "price used in two places" / "leak column slipped
through" bug family (audit 2026-05-17).

Model roles
-----------
* **outcome** — models whose output forms `model_prob` / predicts the
  resolved outcome (m1 temp, m2 winning_bin, m6 is_winning,
  m7 is_impossible). These are *price-exogenous*: feeding the contract's
  own price makes `gross_edge = model_prob - market_prob` circular
  (EEE doc 785-797).
* **return_microstructure** — return / regime / behavioural models
  (m3, m4, m5, m8). Price IS a legitimate input for these.

Group → allowed roles
---------------------
* `post_resolution_truth` (LEAK_COLS): known only AFTER the market
  resolves → allowed for **no** model (label leakage).
* `contract_price` (PRICE_FEATURE_COLS): the contract's own
  price / microstructure → allowed for **return_microstructure** only;
  banned for **outcome** models.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Set

ROLE_OUTCOME = "outcome"
ROLE_RETURN = "return_microstructure"

# The declarative registry. `columns` membership is the authoritative
# definition; the backward-compatible LEAK_COLS / PRICE_FEATURE_COLS
# names are DERIVED from it (do not edit those directly anywhere else).
FEATURE_GROUPS: Dict[str, Dict] = {
    "post_resolution_truth": {
        "description": "Ground truth known only after the market resolves "
                       "(label leakage if used as a feature).",
        "allowed_for": set(),                       # no model, ever
        "columns": {"winning_bin", "actual_temp_c"},
    },
    "contract_price": {
        "description": "The contract's own price / market microstructure. "
                       "Circular edge if it reaches a model_prob/outcome "
                       "model (EEE doc 785-797).",
        "allowed_for": {ROLE_RETURN},               # NOT outcome models
        "columns": {
            "mid_price", "spread", "spread_pct", "depth_imbalance",
            "book_imbalance", "bid_ask_ratio", "price_velocity_1h",
            "price_volatility_1h", "price_mean_1h", "price_acceleration",
            "market_implied_vol", "volume_proxy", "price_vs_fc",
            "price_vs_obs", "obs_vel_x_price_vel", "fc_disagreement_x_spread",
            "best_bid", "best_ask", "bid_depth", "ask_depth",
        },
    },
}

# Which model keys are the price-exogenous "outcome" role. Single source
# for the config default in multi_trainer + docs (D4/D5).
PRICE_EXOGENOUS_MODELS: Set[str] = {
    "m1_temp_regression", "m2_winning_bin",
    "m6_is_winning", "m7_is_impossible",
}

# Backward-compatible names (derived — re-exported by trainer.py).
LEAK_COLS: Set[str] = set(FEATURE_GROUPS["post_resolution_truth"]["columns"])
PRICE_FEATURE_COLS: Set[str] = set(FEATURE_GROUPS["contract_price"]["columns"])


def banned_columns(price_exogenous: bool) -> Set[str]:
    """Columns a model may NOT consume.

    `post_resolution_truth` is banned for every model. `contract_price`
    is additionally banned when the model is price-exogenous (an
    `outcome`-role model).
    """
    role = ROLE_OUTCOME if price_exogenous else ROLE_RETURN
    banned: Set[str] = set()
    for grp in FEATURE_GROUPS.values():
        if role not in grp["allowed_for"]:
            banned |= set(grp["columns"])
    return banned


def assert_no_banned(
    features: Iterable[str],
    price_exogenous: bool,
    model_name: str,
) -> List[str]:
    """Tripwire: raise if any banned column reached the feature set.

    Returns the (sorted) banned columns that were correctly excluded —
    handy for logging. Raises RuntimeError if a banned column is present
    (this must never happen; it means enforcement upstream failed).
    """
    banned = banned_columns(price_exogenous)
    feats = list(features)
    bad = sorted(c for c in feats if c in banned)
    if bad:
        raise RuntimeError(
            f"Banned (leak/price) columns reached feature set for "
            f"{model_name} (price_exogenous={price_exogenous}): {bad} "
            f"— DEVELOPER_DEBT.md D4 policy violated")
    return sorted(banned)
