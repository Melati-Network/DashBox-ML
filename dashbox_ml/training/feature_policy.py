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

D18 — derived-signal groups (scaffold; DEVELOPER_DEBT.md D18)
------------------------------------------------------------
The deepest collected signals (D11 L2 scalars, D15 NO-side / midday
timing, observation provenance) reach **0** models today. D18 wires
them in — but the *breadth itself* is DELIBERATELY gated until **D6**
(adding feature breadth on < D6 data is overfit / zero validated value;
audit standing rule). What is locked NOW (calendar-decoupled) is the
*contract*: which derived columns exist and which model ROLE may
consume each — declared here so the firewall is correct the instant
the data is switched on (`features.derived_signals_enabled`, default
False; join plumbing in `dashbox_ml/features/derived_signals.py`).

* `l2_microstructure` / `no_side` / `midday_timing`: market-derived →
  **return_microstructure** only (same firewall rationale as
  `contract_price`: they encode the contract's own price/state, so
  feeding them to an `outcome` model makes `model_prob` circular).
* `obs_provenance` (sensor source one-hot + observation recency): a
  data-quality signal known AT observation time, independent of the
  contract price and never post-resolution → leak-safe for **every**
  role (allowed for outcome AND return models).

The D18 column names are STABLE / parameter-independent (the join layer
renames D11's notional/level-parametric columns to these), so the
firewall is exact regardless of extractor knobs.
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
            # market_implied_entropy (D26): Shannon entropy of the bins'
            # mid-price-implied probability distribution. Pure function of the
            # contract prices → circular edge for an outcome/model_prob model,
            # same rationale as market_implied_vol/volume_proxy. (Audit
            # 2026-05-30: was missing from this set and leaked into m1/m6/m7.)
            "market_implied_entropy",
            "price_vs_obs", "obs_vel_x_price_vel", "fc_disagreement_x_spread",
            "best_bid", "best_ask", "bid_depth", "ask_depth",
            # Orderbook-state flags (replaces D25 hard spread filter; see
            # FeatureFactory._price_microstructure). Derived from bid/ask so
            # they encode contract state → return_microstructure only.
            "is_floor_bid", "is_ceiling_ask", "is_dead_quote",
            "is_zero_spread", "is_wide_spread",
        },
    },
    # ── D18 derived-signal contract (gated; see module docstring) ──────
    "l2_microstructure": {
        "description": "D18/D11 order-book compact scalars (microprice, "
                       "walked slippage, depth, imbalance, fill fraction). "
                       "Contract-state → return_microstructure only.",
        "allowed_for": {ROLE_RETURN},               # NOT outcome models
        "columns": {
            "l2_microprice", "l2_slip_buy", "l2_slip_sell",
            "l2_buy_filled_frac", "l2_sell_filled_frac",
            "l2_depth_bid", "l2_depth_ask", "l2_imbalance",
            "l2_size_to_move_ask", "l2_n_bid_levels", "l2_n_ask_levels",
        },
    },
    "no_side": {
        "description": "D18/D15 per-bin NO-side series (the aligner keeps "
                       "only YES; D12.4). Contract price → "
                       "return_microstructure only.",
        "allowed_for": {ROLE_RETURN},               # NOT outcome models
        "columns": {"no_mid", "no_spread", "no_is_dead_quote"},
    },
    "midday_timing": {
        "description": "D18/D15 early-elimination market-state timing "
                       "(count of OTHER bins eliminated so far in the same "
                       "market; minutes since first elim). NOT the row's "
                       "own outcome (that stays post_resolution_truth). "
                       "Market-state → return_microstructure only.",
        "allowed_for": {ROLE_RETURN},               # NOT outcome models
        "columns": {"midday_other_bins_elim",
                    "midday_minutes_since_first_elim"},
    },
    "obs_provenance": {
        "description": "D18 observation data-quality signal: sensor source "
                       "(NOAA vs Open-Meteo have different lag regimes). "
                       "Known at obs time, not post-resolution, no contract "
                       "price → LEAK-SAFE for every model role. Note: "
                       "obs_valid_recency_min was promoted to core always-on "
                       "feature in D26.",
        "allowed_for": {ROLE_OUTCOME, ROLE_RETURN},  # every role
        "columns": {"obs_src_noaa", "obs_src_openmeteo", "obs_src_other"},
    },
}

# D18 derived-signal column groups (stable names). Single source for the
# join layer (dashbox_ml/features/derived_signals.py) so the produced
# columns and the firewall contract above can never disagree.
DERIVED_SIGNAL_GROUPS: Set[str] = {
    "l2_microstructure", "no_side", "midday_timing", "obs_provenance",
}


def derived_signal_columns(group: str | None = None) -> Set[str]:
    """All declared D18 derived-signal column names (optionally one group).

    These are NOT produced unless `features.derived_signals_enabled` is
    True (D18 — breadth is D6-gated). The names are the authoritative
    contract the join layer must emit.
    """
    if group is not None:
        return set(FEATURE_GROUPS[group]["columns"])
    out: Set[str] = set()
    for g in DERIVED_SIGNAL_GROUPS:
        out |= set(FEATURE_GROUPS[g]["columns"])
    return out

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
