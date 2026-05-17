"""D9 — m2 winning_bin retired as a standalone target.

DEVELOPER_DEBT.md D9. m2 is subsumed by the distributional view
(m1 → per-bin model_prob) + m3 return; fusion has zero m2 dependency
(D1 demoted it). Asserts: default config disables m2, and the fusion
decision is INVARIANT to the presence/absence of any pred_m2* column
(proof that m2 is not in the decision path). Fast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.utils.config import load_config

CONFIG = Path("D:/DashBox-ML/config/config.yaml")


def test_default_config_disables_m2():
    if not CONFIG.exists():
        pytest.skip("config absent")
    enabled = load_config(str(CONFIG)).get("models", {}).get("enabled", {})
    assert enabled.get("m2_winning_bin") is False, (
        "D9: m2 must default OFF (retired as standalone target)")


def _df():
    n = 5
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="2h",
                                   tz="UTC"),
        "city": ["x"] * n, "bin": [20] * n,
        "pred_m1_temp_regression": [22, 24, 26, 28, 30.0],
        "fc_disagreement": [0.5] * n,
        "mid_price": [0.2, 0.3, 0.4, 0.5, 0.6],
        "best_bid": [0.19, 0.29, 0.39, 0.49, 0.59],
        "best_ask": [0.21, 0.31, 0.41, 0.51, 0.61],
        "bid_depth": [300.0] * n, "ask_depth": [300.0] * n,
        "pred_m4_prob_positive_prob": [0.7] * n,
        "pred_m5_regime_class": ["fast_reprice"] * n,
    })


def test_fusion_decision_invariant_to_m2():
    cfg = {"inference": {"market_category": "weather", "gas_cost": 0.0,
                         "min_net_return": 0.12,
                         "sigma_proxy": "fc_disagreement_plus_half"}}
    base = FusionEngine(cfg).fuse(_df())

    withm2 = _df()
    # inject arbitrary m2 predictions — must change NOTHING
    withm2["pred_m2_winning_bin_class"] = [5, 9, 1, 7, 3]
    withm2["pred_m2_winning_bin_confidence"] = [0.9, 0.1, 0.8, 0.2, 0.5]
    out = FusionEngine(cfg).fuse(withm2)

    for col in ("signal", "net_edge", "net_return", "model_prob",
                "size_usd"):
        np.testing.assert_array_equal(
            base[col].to_numpy(), out[col].to_numpy(),
            err_msg=f"D9: fusion '{col}' changed when m2 preds added "
                    f"→ m2 is NOT subsumed")
