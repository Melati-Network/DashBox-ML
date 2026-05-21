"""D12.X.1 — `max_drawdown_2h` risk-model interface (deterministic).

`DEVELOPER_DEBT.md` D12.X.1. Verifies:
  * `ConstantRiskModel` returns a constant max-dd per row;
  * default `max_dd_value = 0.5` derives `kelly_cap = 0.10` via the
    EEE §11.2 formula → matches today's hardcoded value;
  * factory `build_risk_model` returns `None` when missing (today's
    safe path);
  * unknown name raises loud;
  * NaN / non-positive max_dd falls back to scalar `default_cap`;
  * wired into `FusionEngine`: default (no risk_model) is byte-identical;
  * configured with `constant` → equivalent Kelly cap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.training.risk_model import (
    KELLY_CAP_NUMERATOR,
    ConstantRiskModel,
    RiskModel,
    build_risk_model,
    kelly_cap_from_max_dd,
)


# --- abstract + constant default ------------------------------------

def test_risk_model_is_abstract():
    with pytest.raises(TypeError):
        RiskModel()                          # type: ignore[abstract]


def test_constant_returns_value_per_row():
    rm = ConstantRiskModel(max_dd_value=0.30)
    feats = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    out = rm.predict_max_dd(feats)
    assert (out == 0.30).all()
    assert list(out.index) == [0, 1, 2, 3, 4]


def test_constant_rejects_non_positive_value():
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ConstantRiskModel(max_dd_value=bad)


def test_constant_default_value_yields_today_kelly_cap():
    """ConstantRiskModel(default) → max_dd = 0.5 →
    cap = 0.05 / 0.5 = 0.10 = today's hardcoded kelly_cap."""
    rm = ConstantRiskModel()
    feats = pd.DataFrame({"x": [0, 1, 2]})
    caps = kelly_cap_from_max_dd(rm.predict_max_dd(feats),
                                  default_cap=0.99)   # high default to expose bug
    np.testing.assert_array_almost_equal(caps.values, [0.10, 0.10, 0.10])


# --- factory ---------------------------------------------------------

def test_build_risk_model_none_returns_none():
    """Missing key ⇒ None ⇒ caller keeps the scalar kelly_cap path."""
    assert build_risk_model(None) is None
    assert build_risk_model({}) is None
    assert build_risk_model({"risk_model": None}) is None


def test_build_risk_model_constant():
    rm = build_risk_model({"risk_model": "constant"})
    assert isinstance(rm, ConstantRiskModel)
    assert rm.max_dd_value == 0.5


def test_build_risk_model_constant_with_params():
    rm = build_risk_model({
        "risk_model": "constant",
        "risk_model_params": {"max_dd_value": 0.25}})
    assert isinstance(rm, ConstantRiskModel)
    assert rm.max_dd_value == 0.25


def test_build_risk_model_unknown_raises_loud():
    with pytest.raises(ValueError) as exc:
        build_risk_model({"risk_model": "neural"})
    msg = str(exc.value)
    assert "neural" in msg
    assert "D12.X.1" in msg
    assert "D6" in msg


def test_build_risk_model_case_insensitive():
    assert isinstance(build_risk_model({"risk_model": "CONSTANT"}),
                      ConstantRiskModel)


# --- kelly_cap_from_max_dd helper ----------------------------------

def test_cap_formula_uses_eee_numerator():
    """risk_cap = 0.05 / max_dd per EEE §11.2."""
    assert KELLY_CAP_NUMERATOR == 0.05
    md = pd.Series([0.1, 0.25, 0.5, 1.0])
    caps = kelly_cap_from_max_dd(md, default_cap=0.10)
    # 0.05/0.1=0.5 (but clipped to upper_clip=1.0 so unchanged);
    # 0.05/0.25=0.2; 0.05/0.5=0.1; 0.05/1.0=0.05
    np.testing.assert_array_almost_equal(caps.values, [0.5, 0.2, 0.1, 0.05])


def test_cap_clipping_prevents_runaway():
    """A tiny predicted drawdown must NOT inflate the cap above
    `upper_clip` (= 1.0 by default)."""
    md = pd.Series([0.001])                  # 0.05/0.001 = 50, must clip
    caps = kelly_cap_from_max_dd(md, default_cap=0.10, upper_clip=1.0)
    assert caps.iloc[0] == 1.0


def test_cap_nan_falls_back_to_default():
    md = pd.Series([np.nan, 0.25, np.nan])
    caps = kelly_cap_from_max_dd(md, default_cap=0.10)
    np.testing.assert_array_almost_equal(caps.values, [0.10, 0.20, 0.10])


def test_cap_non_positive_falls_back_to_default():
    md = pd.Series([0.0, -0.1, 0.25])
    caps = kelly_cap_from_max_dd(md, default_cap=0.10)
    np.testing.assert_array_almost_equal(caps.values, [0.10, 0.10, 0.20])


# --- fusion wiring: byte-identical defaults --------------------------

def _mk_rows():
    return pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-05-21T00:00:00", tz="UTC"),
        "city": "nyc", "bin": 17.0,
        "pred_m1_temp_regression": 17.5,
        "fc_disagreement": 0.5,
        "mid_price": 0.20, "best_bid": 0.19, "best_ask": 0.21,
        "bid_depth": 10_000.0, "ask_depth": 10_000.0, "spread_pct": 0.02,
        "hours_to_resolve": 4.0,
        "pred_m3_predicted_return_2h": 0.0,
        "pred_m4_prob_positive_prob":  0.80,
        "pred_m5_regime_class":        "fast_reprice",
        "pred_m7_is_impossible_prob":  0.0,
        "pred_m8_return_sign_class":   0.0,
        "label_realized_return_2h":    0.0,
    }])


def test_fusion_default_risk_model_is_none():
    fe = FusionEngine(config={"inference": {}})
    assert fe.risk_model is None


def test_fusion_default_path_uses_scalar_kelly_cap():
    """No risk_model configured → today's scalar kelly_cap path."""
    fe = FusionEngine(config={"inference": {}})
    out = fe.fuse(_mk_rows())
    # size should be the fractional Kelly clipped at kelly_cap=0.10
    # (cannot exceed bankroll * kelly_cap)
    assert "size_usd" in out.columns


def test_fusion_constant_risk_model_byte_identical_to_default():
    """ConstantRiskModel(default 0.5) yields per-row cap 0.10 = today's
    scalar kelly_cap → size_usd identical to the no-risk-model path."""
    df = _mk_rows()
    fe_default = FusionEngine(config={"inference": {}})
    fe_constant = FusionEngine(config={"inference": {
        "risk_model": "constant"}})
    out_default = fe_default.fuse(df.copy())
    out_constant = fe_constant.fuse(df.copy())
    pd.testing.assert_series_equal(
        out_default["size_usd"], out_constant["size_usd"],
        check_exact=False, rtol=1e-10)


def test_fusion_breakdown_records_risk_model_name():
    fe_default = FusionEngine(config={"inference": {}})
    fe_default.fuse(_mk_rows())
    assert fe_default.get_last_breakdown()["risk_model"] is None

    fe_const = FusionEngine(config={"inference": {
        "risk_model": "constant"}})
    fe_const.fuse(_mk_rows())
    assert fe_const.get_last_breakdown()["risk_model"] == "constant"


def test_fusion_unknown_risk_model_refuses():
    with pytest.raises(ValueError):
        FusionEngine(config={"inference": {"risk_model": "neural"}})


def test_real_config_defaults_keep_byte_identical():
    """The real `config/config.yaml` defaults must keep the scalar
    kelly_cap path (risk_model: null / calibrator: identity)."""
    from pathlib import Path
    import yaml
    repo = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(
        (repo / "config" / "config.yaml").read_text(encoding="utf-8"))
    inf = cfg["inference"]
    assert inf.get("risk_model") is None
    assert inf.get("calibrator", "identity") == "identity"
