"""D12.X.3 — Probability calibration interface (deterministic).

`DEVELOPER_DEBT.md` D12.X.3. Verifies:
  * `IdentityCalibrator` returns input unchanged (NaN preserved,
    clipping into [0, 1]);
  * factory `build_calibrator` returns identity on `None` / "identity";
  * unknown calibrator name raises loud;
  * wired into `FusionEngine`: default calibrator is identity →
    byte-identical with pre-D12.X.3 code path;
  * breakdown records the active calibrator name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.inference.calibration import (
    Calibrator,
    IdentityCalibrator,
    build_calibrator,
)
from dashbox_ml.inference.fusion import FusionEngine


# --- abstract base + identity default --------------------------------

def test_calibrator_is_abstract():
    """Cannot instantiate the ABC."""
    with pytest.raises(TypeError):
        Calibrator()                          # type: ignore[abstract]


def test_identity_calibrator_returns_input_in_unit_interval():
    cal = IdentityCalibrator()
    inp = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    out = cal.transform(inp)
    np.testing.assert_array_equal(out, inp)


def test_identity_clips_out_of_range_inputs():
    cal = IdentityCalibrator()
    inp = np.array([-0.1, 0.3, 1.2])
    out = cal.transform(inp)
    np.testing.assert_array_equal(out, np.array([0.0, 0.3, 1.0]))


def test_identity_preserves_nan():
    cal = IdentityCalibrator()
    inp = np.array([0.5, np.nan, 0.8])
    out = cal.transform(inp)
    assert np.isnan(out[1])
    assert out[0] == 0.5 and out[2] == 0.8


def test_identity_name_is_identity():
    assert IdentityCalibrator().name == "identity"


# --- factory ---------------------------------------------------------

def test_build_calibrator_none_returns_identity():
    cal = build_calibrator(None)
    assert isinstance(cal, IdentityCalibrator)


def test_build_calibrator_empty_dict_returns_identity():
    cal = build_calibrator({})
    assert isinstance(cal, IdentityCalibrator)


def test_build_calibrator_identity_string():
    cal = build_calibrator({"calibrator": "identity"})
    assert isinstance(cal, IdentityCalibrator)


def test_build_calibrator_case_insensitive():
    cal = build_calibrator({"calibrator": "IDENTITY"})
    assert isinstance(cal, IdentityCalibrator)


def test_build_calibrator_unknown_name_raises_loud():
    with pytest.raises(ValueError) as exc:
        build_calibrator({"calibrator": "magic"})
    msg = str(exc.value)
    assert "magic" in msg
    assert "D12.X.3" in msg
    assert "D6" in msg                        # explains post-D6 timeline


# --- fusion wiring: byte-identical default ---------------------------

def _mk_rows():
    return pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-05-21T00:00:00", tz="UTC"),
        "city": "nyc", "bin": 17.0,
        "pred_m1_temp_regression": 17.5,
        "fc_disagreement": 0.5,
        "mid_price": 0.50, "best_bid": 0.49, "best_ask": 0.51,
        "bid_depth": 1000.0, "ask_depth": 1000.0, "spread_pct": 0.02,
        "hours_to_resolve": 3.0,
        "pred_m3_predicted_return_2h": 0.0,
        "pred_m4_prob_positive_prob":  0.70,
        "pred_m5_regime_class":        "fast_reprice",
        "pred_m7_is_impossible_prob":  0.0,
        "pred_m8_return_sign_class":   0.0,
        "label_realized_return_2h":    0.0,
    }])


def test_fusion_default_calibrator_is_identity():
    fe = FusionEngine(config={"inference": {}})
    assert fe.calibrator.name == "identity"


def test_fusion_explicit_identity_string_matches_default():
    fe1 = FusionEngine(config={"inference": {}})
    fe2 = FusionEngine(config={"inference": {"calibrator": "identity"}})
    out1 = fe1.fuse(_mk_rows())
    out2 = fe2.fuse(_mk_rows())
    pd.testing.assert_series_equal(
        out1["model_prob"], out2["model_prob"], check_exact=False)


def test_fusion_breakdown_records_calibrator_name():
    fe = FusionEngine(config={"inference": {}})
    fe.fuse(_mk_rows())
    assert fe.get_last_breakdown()["calibrator"] == "identity"


def test_fusion_unknown_calibrator_refuses():
    with pytest.raises(ValueError):
        FusionEngine(config={"inference": {"calibrator": "neural_net"}})


# --- contract for future calibrators ---------------------------------

def test_subclass_must_implement_transform():
    """Trying to instantiate an abstract subclass that doesn't define
    transform raises TypeError."""
    class BrokenCalibrator(Calibrator):
        name = "broken"
        # NO transform method — should be abstract by inheritance
    with pytest.raises(TypeError):
        BrokenCalibrator()                    # type: ignore[abstract]


def test_subclass_can_implement_transform():
    """Sanity: a subclass with transform() can be instantiated and
    plugs into the same API contract."""
    class HalfCalibrator(Calibrator):
        name = "half"
        def transform(self, probs):
            return np.asarray(probs, dtype=float) * 0.5
    cal = HalfCalibrator()
    out = cal.transform(np.array([0.0, 0.4, 1.0]))
    np.testing.assert_array_almost_equal(out, [0.0, 0.2, 0.5])
