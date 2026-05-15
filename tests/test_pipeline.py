"""Integration test: run full pipeline on a single city."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest
import numpy as np
from scipy.stats import norm

from dashbox_ml.aligner.core import Aligner
from dashbox_ml.labels.generator import LabelGenerator
from dashbox_ml.features.factory import FeatureFactory
from dashbox_ml.training.trainer import Trainer
from dashbox_ml.inference.engine import InferenceEngine


def test_aligner_single_city():
    """Aligner should produce non-empty DataFrame for a known city."""
    aligner = Aligner(raw_data_path="D:/dashbox/data")
    df = aligner.process_city(Path("D:/dashbox/data/amsterdam.db"))
    assert df is not None
    assert len(df) > 0
    assert "obs_temp" in df.columns
    assert "fc_ecmwf_peak" in df.columns


def test_label_generator():
    """Label generator should attach return labels."""
    aligner = Aligner(raw_data_path="D:/dashbox/data")
    df = aligner.process_city(Path("D:/dashbox/data/amsterdam.db"))

    gen = LabelGenerator()
    labeled = gen.generate(df)

    assert "label_actual_temp_c" in labeled.columns
    assert "label_realized_return_2h" in labeled.columns
    assert "label_prob_positive" in labeled.columns


def test_feature_factory():
    """Feature factory should produce ~100 features."""
    aligner = Aligner(raw_data_path="D:/dashbox/data")
    df = aligner.process_city(Path("D:/dashbox/data/amsterdam.db"))
    gen = LabelGenerator()
    labeled = gen.generate(df)

    factory = FeatureFactory()
    featured = factory.transform(labeled)

    assert len(featured.columns) >= 80
    assert "mid_price" in featured.columns
    assert "spread_pct" in featured.columns
    assert "fc_consensus" in featured.columns


def test_trainer_runs():
    """Trainer should train without error on sample data."""
    aligner = Aligner(raw_data_path="D:/dashbox/data")
    df = aligner.process_city(Path("D:/dashbox/data/amsterdam.db"))
    gen = LabelGenerator()
    labeled = gen.generate(df)
    factory = FeatureFactory()
    featured = factory.transform(labeled)

    # Need actual_temp_c for training
    featured = featured[featured["label_actual_temp_c"].notna()]
    if len(featured) < 10:
        pytest.skip("Not enough resolved data for training test")

    trainer = Trainer(
        model_name="test_model",
        target_col="label_actual_temp_c",
        model_type="regression",
        params={
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "max_depth": 3,
            "verbose": -1,
            "num_boost_round": 10,
            "early_stopping_rounds": 5,
        },
    )

    train_df, test_df = trainer.time_split(featured, split_ratio=0.7)
    metrics = trainer.train(train_df, test_df)

    assert "train_rmse" in metrics
    assert "test_rmse" in metrics
    assert trainer.model is not None


# ─────────────────────────────────────────────────────────────────────────────
# Audit-fix tests (added 2026-05-15)
# ─────────────────────────────────────────────────────────────────────────────


def test_inference_high_market_prob():
    """HIGH market: model_prob should be 1 - CDF, not CDF.
    
    When predicted temp is HIGHER than bin threshold,
    model_prob should be HIGH (temp likely reaches this bin).
    """
    engine = InferenceEngine(model_path="D:/DashBox-ML/models/baseline_v1/m1_temp_regression.pkl")
    # Mock model to avoid file loading
    class MockModel:
        best_iteration = 10
        def feature_name(self):
            return ["obs_temp", "fc_ecmwf_peak"]
        def predict(self, X, num_iteration=None):
            return np.array([30.0])  # predict 30C
    engine.model = MockModel()
    engine.feature_cols = ["obs_temp", "fc_ecmwf_peak"]

    df = pd.DataFrame({
        "obs_temp": [25.0],
        "fc_ecmwf_peak": [30.0],
        "fc_disagreement": [0.5],
        "bin": [28],
        "pred_sigma": [1.0],
        "best_ask": [0.20],
        "best_bid": [0.18],
        "mid_price": [0.19],
        "spread_pct": [0.10],
        "bid_depth": [200],
        "ask_depth": [200],
    })

    df = engine.generate_decisions(df)
    z = (30.0 - 28) / 1.0  # z = 2.0
    # For HIGH market: P(Temp >= bin) = Phi(z) because z = (pred - bin) / sigma
    expected_prob = norm.cdf(z)  # ~0.977
    assert df["model_prob"].iloc[0] > 0.5, "HIGH market model_prob should be > 0.5 when pred_temp > bin"
    assert df["model_prob"].iloc[0] == pytest.approx(expected_prob, abs=0.01)


def test_regime_boundary():
    """Regime classifier boundary: r = 0.03 should be slow_reprice, not reverse."""
    gen = LabelGenerator(regime_thresholds={
        "fast_reprice": 0.10,
        "slow_reprice": 0.03,
        "no_reprice": 0.03,
    })

    # _calc_regime expects a DataFrame with the ret_col
    def check(val):
        df = pd.DataFrame({"ret": [val]})
        return gen._calc_regime(df, ret_col="ret").iloc[0]

    # Test exact boundary
    assert check(0.03) == "slow_reprice"
    assert check(0.029) == "no_reprice"
    assert check(0.10) == "fast_reprice"
    assert check(0.05) == "slow_reprice"
    assert check(-0.05) == "reverse"


def test_no_negative_lags():
    """All lags must be non-negative (no future data leakage)."""
    aligner = Aligner(raw_data_path="D:/dashbox/data")
    df = aligner.process_city(Path("D:/dashbox/data/amsterdam.db"))

    assert (df["obs_lag_minutes"] >= 0).all(), "obs_lag_minutes must be >= 0"
    # fc_lag_hours may be NaN for rows without forecast; dropna before check
    assert (df["fc_lag_hours"].dropna() >= 0).all(), "fc_lag_hours must be >= 0"
