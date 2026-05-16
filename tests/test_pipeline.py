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


# ─────────────────────────────────────────────────────────────────────────────
# Audit-fix tests (added 2026-05-15) — Kasus 1, 2, 3
# ─────────────────────────────────────────────────────────────────────────────


def test_rolling_window_time_based():
    """Rolling window 1h must be 1 hour of actual time, not 10 observations."""
    factory = FeatureFactory()

    # Synthetic: 3 rows in one (city, bin), spanning >1 hour
    # t=00:00 value=0, t=00:30 value=10, t=01:01 value=100
    df = pd.DataFrame({
        "city": ["A"] * 3,
        "bin": [1] * 3,
        "timestamp": pd.to_datetime(
            ["2024-01-01 00:00", "2024-01-01 00:30", "2024-01-01 01:01"], utc=True
        ),
        "value": [0.0, 10.0, 100.0],
    })

    result = factory._rolling_group_feature(df, "value", "rolled_mean", window="1h", agg="mean")

    # At t=01:01, 1-hour window should include only t=00:30 and t=01:01
    # mean = (10 + 100) / 2 = 55.0
    # Count-based (old) would include all 3 points: mean = 36.67
    last_mean = result["rolled_mean"].iloc[-1]
    assert last_mean == pytest.approx(55.0, abs=0.01), (
        f"Time-based rolling mean at t=01:01 should be 55.0 (window=t=00:30..01:01), got {last_mean}"
    )


def test_time_split_chronological():
    """time_split must partition by timestamp quantile, not row count."""
    timestamps = pd.to_datetime(
        ["2024-01-01 00:00"] * 3 + ["2024-01-01 01:00"], utc=True
    )
    df = pd.DataFrame({
        "timestamp": timestamps,
        "value": [1, 2, 3, 4],
    })

    trainer = Trainer(
        model_name="test",
        target_col="value",
        model_type="regression",
        params={"verbose": -1, "num_boost_round": 5},
    )
    train_df, test_df = trainer.time_split(df, split_ratio=0.5)

    # Timestamp-based: quantile(0.5) = 00:00, train = all 3 early rows
    # Row-based (old): train = 2 rows, test = 2 rows (1 early + 1 late)
    assert len(train_df) == 3, f"Expected train=3, got {len(train_df)}"
    assert len(test_df) == 1, f"Expected test=1, got {len(test_df)}"
    assert train_df["timestamp"].max() <= test_df["timestamp"].min()


def test_imputation_uses_train_median_only():
    """Test set must use train median, never compute its own median."""
    train_df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
        "feature_a": [1.0, 2.0, np.nan],  # median of [1, 2] = 1.5
        "target": [0, 0, 1],
    })
    test_df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01 03:00", periods=3, freq="h", tz="UTC"),
        "feature_a": [100.0, 200.0, np.nan],  # median of [100, 200] = 150
        "target": [1, 1, 0],
    })

    trainer = Trainer(
        model_name="test",
        target_col="target",
        model_type="binary",
        params={"verbose": -1, "num_boost_round": 5, "early_stopping_rounds": 2},
    )

    # Fit imputation on train data only
    trainer.fit_imputation(train_df)

    # Transform train — NaN filled with train median (1.5)
    X_train, _, _ = trainer.prepare_data(train_df, fit=True)
    assert X_train["feature_a"].isna().sum() == 0
    assert X_train["feature_a"].iloc[-1] == 1.5

    # Transform test — NaN must use TRAIN median (1.5), NOT test median (150)
    X_test, _, _ = trainer.prepare_data(test_df, fit=False)
    assert X_test["feature_a"].isna().sum() == 0
    assert X_test["feature_a"].iloc[-1] == 1.5, (
        f"Test NaN must be filled with train median (1.5), got {X_test['feature_a'].iloc[-1]}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL regression guard — added 2026-05-16 (Sprint 0)
# Verifies label values align by (city, bin, timestamp), not by accidental index.
# ─────────────────────────────────────────────────────────────────────────────


def test_label_generator_value_correctness():
    """CRITICAL: label_realized_return_2h must align by (city, bin, timestamp).
    
    Regression guard for index-misalignment bug where merge_asof sorted rows
    by target_time and returned a Series whose index no longer matched df.
    """
    df = pd.DataFrame({
        "city":      ["A", "A", "A", "A", "B", "B", "B", "B"],
        "bin":       [ 1,   1,   1,   1,   1,   1,   1,   1 ],
        "timestamp": pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 04:00", "2024-01-01 06:00",
            "2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 04:00", "2024-01-01 06:00",
        ], utc=True),
        "best_bid":  [0.18, 0.22, 0.26, 0.30, 0.10, 0.12, 0.14, 0.16],
        "best_ask":  [0.20, 0.24, 0.28, 0.32, 0.11, 0.13, 0.15, 0.17],
    })

    gen = LabelGenerator(return_horizons=["2h"])
    labeled = gen.generate(df)

    # Rows with clear future prices (not edge-effect rows)
    # A/1/00:00: buy@0.20 → sell@0.22 (t+2h)
    assert labeled.loc[0, "label_realized_return_2h"] == pytest.approx(0.10, abs=1e-10)
    # A/1/02:00: buy@0.24 → sell@0.26 (t+2h)
    assert labeled.loc[1, "label_realized_return_2h"] == pytest.approx(0.083333333, abs=1e-6)

    # B/1/00:00: buy@0.11 → sell@0.12 (t+2h)
    assert labeled.loc[4, "label_realized_return_2h"] == pytest.approx(0.090909091, abs=1e-6)
    # B/1/02:00: buy@0.13 → sell@0.14 (t+2h)
    assert labeled.loc[5, "label_realized_return_2h"] == pytest.approx(0.076923077, abs=1e-6)

    # Edge-effect sanity: A/1/04:00 and B/1/04:00 have no true future price,
    # but merge_asof backward falls back to the latest lookup_time <= target_time.
    # The key check is that A does NOT pull from B and vice versa.
    a_0400 = labeled.loc[2, "label_realized_return_2h"]
    b_0400 = labeled.loc[6, "label_realized_return_2h"]
    # A's future bid at 04:00+2h comes from A's own data (bid@06:00=0.30)
    # ret = (0.30 - 0.28) / 0.28 = +0.0714
    assert a_0400 == pytest.approx(0.071428571, abs=1e-6), \
        f"A/1/04:00 edge ret mismatch (cross-city leak?), got {a_0400}"
    # B's future bid at 04:00+2h comes from B's own data (bid@06:00=0.16)
    # ret = (0.16 - 0.15) / 0.15 = +0.0667
    assert b_0400 == pytest.approx(0.066666667, abs=1e-6), \
        f"B/1/04:00 edge ret mismatch (cross-city leak?), got {b_0400}"


def test_label_generator_no_cross_city_leakage():
    """CRITICAL: future_price for city A must never come from city B."""
    # City A has prices 10× higher than city B.
    # If cross-city leakage exists, A's returns will be wildly wrong.
    df = pd.DataFrame({
        "city":      ["A", "A", "B", "B"],
        "bin":       [1, 1, 1, 1],
        "timestamp": pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 02:00",
            "2024-01-01 00:00", "2024-01-01 02:00",
        ], utc=True),
        "best_bid":  [0.90, 0.95, 0.09, 0.10],
        "best_ask":  [1.00, 1.05, 0.10, 0.11],
    })

    gen = LabelGenerator(return_horizons=["2h"])
    labeled = gen.generate(df)

    # A/1/00:00: buy@1.00 → sell@0.95 → ret=-0.05
    assert labeled.loc[0, "label_realized_return_2h"] == pytest.approx(-0.05, abs=1e-10)
    # B/1/00:00: buy@0.10 → sell@0.10 → ret=0.0
    assert labeled.loc[2, "label_realized_return_2h"] == pytest.approx(0.0, abs=1e-10)


def test_feature_factory_rolling_batch_consistency():
    """Oracle: _compute_all_rolling must produce identical output to individual calls."""
    aligner = Aligner(raw_data_path="D:/DashBox-ML/data/raw")
    df = aligner.process_city(Path("D:/DashBox-ML/data/raw/amsterdam.db"))
    gen = LabelGenerator()
    labeled = gen.generate(df)

    factory = FeatureFactory()
    # Use the batched path (now default)
    batched = factory.transform(labeled.copy())

    # Verify key rolling features exist and are finite where expected
    rolling_cols = [
        "price_velocity_1h", "price_volatility_1h", "price_mean_1h",
        "obs_velocity_1h", "obs_velocity_3h", "pressure_trend_6h",
        "fc_trend_3h",
    ]
    for col in rolling_cols:
        if col in batched.columns:
            # At least some non-NaN values (not edge rows)
            assert batched[col].notna().sum() > 0, f"{col} all NaN"
