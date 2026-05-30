"""Tests for CityTrainer / MultiCityOrchestrator (Phase 4: Training Per-City)."""

import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor
from dashbox_ml.labels.city_generator import CityLabelGenerator
from dashbox_ml.training.city_trainer import CityTrainer
from dashbox_ml.training.orchestrator import MultiCityOrchestrator
from dashbox_ml.training.trainer import Trainer

# Reuse helper
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
from test_features_duckdb import _make_rich_city_db
_sys.path.pop(0)

# Minimal fast LightGBM params for tests
FAST_MODELS_CONFIG = {
    "baseline_dir": "baseline_v1",
    "enabled": {
        "m1_temp_regression": True,
        "m4_prob_positive": True,
        "m6_is_winning": True,
    },
    "m1_temp_regression": {
        "model_name": "m1_temp_regression",
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "max_depth": 3,
        "verbose": -1,
        "num_boost_round": 50,
        "early_stopping_rounds": 5,
    },
    "m4_prob_positive": {
        "model_name": "m4_prob_positive",
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "max_depth": 3,
        "verbose": -1,
        "num_boost_round": 50,
        "early_stopping_rounds": 5,
    },
    "m6_is_winning": {
        "model_name": "m6_is_winning",
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "max_depth": 3,
        "verbose": -1,
        "num_boost_round": 50,
        "early_stopping_rounds": 5,
    },
}

FAST_TRAINING_CONFIG = {
    "cv_strategy": "time_split",
    "time_split_ratio": 0.7,
    "seed": 42,
    # D39: the shared synthetic fixture (_make_rich_city_db) has a SINGLE
    # market (one condition_id / target_date). A group-disjoint split needs
    # >= 2 markets, so these mechanics tests disable it (production cities
    # have ~13 markets and DO split). The D39 group-split plumbing itself is
    # verified directly in test_create_trainer_sets_firewall_and_group_split;
    # the price firewall (orthogonal to the split) stays ON here.
    "group_split": False,
}


def _build_label_cache(tmpdir: Path, city: str, n_ticks: int = 100) -> Path:
    """Build a label cache for testing."""
    db_path = tmpdir / f"{city}.db"
    duckdb_dir = tmpdir / "duckdb"
    feature_dir = tmpdir / "features"
    label_dir = tmpdir / "labels"
    registry_dir = tmpdir / "registry"

    _make_rich_city_db(db_path, n_ticks=n_ticks)
    DuckDBIngestor(city, db_path, duckdb_dir).ingest_city()
    CityFeatureEngine(city, duckdb_dir / f"{city}.duckdb", feature_dir, registry_dir).run()
    CityLabelGenerator(city, duckdb_dir / f"{city}.duckdb", feature_dir, label_dir, registry_dir).run()

    return label_dir / f"{city}_labels.parquet"


def test_create_trainer_sets_firewall_and_group_split():
    """D39 regression: the per-city `_create_trainer` MUST pass
    `price_exogenous` (outcome models) and `group_cols` (disjoint split),
    mirroring multi_trainer.py. Pre-fix both were silently dropped because
    the function never received `training_config`."""
    from dashbox_ml.training.city_trainer import _create_trainer

    # Default config (group_split defaults ON) — outcome models firewalled.
    cfg_on = {"seed": 42}
    t_m1 = _create_trainer(
        "m1_temp_regression", FAST_MODELS_CONFIG["m1_temp_regression"], cfg_on)
    assert t_m1.price_exogenous is True
    assert t_m1.group_cols == ["city", "target_date"]
    t_m6 = _create_trainer(
        "m6_is_winning", FAST_MODELS_CONFIG["m6_is_winning"], cfg_on)
    assert t_m6.price_exogenous is True
    # return model → price is a legitimate input (firewall OFF)
    t_m4 = _create_trainer(
        "m4_prob_positive", FAST_MODELS_CONFIG["m4_prob_positive"], cfg_on)
    assert t_m4.price_exogenous is False
    assert t_m4.group_cols == ["city", "target_date"]
    # group_split=False disables grouping (bare timestamp split)
    t_off = _create_trainer(
        "m1_temp_regression", FAST_MODELS_CONFIG["m1_temp_regression"],
        {"seed": 42, "group_split": False})
    assert t_off.group_cols is None


def test_percity_price_firewall_end_to_end():
    """D39 regression: trained OUTCOME models (m1/m6) must carry ZERO
    contract_price columns; the RETURN model (m4) may keep them. Pre-fix
    every per-city model trained with price_exogenous=False, so mid_price/
    spread/market_implied_entropy/... leaked into the model_prob spine."""
    import pickle
    from dashbox_ml.training.feature_policy import PRICE_FEATURE_COLS

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)
        CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        ).train_all()
        mdir = tmpdir / "models" / "testcity"

        def feats(name):
            with open(mdir / f"{name}.pkl", "rb") as f:
                return set(pickle.load(f).feature_name())

        # m1 (outcome) always trains in this fixture
        m1f = feats("m1_temp_regression")
        assert not (m1f & PRICE_FEATURE_COLS), \
            f"price leak in m1: {sorted(m1f & PRICE_FEATURE_COLS)}"
        if (mdir / "m6_is_winning.pkl").exists():
            m6f = feats("m6_is_winning")
            assert not (m6f & PRICE_FEATURE_COLS), \
                f"price leak in m6: {sorted(m6f & PRICE_FEATURE_COLS)}"
        # m4 (return) keeps price features — that is its legitimate input
        m4f = feats("m4_prob_positive")
        assert (m4f & PRICE_FEATURE_COLS), \
            "m4 (return model) should retain contract_price features"


def test_city_trainer_smoke():
    """CityTrainer should produce model files and registry."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)

        trainer = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        )
        registry = trainer.train_all()

        assert len(registry) > 0
        # Model files should exist
        for model_key, entry in registry.items():
            model_path = tmpdir / "models" / "testcity" / f"{entry['model_name']}.pkl"
            assert model_path.exists(), f"Missing model file: {model_path}"
            imp_path = model_path.with_suffix("").with_name(
                model_path.stem + "_imputation.json"
            )
            assert imp_path.exists(), f"Missing imputation file: {imp_path}"

            # Registry entry content validation
            assert "metrics" in entry, f"Missing metrics in {model_key} registry"
            assert "n_rows" in entry, f"Missing n_rows in {model_key} registry"
            assert "trained_at" in entry, f"Missing trained_at in {model_key} registry"
            assert entry["n_rows"] >= 50, f"n_rows < 50 for {model_key}"

        # Registry should exist
        registry_path = tmpdir / "models" / "testcity" / "registry.json"
        assert registry_path.exists()


def test_city_trainer_deterministic():
    """Same seed → identical predictions on same data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)

        config1 = dict(FAST_TRAINING_CONFIG)
        config1["seed"] = 123

        trainer1 = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=config1,
        )
        reg1 = trainer1.train_all()

        # Force retrain with same seed
        trainer2 = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models2",
            models_config=FAST_MODELS_CONFIG,
            training_config=config1,
        )
        reg2 = trainer2.train_all(force=True)

        # Load models and compare predictions on identical data
        df = pd.read_parquet(tmpdir / "labels" / "testcity_labels.parquet")
        df = df[df["label_actual_temp_c"].notna()].copy()

        for model_key in ["m1_temp_regression"]:
            model_file = tmpdir / "models" / "testcity" / f"{model_key}.pkl"
            model_file2 = tmpdir / "models2" / "testcity" / f"{model_key}.pkl"

            import pickle
            with open(model_file, "rb") as f:
                m1 = pickle.load(f)
            with open(model_file2, "rb") as f:
                m2 = pickle.load(f)

            # Use each model's OWN trained feature list (the single
            # source of truth) instead of re-deriving with a hardcoded
            # exclude list that drifted from feature_policy (D4) — that
            # drift caused the 73/74 mismatch (DEVELOPER_DEBT.md D16).
            assert m1.feature_name() == m2.feature_name()
            feats = m1.feature_name()
            X = df.reindex(columns=feats).fillna(0)

            preds1 = m1.predict(X, num_iteration=m1.best_iteration)
            preds2 = m2.predict(X, num_iteration=m2.best_iteration)
            np.testing.assert_allclose(preds1, preds2, rtol=1e-5, atol=1e-5)


def test_city_trainer_vs_old_trainer_oracle():
    """CityTrainer metrics should be close to old Trainer on same 1-city data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)

        # CityTrainer path
        city_trainer = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models_city",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        )
        city_reg = city_trainer.train_all()

        # Old Trainer path (direct)
        df = pd.read_parquet(tmpdir / "labels" / "testcity_labels.parquet")
        df = df[df["label_actual_temp_c"].notna()].copy()

        old_trainer = Trainer(
            model_name="m1_temp_regression",
            target_col="label_actual_temp_c",
            model_type="regression",
            params={
                "learning_rate": 0.1,
                "num_leaves": 7,
                "max_depth": 3,
                "verbose": -1,
                "num_boost_round": 50,
                "early_stopping_rounds": 5,
            },
            seed=42,
        )
        old_metrics = old_trainer.train_cv(df, cv_strategy="time_split", split_ratio=0.7)

        # Compare metrics (within 1% relative or 1e-3 absolute)
        city_m1 = city_reg.get("m1_temp_regression", {}).get("metrics", {})
        if "cv_mean_test_rmse" in city_m1:
            city_rmse = city_m1["cv_mean_test_rmse"]
        elif "test_rmse" in city_m1:
            city_rmse = city_m1["test_rmse"]
        else:
            pytest.skip("No test_rmse in city metrics")

        old_rmse = old_metrics.get("test_rmse", old_metrics.get("cv_mean_test_rmse"))
        if old_rmse is None or city_rmse is None:
            pytest.skip("Missing RMSE for comparison")

        rel_diff = abs(city_rmse - old_rmse) / max(abs(old_rmse), 1e-6)
        assert rel_diff < 0.01 or abs(city_rmse - old_rmse) < 1e-3, (
            f"RMSE mismatch: city={city_rmse}, old={old_rmse}, rel_diff={rel_diff}"
        )


def test_city_trainer_force_retrain():
    """force=True should retrain even if model already exists."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)

        trainer = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        )
        reg1 = trainer.train_all()
        assert len(reg1) > 0

        # Without force: train_all returns only NEWLY-trained entries → 0.
        reg2 = trainer.train_all(force=False)
        assert len(reg2) == 0, "Expected no new training without force"
        # But the trainer should have recorded every model as skipped_existing.
        assert set(trainer.skipped_existing) == set(reg1.keys()), (
            "All previously-trained models should be tracked as skipped_existing"
        )

        # With force: should retrain
        reg3 = trainer.train_all(force=True)
        assert len(reg3) == len(reg1), f"Expected retrain with force, got {len(reg3)}"


def test_city_trainer_noop_preserves_registry():
    """REGRESSION (2026-05-28): train_all(force=False) must NOT wipe the
    registry.json when every enabled model already exists on disk.

    Pre-fix, _write_registry({}) overwrote 51/51 city registries with `{}`
    (2 bytes), breaking the inference path that iterates over registry to
    discover models.
    """
    import json

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)

        trainer = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        )
        reg1 = trainer.train_all()
        registry_path = tmpdir / "models" / "testcity" / "registry.json"

        # Snapshot the on-disk registry after the initial train.
        with open(registry_path) as f:
            on_disk_before = json.load(f)
        assert set(on_disk_before.keys()) == set(reg1.keys())
        assert len(on_disk_before) > 0

        # Run again without force. Every model already exists.
        trainer.train_all(force=False)

        # The on-disk registry must still hold all entries from the prior run.
        with open(registry_path) as f:
            on_disk_after = json.load(f)
        assert on_disk_after == on_disk_before, (
            "no-op run wiped registry entries — see WORKLOG 2026-05-28 incident"
        )


def test_city_trainer_partial_train_merges_registry():
    """If only some enabled models exist on disk, train_all should TRAIN
    the missing ones and MERGE results with the prior registry — not
    replace it.
    """
    import json

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=300)

        # First pass: train only m1.
        cfg_subset = {**FAST_MODELS_CONFIG, "enabled": {"m1_temp_regression": True}}
        t1 = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=cfg_subset,
            training_config=FAST_TRAINING_CONFIG,
        )
        reg_a = t1.train_all()
        assert set(reg_a.keys()) == {"m1_temp_regression"}

        # Second pass: full config (m1 + m4 + m6). m1 should skip
        # (file exists), m4 and m6 should train, registry should merge.
        t2 = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        )
        new_entries = t2.train_all()
        assert "m1_temp_regression" in t2.skipped_existing
        assert set(new_entries.keys()) == {"m4_prob_positive", "m6_is_winning"}

        registry_path = tmpdir / "models" / "testcity" / "registry.json"
        with open(registry_path) as f:
            on_disk = json.load(f)
        assert set(on_disk.keys()) == {
            "m1_temp_regression", "m4_prob_positive", "m6_is_winning",
        }, f"Merged registry missing entries: got {list(on_disk.keys())}"


def test_city_trainer_skip_insufficient_rows():
    """n_ticks=10 → <50 valid rows → all models skipped."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        _build_label_cache(tmpdir, "testcity", n_ticks=10)

        trainer = CityTrainer(
            city="testcity",
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
        )
        registry = trainer.train_all()
        assert len(registry) == 0, f"Expected 0 models (insufficient rows), got {len(registry)}"


def test_orchestrator_parallel_safety():
    """3 cities in parallel → no crash, no file collision."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        cities = ["city_a", "city_b", "city_c"]

        for city in cities:
            _build_label_cache(tmpdir, city, n_ticks=200)

        orch = MultiCityOrchestrator(
            label_cache_dir=tmpdir / "labels",
            model_dir=tmpdir / "models",
            models_config=FAST_MODELS_CONFIG,
            training_config=FAST_TRAINING_CONFIG,
            max_workers=3,
        )
        results = orch.train_all(cities=cities)

        assert len(results) == 3, f"Expected 3 cities, got {len(results)}"
        for city in cities:
            assert city in results, f"Missing results for {city}"
            registry_path = tmpdir / "models" / city / "registry.json"
            assert registry_path.exists(), f"Missing registry for {city}"
