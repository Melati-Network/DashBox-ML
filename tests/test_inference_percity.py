"""Tests for CityInferenceEngine + InferenceDispatcher (Phase 5)."""

import json
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.inference.city_engine import CityInferenceEngine
from dashbox_ml.inference.dispatcher import InferenceDispatcher
from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.inference.multi_model import MultiModelInference
from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor
from dashbox_ml.labels.city_generator import CityLabelGenerator
from dashbox_ml.training.city_trainer import CityTrainer

# Reuse helpers
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
from test_features_duckdb import _make_rich_city_db
from test_training_percity import FAST_MODELS_CONFIG, FAST_TRAINING_CONFIG
_sys.path.pop(0)


def _build_full_pipeline(tmpdir: Path, city: str, n_ticks: int = 300):
    """Build ingestion → features → labels → models for a city."""
    db_path = tmpdir / f"{city}.db"
    duckdb_dir = tmpdir / "duckdb"
    feature_dir = tmpdir / "features"
    label_dir = tmpdir / "labels"
    registry_dir = tmpdir / "registry"
    model_dir = tmpdir / "models"

    _make_rich_city_db(db_path, n_ticks=n_ticks)
    DuckDBIngestor(city, db_path, duckdb_dir).ingest_city()
    CityFeatureEngine(city, duckdb_dir / f"{city}.duckdb", feature_dir, registry_dir).run()
    CityLabelGenerator(city, duckdb_dir / f"{city}.duckdb", feature_dir, label_dir, registry_dir).run()
    CityTrainer(
        city=city,
        label_cache_dir=label_dir,
        model_dir=model_dir,
        models_config=FAST_MODELS_CONFIG,
        training_config=FAST_TRAINING_CONFIG,
    ).train_all()

    return {
        "feature_dir": feature_dir,
        "label_dir": label_dir,
        "model_dir": model_dir,
    }


def test_city_inference_engine_smoke():
    """CityInferenceEngine should load models and produce predictions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths = _build_full_pipeline(tmpdir, "testcity", n_ticks=300)

        # Load features for inference
        df = pd.read_parquet(paths["feature_dir"] / "testcity_features.parquet")
        # Synthetic data uses "daily" market_type; ensure it exists
        assert not df.empty

        engine = CityInferenceEngine("testcity", paths["model_dir"])
        assert engine.is_ready()
        assert len(engine.get_loaded_models()) > 0

        pred_df = engine.predict(df.head(20))
        assert any(c.startswith("pred_") for c in pred_df.columns)

        # Fuse — post-D2/D13.5 EEE contract. The heuristic `fusion_score`
        # was removed by D2 (net_edge/EV/Kelly); this test asserted the
        # obsolete column (DEVELOPER_DEBT.md D16). CityInferenceEngine.fuse
        # delegates to the global FusionEngine, so the schema is the same.
        fused = engine.fuse(pred_df)
        for c in ("signal", "net_edge", "net_return", "model_prob"):
            assert c in fused.columns, f"missing post-D2 column {c}"


def test_city_inference_vs_old_multimodel():
    """CityInferenceEngine predictions should match MultiModelInference on same data.

    We compare by training per-city models and running both engines on the
    same feature rows. Since MultiModelInference loads from a global registry,
    we construct a compatible one from the per-city registry.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths = _build_full_pipeline(tmpdir, "testcity", n_ticks=300)

        df = pd.read_parquet(paths["feature_dir"] / "testcity_features.parquet").head(30)

        # --- CityInferenceEngine path ---
        city_engine = CityInferenceEngine("testcity", paths["model_dir"])
        city_pred = city_engine.predict(df)

        # --- Old MultiModelInference path ---
        # Build a compatible global registry from per-city registry
        city_registry = json.loads(
            (paths["model_dir"] / "testcity" / "registry.json").read_text()
        )
        global_registry = []
        for model_key, entry in city_registry.items():
            global_registry.append({
                "model_name": entry["model_name"],
                "file_path": str(paths["model_dir"] / "testcity" / f"{entry['model_name']}.pkl"),
                "model_type": entry["model_type"],
                "is_active": True,
            })
        global_registry_path = tmpdir / "global_registry.json"
        with open(global_registry_path, "w") as f:
            json.dump(global_registry, f)

        old_inf = MultiModelInference(
            registry_path=str(global_registry_path),
            models_dir=str(paths["model_dir"] / "testcity"),
        )
        old_pred = old_inf.predict(df)

        # Compare prediction columns that exist in both
        pred_cols = [c for c in city_pred.columns if c.startswith("pred_")]
        for col in pred_cols:
            assert col in old_pred.columns, f"Column {col} missing from old inference"
            city_vals = city_pred[col].fillna(0).values
            old_vals = old_pred[col].fillna(0).values
            max_diff = np.abs(city_vals - old_vals).max()
            assert max_diff < 1e-5, (
                f"Prediction mismatch in {col}: max_diff={max_diff}"
            )


def test_inference_feeds_features_in_training_order():
    """Regression guard (audit 2026-05-30): inference MUST feed feature
    columns in the model's TRAINING order.

    LightGBM predicts POSITIONALLY — it does not realign a DataFrame's
    columns by name. The bundle's feature list was previously read from the
    importance-sorted *_feature_importance.csv (a DIFFERENT order than
    training), which silently scrambled every prediction. This test pins the
    contract two ways:
      1. bundle['features'] == booster.feature_name()
      2. engine.predict(...) == booster.predict(df[booster.feature_name()])
         (ground truth), and is NOT equal to the importance-sorted-order
         prediction whenever the two orders differ.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths = _build_full_pipeline(tmpdir, "testcity", n_ticks=300)
        df = pd.read_parquet(paths["feature_dir"] / "testcity_features.parquet").head(40)

        engine = CityInferenceEngine("testcity", paths["model_dir"])
        models = engine._load_models()

        # Use the regression model (m1) — scalar output is easy to compare.
        reg_name = next(
            (n for n, b in models.items() if b["model_type"] == "regression"), None
        )
        assert reg_name is not None, "no regression model trained"
        bundle = models[reg_name]
        booster = bundle["model"]
        train_order = booster.feature_name()

        # 1. Bundle features must be exactly the training order.
        assert bundle["features"] == train_order, (
            "inference feature order drifted from booster.feature_name()"
        )

        # 2. engine.predict must equal the ground-truth positional prediction.
        pred_df = engine.predict(df)
        Xtrue = df[train_order].copy()
        for col in Xtrue.columns:
            if Xtrue[col].isna().any():
                Xtrue[col] = Xtrue[col].fillna(bundle["imputation"].get(col, 0.0))
        ground_truth = booster.predict(Xtrue)
        np.testing.assert_allclose(
            pred_df[f"pred_{reg_name}"].values, ground_truth, rtol=0, atol=1e-9
        )

        # 3. Sanity: if the importance CSV order differs from training order,
        #    feeding that order would give a DIFFERENT (wrong) answer — proving
        #    the test has teeth.
        fi = pd.read_csv(
            paths["model_dir"] / "testcity" / f"{reg_name}_feature_importance.csv"
        )
        csv_order = fi["feature"].tolist()
        if csv_order != train_order:
            Xwrong = df[csv_order].copy()
            for col in Xwrong.columns:
                if Xwrong[col].isna().any():
                    Xwrong[col] = Xwrong[col].fillna(bundle["imputation"].get(col, 0.0))
            wrong = booster.predict(Xwrong)
            assert not np.allclose(ground_truth, wrong), (
                "csv-order == train-order by luck; test cannot detect the bug"
            )


def test_inference_dispatcher_missing_city():
    """Dispatcher should handle missing city models gracefully."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths = _build_full_pipeline(tmpdir, "testcity", n_ticks=300)

        # Add rows for a city with no models
        df = pd.read_parquet(paths["feature_dir"] / "testcity_features.parquet").head(10)
        # Duplicate with a fake city
        fake_df = df.copy()
        fake_df["city"] = "fakecity"
        combined = pd.concat([df, fake_df], ignore_index=True)

        dispatcher = InferenceDispatcher(model_dir=paths["model_dir"])
        decisions = dispatcher.generate_decisions(combined)

        # Should not crash; only testcity rows should have decisions
        assert "city" in decisions.columns
        if not decisions.empty:
            assert (decisions["city"] == "testcity").all()


def test_inference_model_cache():
    """Repeated predictions same city → model file read once only."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths = _build_full_pipeline(tmpdir, "testcity", n_ticks=300)

        df = pd.read_parquet(paths["feature_dir"] / "testcity_features.parquet").head(5)

        engine = CityInferenceEngine("testcity", paths["model_dir"])

        # First call triggers load
        _ = engine.predict(df)
        load_time_1 = engine._load_time
        assert load_time_1 is not None

        # Second call should NOT reload models
        _ = engine.predict(df)
        assert engine._load_time == load_time_1, "Models reloaded unexpectedly (cache broken)"


def test_inference_dispatcher_batch():
    """Dispatcher handles batch of mixed-city rows."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths_a = _build_full_pipeline(tmpdir, "city_a", n_ticks=200)
        paths_b = _build_full_pipeline(tmpdir, "city_b", n_ticks=200)

        df_a = pd.read_parquet(paths_a["feature_dir"] / "city_a_features.parquet").head(10)
        df_b = pd.read_parquet(paths_b["feature_dir"] / "city_b_features.parquet").head(10)
        combined = pd.concat([df_a, df_b], ignore_index=True)

        dispatcher = InferenceDispatcher(model_dir=tmpdir / "models")
        decisions = dispatcher.generate_decisions(combined)

        # Should have decisions from both cities
        if not decisions.empty:
            cities = set(decisions["city"].unique())
            assert cities == {"city_a", "city_b"}, f"Unexpected cities: {cities}"


def test_dispatcher_cache_eviction():
    """max_cached_cities=1 should evict oldest when loading second city."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths_a = _build_full_pipeline(tmpdir, "city_a", n_ticks=200)
        paths_b = _build_full_pipeline(tmpdir, "city_b", n_ticks=200)

        df_a = pd.read_parquet(paths_a["feature_dir"] / "city_a_features.parquet").head(5)
        df_b = pd.read_parquet(paths_b["feature_dir"] / "city_b_features.parquet").head(5)

        dispatcher = InferenceDispatcher(
            model_dir=tmpdir / "models",
            max_cached_cities=1,
        )
        # Load city_a
        _ = dispatcher.predict(df_a)
        assert "city_a" in dispatcher.get_loaded_cities()

        # Load city_b → should evict city_a
        _ = dispatcher.predict(df_b)
        assert "city_b" in dispatcher.get_loaded_cities()
        assert "city_a" not in dispatcher.get_loaded_cities()


def test_dispatcher_clear_cache():
    """clear_cache() should unload all cities."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        paths = _build_full_pipeline(tmpdir, "testcity", n_ticks=200)

        df = pd.read_parquet(paths["feature_dir"] / "testcity_features.parquet").head(5)
        dispatcher = InferenceDispatcher(model_dir=tmpdir / "models")
        _ = dispatcher.predict(df)
        assert len(dispatcher.get_loaded_cities()) > 0

        dispatcher.clear_cache()
        assert len(dispatcher.get_loaded_cities()) == 0
