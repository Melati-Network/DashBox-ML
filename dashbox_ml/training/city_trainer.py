"""CityTrainer: train M1-M8 for a single city from cached labels.

Phase 4 of DuckDB + Per-City refactor.
"""

import json
import logging
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashbox_ml.training.trainer import Trainer

logger = logging.getLogger(__name__)

# Model config → target column mapping.
# D27: m1 regresses ``winning_bin`` (Polymarket's official airport station
# settlement), NOT ``label_actual_temp_c`` (Open-Meteo observation).
# Open-Meteo carries a 0.4-1.6 C sensor basis vs the station thermometer
# that resolves contracts; training on ``label_actual_temp_c`` calibrates
# the model to the wrong sensor. ``winning_bin`` is integer-bin-space
# (= integer C in this market family) so the fusion CDF
# ``norm.cdf((pred - bin)/sigma)`` keeps working unchanged. Target-only
# use: ``target_col`` is excluded from features in trainer.py:115, so the
# LEAK_COLS membership of ``winning_bin`` (post_resolution_truth) is
# structurally fine. Kept in sync with multi_trainer.py.
TARGET_MAP = {
    "m1_temp_regression": "winning_bin",
    "m2_winning_bin": "winning_bin",
    "m3_return_2h": "label_realized_return_2h",
    "m4_prob_positive": "label_prob_positive",
    "m5_regime": "label_regime",
    "m6_is_winning": "label_is_winning",
    "m7_is_impossible": "label_is_impossible",
    "m8_return_sign": "label_return_2h_sign",
}

MODEL_TYPE_MAP = {
    "regression": "regression",
    "binary": "binary",
    "multiclass": "multiclass",
}


def _create_trainer(model_key: str, model_cfg: Dict, seed: int = 42) -> Optional[Trainer]:
    """Create a Trainer for a model key."""
    target_col = TARGET_MAP.get(model_key)
    if not target_col:
        logger.warning(f"No target mapping for {model_key}")
        return None

    objective = model_cfg.get("objective", "regression")
    model_type = MODEL_TYPE_MAP.get(objective, "regression")

    # Extract LightGBM params (exclude metadata keys)
    params = {
        k: v for k, v in model_cfg.items()
        if k not in {"model_name", "objective", "metric"}
    }
    # Limit threads per city to avoid CPU contention
    params["num_threads"] = 2

    model_name = model_cfg.get("model_name", model_key)

    return Trainer(
        model_name=model_name,
        target_col=target_col,
        model_type=model_type,
        params=params,
        seed=seed,
    )


class CityTrainer:
    """Train all enabled models for a single city."""

    def __init__(
        self,
        city: str,
        label_cache_dir: Path,
        model_dir: Path,
        models_config: Dict,
        training_config: Dict,
    ):
        self.city = city
        self.label_cache_dir = Path(label_cache_dir)
        self.model_dir = Path(model_dir) / city
        self.models_config = models_config
        self.training_config = training_config

    @property
    def label_cache_path(self) -> Path:
        return self.label_cache_dir / f"{self.city}_labels.parquet"

    def train_all(self, force: bool = False) -> Dict[str, Dict]:
        """Train all enabled models for this city. Returns registry dict."""
        df = self._load_labels()
        if df.empty:
            logger.warning(f"[{self.city}] No label data found")
            return {}

        # Convert to float32 for memory efficiency
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].astype(np.float32)

        enabled = self._get_enabled_models()
        logger.info(f"[{self.city}] Training {len(enabled)} models: {enabled}")

        registry = {}
        for model_key in enabled:
            model_cfg = self.models_config.get(model_key, {})
            result = self._train_single(model_key, model_cfg, df, force=force)
            if result:
                registry[model_key] = result

        # Write per-city registry
        self._write_registry(registry)
        return registry

    def _load_labels(self) -> pd.DataFrame:
        """Load label cache for this city."""
        if not self.label_cache_path.exists():
            return pd.DataFrame()
        df = pd.read_parquet(self.label_cache_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    def _get_enabled_models(self) -> List[str]:
        """Return enabled model keys."""
        enabled = self.models_config.get("enabled", {})
        return [k for k, v in enabled.items() if v]

    def _train_single(
        self,
        model_key: str,
        model_cfg: Dict,
        df: pd.DataFrame,
        force: bool = False,
    ) -> Optional[Dict]:
        """Train a single model. Returns registry entry dict or None."""
        model_name = model_cfg.get("model_name", model_key)
        model_path = self.model_dir / f"{model_name}.pkl"

        if not force and model_path.exists():
            logger.info(f"[{self.city}] {model_key} already exists, skipping (use --force to retrain)")
            return None

        trainer = _create_trainer(model_key, model_cfg, seed=self.training_config.get("seed", 42))
        if trainer is None:
            return None

        valid_df = df[df[trainer.target_col].notna()].copy()
        n_days = 0
        if "timestamp" in valid_df.columns and len(valid_df) > 0:
            n_days = (valid_df["timestamp"].max() - valid_df["timestamp"].min()).days

        # Guard: skip return models if < 15 days
        if model_key == "m3_return_2h" and n_days < 15:
            logger.warning(f"[{self.city}] Skipping {model_key}: only {n_days} days (< 15)")
            return None

        if len(valid_df) < 50:
            logger.warning(f"[{self.city}] Skipping {model_key}: only {len(valid_df)} valid rows")
            return None

        logger.info(f"[{self.city}] Training {model_key}: {model_name}")

        try:
            cv_strategy = self.training_config.get("cv_strategy", "walk_forward")
            adaptive = self.training_config.get("adaptive_window", True)

            if cv_strategy == "walk_forward":
                wf_kwargs = {
                    "train_days": self.training_config.get("rolling_train_days", 60),
                    "test_days": self.training_config.get("rolling_test_days", 7),
                    "step_days": self.training_config.get("rolling_step_days", 14),
                    "adaptive_window": adaptive,
                    "min_train_days": self.training_config.get("min_train_days", 7),
                    "max_train_days": self.training_config.get("max_train_days", 60),
                    "max_folds": self.training_config.get("max_folds", 12),
                }
                metrics = trainer.train_cv(valid_df, cv_strategy="walk_forward", **wf_kwargs)
            else:
                split_ratio = self.training_config.get("time_split_ratio", 0.7)
                metrics = trainer.train_cv(valid_df, cv_strategy="time_split", split_ratio=split_ratio)

            # Atomic save: write to temp dir then rename
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"{self.city}_{model_key}_"))
            try:
                trainer.save(str(tmp_dir))
                # Ensure target dir exists
                self.model_dir.mkdir(parents=True, exist_ok=True)
                # Move files atomically
                for src in tmp_dir.iterdir():
                    dst = self.model_dir / src.name
                    shutil.move(str(src), str(dst))
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            return {
                "model_key": model_key,
                "model_name": model_name,
                "target_col": trainer.target_col,
                "model_type": trainer.model_type,
                "metrics": metrics,
                "num_features": metrics.get("num_features", metrics.get("cv_mean_num_features", 0)),
                "best_iteration": metrics.get("best_iteration", metrics.get("cv_mean_best_iteration", 0)),
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "n_rows": len(valid_df),
                "n_days": n_days,
            }

        except Exception as e:
            logger.error(f"[{self.city}] Failed to train {model_key}: {e}")
            return None

    def _write_registry(self, registry: Dict) -> None:
        """Write per-city registry.json."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        registry_path = self.model_dir / "registry.json"
        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2, default=str)
        logger.info(f"[{self.city}] Registry saved to {registry_path}")
