"""Multi-trainer: orchestrate training of all enabled models."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from dashbox_ml.training.trainer import Trainer

logger = logging.getLogger(__name__)


class MultiTrainer:
    """Train multiple models sequentially based on config."""

    def __init__(self, config: Dict):
        self.config = config
        self.models_config = config.get("models", {})
        self.training_config = config.get("training", {})
        self.trainers: Dict[str, Trainer] = {}
        self.manifest: List[Dict] = []

    def _get_enabled_models(self) -> List[str]:
        """Return list of enabled model keys from config."""
        enabled = self.models_config.get("enabled", {})
        return [k for k, v in enabled.items() if v]

    def _create_trainer(self, model_key: str) -> Optional[Trainer]:
        """Create a Trainer instance for a given model key."""
        model_cfg = self.models_config.get(model_key)
        if not model_cfg:
            logger.warning(f"No config found for {model_key}, skipping.")
            return None

        model_name = model_cfg.get("model_name", model_key)
        objective = model_cfg.get("objective", "regression")

        # Map model key to target column.
        # D27: m1 regresses ``winning_bin`` (Polymarket's official airport
        # station settlement), NOT ``label_actual_temp_c`` (Open-Meteo
        # observation). Open-Meteo carries a 0.4-1.6 C sensor basis vs the
        # station thermometer that resolves contracts; training on
        # ``label_actual_temp_c`` calibrates the model to the wrong sensor.
        # ``winning_bin`` is integer-bin-space (= integer C in this market
        # family) so the fusion CDF ``norm.cdf((pred - bin)/sigma)`` keeps
        # working unchanged. Target-only use: ``target_col`` is excluded
        # from features in trainer.py:115, so the LEAK_COLS membership of
        # ``winning_bin`` (post_resolution_truth) is structurally fine.
        target_map = {
            "m1_temp_regression": "winning_bin",
            "m2_winning_bin": "winning_bin",
            "m3_return_2h": "label_realized_return_2h",
            "m4_prob_positive": "label_prob_positive",
            "m5_regime": "label_regime",
            "m6_is_winning": "label_is_winning",
            "m7_is_impossible": "label_is_impossible",
            "m8_return_sign": "label_return_2h_sign",
        }
        target_col = target_map.get(model_key)
        if not target_col:
            logger.warning(f"No target mapping for {model_key}, skipping.")
            return None

        # Determine model type from objective
        model_type = "regression"
        if objective == "binary":
            model_type = "binary"
        elif objective == "multiclass":
            model_type = "multiclass"

        params = {k: v for k, v in model_cfg.items() if k not in ["model_name", "objective", "metric"]}

        # Group-disjoint split (audit 2026-05-17 §7): markets
        # (city|target_date) must not straddle train/test, else
        # market-constant labels (is_winning/is_impossible/winning_bin/
        # actual_temp) leak. Default ON.
        group_split = self.training_config.get("group_split", True)
        group_cols = self.training_config.get(
            "group_split_cols", ["city", "target_date"])

        # #1 Price-feature firewall: outcome / model_prob models must not
        # see the contract's own price (circular edge — EEE doc 785-797;
        # docs/DEVELOPER_DEBT.md D4). Return/microstructure/behavioural
        # models (m3,m4,m5,m8) legitimately may use price.
        # D4: default is the single-source policy registry, not a
        # second hardcoded copy. Config may still override.
        from dashbox_ml.training.feature_policy import PRICE_EXOGENOUS_MODELS
        pe_models = self.training_config.get(
            "price_exogenous_models", sorted(PRICE_EXOGENOUS_MODELS))

        return Trainer(
            model_name=model_name,
            target_col=target_col,
            model_type=model_type,
            params=params,
            seed=self.training_config.get("seed", 42),
            group_cols=(group_cols if group_split else None),
            price_exogenous=(model_key in pe_models),
            market_corr_warn=self.training_config.get("market_corr_warn", 0.90),
        )

    def train_all(self, df: pd.DataFrame) -> List[Dict]:
        """Train all enabled models and return manifest.
        
        Supports:
        - Global models (single model for all cities)
        - Per-city models (separate model per city)
        - Walk-forward CV with adaptive window
        """
        enabled = self._get_enabled_models()
        logger.info(f"Training {len(enabled)} models: {enabled}")

        model_scope = self.training_config.get("model_scope", "global")
        cv_strategy = self.training_config.get("cv_strategy", "time_split")

        if model_scope == "per_city":
            return self._train_per_city(df, enabled, cv_strategy)
        else:
            return self._train_global(df, enabled, cv_strategy)

    def _train_global(
        self,
        df: pd.DataFrame,
        enabled: List[str],
        cv_strategy: str,
    ) -> List[Dict]:
        """Train global models on all cities combined."""
        models_dir = Path(self.config.get("paths", {}).get("models", "models")) / self.models_config.get("baseline_dir", "baseline_v1")

        for model_key in enabled:
            trainer = self._create_trainer(model_key)
            if trainer is None:
                continue

            logger.info(f"{'='*60}")
            logger.info(f"Training {model_key}: {trainer.model_name}")
            logger.info(f"{'='*60}")

            try:
                metrics = self._train_single(trainer, df, model_key, cv_strategy)
                if metrics is None:
                    continue

                trainer.save(str(models_dir))
                self.trainers[model_key] = trainer
                self._append_manifest(model_key, trainer, metrics, str(models_dir))

            except Exception as e:
                logger.error(f"Failed to train {model_key}: {e}")
                continue

        logger.info(f"Trained {len(self.trainers)}/{len(enabled)} models successfully")
        return self.manifest

    def _train_per_city(
        self,
        df: pd.DataFrame,
        enabled: List[str],
        cv_strategy: str,
    ) -> List[Dict]:
        """Train separate models for each city."""
        base_models_dir = Path(self.config.get("paths", {}).get("models", "models")) / self.models_config.get("baseline_dir", "baseline_v1")
        cities = df["city"].unique()
        logger.info(f"Per-city training for {len(cities)} cities: {list(cities)}")

        for model_key in enabled:
            for city in cities:
                city_df = df[df["city"] == city].copy()
                city_model_key = f"{model_key}_{city}"
                city_models_dir = base_models_dir / city

                trainer = self._create_trainer(model_key)
                if trainer is None:
                    continue
                # Override model name for per-city
                trainer.model_name = f"{trainer.model_name}_{city}"

                logger.info(f"{'='*60}")
                logger.info(f"Training {city_model_key}: {trainer.model_name}")
                logger.info(f"{'='*60}")

                try:
                    metrics = self._train_single(trainer, city_df, model_key, cv_strategy)
                    if metrics is None:
                        continue

                    trainer.save(str(city_models_dir))
                    self.trainers[city_model_key] = trainer
                    self._append_manifest(city_model_key, trainer, metrics, str(city_models_dir))

                except Exception as e:
                    logger.error(f"Failed to train {city_model_key}: {e}")
                    continue

        logger.info(f"Trained {len(self.trainers)}/{len(enabled) * len(cities)} per-city models successfully")
        return self.manifest

    def _train_single(
        self,
        trainer: Trainer,
        df: pd.DataFrame,
        model_key: str,
        cv_strategy: str,
    ) -> Optional[Dict]:
        """Train a single model with appropriate CV strategy."""
        valid_df = df[df[trainer.target_col].notna()].copy()
        n_days = (valid_df["timestamp"].max() - valid_df["timestamp"].min()).days if "timestamp" in valid_df.columns and len(valid_df) > 0 else 0

        # Guard: skip return models if < 15 days data
        if model_key == "m3_return_2h" and n_days < 15:
            logger.warning(f"Skipping {model_key}: only {n_days} days (< 15)")
            return None

        if len(valid_df) < 50:
            logger.warning(f"Skipping {model_key}: only {len(valid_df)} valid rows")
            return None

        # Walk-forward config
        use_walk_forward = cv_strategy == "walk_forward"
        adaptive = self.training_config.get("adaptive_window", True)

        if use_walk_forward:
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

        print(f"\n[{model_key}] {trainer.model_name} Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

        return metrics

    def _append_manifest(self, model_key: str, trainer: Trainer, metrics: Dict, artifact_dir: str) -> None:
        """Add training result to manifest."""
        self.manifest.append({
            "model_key": model_key,
            "model_name": trainer.model_name,
            "target_col": trainer.target_col,
            "model_type": trainer.model_type,
            "metrics": metrics,
            "num_features": metrics.get("num_features", metrics.get("cv_mean_num_features", 0)),
            "best_iteration": metrics.get("best_iteration", metrics.get("cv_mean_best_iteration", 0)),
            "artifact_dir": artifact_dir,
        })
