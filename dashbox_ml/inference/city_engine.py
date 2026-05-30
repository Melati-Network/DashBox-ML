"""CityInferenceEngine: per-city model loading, prediction, and fusion.

Phase 5 of DuckDB + Per-City refactor.
"""

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashbox_ml.inference.fusion import FusionEngine

logger = logging.getLogger(__name__)

# Columns added by prediction (for stripping before re-predict)
PRED_COL_PREFIXES = ("pred_", "m1_model_prob", "m1_edge", "market_prob",
                     "z_score", "pred_sigma", "fusion_score", "signal")


class CityInferenceEngine:
    """Load per-city models, predict, and fuse into decisions.

    Models are loaded lazily on first call and cached in memory.
    """

    def __init__(
        self,
        city: str,
        model_dir: Path,
        config: Optional[Dict] = None,
    ):
        self.city = city
        self.model_dir = Path(model_dir) / city
        self.config = config or {}
        self.fusion_engine = FusionEngine(config=self.config)

        # Lazy-loaded cache
        self._models: Optional[Dict[str, dict]] = None
        self._load_time: Optional[float] = None

    @property
    def registry_path(self) -> Path:
        return self.model_dir / "registry.json"

    def _load_models(self) -> Dict[str, dict]:
        """Load all models for this city from registry."""
        if self._models is not None:
            return self._models

        if not self.registry_path.exists():
            logger.warning(f"[{self.city}] Registry not found: {self.registry_path}")
            self._models = {}
            return self._models

        start = time.time()
        with open(self.registry_path, "r") as f:
            registry = json.load(f)

        models = {}
        for model_key, entry in registry.items():
            model_name = entry.get("model_name", model_key)
            pkl_path = self.model_dir / f"{model_name}.pkl"
            if not pkl_path.exists():
                logger.warning(f"[{self.city}] Model file not found: {pkl_path}")
                continue

            try:
                with open(pkl_path, "rb") as f:
                    model_obj = pickle.load(f)

                # Label encoder
                le = None
                le_path = self.model_dir / f"{model_name}_label_encoder.pkl"
                if le_path.exists():
                    with open(le_path, "rb") as f:
                        le = pickle.load(f)

                # Features — MUST be in the model's TRAINING column order.
                # LightGBM predicts POSITIONALLY (it does NOT realign a
                # DataFrame's columns by name), so the model's own
                # feature_name() is the authoritative order. The
                # *_feature_importance.csv is sorted by importance — a
                # DIFFERENT order — and feeding columns in that order silently
                # scrambles every prediction. Mirror the proven legacy
                # InferenceEngine path (inference/engine.py:61). CSV is only a
                # last-resort fallback for boosters without feature_name().
                features = []
                try:
                    features = list(model_obj.feature_name())
                except Exception:
                    features = []
                if not features:
                    fi_path = self.model_dir / f"{model_name}_feature_importance.csv"
                    if fi_path.exists():
                        fi_df = pd.read_csv(fi_path)
                        features = fi_df["feature"].tolist()

                # Imputation
                imputation = {}
                imp_path = self.model_dir / f"{model_name}_imputation.json"
                if imp_path.exists():
                    with open(imp_path, "r") as f:
                        imputation = json.load(f)

                model_type = entry.get("model_type", "unknown")
                if model_type == "unknown":
                    if "regression" in model_name:
                        model_type = "regression"
                    elif any(k in model_name for k in ("regime", "winning_bin", "return_sign")):
                        model_type = "multiclass"
                    else:
                        model_type = "binary"

                models[model_name] = {
                    "model": model_obj,
                    "features": features,
                    "label_encoder": le,
                    "model_type": model_type,
                    "imputation": imputation,
                    "meta": entry,
                }
                logger.info(
                    f"[{self.city}] Loaded {model_name} ({model_type}) "
                    f"with {len(features)} features"
                )
            except Exception as e:
                logger.error(f"[{self.city}] Failed to load {model_name}: {e}")

        self._load_time = time.time() - start
        self._models = models
        logger.info(f"[{self.city}] Model cache loaded: {len(models)} models in {self._load_time:.2f}s")
        return models

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions for all loaded models. Returns df + pred_* columns."""
        models = self._load_models()
        if not models:
            logger.warning(f"[{self.city}] No models loaded, returning input unchanged")
            return df.copy()

        df = df.copy()
        # Strip any stale prediction columns
        for col in list(df.columns):
            if any(col.startswith(p) for p in PRED_COL_PREFIXES):
                df = df.drop(columns=[col])

        for name, bundle in models.items():
            df = self._predict_single(df, name, bundle)

        return df

    @staticmethod
    def _predict_single(df: pd.DataFrame, name: str, bundle: dict) -> pd.DataFrame:
        """Generate predictions for a single model (same logic as MultiModelInference)."""
        model = bundle["model"]
        features = bundle["features"]
        model_type = bundle["model_type"]
        le = bundle.get("label_encoder")

        # Ensure features exist
        missing = [f for f in features if f not in df.columns]
        if missing:
            logger.warning(f"[{name}] missing features {missing}, filling with 0")
            for f in missing:
                df[f] = 0.0

        # Impute NaNs
        X = df[features].copy()
        imputation = bundle.get("imputation", {})
        for col in X.columns:
            if X[col].isna().any():
                fill_val = imputation.get(col, 0.0)
                X[col] = X[col].fillna(fill_val)

        if model_type == "regression":
            preds = model.predict(X)
            df[f"pred_{name}"] = preds
        elif model_type == "binary":
            probs_pos = model.predict(X)
            df[f"pred_{name}_prob"] = probs_pos
            df[f"pred_{name}_class"] = (probs_pos > 0.5).astype(int)
        elif model_type == "multiclass":
            probs = model.predict(X)
            if probs.ndim == 1:
                probs = probs.reshape(-1, 1)
            preds_class = np.argmax(probs, axis=1)
            if le is not None:
                preds_class = le.inverse_transform(preds_class)
            df[f"pred_{name}_class"] = preds_class
            df[f"pred_{name}_confidence"] = np.max(probs, axis=1)
            if probs.shape[1] <= 5:
                for i in range(probs.shape[1]):
                    class_name = str(le.classes_[i]) if le is not None and i < len(le.classes_) else str(i)
                    df[f"pred_{name}_prob_{class_name}"] = probs[:, i]
        else:
            preds = model.predict(X)
            df[f"pred_{name}"] = preds

        return df

    def fuse(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run fusion engine on predictions. Returns decision DataFrame."""
        return self.fusion_engine.fuse(df)

    def generate_decisions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full pipeline: predict + fuse. Returns decisions DataFrame."""
        df = self.predict(df)
        decisions = self.fusion_engine.generate_decisions(df)
        return decisions

    def is_ready(self) -> bool:
        """Return True if at least one model is loaded."""
        return len(self._load_models()) > 0

    def get_loaded_models(self) -> List[str]:
        """Return list of loaded model names."""
        return list(self._load_models().keys())
