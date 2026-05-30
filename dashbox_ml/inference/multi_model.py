"""Multi-model inference: load all active models and generate predictions."""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MultiModelInference:
    """Load all active models from registry and generate per-row predictions."""

    def __init__(self, registry_path: str, models_dir: str):
        self.registry_path = Path(registry_path)
        self.models_dir = Path(models_dir)
        self.models: Dict[str, dict] = {}  # name -> {model, meta, label_encoder}
        self._load_registry()

    def _load_registry(self) -> None:
        """Load active models from registry JSON."""
        if not self.registry_path.exists():
            logger.warning(f"Registry not found: {self.registry_path}")
            return

        with open(self.registry_path, "r") as f:
            registry = json.load(f)

        # Registry may be a list or a dict with "models" key
        entries = registry if isinstance(registry, list) else registry.get("models", [])

        for entry in entries:
            if not entry.get("is_active"):
                continue
            name = entry["model_name"]
            pkl_path = Path(entry["file_path"])
            if not pkl_path.is_absolute():
                pkl_path = self.models_dir / pkl_path.name

            if not pkl_path.exists():
                logger.warning(f"Model file not found: {pkl_path}, skipping {name}")
                continue

            try:
                with open(pkl_path, "rb") as f:
                    model_obj = pickle.load(f)

                # Try to load label encoder if exists
                le = None
                le_path = pkl_path.parent / f"{name}_label_encoder.pkl"
                if le_path.exists():
                    with open(le_path, "rb") as f:
                        le = pickle.load(f)

                # Features — MUST be in the model's TRAINING column order.
                # LightGBM predicts POSITIONALLY (it does NOT realign a
                # DataFrame's columns by name), so the model's own
                # feature_name() is authoritative. The *_feature_importance.csv
                # is sorted by importance — a DIFFERENT order — and feeding
                # columns in that order silently scrambles every prediction.
                # Mirror the legacy InferenceEngine (inference/engine.py:61).
                features = []
                try:
                    features = list(model_obj.feature_name())
                except Exception:
                    features = []
                if not features:
                    fi_path = pkl_path.parent / f"{name}_feature_importance.csv"
                    if fi_path.exists():
                        fi_df = pd.read_csv(fi_path)
                        features = fi_df["feature"].tolist()

                # Load imputation values for inference consistency
                imputation = {}
                imp_path = pkl_path.parent / f"{name}_imputation.json"
                if imp_path.exists():
                    with open(imp_path, "r") as f:
                        imputation = json.load(f)

                # Determine model type from registry or inference
                model_type = entry.get("model_type", "unknown")
                if model_type == "unknown":
                    # Infer from objective in metrics/params or from file naming
                    if "regression" in name:
                        model_type = "regression"
                    elif "regime" in name or "winning_bin" in name or "return_sign" in name:
                        model_type = "multiclass"
                    else:
                        model_type = "binary"

                self.models[name] = {
                    "model": model_obj,
                    "features": features,
                    "label_encoder": le,
                    "model_type": model_type,
                    "imputation": imputation,
                    "meta": entry,
                }
                logger.info(f"Loaded model {name} ({model_type}) with {len(features)} features from {pkl_path}")
            except Exception as e:
                logger.error(f"Failed to load model {name}: {e}")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions from all loaded models.
        
        Returns DataFrame with original columns + prediction columns.
        """
        df = df.copy()
        for name, bundle in self.models.items():
            df = self._predict_single(df, name, bundle)
        return df

    def _predict_single(self, df: pd.DataFrame, name: str, bundle: dict) -> pd.DataFrame:
        """Generate predictions for a single model."""
        model = bundle["model"]
        features = bundle["features"]
        model_type = bundle["model_type"]
        le = bundle.get("label_encoder")

        # Ensure all required features exist
        missing = [f for f in features if f not in df.columns]
        if missing:
            logger.warning(f"{name}: missing features {missing}, filling with 0")
            for f in missing:
                df[f] = 0.0

        # Impute NaNs using training median values (fallback to 0)
        X = df[features].copy()
        imputation = bundle.get("imputation", {})
        for col in X.columns:
            if X[col].isna().any():
                fill_val = imputation.get(col, 0.0)
                X[col] = X[col].fillna(fill_val)
                if col in imputation:
                    logger.debug(f"{name}: imputed {col} with training median {fill_val}")
                else:
                    logger.warning(f"{name}: no imputation value for {col}, using 0")

        if model_type == "regression":
            preds = model.predict(X)
            df[f"pred_{name}"] = preds
        elif model_type == "binary":
            # LightGBM Booster.predict() for binary returns prob of positive class
            probs_pos = model.predict(X)
            df[f"pred_{name}_prob"] = probs_pos
            df[f"pred_{name}_class"] = (probs_pos > 0.5).astype(int)
        elif model_type == "multiclass":
            # LightGBM Booster.predict() for multiclass returns 2D array (n_samples, n_classes)
            probs = model.predict(X)
            if probs.ndim == 1:
                # Shouldn't happen for multiclass, but handle gracefully
                probs = probs.reshape(-1, 1)
            preds_class = np.argmax(probs, axis=1)
            # Map back through label encoder if available
            if le is not None:
                preds_class = le.inverse_transform(preds_class)
            df[f"pred_{name}_class"] = preds_class
            df[f"pred_{name}_confidence"] = np.max(probs, axis=1)
            if probs.shape[1] <= 5:
                for i in range(probs.shape[1]):
                    class_name = str(i)
                    if le is not None and i < len(le.classes_):
                        class_name = str(le.classes_[i])
                    df[f"pred_{name}_prob_{class_name}"] = probs[:, i]
        else:
            preds = model.predict(X)
            df[f"pred_{name}"] = preds

        return df

    def list_models(self) -> List[str]:
        return list(self.models.keys())
