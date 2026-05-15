"""Training pipeline: train ML models with time-series cross-validation."""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, log_loss, roc_auc_score

logger = logging.getLogger(__name__)


class Trainer:
    """Train and evaluate LightGBM models."""

    def __init__(
        self,
        model_name: str,
        target_col: str,
        model_type: str = "regression",  # regression, binary, multiclass
        params: Optional[Dict] = None,
        feature_cols: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        seed: int = 42,
    ):
        self.model_name = model_name
        self.target_col = target_col
        self.model_type = model_type
        self.params = params or {}
        self.feature_cols = feature_cols
        self.exclude_patterns = exclude_patterns or [
            "timestamp",
            "city",
            "market_type",
            "target_date",
            "label_",
            "resolved_actual_temp_c",
            "winning_bin",
            "best_bid",
            "best_ask",
            "bid_depth",
            "ask_depth",
            "bids_json",
            "asks_json",
            "token_id",
            "condition_id",
            "obs_source",
            "fc_snapshot_id",
            "fc_time",
            "obs_time",
            "target_date_dt",
        ]
        self.seed = seed
        self.model = None
        self.feature_importance = None

    def _select_features(self, df: pd.DataFrame) -> List[str]:
        """Auto-select numeric feature columns."""
        if self.feature_cols:
            return [c for c in self.feature_cols if c in df.columns]

        exclude = set()
        for col in df.columns:
            for pat in self.exclude_patterns:
                if pat in col:
                    exclude.add(col)

        # Also exclude non-numeric
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        features = [c for c in numeric_cols if c not in exclude and c != self.target_col]
        logger.info(f"Auto-selected {len(features)} features for {self.model_name}")
        return features

    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Return feature matrix X, target y, and feature names."""
        df = df.copy()
        # Filter rows with valid target
        df = df[df[self.target_col].notna()].copy()
        if df.empty:
            raise ValueError(f"No rows with non-null target '{self.target_col}'")

        features = self._select_features(df)
        X = df[features].copy()
        y = df[self.target_col].copy()

        # Fill NaNs in features with median (simple imputation for baseline)
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)

        return X, y, features

    def time_split(
        self,
        df: pd.DataFrame,
        split_ratio: float = 0.7,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data chronologically by timestamp."""
        df = df.sort_values("timestamp").reset_index(drop=True)
        split_idx = int(len(df) * split_ratio)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        logger.info(
            f"Time split: train={len(train_df):,} ({train_df['timestamp'].min()} -> {train_df['timestamp'].max()}), "
            f"test={len(test_df):,} ({test_df['timestamp'].min()} -> {test_df['timestamp'].max()})"
        )
        return train_df, test_df

    def train(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """Train the model and return metrics."""
        X_train, y_train, features = self.prepare_data(train_df)

        if test_df is not None and not test_df.empty:
            X_test, y_test, _ = self.prepare_data(test_df)
        else:
            X_test, y_test = None, None

        # LightGBM dataset
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=features)
        valid_sets = [train_data]
        valid_names = ["train"]

        if X_test is not None:
            test_data = lgb.Dataset(X_test, label=y_test, feature_name=features, reference=train_data)
            valid_sets.append(test_data)
            valid_names.append("test")

        # Default params
        params = dict(self.params)
        params["seed"] = self.seed
        params["verbose"] = params.get("verbose", -1)

        if self.model_type == "regression":
            params.setdefault("objective", "regression")
            params.setdefault("metric", "rmse")
        elif self.model_type == "binary":
            params.setdefault("objective", "binary")
            params.setdefault("metric", "auc")
        elif self.model_type == "multiclass":
            params.setdefault("objective", "multiclass")
            params.setdefault("metric", "multi_logloss")
            if "num_class" not in params:
                params["num_class"] = y_train.nunique()

        num_boost = params.pop("num_boost_round", 1000)
        early_stop = params.pop("early_stopping_rounds", 50)

        logger.info(f"Training {self.model_name} with params: {params}")

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=num_boost,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
        )

        # Feature importance
        self.feature_importance = pd.DataFrame({
            "feature": features,
            "importance": self.model.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False)

        # Metrics
        metrics = self._evaluate(X_train, y_train, features, "train")
        if X_test is not None:
            metrics.update(self._evaluate(X_test, y_test, features, "test"))

        metrics["best_iteration"] = self.model.best_iteration
        metrics["num_features"] = len(features)
        logger.info(f"Training complete. Metrics: {metrics}")
        return metrics

    def _evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        features: List[str],
        split_name: str,
    ) -> Dict:
        """Evaluate model on a dataset."""
        preds = self.model.predict(X, num_iteration=self.model.best_iteration)
        prefix = f"{split_name}_"

        if self.model_type == "regression":
            return {
                f"{prefix}rmse": float(np.sqrt(mean_squared_error(y, preds))),
                f"{prefix}mae": float(mean_absolute_error(y, preds)),
            }
        elif self.model_type == "binary":
            preds_binary = (preds > 0.5).astype(int)
            return {
                f"{prefix}auc": float(roc_auc_score(y, preds)) if len(np.unique(y)) > 1 else np.nan,
                f"{prefix}accuracy": float(accuracy_score(y, preds_binary)),
            }
        elif self.model_type == "multiclass":
            preds_class = np.argmax(preds, axis=1)
            return {
                f"{prefix}accuracy": float(accuracy_score(y, preds_class)),
                f"{prefix}logloss": float(log_loss(y, preds)),
            }
        return {}

    def save(self, output_dir: str) -> None:
        """Save model, metadata, and feature importance."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Model pickle
        model_path = out / f"{self.model_name}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)

        # Feature importance
        if self.feature_importance is not None:
            fi_path = out / f"{self.model_name}_feature_importance.csv"
            self.feature_importance.to_csv(fi_path, index=False)

        logger.info(f"Saved model to {out}")

    def load(self, output_dir: str) -> None:
        """Load model from disk."""
        model_path = Path(output_dir) / f"{self.model_name}.pkl"
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        logger.info(f"Loaded model from {model_path}")
