"""Training pipeline: train ML models with time-series cross-validation."""

import itertools
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# Post-resolution ground-truth columns: known ONLY after the market
# resolves, so they must NEVER be model inputs (label leakage). These are
# excluded by EXACT name in _select_features, independent of the substring
# exclude_patterns. The `label_` / `resolved_` families are handled by the
# patterns; this set catches the bare outcome columns that slip through
# (audit 2026-05-17: docs/archive/AUDIT_LABEL_LEAKAGE_2026-05-17.md).
LEAK_COLS = {"winning_bin", "actual_temp_c"}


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
            "resolved_",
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
        self.label_encoder = None
        self.imputation_values: Dict[str, float] = {}

    def _select_features(self, df: pd.DataFrame) -> List[str]:
        """Auto-select numeric feature columns.

        Hard guard: post-resolution ground-truth columns (LEAK_COLS) are
        excluded by EXACT name regardless of the substring patterns — they
        are only known after the market resolves and would leak the label
        (audit 2026-05-17). A defensive tripwire re-checks the final set.
        """
        if self.feature_cols:
            return [c for c in self.feature_cols
                    if c in df.columns and c not in LEAK_COLS]

        exclude = {c for c in LEAK_COLS if c in df.columns}
        leak_present = sorted(exclude)
        for col in df.columns:
            for pat in self.exclude_patterns:
                if pat in col:
                    exclude.add(col)

        # Also exclude non-numeric
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        features = [c for c in numeric_cols if c not in exclude and c != self.target_col]
        leaked = [c for c in features if c in LEAK_COLS]
        if leaked:  # must never happen — refactor tripwire
            raise RuntimeError(
                f"Label-leak columns reached feature set for "
                f"{self.model_name}: {leaked}")
        if leak_present:
            logger.info(
                f"{self.model_name}: dropped post-resolution leak columns "
                f"{leak_present}")
        logger.info(f"Auto-selected {len(features)} features for {self.model_name}")
        return features

    def fit_imputation(self, df: pd.DataFrame) -> None:
        """Compute median imputation values from training data.
        
        Must be called once before training/testing to avoid leakage.
        """
        features = self._select_features(df)
        X = df[features].copy()
        self.imputation_values = {}
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                self.imputation_values[col] = float(median_val)

    def transform_imputation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply stored imputation values to a DataFrame."""
        df = df.copy()
        for col in df.columns:
            if col in self.imputation_values and df[col].isna().any():
                df[col] = df[col].fillna(self.imputation_values[col])
        return df

    def prepare_data(self, df: pd.DataFrame, fit: bool = False) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Return feature matrix X, target y, and feature names.
        
        Args:
            df: Input DataFrame
            fit: If True, fit label encoder (for multiclass) on this data.
                 Imputation values must already be set via fit_imputation().
        """
        df = df.copy()
        # Filter rows with valid target
        df = df[df[self.target_col].notna()].copy()
        if df.empty:
            raise ValueError(f"No rows with non-null target '{self.target_col}'")

        features = self._select_features(df)
        X = df[features].copy()
        y = df[self.target_col].copy()

        # Encode multiclass labels if needed
        if fit and self.model_type == "multiclass":
            self.label_encoder = LabelEncoder()
            y = pd.Series(self.label_encoder.fit_transform(y), index=y.index)
            logger.info(f"{self.model_name}: encoded {len(self.label_encoder.classes_)} classes")
        elif self.model_type == "multiclass" and self.label_encoder is not None:
            y = pd.Series(self.label_encoder.transform(y), index=y.index)

        # Apply imputation using pre-computed values
        X = self.transform_imputation(X)

        return X, y, features

    def time_split(
        self,
        df: pd.DataFrame,
        split_ratio: float = 0.7,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data chronologically by timestamp."""
        df = df.sort_values("timestamp").reset_index(drop=True)
        split_ts = df["timestamp"].quantile(split_ratio)
        train_df = df[df["timestamp"] <= split_ts]
        test_df = df[df["timestamp"] > split_ts]
        logger.info(
            f"Time split: train={len(train_df):,} ({train_df['timestamp'].min()} -> {train_df['timestamp'].max()}), "
            f"test={len(test_df):,} ({test_df['timestamp'].min()} -> {test_df['timestamp'].max()})"
        )
        return train_df, test_df

    def walk_forward_splits(
        self,
        df: pd.DataFrame,
        train_days: float = 60,
        test_days: float = 7,
        step_days: float = 7,
        min_train_rows: int = 1000,
        adaptive_window: bool = True,
        min_train_days: float = 7,
        max_train_days: float = 60,
        max_folds: Optional[int] = None,
    ) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Generate walk-forward cross-validation splits (lazy generator).
        
        Yields one (train_df, test_df) tuple at a time to avoid OOM.
        
        If adaptive_window=True, train_days is computed as:
            min(max_train_days, max(min_train_days, data_span - test_days - 1))
        This ensures WF CV activates as soon as data span exceeds test_days + min_train_days.
        
        Args:
            max_folds: Hard cap on number of folds to yield (None = unlimited).
                       Recommended: 12 for long time spans.
        """
        df = df.sort_values("timestamp").reset_index(drop=True)
        min_ts = df["timestamp"].min()
        max_ts = df["timestamp"].max()
        total_span = (max_ts - min_ts).total_seconds() / 86400.0

        if adaptive_window:
            train_days = min(max_train_days, max(min_train_days, total_span - test_days - 1))
            logger.info(f"Adaptive window: data_span={total_span:.1f}d, train_days={train_days:.1f}d, test_days={test_days:.1f}d")

        min_span_needed = train_days + test_days
        if total_span < min_span_needed:
            logger.warning(
                f"Data span ({total_span:.1f} days) < required ({min_span_needed:.1f} days = train {train_days:.1f} + test {test_days:.1f}). "
                f"Falling back to single time split."
            )
            train_df, test_df = self.time_split(df, split_ratio=0.7)
            yield (train_df, test_df)
            return

        current_start = min_ts
        fold = 0
        emitted = 0
        test_periods: List[Tuple[pd.Timestamp, pd.Timestamp]] = []

        while True:
            if max_folds is not None and emitted >= max_folds:
                logger.info(f"Max folds ({max_folds}) reached, stopping CV generation")
                break

            train_end = current_start + pd.Timedelta(days=train_days)
            test_end = train_end + pd.Timedelta(days=test_days)

            if test_end > max_ts:
                break

            train_mask = (df["timestamp"] >= current_start) & (df["timestamp"] < train_end)
            # Purge: exclude any data that was in previous test sets
            for test_start, test_end_prev in test_periods:
                train_mask = train_mask & ~((df["timestamp"] >= test_start) & (df["timestamp"] < test_end_prev))

            test_mask = (df["timestamp"] >= train_end) & (df["timestamp"] < test_end)

            train_fold = df[train_mask].copy()
            test_fold = df[test_mask].copy()

            if len(train_fold) < min_train_rows or len(test_fold) < 10:
                logger.warning(f"Fold {fold}: insufficient data (train={len(train_fold)}, test={len(test_fold)}), skipping")
                current_start += pd.Timedelta(days=step_days)
                fold += 1
                continue

            logger.info(
                f"Walk-forward fold {fold}: train={len(train_fold):,} ({train_fold['timestamp'].min()} -> {train_fold['timestamp'].max()}), "
                f"test={len(test_fold):,} ({test_fold['timestamp'].min()} -> {test_fold['timestamp'].max()})"
            )
            yield (train_fold, test_fold)
            emitted += 1
            test_periods.append((train_end, test_end))

            current_start += pd.Timedelta(days=step_days)
            fold += 1

        if emitted == 0:
            logger.warning("No valid walk-forward folds generated, falling back to time split")
            train_df, test_df = self.time_split(df, split_ratio=0.7)
            yield (train_df, test_df)
            return

        logger.info(f"Walk-forward active: {emitted} fold(s)")

    def train_cv(
        self,
        df: pd.DataFrame,
        cv_strategy: str = "walk_forward",
        **cv_kwargs,
    ) -> Dict:
        """Train with cross-validation and return averaged metrics.
        
        Returns dict with per-fold metrics and aggregate means.
        Consumes walk-forward splits lazily to avoid OOM.
        """
        if cv_strategy == "walk_forward":
            splits = self.walk_forward_splits(df, **cv_kwargs)
            # Peek at first element to determine WF vs fallback without materialising all folds
            first = next(splits, None)
            if first is None:
                # Should not happen — generator always yields at least one split
                split_ratio = cv_kwargs.get("split_ratio", 0.7)
                splits = [self.time_split(df, split_ratio=split_ratio)]
            else:
                splits = itertools.chain([first], splits)
        elif cv_strategy == "time_split":
            split_ratio = cv_kwargs.get("split_ratio", 0.7)
            splits = [self.time_split(df, split_ratio=split_ratio)]
        else:
            raise ValueError(f"Unknown cv_strategy: {cv_strategy}")

        all_metrics = []
        best_test_metric = -float("inf")
        best_model = None
        best_features = None
        cv_folds = 0

        for fold_idx, (train_df, test_df) in enumerate(splits):
            cv_folds += 1
            logger.info(f"=== CV Fold {fold_idx + 1} ===")
            # Per-fold imputation: only from this fold's training data
            # (prevents look-ahead: fold 1 must not see fold N's statistics)
            self.fit_imputation(train_df)
            metrics = self.train(train_df, test_df)
            all_metrics.append(metrics)

            # Track best model by test metric
            test_metric = self._pick_test_metric(metrics)
            if test_metric > best_test_metric:
                best_test_metric = test_metric
                # Clone model for best selection (LightGBM Booster can't be deepcopied easily,
                # so we retrain the final model on all data after CV)
                best_model = self.model
                best_features = self._select_features(train_df)

        if cv_folds > 1:
            logger.info(f"Walk-forward active: {cv_folds} fold(s)")
        else:
            logger.info("Fallback to time-split")

        # Aggregate metrics
        aggregate = self._aggregate_cv_metrics(all_metrics)
        aggregate["cv_folds"] = cv_folds
        aggregate["cv_strategy"] = cv_strategy

        # If multiple folds, retrain final model on all data with a validation holdout.
        # NOTE: use cv_folds (the actual number of folds consumed), NOT
        # len(splits) — `splits` is a lazy itertools.chain with no __len__,
        # so len() would raise on EVERY walk-forward run (any data span).
        if cv_folds > 1:
            logger.info("Retraining final model on full dataset with validation holdout")
            # Reserve last 10% by time as validation for early stopping
            df = df.sort_values("timestamp").reset_index(drop=True)
            val_ts = df["timestamp"].quantile(0.9)
            train_full = df[df["timestamp"] <= val_ts]
            val_full = df[df["timestamp"] > val_ts]
            # Recompute imputation on train_full only (exclude val holdout)
            self.fit_imputation(train_full)
            full_metrics = self.train(train_full, val_full)
            aggregate["final_train_metrics"] = full_metrics

        return aggregate

    def _pick_test_metric(self, metrics: Dict) -> float:
        """Pick a single test metric for model selection."""
        if self.model_type == "regression":
            return -metrics.get("test_rmse", float("inf"))  # Lower is better
        elif self.model_type == "binary":
            return metrics.get("test_auc", 0.0)  # Higher is better
        elif self.model_type == "multiclass":
            return metrics.get("test_accuracy", 0.0)  # Higher is better
        return 0.0

    def _aggregate_cv_metrics(self, all_metrics: List[Dict]) -> Dict:
        """Average metrics across CV folds."""
        if not all_metrics:
            return {}

        result = {}
        # Collect all numeric keys
        numeric_keys = set()
        for m in all_metrics:
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    numeric_keys.add(k)

        for key in sorted(numeric_keys):
            values = [m[key] for m in all_metrics if key in m and m[key] is not None and not (isinstance(m[key], float) and np.isnan(m[key]))]
            if values:
                result[f"cv_mean_{key}"] = float(np.mean(values))
                result[f"cv_std_{key}"] = float(np.std(values))
                result[f"cv_min_{key}"] = float(np.min(values))
                result[f"cv_max_{key}"] = float(np.max(values))

        return result

    def train(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """Train the model and return metrics."""
        # Backward compat: fit imputation if not already done
        if not self.imputation_values:
            self.fit_imputation(train_df)

        X_train, y_train, features = self.prepare_data(train_df, fit=True)

        if test_df is not None and not test_df.empty:
            X_test, y_test, _ = self.prepare_data(test_df, fit=False)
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
            # Pass the full class set explicitly: a CV fold's y_true may
            # contain fewer distinct classes than the model's num_class
            # (= preds.shape[1]); without labels=, sklearn log_loss raises
            # "y_true and y_prob contain different number of classes".
            return {
                f"{prefix}accuracy": float(accuracy_score(y, preds_class)),
                f"{prefix}logloss": float(
                    log_loss(y, preds, labels=np.arange(preds.shape[1]))),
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

        # Label encoder (for multiclass)
        if self.label_encoder is not None:
            le_path = out / f"{self.model_name}_label_encoder.pkl"
            with open(le_path, "wb") as f:
                pickle.dump(self.label_encoder, f)

        # Feature importance
        if self.feature_importance is not None:
            fi_path = out / f"{self.model_name}_feature_importance.csv"
            self.feature_importance.to_csv(fi_path, index=False)

        # Imputation values for inference consistency
        if self.imputation_values:
            imp_path = out / f"{self.model_name}_imputation.json"
            with open(imp_path, "w") as f:
                json.dump(self.imputation_values, f, indent=2)

        logger.info(f"Saved model to {out}")

    def load(self, output_dir: str) -> None:
        """Load model from disk."""
        model_path = Path(output_dir) / f"{self.model_name}.pkl"
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        
        # Load label encoder if exists
        le_path = Path(output_dir) / f"{self.model_name}_label_encoder.pkl"
        if le_path.exists():
            with open(le_path, "rb") as f:
                self.label_encoder = pickle.load(f)

        # Load imputation values if exists
        imp_path = Path(output_dir) / f"{self.model_name}_imputation.json"
        if imp_path.exists():
            with open(imp_path, "r") as f:
                self.imputation_values = json.load(f)
        
        logger.info(f"Loaded model from {model_path}")
