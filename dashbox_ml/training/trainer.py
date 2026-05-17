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

# Contract-price / market-microstructure-derived columns. Feeding these
# into a model whose output forms `model_prob` makes the edge circular:
# `gross_edge = model_prob - market_prob` is only meaningful if model_prob
# is computed WITHOUT the market's own price (EEE doc lines 785-797;
# fusion methodology finding 2026-05-17, docs/DEVELOPER_DEBT.md D4/D5).
# Excluded by EXACT name when a Trainer is constructed price_exogenous=True
# (outcome / model_prob models: m1,m2,m6,m7). Return / microstructure /
# behavioural models (m3,m4,m5,m8) legitimately MAY use price.
PRICE_FEATURE_COLS = {
    "mid_price", "spread", "spread_pct", "depth_imbalance", "book_imbalance",
    "bid_ask_ratio", "price_velocity_1h", "price_volatility_1h",
    "price_mean_1h", "price_acceleration", "market_implied_vol",
    "volume_proxy", "price_vs_fc", "price_vs_obs", "obs_vel_x_price_vel",
    "fc_disagreement_x_spread",
    "best_bid", "best_ask", "bid_depth", "ask_depth",
}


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
        group_cols: Optional[List[str]] = None,
        price_exogenous: bool = False,
        market_corr_warn: float = 0.90,
    ):
        self.model_name = model_name
        self.target_col = target_col
        self.model_type = model_type
        self.params = params or {}
        self.feature_cols = feature_cols
        # Columns that define a resolution GROUP (market). When set, every
        # split (time-split, walk-forward, final holdout) is made
        # group-DISJOINT: a market is wholly in train OR test, never both.
        # Required because labels like is_winning/is_impossible/winning_bin/
        # actual_temp are CONSTANT within (city,target_date) → a bare
        # timestamp split leaks the answer (audit 2026-05-17 §7).
        self.group_cols = list(group_cols) if group_cols else None
        # Outcome / model_prob models must NOT see the contract's own price
        # (circular edge). See PRICE_FEATURE_COLS.
        self.price_exogenous = bool(price_exogenous)
        # #3 guard threshold: |corr(test pred, market mid_price)| at/above
        # this ⇒ the model just tracks the price (no independent edge).
        self.market_corr_warn = float(market_corr_warn)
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
        banned = set(LEAK_COLS)
        if self.price_exogenous:
            banned |= PRICE_FEATURE_COLS

        if self.feature_cols:
            return [c for c in self.feature_cols
                    if c in df.columns and c not in banned]

        exclude = {c for c in banned if c in df.columns}
        leak_present = sorted(c for c in exclude if c in LEAK_COLS)
        price_dropped = sorted(c for c in exclude if c in PRICE_FEATURE_COLS)
        for col in df.columns:
            for pat in self.exclude_patterns:
                if pat in col:
                    exclude.add(col)

        # Also exclude non-numeric
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        features = [c for c in numeric_cols if c not in exclude and c != self.target_col]
        bad = [c for c in features if c in banned]
        if bad:  # must never happen — refactor tripwire
            raise RuntimeError(
                f"Banned (leak/price) columns reached feature set for "
                f"{self.model_name}: {bad}")
        if price_dropped:
            logger.info(
                f"{self.model_name}: price-exogenous — dropped "
                f"{len(price_dropped)} price feature(s) {price_dropped}")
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

        # Encode multiclass labels. The encoder is fit ONCE on the full
        # label space in train_cv (see there) so every group-disjoint fold
        # — train AND test — transforms consistently and a test-only class
        # can never raise "previously unseen labels". Fitting on the set of
        # possible classes is schema/cardinality, not per-row outcome →
        # not leakage. The legacy branch (no global fit) still works.
        if self.model_type == "multiclass":
            if self.label_encoder is None:
                self.label_encoder = LabelEncoder().fit(y)
                logger.info(f"{self.model_name}: encoded "
                            f"{len(self.label_encoder.classes_)} classes")
            y = pd.Series(self.label_encoder.transform(y), index=y.index)

        # Apply imputation using pre-computed values
        X = self.transform_imputation(X)

        return X, y, features

    def _group_key(self, df: pd.DataFrame) -> Optional[pd.Series]:
        """String group id per row, or None if grouping is off / impossible.

        Missing group columns are a LEAK RISK for market-constant labels, so
        the fallback to a plain timestamp split is logged loudly (not silent).
        """
        if not self.group_cols:
            return None
        miss = [c for c in self.group_cols if c not in df.columns]
        if miss:
            logger.warning(
                f"{self.model_name}: group_cols missing {miss} — using a "
                f"TIMESTAMP split (LEAK RISK if the label is market-constant).")
            return None
        return df[self.group_cols].astype(str).agg("|".join, axis=1)

    def _group_order(self, df: pd.DataFrame, gk: pd.Series) -> pd.DataFrame:
        """One row per group, ordered by RESOLUTION (target_date) then
        earliest timestamp. Predict later-resolving markets from
        earlier-resolving ones — temporally valid AND group-disjoint."""
        tmp = pd.DataFrame({"g": gk.values, "ts": df["timestamp"].values})
        if "target_date" in df.columns:
            tmp["rk"] = df["target_date"].astype(str).values
        else:
            tmp["rk"] = tmp["ts"].astype(str)
        agg = tmp.groupby("g").agg(rk=("rk", "min"), ts=("ts", "min"),
                                   n=("g", "size")).reset_index()
        return agg.sort_values(["rk", "ts", "g"]).reset_index(drop=True)

    def time_split(
        self,
        df: pd.DataFrame,
        split_ratio: float = 0.7,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split into train/test.

        If group_cols is set: GROUP-DISJOINT split — whole markets
        (city|target_date) go to exactly one side, ordered by resolution so
        train resolves before test (no future leakage, no shared market).
        Otherwise: legacy chronological timestamp split.
        """
        df = df.sort_values("timestamp").reset_index(drop=True)
        gk = self._group_key(df)
        if gk is None:
            split_ts = df["timestamp"].quantile(split_ratio)
            train_df = df[df["timestamp"] <= split_ts].copy()
            test_df = df[df["timestamp"] > split_ts].copy()
        else:
            order = self._group_order(df, gk)
            if len(order) < 2:
                raise ValueError(
                    f"{self.model_name}: only {len(order)} market group(s) — "
                    f"cannot make a leak-free split; need more calendar data.")
            cum = order["n"].cumsum()
            total = int(order["n"].sum())
            k = int((cum <= split_ratio * total).sum())
            k = min(max(k, 1), len(order) - 1)
            train_groups = set(order["g"].iloc[:k])
            is_tr = gk.isin(train_groups)
            train_df = df[is_tr].copy()
            test_df = df[~is_tr].copy()
            if train_df.empty or test_df.empty:
                raise ValueError(
                    f"{self.model_name}: group split produced an empty side "
                    f"({len(train_df)}/{len(test_df)}); need more calendar data.")
            logger.info(
                f"Group split: {k}/{len(order)} markets train / rest test "
                f"(disjoint by {self.group_cols}, ordered by resolution)")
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
        gk = self._group_key(df)            # group-disjoint purge (if on)
        prev_test_groups: set = set()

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

            # Group-disjoint purge: a market that has ANY row in this fold's
            # test (or any previous test) is removed ENTIRELY from train, so
            # a market-constant label can never be seen on both sides.
            if gk is not None:
                tg = set(gk[test_mask])
                train_mask = (train_mask
                              & ~gk.isin(tg)
                              & ~gk.isin(prev_test_groups))
                prev_test_groups |= tg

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
        # Fix the multiclass label space ONCE over all rows before any
        # split, so every group-disjoint fold (train AND test) encodes
        # consistently and a test-only class cannot raise "previously
        # unseen labels". This is the set of possible classes (schema),
        # not per-row outcomes → not leakage.
        if self.model_type == "multiclass" and self.label_encoder is None:
            yall = df[self.target_col].dropna()
            self.label_encoder = LabelEncoder().fit(yall)
            logger.info(
                f"{self.model_name}: label space fixed to "
                f"{len(self.label_encoder.classes_)} classes across all folds")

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
            # ~10% held out for early stopping — via the SAME group-aware
            # time_split so the SAVED model's early-stopping validation is
            # also leak-free (a market-constant label must not leak here).
            train_full, val_full = self.time_split(df, split_ratio=0.9)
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
                params["num_class"] = (
                    len(self.label_encoder.classes_)
                    if self.label_encoder is not None
                    else y_train.nunique())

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

            # #3 Circularity guard: does the binary model's test prediction
            # just track the market price? If so it has no independent edge
            # (EEE doc 785-797; DEVELOPER_DEBT.md D5). Price is read from the
            # raw test_df (still present even when firewalled from features).
            if (self.model_type == "binary" and test_df is not None
                    and "mid_price" in test_df.columns):
                p = self.model.predict(
                    X_test, num_iteration=self.model.best_iteration)
                mp = pd.to_numeric(
                    test_df.loc[X_test.index, "mid_price"], errors="coerce")
                corr = float(pd.Series(np.asarray(p, dtype=float),
                                       index=X_test.index).corr(mp))
                if not np.isnan(corr):
                    metrics["test_model_vs_market_corr"] = corr
                    if abs(corr) >= self.market_corr_warn:
                        logger.warning(
                            f"{self.model_name}: |corr(test pred, market "
                            f"mid_price)| = {corr:.3f} >= "
                            f"{self.market_corr_warn} — model largely TRACKS "
                            f"THE PRICE, little independent edge "
                            f"(DEVELOPER_DEBT.md D5)")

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
