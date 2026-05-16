"""Inference & Fusion Engine: generate trading decisions from model predictions."""

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Stage 1A inference: predict temp -> convert to bin probabilities -> decisions."""

    def __init__(
        self,
        model_path: str,
        sigma_proxy: str = "fc_disagreement_plus_half",
        min_net_edge: float = 0.12,
        max_spread_pct: float = 0.15,
        min_depth: float = 100,
        gas_cost_pct: float = 0.01,
        time_boxed_hours: float = 2.0,
    ):
        self.model_path = Path(model_path)
        self.sigma_proxy = sigma_proxy
        self.min_net_edge = min_net_edge
        self.max_spread_pct = max_spread_pct
        self.min_depth = min_depth
        self.gas_cost_pct = gas_cost_pct
        self.time_boxed_hours = time_boxed_hours
        self.model = None
        self.feature_cols = None

    def load_model(self):
        """Load trained LightGBM model."""
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        logger.info(f"Loaded model from {self.model_path}")

    def _get_sigma(self, df: pd.DataFrame) -> pd.Series:
        """Compute uncertainty proxy for Gaussian CDF."""
        if self.sigma_proxy == "fc_disagreement_plus_half":
            return df.get("fc_disagreement", 0.5).fillna(0.5) + 0.5
        elif self.sigma_proxy == "constant":
            return pd.Series(1.0, index=df.index)
        else:
            return pd.Series(1.0, index=df.index)

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and clean feature matrix using training-time imputation values."""
        # Load feature names from model if available
        if self.feature_cols is None:
            # Try to infer from model
            try:
                self.feature_cols = self.model.feature_name()
            except Exception:
                # Fallback: use all numeric columns excluding identifiers/labels
                exclude = [
                    "timestamp", "city", "market_type", "target_date",
                    "label_", "resolved_actual_temp_c", "winning_bin",
                    "best_bid", "best_ask", "bid_depth", "ask_depth",
                    "bids_json", "asks_json", "token_id", "condition_id",
                    "obs_source", "fc_snapshot_id",
                ]
                numeric = df.select_dtypes(include=[np.number]).columns
                self.feature_cols = [c for c in numeric if not any(p in c for p in exclude)]

        X = df[self.feature_cols].copy()

        # Load training-time imputation values to avoid train/serve skew
        imp_path = str(self.model_path).replace(".pkl", "_imputation.json")
        if os.path.exists(imp_path):
            with open(imp_path) as f:
                imputation_values = json.load(f)
            for col, val in imputation_values.items():
                if col in X.columns and X[col].isna().any():
                    X[col] = X[col].fillna(val)
        else:
            logger.warning("No imputation file found, using batch median (train/serve skew risk)")
            for col in X.columns:
                if X[col].isna().any():
                    X[col] = X[col].fillna(X[col].median())
        return X

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run inference and attach predictions."""
        if self.model is None:
            self.load_model()

        X = self._prepare_features(df)
        df = df.copy()
        df["pred_temp_c"] = self.model.predict(X, num_iteration=self.model.best_iteration)

        # Uncertainty
        df["pred_sigma"] = self._get_sigma(df)

        return df

    def generate_decisions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate per-bin trading decisions.
        
        Phase 1 scope: HIGH markets only. Non-HIGH markets are filtered out
        because the Gaussian CDF direction assumes P(Temp >= bin).
        """
        df = self.predict(df)

        # Phase 1: HIGH markets only
        if "market_type" in df.columns:
            non_high = df["market_type"] != "HIGH"
            n_non_high = non_high.sum()
            if n_non_high > 0:
                logger.warning(
                    f"Filtering out {n_non_high:,} non-HIGH market rows "
                    "(Phase 1 only supports HIGH markets)"
                )
                df = df[~non_high].copy()
            if df.empty:
                logger.warning("No HIGH markets in decisions")
                return df

        # Compute per-bin model probability using Gaussian CDF
        # For HIGH markets: P(Tmax >= bin) = 1 - Phi((bin - pred) / sigma)
        # But we simplify: model_prob = probability that temperature reaches this bin
        df["z_score"] = (df["pred_temp_c"] - df["bin"]) / df["pred_sigma"].clip(lower=0.1)
        # For HIGH market with z = (pred - bin) / sigma:
        # P(Temp >= bin) = Phi(z) because z = -(bin - pred) / sigma
        # and P(Temp >= bin) = 1 - Phi(-z) = Phi(z)
        df["model_prob"] = norm.cdf(df["z_score"])

        # Market probability = mid_price (or best_bid_yes)
        df["market_prob"] = df["mid_price"]

        # Edge calculation
        df["gross_edge"] = df["model_prob"] - df["market_prob"]
        df["net_edge"] = df["gross_edge"] - df["spread_pct"] - self.gas_cost_pct

        # Apply filters
        depth_ok = (
            df.get("bid_depth", 0).fillna(0) >= self.min_depth
        ) & (
            df.get("ask_depth", 0).fillna(0) >= self.min_depth
        )
        spread_ok = df["spread_pct"] <= self.max_spread_pct
        edge_ok = df["net_edge"] >= self.min_net_edge

        df["signal"] = "HOLD"
        df.loc[depth_ok & spread_ok & edge_ok, "signal"] = "BUY_YES"

        # Strategy: always time-boxed in Phase 1
        df["strategy"] = "TIME_BOXED"
        df.loc[df["signal"] == "HOLD", "strategy"] = "NONE"
        df["hold_hours"] = np.where(df["signal"] == "BUY_YES", self.time_boxed_hours, 0)

        # Decision metadata
        df["entry_price"] = np.where(df["signal"] == "BUY_YES", df["best_ask"], np.nan)
        df["exit_price"] = np.where(df["signal"] == "BUY_YES", df["best_bid"], np.nan)

        n_signals = (df["signal"] == "BUY_YES").sum()
        logger.info(f"Generated {n_signals:,} BUY_YES signals out of {len(df):,} rows")

        return df

    def save(self, df: pd.DataFrame, output_path: str) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False, engine="pyarrow")
        logger.info(f"Saved decisions to {out}")
