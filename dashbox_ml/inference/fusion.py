"""Decision fusion engine: combine multi-model predictions into trading decisions."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)


class FusionEngine:
    """Fuse predictions from multiple models into a unified decision score.
    
    Strategy:
    1. M1 (temp regression) provides base edge: model_prob - market_prob
    2. M4 (prob_positive) scales edge by likelihood of positive return
    3. M6 (is_winning) boosts edge for bins likely to win
    4. M8 (return_sign) filters to positive-sign predictions
    5. M7 (is_impossible) blocks trades on impossible bins
    6. M5 (regime) optionally blocks low-movement regimes
    7. M2 (winning_bin) provides auxiliary confirmation
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.fusion = self.config.get("fusion", {})
        self.risk = self.config.get("risk", {})

    def fuse(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fusion rules to produce unified decision scores."""
        df = df.copy()
        total_rows = len(df)
        breakdown = {"total_rows": total_rows}

        # --- Base M1 temperature signal ---
        if "pred_m1_temp_regression" in df.columns:
            df = self._apply_m1_signal(df)
        else:
            logger.warning("M1 prediction not found, using market mid as fallback")
            df["m1_model_prob"] = df.get("mid_price", 0.5)
            df["m1_edge"] = 0.0

        # --- Fusion score: combine multiple models ---
        df["fusion_score"] = df["m1_edge"].copy()
        n_after_m1 = (df["fusion_score"] > 0).sum()
        breakdown["after_m1_positive_edge"] = int(n_after_m1)

        # M4: scale by prob of positive return
        if "pred_m4_prob_positive_prob" in df.columns:
            m4_weight = self.fusion.get("m4_weight", 1.0)
            m4_min = self.fusion.get("m4_min_prob", 0.5)
            m4_prob = df["pred_m4_prob_positive_prob"]
            m4_passed = m4_prob >= m4_min
            df["fusion_score"] *= np.where(m4_passed, m4_prob * m4_weight, 0.0)
            breakdown["blocked_by_m4"] = int((~m4_passed).sum())
            logger.info(f"M4 applied: min_prob={m4_min}, weight={m4_weight}")

        # M6: boost if this bin is likely to win
        if "pred_m6_is_winning_prob" in df.columns:
            m6_weight = self.fusion.get("m6_weight", 1.0)
            m6_prob = df["pred_m6_is_winning_prob"]
            df["fusion_score"] *= (1 + m6_prob * m6_weight)
            logger.info(f"M6 applied: weight={m6_weight}")

        # M8: filter to positive return sign
        if "pred_m8_return_sign_class" in df.columns:
            m8_weight = self.fusion.get("m8_weight", 1.0)
            # Class encoding: -1=negative, 0=neutral, 1=positive
            # Only treat explicit +1 as "positive return predicted"
            m8_positive = (df["pred_m8_return_sign_class"] == 1).astype(float)
            m8_passed = m8_positive > 0
            df["fusion_score"] *= np.where(m8_passed, m8_weight, 0.0)
            breakdown["blocked_by_m8"] = int((~m8_passed).sum())
            logger.info(f"M8 applied: weight={m8_weight}")

        # M2: auxiliary confirmation (predicted winning bin == this bin)
        if "pred_m2_winning_bin_class" in df.columns:
            m2_weight = self.fusion.get("m2_weight", 0.5)
            m2_match = (df["pred_m2_winning_bin_class"] == df["bin"]).astype(float)
            df["fusion_score"] *= (1 + m2_match * m2_weight)
            logger.info(f"M2 applied: weight={m2_weight}")

        # --- Risk filters: block trades ---
        df, risk_breakdown = self._apply_risk_filters(df)
        breakdown.update(risk_breakdown)

        # --- Final decision ---
        min_edge = self.fusion.get("min_fusion_edge", 0.05)
        df["signal"] = np.where(df["fusion_score"] >= min_edge, "BUY_YES", "NO_TRADE")

        n_signals = (df["signal"] == "BUY_YES").sum()
        breakdown["final_buy_yes"] = int(n_signals)
        breakdown["final_no_trade"] = int(total_rows - n_signals)
        breakdown["threshold"] = min_edge

        self._log_breakdown(breakdown)
        self._last_breakdown = breakdown

        return df

    def _log_breakdown(self, breakdown: Dict) -> None:
        """Log and optionally save signal breakdown."""
        lines = [
            "Signal Breakdown:",
            f"  Total rows evaluated: {breakdown['total_rows']:,}",
            f"  After M1 positive edge: {breakdown.get('after_m1_positive_edge', 'N/A'):,}",
            f"  Blocked by M4 (< threshold): {breakdown.get('blocked_by_m4', 0):,}",
            f"  Blocked by M8 (not positive): {breakdown.get('blocked_by_m8', 0):,}",
            f"  Blocked by M7 (impossible): {breakdown.get('blocked_by_m7', 0):,}",
            f"  Blocked by spread/depth: {breakdown.get('blocked_by_spread_depth', 0):,}",
            f"  Final BUY_YES: {breakdown['final_buy_yes']:,}",
            f"  Final NO_TRADE: {breakdown['final_no_trade']:,}",
        ]
        for line in lines:
            logger.info(line)

    def _apply_m1_signal(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute M1-based model probability and edge."""
        sigma_proxy = self.config.get("inference", {}).get("sigma_proxy", "fc_disagreement_plus_half")
        df["pred_sigma"] = self._get_sigma(df, sigma_proxy)
        df["z_score"] = (df["pred_m1_temp_regression"] - df["bin"]) / df["pred_sigma"].clip(lower=0.1)
        df["m1_model_prob"] = norm.cdf(df["z_score"])
        df["market_prob"] = df["mid_price"]
        df["m1_edge"] = df["m1_model_prob"] - df["market_prob"]
        return df

    @staticmethod
    def _get_sigma(df: pd.DataFrame, sigma_proxy: str) -> pd.Series:
        """Compute uncertainty proxy for Gaussian CDF."""
        if sigma_proxy == "fc_disagreement_plus_half":
            return df.get("fc_disagreement", 0.5).fillna(0.5) + 0.5
        elif sigma_proxy == "constant":
            return pd.Series(1.0, index=df.index)
        else:
            return pd.Series(1.0, index=df.index)

    def _apply_risk_filters(self, df: pd.DataFrame) -> tuple:
        """Apply risk management filters. Returns (df, breakdown_dict)."""
        breakdown = {}

        # M7: block impossible bins
        if "pred_m7_is_impossible_prob" in df.columns:
            m7_threshold = self.risk.get("impossible_threshold", 0.5)
            blocked = df["pred_m7_is_impossible_prob"] > m7_threshold
            df.loc[blocked, "fusion_score"] = -999.0
            breakdown["blocked_by_m7"] = int(blocked.sum())
            if blocked.sum() > 0:
                logger.info(f"Risk: blocked {blocked.sum():,} rows (M7 impossible > {m7_threshold})")

        # M5: block no_reprice regime (low expected movement)
        if "pred_m5_regime_class" in df.columns:
            block_regimes = self.risk.get("block_regimes", [])
            if "pred_m5_regime_confidence" in df.columns:
                high_conf = df["pred_m5_regime_confidence"] > 0.8
                low_m4 = df.get("pred_m4_prob_positive_prob", 0.5) < 0.5
                blocked = high_conf & low_m4
                df.loc[blocked, "fusion_score"] *= 0.5
                logger.info(f"Risk: reduced score for {blocked.sum():,} low-movement regime rows")

        # Standard filters
        max_spread = self.risk.get("max_spread_pct", 0.15)
        min_depth = self.risk.get("min_depth", 100)

        df["spread_pct"] = (df["best_ask"] - df["best_bid"]) / ((df["best_bid"] + df["best_ask"]) / 2.0)
        total_depth = df.get("bid_depth", 0).fillna(0) + df.get("ask_depth", 0).fillna(0)

        bad_spread = df["spread_pct"] > max_spread
        bad_depth = total_depth < min_depth
        df.loc[bad_spread | bad_depth, "fusion_score"] = -999.0

        breakdown["blocked_by_spread_depth"] = int((bad_spread | bad_depth).sum())
        if (bad_spread | bad_depth).sum() > 0:
            logger.info(f"Risk: filtered {(bad_spread | bad_depth).sum():,} rows (spread>{max_spread} or depth<{min_depth})")

        return df, breakdown

    def generate_decisions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate final decision DataFrame with required columns."""
        df = self.fuse(df)
        decisions = df[df["signal"] == "BUY_YES"].copy()

        # Select output columns
        out_cols = [
            "timestamp", "city", "bin", "market_prob", "m1_model_prob",
            "m1_edge", "fusion_score", "signal",
        ]
        # Add prediction columns for audit
        pred_cols = [c for c in df.columns if c.startswith("pred_")]
        out_cols.extend(pred_cols)

        # Ensure all exist
        for c in out_cols:
            if c not in decisions.columns:
                decisions[c] = np.nan

        return decisions[out_cols]

    def get_last_breakdown(self) -> Dict:
        """Return the signal breakdown from the last fuse() call."""
        return getattr(self, "_last_breakdown", {})
