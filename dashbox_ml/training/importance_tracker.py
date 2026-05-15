"""Feature importance tracker: save, load, and compare across training runs."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ImportanceTracker:
    """Track feature importance week-over-week to detect drift."""

    ALERT_THRESHOLD_DROP_PCT = 0.50  # Top-5 feature drops >50% → alert

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)

    def save(self, feature_importance: pd.DataFrame, model_name: str) -> Path:
        """Save feature importance CSV to model directory."""
        out_path = self.model_dir / f"{model_name}_feature_importance.csv"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        feature_importance.to_csv(out_path, index=False)
        logger.info(f"Saved feature importance to {out_path}")
        return out_path

    def load(self, model_name: str) -> Optional[pd.DataFrame]:
        """Load feature importance CSV for a model."""
        path = self.model_dir / f"{model_name}_feature_importance.csv"
        if not path.exists():
            return None
        return pd.read_csv(path)

    def compare(
        self,
        current: pd.DataFrame,
        previous: pd.DataFrame,
        top_n: int = 5,
    ) -> Dict:
        """Compare current vs previous feature importance.

        Returns dict with drift analysis and alerts.
        """
        # Normalize to sum=1 for fair comparison
        curr = current.copy()
        prev = previous.copy()
        curr["importance_norm"] = curr["importance"] / curr["importance"].sum()
        prev["importance_norm"] = prev["importance"] / prev["importance"].sum()

        merged = curr[["feature", "importance_norm"]].merge(
            prev[["feature", "importance_norm"]],
            on="feature",
            how="outer",
            suffixes=("_current", "_previous"),
        ).fillna(0)

        merged["change"] = merged["importance_norm_current"] - merged["importance_norm_previous"]
        merged["change_pct"] = (
            merged["change"] / merged["importance_norm_previous"].replace(0, pd.NA)
        )

        # Top-N current features
        top_current = curr.nlargest(top_n, "importance_norm")["feature"].tolist()
        top_previous = prev.nlargest(top_n, "importance_norm")["feature"].tolist()

        alerts = []
        for feat in top_previous:
            prev_val = merged.loc[merged["feature"] == feat, "importance_norm_previous"].values[0]
            curr_val = merged.loc[merged["feature"] == feat, "importance_norm_current"].values[0]
            if prev_val > 0 and curr_val / prev_val < (1 - self.ALERT_THRESHOLD_DROP_PCT):
                alerts.append({
                    "feature": feat,
                    "previous": round(float(prev_val), 6),
                    "current": round(float(curr_val), 6),
                    "drop_pct": round(float(1 - curr_val / prev_val), 2),
                })

        new_in_top = [f for f in top_current if f not in top_previous]
        dropped_from_top = [f for f in top_previous if f not in top_current]

        return {
            "top_n": top_n,
            "top_current": top_current,
            "top_previous": top_previous,
            "new_in_top": new_in_top,
            "dropped_from_top": dropped_from_top,
            "alerts": alerts,
            "has_drift": len(alerts) > 0 or len(new_in_top) > 0 or len(dropped_from_top) > 0,
            "feature_count": {
                "current": len(curr),
                "previous": len(prev),
            },
            "merged": merged.to_dict(orient="records"),
        }

    def compare_weeks(
        self,
        current_week_dir: Path,
        previous_week_dir: Path,
        model_name: str,
    ) -> Optional[Dict]:
        """Convenience: compare feature importance between two weekly model directories."""
        curr = ImportanceTracker(current_week_dir).load(model_name)
        prev = ImportanceTracker(previous_week_dir).load(model_name)

        if curr is None or prev is None:
            logger.warning(f"Cannot compare {model_name}: missing importance file(s)")
            return None

        return self.compare(curr, prev)
