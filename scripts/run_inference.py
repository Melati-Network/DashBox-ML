#!/usr/bin/env python
"""Run the inference stage."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.inference.engine import InferenceEngine
from dashbox_ml.utils.config import load_config


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config("config/config.yaml")
    featured_path = Path(config.paths["featured"]) / config.get("features", {}).get("output_name", "featured_v1.parquet")
    models_dir = Path(config.paths["models"]) / config.get("models", {}).get("baseline_dir", "baseline_v1")
    model_path = models_dir / "m1_temp_regression.pkl"
    output_dir = config.paths["decisions"]
    output_path = Path(output_dir) / "decisions_v1.parquet"

    logger = logging.getLogger(__name__)
    logger.info(f"Loading featured data from {featured_path}")
    df = pd.read_parquet(featured_path)

    inf_config = config.get("inference", {})
    engine = InferenceEngine(
        model_path=str(model_path),
        sigma_proxy=inf_config.get("sigma_proxy", "fc_disagreement_plus_half"),
        min_net_edge=inf_config.get("min_net_edge", 0.12),
        max_spread_pct=inf_config.get("max_spread_pct", 0.15),
        min_depth=inf_config.get("min_bid_depth", 100),
        gas_cost_pct=config.get("backtest", {}).get("gas_cost_pct", 0.01),
        time_boxed_hours=inf_config.get("time_boxed_hours", 2.0),
    )

    decisions = engine.generate_decisions(df)
    engine.save(decisions, str(output_path))

    print(f"\n[OK] Inference complete: {len(decisions):,} rows -> {output_path}")


if __name__ == "__main__":
    main()
