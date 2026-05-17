#!/usr/bin/env python
"""Run inference: generate trading decisions from trained models."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.inference import MultiModelInference, FusionEngine
from dashbox_ml.training.model_guard import check_registry_health
from dashbox_ml.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Generate trading decisions")
    parser.add_argument("--legacy", action="store_true", help="Use legacy M1-only inference")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    featured_path = Path(config.paths["featured"]) / config.get("features", {}).get("output_name", "featured_v1.parquet")
    models_dir = Path(config.paths["models"]) / config.get("models", {}).get("baseline_dir", "baseline_v1")
    registry_path = models_dir / "registry.json"
    output_path = Path(config.paths["decisions"]) / config.get("inference", {}).get("output_name", "decisions_v1.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.info(f"Loading featured data from {featured_path}")
    df = pd.read_parquet(featured_path)

    # Guard: per-city models not yet supported by fusion engine
    model_scope = config.get("training", {}).get("model_scope", "global")
    if model_scope == "per_city" and not args.legacy:
        raise NotImplementedError(
            "Per-city models require custom inference logic not yet implemented. "
            "Use --legacy for now, or switch model_scope to 'global' in config."
        )

    if args.legacy:
        # Legacy M1-only mode
        from dashbox_ml.inference.engine import InferenceEngine
        engine = InferenceEngine(
            model_path=str(models_dir / "m1_temp_regression.pkl"),
            sigma_proxy=config.get("inference", {}).get("sigma_proxy", "fc_disagreement_plus_half"),
            min_net_edge=config.get("inference", {}).get("min_net_edge", 0.12),
            max_spread_pct=config.get("inference", {}).get("max_spread_pct", 0.15),
            min_depth=config.get("inference", {}).get("min_bid_depth", 100),
        )
        decisions = engine.generate_decisions(df)
    else:
        # D8: refuse / loud-warn BEFORE loading stale or inconsistent
        # models (the 2026-05-17 trap: inference silently runs old models
        # on new data after a skipped/failed training run).
        strict = bool(config.get("inference", {}).get("strict_registry", False))
        check_registry_health(
            registry_path, models_dir,
            data_ref_path=featured_path, strict=strict)

        # Multi-model fusion mode
        logger.info(f"Loading models from registry: {registry_path}")
        multi = MultiModelInference(str(registry_path), str(models_dir))
        logger.info(f"Loaded models: {multi.list_models()}")

        df = multi.predict(df)
        logger.info(f"Predictions generated. Columns: {[c for c in df.columns if c.startswith('pred_')]}")

        fusion = FusionEngine(config.to_dict())
        decisions = fusion.generate_decisions(df)

        # Save signal breakdown
        breakdown = fusion.get_last_breakdown()
        if breakdown:
            breakdown_path = output_path.parent / "signal_breakdown.json"
            import json
            with open(breakdown_path, "w") as f:
                json.dump(breakdown, f, indent=2)
            logger.info(f"Saved signal breakdown to {breakdown_path}")

    decisions.to_parquet(output_path, index=False)
    logger.info(f"Saved {len(decisions)} decisions to {output_path}")
    print(f"\n[OK] Inference complete: {len(decisions):,} signals -> {output_path}")


if __name__ == "__main__":
    main()
