#!/usr/bin/env python
"""Run per-city inference on live snapshot rows.

Usage:
    python scripts/inference_run.py --config config/config.yaml --city amsterdam
    python scripts/inference_run.py --config config/config.yaml --all
    python scripts/inference_run.py --config config/config.yaml --city amsterdam --output decisions.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.inference.dispatcher import InferenceDispatcher
from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run per-city inference")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--city", help="Infer only this city")
    parser.add_argument("--all", action="store_true", help="Infer all cities with models")
    parser.add_argument("--input", help="Input parquet/CSV file (default: live from feature cache)")
    parser.add_argument("--output", default="pipeline/decisions.json", help="Output path")
    parser.add_argument("--format", choices=["json", "csv", "parquet"], default="json", help="Output format")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    model_dir = Path("models")
    feature_dir = Path("pipeline/features")

    if args.input:
        df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input)
    elif args.city:
        feature_path = feature_dir / f"{args.city}_features.parquet"
        if not feature_path.exists():
            logger.error(f"Feature cache not found: {feature_path}")
            sys.exit(1)
        df = pd.read_parquet(feature_path)
    else:
        logger.error("Specify --city or --input")
        sys.exit(1)

    # Ensure timestamp is parsed
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    dispatcher = InferenceDispatcher(model_dir=model_dir, config=config.to_dict())

    if args.city:
        # Preload specific city
        dispatcher.preload_all([args.city])
    elif args.all:
        dispatcher.preload_all()

    logger.info(f"Running inference on {len(df):,} rows")
    decisions = dispatcher.generate_decisions(df)
    logger.info(f"Generated {len(decisions):,} BUY_YES decisions")

    # Save output
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "json":
        # Only save BUY_YES rows
        records = decisions.to_dict(orient="records")
        with open(out, "w") as f:
            json.dump(records, f, indent=2, default=str)
    elif args.format == "csv":
        decisions.to_csv(out, index=False)
    elif args.format == "parquet":
        decisions.to_parquet(out, index=False)

    logger.info(f"Decisions saved to {out}")

    # Print summary
    if not decisions.empty:
        print(f"\n=== Inference Summary ===")
        print(f"Total rows evaluated: {len(df):,}")
        print(f"BUY_YES signals: {len(decisions):,}")
        print(f"Cities with signals: {decisions['city'].nunique()}")
        print(f"Average fusion score: {decisions['fusion_score'].mean():.4f}")


if __name__ == "__main__":
    main()
