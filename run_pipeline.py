#!/usr/bin/env python
"""DashBox-ML Phase 1 Pipeline Orchestrator.

Usage:
    python run_pipeline.py --stage all
    python run_pipeline.py --stage align,label,feature
    python run_pipeline.py --stage train,infer,backtest
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path


STAGES = {
    "align": "scripts/run_aligner.py",
    "label": "scripts/run_labels.py",
    "feature": "scripts/run_features.py",
    "train": "scripts/run_training.py",
    "infer": "scripts/run_inference.py",
    "backtest": "scripts/run_backtest.py",
}


def run_stage(script: str) -> int:
    """Run a stage script and return exit code."""
    logging.info(f"Running stage: {script}")
    result = subprocess.run([sys.executable, script], cwd=Path(__file__).parent)
    if result.returncode != 0:
        logging.error(f"Stage failed: {script} (exit {result.returncode})")
    else:
        logging.info(f"Stage complete: {script}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="DashBox-ML Pipeline")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        help=f"Comma-separated stages or 'all'. Available: {','.join(STAGES.keys())}",
    )
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.stage == "all":
        stages = list(STAGES.keys())
    else:
        stages = [s.strip() for s in args.stage.split(",")]

    for stage in stages:
        if stage not in STAGES:
            logging.error(f"Unknown stage: {stage}. Available: {list(STAGES.keys())}")
            sys.exit(1)

    logging.info("=" * 60)
    logging.info("DashBox-ML Phase 1 Pipeline Starting")
    logging.info("=" * 60)

    failed = False
    for stage in stages:
        rc = run_stage(STAGES[stage])
        if rc != 0:
            failed = True
            break

    if failed:
        logging.error("Pipeline failed.")
        sys.exit(1)
    else:
        logging.info("=" * 60)
        logging.info("Pipeline complete!")
        logging.info("=" * 60)


if __name__ == "__main__":
    main()
