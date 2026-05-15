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
import time
from pathlib import Path

from dashbox_ml.utils.structured_logging import PipelineLogger


STAGES = {
    "align": "scripts/run_aligner.py",
    "label": "scripts/run_labels.py",
    "feature": "scripts/run_features.py",
    "train": "scripts/run_training.py",
    "infer": "scripts/run_inference.py",
    "backtest": "scripts/run_backtest.py",
}


def run_stage(script: str, config_path: str, logger: PipelineLogger) -> int:
    """Run a stage script and return exit code."""
    stage_name = Path(script).stem.replace("run_", "")
    logger.log_event(
        event_type="stage_start",
        message=f"Running stage: {script}",
        stage=stage_name,
    )

    start = time.time()
    result = subprocess.run(
        [sys.executable, script, "--config", config_path],
        cwd=Path(__file__).parent,
    )
    duration_ms = (time.time() - start) * 1000

    if result.returncode != 0:
        logger.log_event(
            event_type="stage_failed",
            message=f"Stage failed: {script} (exit {result.returncode})",
            stage=stage_name,
            duration_ms=duration_ms,
            level=logging.ERROR,
        )
    else:
        logger.log_event(
            event_type="stage_complete",
            message=f"Stage complete: {script}",
            stage=stage_name,
            duration_ms=duration_ms,
        )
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
    parser.add_argument("--log-dir", type=str, default="logs")
    args = parser.parse_args()

    if args.stage == "all":
        stages = list(STAGES.keys())
    else:
        stages = [s.strip() for s in args.stage.split(",")]

    for stage in stages:
        if stage not in STAGES:
            logging.error(f"Unknown stage: {stage}. Available: {list(STAGES.keys())}")
            sys.exit(1)

    with PipelineLogger(log_dir=args.log_dir) as pl:
        pl.log_pipeline_start(config={"stages": stages, "config_file": args.config})

        logging.info("=" * 60)
        logging.info("DashBox-ML Phase 1 Pipeline Starting")
        logging.info("=" * 60)

        failed = False
        for stage in stages:
            rc = run_stage(STAGES[stage], args.config, pl)
            if rc != 0:
                failed = True
                break

        if failed:
            pl.log_pipeline_end(success=False)
            logging.error("Pipeline failed.")
            sys.exit(1)
        else:
            pl.log_pipeline_end(success=True)
            logging.info("=" * 60)
            logging.info("Pipeline complete!")
            logging.info("=" * 60)


if __name__ == "__main__":
    main()
