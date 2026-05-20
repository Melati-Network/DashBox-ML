#!/usr/bin/env python
"""DashBox-ML Phase 1 Pipeline Orchestrator.

Usage:
    python run_pipeline.py --stage all
    python run_pipeline.py --stage align,label,feature
    python run_pipeline.py --stage train,infer,backtest

Each invocation produces two artefacts in ``logs/``:

* ``pipeline_<run_id>.log``   — auditor-friendly plain text (banner,
  per-stage captured stdout/stderr, summary footer). Share this when
  asking the auditor to look at a run.
* ``pipeline_<run_id>.jsonl`` — machine-readable structured events.
"""

import argparse
import logging
import sys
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

    repo_root = Path(__file__).parent
    command = [sys.executable, "run_pipeline.py", "--stage", args.stage,
               "--config", args.config]

    with PipelineLogger(log_dir=args.log_dir) as pl:
        pl.write_banner(command=command, config_path=args.config, stages=stages)
        pl.log_pipeline_start(config={"stages": stages, "config_file": args.config})

        logging.info("=" * 60)
        logging.info(f"DashBox-ML Phase 1 Pipeline Starting (run_id={pl.run_id})")
        logging.info(f"  audit log: {pl.text_log_path}")
        logging.info("=" * 60)

        failed = False
        for stage in stages:
            script = STAGES[stage]
            pl.write_stage_header(stage=stage, script=script)
            rc = pl.run_subprocess(
                cmd=[sys.executable, script, "--config", args.config],
                stage=stage,
                cwd=repo_root,
            )
            if rc != 0:
                failed = True
                break

        pl.write_summary(success=not failed)

        if failed:
            pl.log_pipeline_end(success=False)
            logging.error(f"Pipeline failed. Audit log: {pl.text_log_path}")
            sys.exit(1)
        else:
            pl.log_pipeline_end(success=True)
            logging.info("=" * 60)
            logging.info(f"Pipeline complete! Audit log: {pl.text_log_path}")
            logging.info("=" * 60)


if __name__ == "__main__":
    main()
