#!/usr/bin/env python
"""Sterilize pipeline and model artifacts to prepare for a clean rebuild.

Usage:
    python scripts/sterilize_pipeline.py
    python scripts/sterilize_pipeline.py --dry-run
"""

import argparse
import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger("sterilize")


def clean_directory_contents(dir_path: Path, dry_run: bool = False, keep_files: list = None):
    """Safely delete all files and directories inside dir_path except those in keep_files."""
    if keep_files is None:
        keep_files = []

    if not dir_path.exists():
        logger.info(f"Directory does not exist, skipping: {dir_path}")
        return

    logger.info(f"Cleaning contents of: {dir_path}")
    for item in dir_path.iterdir():
        if item.name in keep_files:
            logger.debug(f"  Keeping: {item.name}")
            continue

        if dry_run:
            logger.info(f"  [DRY RUN] Would delete: {item}")
            continue

        try:
            if item.is_dir():
                shutil.rmtree(item)
                logger.info(f"  Deleted directory: {item.name}/")
            else:
                item.unlink()
                logger.info(f"  Deleted file: {item.name}")
        except Exception as e:
            logger.warning(f"  Failed to delete {item.name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Sterilize all derived pipeline and model artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without deleting")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    project_root = Path(__file__).resolve().parents[1]

    # 1. Clean pipeline/db, pipeline/features, pipeline/labels, pipeline/registry
    pipeline_dir = project_root / "pipeline"
    for subdir_name in ["db", "features", "labels", "registry"]:
        subdir = pipeline_dir / subdir_name
        clean_directory_contents(subdir, dry_run=args.dry_run)

    # 2. Clean pipeline/decisions.json
    decisions_json = pipeline_dir / "decisions.json"
    if decisions_json.exists():
        if args.dry_run:
            logger.info(f"  [DRY RUN] Would delete: {decisions_json}")
        else:
            try:
                decisions_json.unlink()
                logger.info(f"  Deleted file: {decisions_json.name}")
            except Exception as e:
                logger.warning(f"  Failed to delete {decisions_json.name}: {e}")

    # 3. Clean models directory (keep .gitkeep)
    models_dir = project_root / "models"
    clean_directory_contents(models_dir, dry_run=args.dry_run, keep_files=[".gitkeep"])

    if args.dry_run:
        logger.info("\n[DRY RUN] Sterilization planning complete. No files were deleted.")
    else:
        logger.info("\n[OK] Sterilization complete. The workspace is now sterile and ready for a clean rebuild.")


if __name__ == "__main__":
    main()
