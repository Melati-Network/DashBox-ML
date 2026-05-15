#!/usr/bin/env python
"""Check data quality across all city SQLite databases with PASS/WARN/FAIL grading.

Usage:
    python scripts/check_data_quality.py --config config/config.yaml
    python scripts/check_data_quality.py --raw-data D:/DashBox-ML/data/raw
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.quality.checker import QualityChecker
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Check data quality for all cities")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--raw-data", help="Override raw data directory")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.raw_data:
        raw_data = Path(args.raw_data)
    else:
        config = load_config(args.config)
        raw_data = Path(config.paths["raw_data"])

    db_files = sorted(raw_data.glob("*.db"))
    logger.info(f"Checking {len(db_files)} city DBs in {raw_data}")

    all_results = []
    fail_count = 0
    warn_count = 0

    for db_path in db_files:
        checker = QualityChecker(db_path)
        result = checker.run()
        all_results.append(result)

        if result["grade"] == "FAIL":
            fail_count += 1
            logger.warning(f"{result['city']}: FAIL — {len(result['issues'])} issue(s)")
            for issue in result["issues"]:
                logger.warning(f"  - {issue}")
        elif result["grade"] == "WARN":
            warn_count += 1
            logger.warning(f"{result['city']}: WARN — {len(result['warnings'])} warning(s)")
            for warn in result["warnings"]:
                logger.warning(f"  - {warn}")
        else:
            logger.info(f"{result['city']}: PASS")

    report = {
        "generated_at": datetime.now().isoformat(),
        "raw_data_dir": str(raw_data),
        "total_cities": len(db_files),
        "pass_count": len(db_files) - fail_count - warn_count,
        "warn_count": warn_count,
        "fail_count": fail_count,
        "results": all_results,
    }

    report_dir = Path("logs")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"quality_report_{datetime.now().strftime('%Y%m%d')}.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Quality report saved to {report_path}")
    logger.info(f"Summary: {report['pass_count']} PASS, {report['warn_count']} WARN, {report['fail_count']} FAIL")

    if fail_count > 0:
        logger.error("Data quality check FAILED — do not proceed with training")
        sys.exit(1)
    elif warn_count > 0:
        logger.warning("Data quality check passed with warnings")
        sys.exit(0)
    else:
        logger.info("Data quality check PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
