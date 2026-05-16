# DashBox-ML Phase 1

Baseline ML pipeline for the Edge Extraction Engine (EEE).

## Architecture

```
Raw DBs (51 cities) → Aligner → Labels → Features → Training → Inference → Backtest
```

## Quick Start

```bash
# Run full pipeline
python run_pipeline.py --stage all

# Or run individual stages
python scripts/run_aligner.py
python scripts/run_labels.py
python scripts/run_features.py
python scripts/run_training.py
python scripts/run_inference.py
python scripts/run_backtest.py
```

## Operations — VPS Data Sync & Ingestion

The collector runs on the VPS and appends to per-city SQLite DBs. The ML side
consumes a **per-city DuckDB store** (`pipeline/db/*.duckdb`) which is the
**accumulator**: ingestion is incremental + idempotent (dedup by PK,
`MAX(timestamp)` delta). The raw `.db` file is only a transfer carrier.

> ⚠️ `scripts/sync_vps_db.py` **replaces** the local `data/raw/<city>.db`
> file (it does NOT row-merge SQLite). If the VPS DBs don't contain your
> older local-only dates, you must ingest the current local DBs into DuckDB
> **before** syncing, then ingest again after. DuckDB keeps the old dates
> even after the `.db` is overwritten.

**Safe sync workflow (combine e.g. local 13–15 + VPS 15–17 with zero loss):**

```bash
# 1. Ingest the CURRENT local .db (e.g. 13,14,15) into DuckDB FIRST
python scripts/run_ingestion.py

# 2. Sync from the VPS (local data/raw/*.db is overwritten with 15,16,17;
#    a timestamped backup data/raw_backup_<ts> is made automatically)
python scripts/sync_vps_db.py            # --dry-run to preview; --checkpoint recommended

# 3. Ingest again — incremental: detects MAX(ts)=15, reads 16,17 from the
#    new .db → DuckDB now holds the full union 13..17 (overlap 15 deduped)
python scripts/run_ingestion.py

# then continue the per-city pipeline:
python scripts/run_city_features.py
python scripts/run_city_labels.py
python scripts/train_cities.py
```

Sync config (no secrets in git): `cp scripts/sync_vps_db.env.example scripts/.env`
then fill `VPS_SSH`, `VPS_DB_DIR`, etc. `scripts/.env` is gitignored; the
script supports SSH key or username/password (env or hidden prompt — never
hardcoded). See the script header for all flags (`--consistent`, `--mirror`, …).

## Modules

| Module | Path | Purpose |
|--------|------|---------|
| Aligner | `dashbox_ml/aligner/` | Fuse ticks + observations + forecasts into aligned snapshots |
| Labels | `dashbox_ml/labels/` | Generate ground-truth labels (returns, regimes, etc.) |
| Features | `dashbox_ml/features/` | Transform raw data into ~100 model-ready features |
| Training | `dashbox_ml/training/` | Train LightGBM models with time-series CV |
| Inference | `dashbox_ml/inference/` | Generate trading decisions from model predictions |
| Backtest | `dashbox_ml/backtest/` | Simulate trades and compute PnL metrics |

## Data Flow

| Stage | Input | Output |
|-------|-------|--------|
| Align | `D:/dashbox/data/*.db` | `data/aligned/aligned_snapshots.parquet` |
| Labels | `data/aligned/*.parquet` | `data/labels/labels.parquet` |
| Features | `data/labels/*.parquet` | `data/featured/featured_v1.parquet` |
| Training | `data/featured/*.parquet` | `models/baseline_v1/*.pkl` |
| Inference | `data/featured/*.parquet` + model | `data/decisions/decisions_v1.parquet` |
| Backtest | `data/decisions/*.parquet` | `data/backtest/backtest_v1.parquet` + `.json` |

## Current Status

- **Data**: ~2 days (May 13–14, 2026), 20,868 aligned rows after filtering
- **Model**: M1 Temperature Regression (LightGBM)
  - Test RMSE: ~1.07°C
  - Test MAE: ~0.71°C
- **Backtest**: Slightly unprofitable on out-of-sample data (expected with 2-day dataset)
  - Winrate: 46%
  - Avg Return: -3.9%
  - Sharpe: -0.70

## Notebooks

- `notebooks/01_data_exploration.ipynb` — Inspect raw data distributions
- `notebooks/02_feature_analysis.ipynb` — Feature importance & correlations
- `notebooks/03_backtest_results.ipynb` — PnL curves & per-city breakdown

## Known Limitations (Phase 1)

- **Rolling windows are count-based**, not time-based. `window="1h"` means ~10 observations, not 60 minutes. This means the effective time window varies by city liquidity. Will be fixed in Phase 2 with `pd.Grouper(freq="1H")`.
- **Time split is by row count**, not by calendar date. Acceptable for <7 days of data. Will switch to walk-forward CV when data reaches 15+ days.
- **Median imputation** is computed per-split (train median for train, test median for test). In Phase 2, will use a proper `fit`/`transform` imputation pipeline.

## Project Docs

Version-controlled (canonical reference): `docs/Edge_Extraction_Engine_Technical_Documentation_v1.2.md`,
`docs/ARCHITECTURE_v*.md`, `docs/ROLE_*.md`, `docs/WEEKLY_REPORT_TEMPLATE.md`,
`README.md`, `WORKLOG.md`.

Operational/ephemeral docs (audit reports, fix plans, work reports, strategy
notes) are kept **locally only** under `docs/archive/` (gitignored) — they are
history/working notes, not part of the shipped repo.

## Next Steps (Phase 2)

1. Collect 15–30 days of data
2. Enable return prediction models (M3–M5)
3. Add Featuretools auto-generation
4. Hyperparameter optimization with Optuna
