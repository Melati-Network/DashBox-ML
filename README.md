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

The collector runs on the VPS and appends to per-city SQLite DBs.

- **Local `data/raw/*.db` = append-only ARCHIVE / source of truth** —
  full fidelity (incl. `bids_json`/`asks_json` for future slippage/depth).
  Never overwritten, never pruned.
- **`scripts/sync_vps_delta.py` = incremental delta-append sync.** Pulls
  only rows above a per-(city,table) cursor
  (`pipeline/registry/sync_cursor.json`), gzipped; merges + verifies +
  advances the cursor only on success (idempotent retry; reset-detection).
  Non-disruptive: reads a consistent WAL snapshot, never stops the
  collector. Transfer size ∝ the weekly increment, not total history.
- **DuckDB `pipeline/db/*.duckdb` = training accumulator** — `run_ingestion.py`
  reads the archive incrementally + idempotently (dedup by PK,
  `MAX(timestamp)` delta) and drops heavy JSON for training. DuckDB is
  *derived*; the archive is what gets backed up.
- **`scripts/prune_vps.py` = self-gating VPS disk control** — separate,
  threshold-triggered, **dry-run by default**, never auto-runs after a
  sync. Deletes only old `ticks` that are already archived (id ≤ cursor)
  **and** in a 2nd backup; stops then always restarts the collector.

```powershell
# First time only — seed the archive (full pull) + create the cursor:
python scripts\sync_vps_delta.py --dry-run        # sanity, no changes
python scripts\sync_vps_delta.py

# Steady state (weekly): delta pull → GATE → ingest → pipeline
python scripts\sync_vps_delta.py
python scripts\analyze_ingestion.py               # ★ GATE (must pass)
python scripts\run_ingestion.py
python scripts\run_city_features.py
python scripts\run_city_labels.py
python scripts\train_cities.py
```

Config (no secrets in git): `copy scripts\sync_vps_db.env.example scripts\.env`
then fill `VPS_SSH`, `VPS_DB_DIR`, … `scripts/.env` is gitignored; SSH key
**or** username/password (env or hidden prompt — never hardcoded). Both
sync and prune share this file. Each tool has `--selftest` / `--dry-run`
and a documented header.

> 📅 **Weekly routine** (delta sync + GATE + DuckDB ingest + verified
> backup + self-gating VPS prune so the collector always has free disk and
> the full history stays safe locally) — the complete unambiguous runbook
> is **[`docs/WEEKLY_MAINTENANCE.md`](docs/WEEKLY_MAINTENANCE.md)**.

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
[`docs/WEEKLY_MAINTENANCE.md`](docs/WEEKLY_MAINTENANCE.md), `README.md`, `WORKLOG.md`.

Operational/ephemeral docs (audit reports, fix plans, work reports, strategy
notes) are kept **locally only** under `docs/archive/` (gitignored) — they are
history/working notes, not part of the shipped repo.

## Next Steps (Phase 2)

1. Collect 15–30 days of data
2. Enable return prediction models (M3–M5)
3. Add Featuretools auto-generation
4. Hyperparameter optimization with Optuna
