# DashBox-ML Worklog

## Phase 1.5 — Multi-Task + Fusion Engine (v1.1.0)

**Date**: 2026-05-15  
**Branch**: `p1-multitask` → merged to `main`  
**Tag**: `v1.1.0`

---

### Workstream A: Multi-Model Training Orchestrator ✅

| Task | File | Status |
|------|------|--------|
| MultiTrainer | `dashbox_ml/training/multi_trainer.py` | ✅ New |
| ModelRegistry | `dashbox_ml/training/model_registry.py` | ✅ New |
| LabelEncoder support | `dashbox_ml/training/trainer.py` | ✅ Modified |
| Registry integration | `scripts/run_training.py` | ✅ Modified |

**Result**: 7/7 models train successfully in single command.

---

### Workstream B: Decision Fusion Engine + Risk Manager ✅

| Task | File | Status |
|------|------|--------|
| MultiModelInference | `dashbox_ml/inference/multi_model.py` | ✅ New |
| FusionEngine | `dashbox_ml/inference/fusion.py` | ✅ New |
| Legacy fallback | `scripts/run_inference.py` | ✅ `--legacy` flag |
| Risk filters | `config/config.yaml` | ✅ `fusion:` + `risk:` sections |

**Result**: 56 BUY_YES signals from 20,868 rows (0.27% selectivity).

---

### Workstream C: Walk-Forward CV, Per-City Toggle, Structured Logging ✅

| Task | File | Status |
|------|------|--------|
| Walk-forward CV | `dashbox_ml/training/trainer.py` | ✅ Purged, adaptive window |
| Per-city toggle | `dashbox_ml/training/multi_trainer.py` | ✅ `model_scope` config |
| Structured logging | `dashbox_ml/utils/structured_logging.py` | ✅ JSONL output |
| Pipeline orchestrator | `run_pipeline.py` | ✅ PipelineLogger integration |

---

### Audit Fixes (Post-Commit) ✅

| # | Issue | Fix |
|---|-------|-----|
| 1 | `run_pipeline.py` didn't pass `--config` | All stage scripts now accept `--config` |
| 2 | WF CV was expanding window, not rolling | Changed train_mask to `[current_start, train_end)` + purge previous test data |
| 3 | Per-city models incompatible with Fusion | Guard: `NotImplementedError` if `model_scope == "per_city"` |
| 4 | Final retrain without validation | Reserve last 10% as validation holdout |
| 5 | Auto-promote used wrong metric | `metric_map` per model_type (AUC for binary, accuracy for multiclass) |
| 6 | Fusion sigma hardcoded to 1.0 | Reads `sigma_proxy` from config (`fc_disagreement_plus_half`) |
| 7 | Registry missing `model_type` | Added to `register()` + populated from training |

---

### P0.2 — Adaptive Rolling Window Config ✅

- Replaced fixed `min_days_for_rolling: 7` with adaptive formula
- `train_days = min(60, max(7, data_span - test_days - 1))`
- WF CV activates at ≥80 days (produces ≥2 folds)
- Fallback to time-split for < 80 days

---

### P0.3 — Imputation Serialization ✅

- Training: median values stored in `<model>_imputation.json`
- Inference: loads median values, applies instead of `fillna(0)`
- Signal count diff: < 1% (56 → 56 signals)

---

### P1.6 — Walk-Forward CV Validation ✅

- Verified: 80 days → 2 folds, 100 days → 5 folds
- Verified: no data leakage between folds (purged)
- Verified: no overlap within fold (train ends before test starts)

---

### P1.7 — Backtest OOS Fix ✅

- Backtest now uses last `rolling_test_days` when WF CV active
- Backtest uses time-split test set when WF fallback
- No train-set decisions ever enter backtest

---

### P1.8 — Signal Count & Selectivity Analysis ✅

- `signal_breakdown.json` created after each inference run
- Tracks: total rows, M1 edge, M4/M7/M8 blocks, spread/depth blocks, final BUY_YES

---

### P2.9 — Data Quality Check Script ✅

- `scripts/verify_data_quality.py` scans all city DBs
- Checks: missing tables, invalid prices, gaps > 6h, missing observations/forecasts
- Output: `data/data_quality_report.json`
- Exit code: 1 if any city has gap > 6h

---

### P2.10 — Backtest Report Auto-Export ✅

- `BacktestEngine.save()` emits `backtest_complete` structured log event
- Dated summary JSON: `backtest_summary_YYYYMMDD.json`

---

### P2.11 — Documentation Update ✅

- `docs/ARCHITECTURE_v1.2.md` — reflects current pipeline
- `WORKLOG.md` — this file

---

## Next: Phase 2 (Execution Layer)

Pending 30-day data collection (P0.1). Once data is ready:
- P1.4: Full pipeline run on 30 days
- P1.5: Model sanity check (verify AUC realistic)
- Phase 2: Live execution layer, position sizing, order routing
