# DashBox-ML Weekly Report — Template

> Copy file ini setiap minggu dan rename ke `WEEKLY_REPORT_W<NN>.md`.
> Contoh: `WEEKLY_REPORT_W01.md`, `WEEKLY_REPORT_W02.md`, ...
>
> ⚠️ Until **D6** (≥ ~80 days, ≈ 2026-08-03) every metric here is
> **plumbing only — not performance** (`docs/DEVELOPER_DEBT_PLAN.md`).
> "Pipeline Version" should reference the current plan phase, not a
> fixed label.

---

## 📋 Metadata

| Field | Value |
|-------|-------|
| **Week** | W01 / W02 / ... |
| **Report Date** | YYYY-MM-DD |
| **Data Period** | YYYY-MM-DD → YYYY-MM-DD |
| **Total Data Days** | N days |
| **New Data This Week** | +N days |
| **Reporter** | @developer_name |
| **Pipeline Version** | <plan phase — see docs/DEVELOPER_DEBT_PLAN.md> |

---

## 🎯 Executive Summary

<!-- 3 bullet points max. Highlight the most important takeaway. -->

- ...
- ...
- ...

---

## 1. Data Quality Check

<!-- Run `scripts/verify_data_quality.py` and paste results -->

| Check | Result | Threshold | Status |
|-------|--------|-----------|--------|
| Total cities with data | N / 51 | 51 | ✅ / ⚠️ / ❌ |
| Cities with gaps > 2h | N | 0 | ✅ / ⚠️ / ❌ |
| Missing observations (%) | N% | < 5% | ✅ / ⚠️ / ❌ |
| Missing forecasts (%) | N% | < 5% | ✅ / ⚠️ / ❌ |
| Ticks per city per day (avg) | N | > 100 | ✅ / ⚠️ / ❌ |
| Outlier prices (ask < bid) | N rows | 0 | ✅ / ⚠️ / ❌ |

**Notes:**
- ...

---

## 2. Training Metrics

<!-- Paste from `registry.json` or training stdout -->

| Model | Type | Target | Metric | This Week | Last Week | Trend |
|-------|------|--------|--------|-----------|-----------|-------|
| M1 | Regression | `label_actual_temp_c` | RMSE | N.NN | N.NN | ↑ / ↓ / → |
| M2 | Multiclass | `winning_bin` | Accuracy | N.NN% | N.NN% | ↑ / ↓ / → |
| M3 | Regression | `label_realized_return_2h` | RMSE | N.NN | N.NN | ↑ / ↓ / → |
| M4 | Binary | `label_prob_positive` | AUC | 0.NN | 0.NN | ↑ / ↓ / → |
| M5 | Multiclass | `label_regime` | Accuracy | N.NN% | N.NN% | ↑ / ↓ / → |
| M6 | Binary | `label_is_winning` | AUC | 0.NN | 0.NN | ↑ / ↓ / → |
| M7 | Binary | `label_is_impossible` | AUC | 0.NN | 0.NN | ↑ / ↓ / → |
| M8 | Multiclass | `label_return_2h_sign` | Accuracy | N.NN% | N.NN% | ↑ / ↓ / → |

### Cross-Validation Status

| Field | Value |
|-------|-------|
| CV Strategy | `time_split` / `walk_forward` |
| CV Folds | N |
| Data span (days) | N |
| WF active? | Yes / No (fallback) |

**Notes:**
- ...

---

## 3. Signal Analysis

<!-- From `run_inference.py` logs or `decisions_v1.parquet` -->

| Metric | Value |
|--------|-------|
| Total rows evaluated | N |
| Legacy M1-only signals | N |
| **Fusion BUY_YES signals** | **N** |
| Signal rate (%) | N% |

### Signal Breakdown (Why trades were blocked)

| Filter | Blocked Count | % of Total |
|--------|---------------|------------|
| M7: Impossible bin | N | N% |
| M4: Below min prob | N | N% |
| Spread too wide | N | N% |
| Depth too low | N | N% |
| M8: Non-positive sign | N | N% |
| Passed all filters | N | N% |

### Signal Distribution

| City | Signals | % of Total |
|------|---------|------------|
| amsterdam | N | N% |
| ankara | N | N% |
| ... | ... | ... |

**Notes:**
- ...

---

## 4. Backtest Results (Out-of-Sample Only)

<!-- From `backtest_v1.parquet` summary -->

| Metric | Value | Notes |
|--------|-------|-------|
| Total trades | N | |
| Win rate | N% | Win = realized_return > 0 |
| Avg return per trade | N.NN% | After gas cost |
| Avg win | N.NN% | |
| Avg loss | -N.NN% | |
| Sharpe ratio (annualized) | N.NN | |
| Profit factor | N.NN | Gross profit / Gross loss |
| Max drawdown | -N.NN% | Peak to trough |
| Total P&L | $NN.NN | |

### Backtest Sanity Check

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Trades from test set only | Yes | Yes/No | ✅ / ❌ |
| No lookahead leakage | Yes | Yes/No | ✅ / ❌ |
| Win rate 45–65% | Yes | Yes/No | ✅ / ⚠️ / ❌ |
| Sharpe not > 3.0 | Yes | Yes/No | ✅ / ⚠️ / ❌ |

**Notes:**
- ...

---

## 5. Model Registry Status

<!-- From `models/baseline_v1/registry.json` -->

| Model | Version | Active? | File Size | Feature Count |
|-------|---------|---------|-----------|---------------|
| m1_temp_regression | v1 | ✅ | N KB | NN |
| m2_winning_bin | v1 | ✅ | N KB | NN |
| m3_return_2h | v1 | ✅ / ❌ (skip) | — | — |
| m4_prob_positive | v1 | ✅ | N KB | NN |
| m5_regime | v1 | ✅ | N KB | NN |
| m6_is_winning | v1 | ✅ | N KB | NN |
| m7_is_impossible | v1 | ✅ | N KB | NN |
| m8_return_sign | v1 | ✅ | N KB | NN |

**Auto-promote metric used:**
- M1: `test_rmse` (lower is better)
- M4/M6/M7: `test_auc` (higher is better)
- M2/M5/M8: `test_accuracy` (higher is better)

---

## 6. Red Flags & Anomalies

<!-- Check against known red flags. If none, write "None this week." -->

| # | Flag | Severity | Description | Action Taken |
|---|------|----------|-------------|--------------|
| 1 | ... | 🔴 / 🟡 / 🟢 | ... | ... |

### Red Flag Checklist

- [ ] AUC M6/M7 > 0.85 (possible leakage)
- [ ] AUC M6/M7 dropped > 0.15 from last week (model unstable)
- [ ] Signal count = 0 or < 5 (too restrictive)
- [ ] Win rate 100% or 0% (backtest error)
- [ ] Sharpe > 3.0 (overfit / data snooping)
- [ ] Max drawdown > 20%
- [ ] Data gaps > 6h in > 3 cities
- [ ] WF CV not active despite data > 30 days
- [ ] M3 skipped despite data > 15 days

---

## 7. Week-over-Week Comparison

<!-- Compare key metrics to last week. If first week, skip. -->

| Metric | Last Week | This Week | Delta | Interpretation |
|--------|-----------|-----------|-------|----------------|
| Total data days | N | N | +N | |
| M1 RMSE | N.NN | N.NN | ±N.NN | |
| M4 AUC | 0.NN | 0.NN | ±0.NN | |
| M6 AUC | 0.NN | 0.NN | ±0.NN | |
| Fusion signals | N | N | ±N | |
| Backtest Sharpe | N.NN | N.NN | ±N.NN | |
| Backtest win rate | N% | N% | ±N% | |

**Trend Analysis:**
- ...

---

## 8. Action Items for Next Week

| # | Action | Owner | Priority |
|---|--------|-------|----------|
| 1 | ... | @... | P0 / P1 / P2 |

---

## 📎 Attachments

<!-- Link or attach files -->

- [ ] `logs/pipeline_YYYYMMDD_HHMMSS.jsonl`
- [ ] `models/baseline_v1/registry.json`
- [ ] `backtest/backtest_v1.parquet` summary
- [ ] Screenshot/plot (optional)

---

*Template version: Phase 1.5*
