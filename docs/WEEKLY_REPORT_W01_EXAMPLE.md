# DashBox-ML Weekly Report — W01 (Example)

> [!IMPORTANT]
> **ILLUSTRATIVE EXAMPLE — every number below is a fabricated placeholder showing the report *format*, NOT real performance.**
> Nothing is performance-validated until **D6** (≥ ~80 days, ≈ 2026-08-03; see `docs/DEVELOPER_DEBT_PLAN.md`). Never cite figures from this file as results. Use it only as a layout reference when filling `WEEKLY_REPORT_TEMPLATE.md`.

---

## 📋 Metadata

| Field | Value |
|---|---|
| **Week** | W01 |
| **Report Date** | 2026-05-15 |
| **Data Period** | 2026-05-13 → 2026-05-15 |
| **Total Data Days** | 2.5 days |
| **New Data This Week** | +2.5 days (initial collection) |
| **Reporter** | @developer |
| **Pipeline Version** | Phase 1.5 (post-audit fixes applied) |

---

## 🎯 Executive Summary

- The end-to-end pipeline executes error-free after applying 6 critical fixes.
- A data span of 2.5 days is too short for meaningful trading evaluation — this represents a pipeline smoke test.
- M6/M7 AUC of 0.94 is suspiciously high, likely due to overfitting on a minimal sample (expected for week 1).

---

## 1. Data Quality Check

| Check | Result | Threshold | Status |
|---|---|---|---|
| Total cities with data | 51 / 51 | 51 | ✅ |
| Cities with gaps > 2h | 0 | 0 | ✅ |
| Missing observations (%) | < 1% | < 5% | ✅ |
| Missing forecasts (%) | < 1% | < 5% | ✅ |
| Ticks per city per day (avg) | ~180 | > 100 | ✅ |
| Outlier prices (ask < bid) | 0 rows | 0 | ✅ |

**Notes:**
- Data collection initiated this week. Good data quality with no significant gaps.

---

## 2. Training Metrics

| Model | Type | Target | Metric | This Week | Last Week | Trend |
|---|---|---|---|---|---|---|
| M1 | Regression | `label_actual_temp_c` | RMSE | 1.88 | — | — |
| M2 | Multiclass | `winning_bin` | Accuracy | 2.3% | — | — |
| M3 | Regression | `label_realized_return_2h` | RMSE | — | — | — |
| M4 | Binary | `label_prob_positive` | AUC | 0.76 | — | — |
| M5 | Multiclass | `label_regime` | Accuracy | 77% | — | — |
| M6 | Binary | `label_is_winning` | AUC | 0.94 | — | — |
| M7 | Binary | `label_is_impossible` | AUC | 0.94 | — | — |
| M8 | Multiclass | `label_return_2h_sign` | Accuracy | 77% | — | — |

**Notes:**
- M3 skipped by safety guard (`n_days < 15`). Expected behavior.
- M2 accuracy of 2.3% matches random baseline (1/24 ≈ 4.2%). Expected on 2 days of data.
- M5/M8 accuracy of 77% reflects majority class dominance ('no_reprice' / '0'). Expected.
- ⚠️ M6/M7 AUC of 0.94 is a **red flag**. The model is likely memorizing the 2-day data sample. It is expected to converge to realistic ranges (0.60–0.75) as data volume increases.

### Cross-Validation Status

| Field | Value |
|---|---|
| CV Strategy | `time_split` (fallback) |
| CV Folds | 1 |
| Data span (days) | 2.5 |
| WF active? | No — data < 67 days required for default rolling window |

**Notes:**
- Walk-forward CV is not yet active. Will activate once data $\ge \sim 30$ days (using adaptive windows) or $\ge 67$ days (using default configs).

---

## 3. Signal Analysis

| Metric | Value |
|---|---|
| Total rows evaluated | ~15,000 |
| Legacy M1-only signals | 2,372 |
| **Fusion BUY_YES signals** | **57** |
| Signal rate (%) | 0.38% |

### Signal Breakdown (Why trades were blocked)

| Filter | Blocked Count | % of Total |
|---|---|---|
| M7: Impossible bin | ~420 | 2.8% |
| M4: Below min prob | ~890 | 5.9% |
| Spread too wide | ~1,200 | 8.0% |
| Depth too low | ~310 | 2.1% |
| M8: Non-positive sign | ~650 | 4.3% |
| Passed all filters | **57** | **0.38%** |

**Notes:**
- The Fusion engine is highly selective (filtering 2,372 signals down to 57). This is by design, but requires close monitoring to ensure it is not overly restrictive as data volume grows.

---

## 4. Backtest Results (Out-of-Sample Only)

| Metric | Value | Notes |
|---|---|---|
| Total trades | 17 | From test set time-split slice (30%) |
| Win rate | 52.9% | Coinflip range |
| Avg return per trade | -0.4% | After transaction and gas costs |
| Avg win | +1.8% | |
| Avg loss | -2.9% | |
| Sharpe ratio (annualized) | -0.12 | Statistically insignificant on small sample size |
| Profit factor | 0.85 | Underperforming slightly |
| Max drawdown | -6.2% | |
| Total P&L | -$12.50 | |

### Backtest Sanity Check

| Check | Expected | Actual | Status |
|---|---|---|---|
| Trades from test set only | Yes | Yes | ✅ |
| No lookahead leakage | Yes | Yes | ✅ |
| Win rate 45–65% | Yes | 52.9% | ✅ |
| Sharpe not > 3.0 | Yes | -0.12 | ✅ |

**Notes:**
- Backtesting on 2.5 days of data is **statistically insignificant** due to the small sample size (17 trades). No trading decisions should be drawn from these results.
- Negative P&L is expected due to edge truncation effects (unresolved return labels at the end of the window).

---

## 5. Model Registry Status

| Model | Version | Active? | File Size | Feature Count |
|---|---|---|---|---|
| m1_temp_regression | v1 | ✅ | 245 KB | 78 |
| m2_winning_bin | v1 | ✅ | 180 KB | 78 |
| m3_return_2h | v1 | ❌ (skipped) | — | — |
| m4_prob_positive | v1 | ✅ | 155 KB | 78 |
| m5_regime | v1 | ✅ | 165 KB | 78 |
| m6_is_winning | v1 | ✅ | 148 KB | 78 |
| m7_is_impossible | v1 | ✅ | 142 KB | 78 |
| m8_return_sign | v1 | ✅ | 158 KB | 78 |

**Auto-promote metric used:**
- M1: `test_rmse` (lower is better)
- M4/M6/M7: `test_auc` (higher is better)
- M2/M5/M8: `test_accuracy` (higher is better)

---

## 6. Red Flags & Anomalies

| # | Flag | Severity | Description | Action Taken |
|---|---|---|---|---|
| 1 | M6/M7 AUC too high | 🟡 Medium | AUC of 0.94 on 2.5 days of data indicates severe overfitting. | Closely monitored. Must decrease as data scale grows. |
| 2 | Signal count very low | 🟡 Medium | 57 signals out of 15K rows. May be too restrictive. | Closely monitored. Re-evaluate threshold when data span reaches 7+ days. |
| 3 | M3 skipped | 🟢 Low | Safety guard triggered due to data span < 15 days. | No action required. Will auto-activate in week 3 (W03+). |

### Red Flag Checklist

- [x] AUC M6/M7 > 0.85 (possible leakage) — **WARNING, monitored closely**
- [ ] AUC M6/M7 dropped > 0.15 from last week (model unstable)
- [x] Signal count = 0 or < 5 (too restrictive) — **57 signals, acceptable**
- [ ] Win rate 100% or 0% (backtest error)
- [ ] Sharpe > 3.0 (overfit / data snooping)
- [ ] Max drawdown > 20%
- [ ] Data gaps > 6h in > 3 cities
- [ ] WF CV not active despite data > 30 days
- [x] M3 skipped despite data > 15 days — **Expected trigger**

---

## 7. Week-over-Week Comparison

N/A (initial week).

---

## 8. Action Items for Next Week

| # | Action | Owner | Priority |
|---|---|---|---|
| 1 | Accumulate data up to ~10 days | @developer | P0 |
| 2 | Monitor M6/M7 AUC — must begin to converge | @developer | P1 |
| 3 | Evaluate if signal rate rises as data volume increases | @developer | P1 |
| 4 | Prepare adaptive rolling window configurations for Walk-Forward CV | @developer | P1 |

---

## 📎 Attachments

- [x] `logs/pipeline_20260515_085732.jsonl`
- [x] `models/baseline_v1/registry.json`
- [x] `backtest/backtest_v1.parquet` summary
