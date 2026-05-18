# DashBox-ML Weekly Report — W01 (Example)

> ⚠️ **ILLUSTRATIVE EXAMPLE — every number below is a fabricated
> placeholder showing the report *format*, NOT real performance.**
> Nothing is performance-validated until **D6** (≥ ~80 days,
> ≈ 2026-08-03; see `docs/DEVELOPER_DEBT_PLAN.md`). Never cite figures
> from this file as results. Use it only as a layout reference when
> filling `WEEKLY_REPORT_TEMPLATE.md`.

---

## 📋 Metadata

| Field | Value |
|-------|-------|
| **Week** | W01 |
| **Report Date** | 2026-05-15 |
| **Data Period** | 2026-05-13 → 2026-05-15 |
| **Total Data Days** | 2.5 days |
| **New Data This Week** | +2.5 days (initial collection) |
| **Reporter** | @developer |
| **Pipeline Version** | Phase 1.5 (post-audit fixes applied) |

---

## 🎯 Executive Summary

- Pipeline end-to-end berjalan tanpa error setelah 6 critical fixes di-apply.
- Data 2.5 hari terlalu sedikit untuk evaluasi trading yang meaningful — ini adalah **smoke test**.
- M6/M7 AUC 0.94 suspiciously high, kemungkinan overfit pada data minim (expected untuk minggu awal).

---

## 1. Data Quality Check

| Check | Result | Threshold | Status |
|-------|--------|-----------|--------|
| Total cities with data | 51 / 51 | 51 | ✅ |
| Cities with gaps > 2h | 0 | 0 | ✅ |
| Missing observations (%) | < 1% | < 5% | ✅ |
| Missing forecasts (%) | < 1% | < 5% | ✅ |
| Ticks per city per day (avg) | ~180 | > 100 | ✅ |
| Outlier prices (ask < bid) | 0 rows | 0 | ✅ |

**Notes:**
- Data baru mulai dikumpulkan minggu ini. Kualitas data baik, tidak ada gap signifikan.

---

## 2. Training Metrics

| Model | Type | Target | Metric | This Week | Last Week | Trend |
|-------|------|--------|--------|-----------|-----------|-------|
| M1 | Regression | `label_actual_temp_c` | RMSE | 1.88 | — | — |
| M2 | Multiclass | `winning_bin` | Accuracy | 2.3% | — | — |
| M3 | Regression | `label_realized_return_2h` | RMSE | — | — | — |
| M4 | Binary | `label_prob_positive` | AUC | 0.76 | — | — |
| M5 | Multiclass | `label_regime` | Accuracy | 77% | — | — |
| M6 | Binary | `label_is_winning` | AUC | 0.94 | — | — |
| M7 | Binary | `label_is_impossible` | AUC | 0.94 | — | — |
| M8 | Multiclass | `label_return_2h_sign` | Accuracy | 77% | — | — |

**Notes:**
- M3 skipped oleh guard (`n_days < 15`). Expected.
- M2 accuracy 2.3% = random baseline (1/24 ≈ 4.2%). Expected pada data 2 hari.
- M5/M8 accuracy 77% = majority class dominance ("no_reprice" / "0"). Expected.
- ⚠️ M6/M7 AUC 0.94 = **red flag**. Model kemungkinan menghafal data 2 hari. Harus turun ke 0.60–0.75 saat data bertambah.

### Cross-Validation Status

| Field | Value |
|-------|-------|
| CV Strategy | `time_split` (fallback) |
| CV Folds | 1 |
| Data span (days) | 2.5 |
| WF active? | No — data < 67 days required for rolling window |

**Notes:**
- Walk-forward CV belum aktif. Will activate once data ≥ ~30 days (with adaptive window) or ≥ 67 days (with default config).

---

## 3. Signal Analysis

| Metric | Value |
|--------|-------|
| Total rows evaluated | ~15,000 |
| Legacy M1-only signals | 2,372 |
| **Fusion BUY_YES signals** | **57** |
| Signal rate (%) | 0.38% |

### Signal Breakdown (Why trades were blocked)

| Filter | Blocked Count | % of Total |
|--------|---------------|------------|
| M7: Impossible bin | ~420 | 2.8% |
| M4: Below min prob | ~890 | 5.9% |
| Spread too wide | ~1,200 | 8.0% |
| Depth too low | ~310 | 2.1% |
| M8: Non-positive sign | ~650 | 4.3% |
| Passed all filters | **57** | **0.38%** |

**Notes:**
- Fusion sangat selektif (dari 2,372 → 57 signals). Ini by design, tapi perlu dimonitor apakah terlalu restrictive saat data bertambah.

---

## 4. Backtest Results (Out-of-Sample Only)

| Metric | Value | Notes |
|--------|-------|-------|
| Total trades | 17 | Dari test set time-split (30%) |
| Win rate | 52.9% | Coin flip territory |
| Avg return per trade | -0.4% | After gas cost |
| Avg win | +1.8% | |
| Avg loss | -2.9% | |
| Sharpe ratio (annualized) | -0.12 | Not meaningful dengan sample size kecil |
| Profit factor | 0.85 | Losing slightly |
| Max drawdown | -6.2% | |
| Total P&L | -$12.50 | |

### Backtest Sanity Check

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Trades from test set only | Yes | Yes | ✅ |
| No lookahead leakage | Yes | Yes | ✅ |
| Win rate 45–65% | Yes | 52.9% | ✅ |
| Sharpe not > 3.0 | Yes | -0.12 | ✅ |

**Notes:**
- Backtest pada 2.5 hari data = **tidak meaningful**. Sample size terlalu kecil (17 trades). Jangan ambil keputusan trading dari sini.
- Negative P&L expected karena edge effect (banyak return labels = NaN di akhir window).

---

## 5. Model Registry Status

| Model | Version | Active? | File Size | Feature Count |
|-------|---------|---------|-----------|---------------|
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
|---|------|----------|-------------|--------------|
| 1 | M6/M7 AUC too high | 🟡 Medium | AUC 0.94 pada 2.5 hari data kemungkinan overfit. | Dipantau. Harus turun saat data bertambah. |
| 2 | Signal count very low | 🟡 Medium | 57 signals dari 15K rows. Mungkin terlalu restrictive. | Dipantau. Evaluasi ulang threshold saat data 7+ hari. |
| 3 | M3 skipped | 🟢 Low | Guard aktif karena data < 15 hari. Expected. | Tidak perlu action. Akan otomatis aktif di W03+. |

### Red Flag Checklist

- [x] AUC M6/M7 > 0.85 (possible leakage) — **WASPADA, monitor**
- [ ] AUC M6/M7 dropped > 0.15 from last week (model unstable)
- [x] Signal count = 0 or < 5 (too restrictive) — **57, acceptable**
- [ ] Win rate 100% or 0% (backtest error)
- [ ] Sharpe > 3.0 (overfit / data snooping)
- [ ] Max drawdown > 20%
- [ ] Data gaps > 6h in > 3 cities
- [ ] WF CV not active despite data > 30 days
- [x] M3 skipped despite data > 15 days — **Expected**

---

## 7. Week-over-Week Comparison

<!-- First week — no comparison yet. -->

N/A (first week).

---

## 8. Action Items for Next Week

| # | Action | Owner | Priority |
|---|--------|-------|----------|
| 1 | Kumpulkan data hingga total ~10 hari | @developer | P0 |
| 2 | Monitor M6/M7 AUC — harus mulai turun | @developer | P1 |
| 3 | Evaluasi apakah signal count naik saat data bertambah | @developer | P1 |
| 4 | Siapkan adaptive rolling window untuk WF CV | @developer | P1 |

---

## 📎 Attachments

- [x] `logs/pipeline_20260515_085732.jsonl`
- [x] `models/baseline_v1/registry.json`
- [x] `backtest/backtest_v1.parquet` summary
- [ ] Screenshot/plot (optional)

---

*Report generated: 2026-05-15*
