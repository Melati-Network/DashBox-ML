# Audit Report: Phase 1 Week 1 Deliverables

**Commit:** `deed185`  
**Auditor:** AI Auditor (Kimi Code CLI)  
**Date:** 2026-05-15  
**Scope:** Backtest Engine v1, Data Quality Monitor, Feature Importance Tracker  

---

## Executive Summary

| Item | Status |
|------|--------|
| Test Suite | 17/17 PASS |
| Code Review | 3 findings (1 CRITICAL, 1 MEDIUM, 1 MINOR) |
| Documentation | Adequate |
| **Verdict** | **CONDITIONAL PASS — Fix CRITICAL before next phase** |

All 17 tests pass and the codebase is generally well-structured. However, one **CRITICAL** bug in the backtest engine causes spread costs to be double-counted, making backtest results materially incorrect and overly pessimistic. This must be fixed before the backtest is used for signal evaluation.

---

## Test Results

```
============================= test session starts =============================
platform win32 -- Python 3.14.4, pytest-9.0.3, pluggy-1.6.0
collected 17 items

tests/test_backtest.py::test_backtest_5_trades_2_win_3_loss PASSED       [  5%]
tests/test_backtest.py::test_backtest_spread_filter_rejects_wide_spread PASSED [ 11%]
tests/test_backtest.py::test_backtest_edge_filter_rejects_low_edge PASSED [ 17%]
tests/test_backtest.py::test_backtest_force_exit_on_impossible PASSED    [ 23%]
tests/test_backtest.py::test_backtest_no_buysignal_returns_empty PASSED  [ 29%]
tests/test_backtest.py::test_metrics_empty_trades PASSED                 [ 35%]
tests/test_backtest.py::test_metrics_no_valid_returns PASSED             [ 41%]
tests/test_pipeline.py::test_aligner_single_city PASSED                  [ 47%]
tests/test_pipeline.py::test_label_generator PASSED                      [ 52%]
tests/test_pipeline.py::test_feature_factory PASSED                      [ 58%]
tests/test_pipeline.py::test_trainer_runs PASSED                         [ 64%]
tests/test_pipeline.py::test_inference_high_market_prob PASSED           [ 70%]
tests/test_pipeline.py::test_regime_boundary PASSED                      [ 76%]
tests/test_pipeline.py::test_no_negative_lags PASSED                     [ 82%]
tests/test_pipeline.py::test_rolling_window_time_based PASSED            [ 88%]
tests/test_pipeline.py::test_time_split_chronological PASSED             [ 94%]
tests/test_pipeline.py::test_imputation_uses_train_median_only PASSED    [100%]

============================= 17 passed in 2.43s =============================
```

---

## Detailed Findings

### 🔴 CRITICAL: Backtest Engine Double-Counts Spread Cost

**Location:** `dashbox_ml/backtest/engine.py`, lines 67–72  
**Impact:** Backtest PnL is incorrect by ~10% per trade (typical spread). Signals that are actually profitable may appear unprofitable.  
**Status:** UNFIXED

**Root Cause:**

The `LabelGenerator` (`dashbox_ml/labels/generator.py`, lines 98–105) computes realized returns using **realistic execution prices**:

```python
# CRITICAL: buy at ask (entry), sell at bid (exit)
entry_price = df["best_ask"]
exit_price = self._lookup_future_price(df, horizon, price_col="best_bid")
ret = (exit_price - entry_price) / entry_price
df[f"label_realized_return_{horizon_str}"] = ret
```

This means `label_realized_return_2h` is **already net of bid-ask spread** — it reflects the actual cash flow of buying at the ask and selling at the future bid.

However, the backtest engine subtracts spread costs **again**:

```python
trades["round_trip_spread_cost"] = (
    (trades["entry_price"] - trades["exit_price"]) / trades["entry_price"]
).clip(lower=0)
trades["net_return"] = (
    trades["realized_return"]
    - trades["round_trip_spread_cost"]
    - self.gas_cost_pct
    - trades["slippage_pct"]
)
```

**Example with typical 10% spread:**

| Scenario | Engine Calculation | Correct Calculation |
|----------|-------------------|---------------------|
| Realized return (ask→bid) | +5.0% | +5.0% |
| Spread cost (double-counted) | −10.0% | 0% (already in label) |
| Gas + slippage | −1.25% | −1.25% |
| **Net return (engine)** | **−6.25%** | — |
| **Net return (correct)** | — | **+3.75%** |

**Recommendation:**

Remove `round_trip_spread_cost` from the `net_return` calculation in `engine.py`. The engine should only subtract gas and slippage, since `label_realized_return_2h` already embeds the bid-ask execution cost.

Additionally, update `tests/test_backtest.py` to reflect the corrected cost model (gas + slippage only, no spread).

---

### 🟡 MEDIUM: Column Name Collision in `run_backtest.py`

**Location:** `scripts/run_backtest.py`, lines 67–72  
**Impact:** If `decisions_df` already contains `label_realized_return_2h` (e.g., from a prior pipeline stage), the merge produces suffixed columns (`label_realized_return_2h_x`, `label_realized_return_2h_y`). The engine then fails to find `label_realized_return_2h` and returns `NaN` for all realized returns, silently corrupting backtest results.  
**Status:** UNFIXED

**Problem Code:**

```python
labels_path = Path(config.paths["labels"]) / config.get("labels", {}).get("output_name", "labels.parquet")
if labels_path.exists():
    labels = pd.read_parquet(labels_path)
    label_cols = ["timestamp", "city", "bin", "label_realized_return_2h"]
    available_cols = [c for c in label_cols if c in labels.columns]
    df = df.merge(labels[available_cols], on=["timestamp", "city", "bin"], how="left")
```

**Recommendation:**

Drop any existing label columns from `df` before merging to prevent pandas suffix collision:

```python
for col in available_cols:
    if col in df.columns and col not in ["timestamp", "city", "bin"]:
        df = df.drop(columns=[col])
df = df.merge(labels[available_cols], on=["timestamp", "city", "bin"], how="left")
```

---

### 🟢 MINOR: Test Inconsistency with Label Generator

**Location:** `tests/test_backtest.py`, `test_backtest_5_trades_2_win_3_loss`  
**Impact:** Test passes but does not reflect real pipeline behavior. Low risk because it is a synthetic smoke test.  
**Status:** UNFIXED

**Issue:** The test supplies `label_realized_return_2h` as a **gross return** (no spread embedded):

```python
label_realized_return_2h=[0.20, -0.05, 0.15, -0.10, 0.05],
```

But the real `LabelGenerator` produces **net returns** (ask→bid, spread already deducted). The test therefore validates an engine behavior that is inconsistent with production data.

**Recommendation:** After fixing the CRITICAL spread double-counting bug, update the test to use realistic net-return values or add a comment clarifying that synthetic test data assumes gross returns for unit-test isolation.

---

### 🟢 MINOR: Quality Checker `days` Calculation Masks Short Spans

**Location:** `dashbox_ml/quality/checker.py`, lines 98–99, 142–143  
**Impact:** For data spans < 24 hours, `max(1, ...)` reports ticks "per day" as if a full day existed. Could mask data quality issues for newly launched cities.  
**Status:** UNFIXED (acceptable for current use)

**Problem Code:**

```python
days = max(1, (df["timestamp"].max() - df["timestamp"].min()).days)
ticks_per_day = len(df) / days
```

If a city has only 2 hours of data (120 ticks), `days = 1` and `ticks_per_day = 120`, which passes the 100/day threshold even though the city is severely under-collected.

**Recommendation:** Consider adding a minimum data-span check (e.g., require ≥12 hours of data before grading ticks_per_day) or report `data_span_hours` explicitly in the quality report.

---

## Code Quality Observations

| Aspect | Assessment |
|--------|------------|
| **Architecture** | Clean separation: `engine.py` + `metrics.py` + `checker.py` + `importance_tracker.py` |
| **Configurability** | Good — thresholds and costs are parameterized via `__init__` or YAML |
| **Error Handling** | Adequate — quality checker catches DB errors; engine handles empty signals |
| **Logging** | Consistent use of `logging.getLogger(__name__)` |
| **Type Hints** | Present and correct |
| **CLI Scripts** | All three scripts (`check_data_quality.py`, `compare_importance.py`, `run_backtest.py`) have `--help`, config override, and sensible defaults |
| **Test Coverage** | 7 backtest + 10 pipeline = 17 tests. Good for smoke-test phase. |

---

## Files Audited

| File | Lines | Status |
|------|-------|--------|
| `dashbox_ml/backtest/engine.py` | 133 | 🔴 CRITICAL bug found |
| `dashbox_ml/backtest/metrics.py` | 62 | ✅ Clean |
| `dashbox_ml/quality/checker.py` | 174 | 🟢 Minor issue |
| `dashbox_ml/training/importance_tracker.py` | 112 | ✅ Clean |
| `scripts/run_backtest.py` | 120 | 🟡 MEDIUM bug found |
| `scripts/check_data_quality.py` | 98 | ✅ Clean |
| `scripts/compare_importance.py` | 76 | ✅ Clean |
| `tests/test_backtest.py` | 139 | 🟢 Minor inconsistency |
| `tests/test_pipeline.py` | 259 | ✅ Clean |
| `dashbox_ml/labels/generator.py` | 187 | ✅ Clean (but implicated in CRITICAL finding) |

---

## Verdict

**CONDITIONAL PASS.**

The Week 1 deliverables meet structural and functional requirements. All 17 tests pass. Documentation is adequate.

**However, the CRITICAL double-counting spread bug must be fixed before the backtest engine is used for any signal evaluation or capital allocation decisions.** With typical spreads of 10%, the engine currently overstates losses by ~10 percentage points per trade, which will produce false negatives on profitable signals.

### Required Actions Before Phase 1 Week 2

1. **Fix CRITICAL:** Remove `round_trip_spread_cost` from `engine.py` `net_return` calculation (or redesign label generator to use mid-price and keep spread cost in engine).
2. **Fix MEDIUM:** Prevent column collision in `scripts/run_backtest.py` merge.
3. **Update tests:** Adjust `test_backtest_5_trades_2_win_3_loss` expected costs after CRITICAL fix.
4. **Re-run test suite:** Confirm 17/17 pass after fixes.

---

*Report generated: 2026-05-15*  
*Auditor: AI Auditor (Kimi Code CLI)*  
*Scope: commit deed185, Backtest Engine v1 + Data Quality Monitor + Feature Importance Tracker*
