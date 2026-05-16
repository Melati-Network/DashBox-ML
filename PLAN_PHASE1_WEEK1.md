# DashBox-ML — Phase 1 Week 1 Implementation Plan
## Target Developer: DashBox-ML Pipeline Engineer

---

## Executive Summary

Data collector (DashBox VPS) sudah stabil. Sekarang butuh 3 komponen di DashBox-ML sebelum data 15 hari terkumpul (~30 Mei):

| # | Komponen | Priority | Blocking untuk |
|---|----------|----------|----------------|
| 1 | **Backtest Engine v1** | 🔴 P0 | Phase 1 paper trade simulation |
| 2 | **Data Quality Monitor** | 🟡 P1 | Early warning data corruption sebelum training |
| 3 | **Feature Importance Tracker** | 🟢 P2 | Detect feature drift antar minggu |

> **Note:** Climatology Fetcher dipindah ke DashBox (collector) — data statis per kota lebih masuk akal di-fetch oleh collector dan disimpan ke SQLite DB. DashBox-ML tinggal read dari DB.

**Total estimated effort:** 8–10 jam coding + 2 jam testing

---

## 1. Backtest Engine v1 (P0 — 5–6 jam)

### Purpose
Simulasi paper trade dari `edge_matrix` output. Jawab pertanyaan: "Kalau kita ikuti signal model 100% time-boxed 2 jam, profit/loss-nya berapa?"

### Architecture

```
Input: edge_matrix parquet (output dari inference engine)
  ↓
BacktestEngine.run()
  ├─ Entry filter: liquidity_ok, spread < 15%, net_edge > 12%
  ├─ Execution: buy at ask, hold 2h, sell at bid
  ├─ Cost model: spread + 1% gas + slippage estimate
  └─ Exit: time stop 2h OR force exit if is_impossible > 0.9
  ↓
Output: backtest_summary.json + backtest_trades.csv
```

### Files to Create/Modify

| File | Action | Description |
|------|--------|-------------|
| `dashbox_ml/backtest/engine.py` | **CREATE** | Core backtest loop |
| `dashbox_ml/backtest/metrics.py` | **CREATE** | PnL, Sharpe, winrate, max drawdown |
| `dashbox_ml/backtest/__init__.py` | **CREATE** | Package init |
| `scripts/run_backtest.py` | **CREATE** | CLI entry point |
| `config/config.yaml` | **MODIFY** | Add `backtest:` section |

### Spec: `BacktestEngine`

```python
class BacktestEngine:
    def __init__(self, config: dict):
        self.initial_capital = config.get("initial_capital", 10000)
        self.max_position_usd = config.get("max_position_usd", 500)
        self.gas_cost_pct = config.get("gas_cost_pct", 0.01)
        self.time_boxed_hours = config.get("time_boxed_hours", 2)

    def run(self, edge_df: pd.DataFrame) -> dict:
        """
        edge_df columns:
          timestamp, city, bin, signal, entry_price, exit_price,
          net_edge, spread_pct, bid_depth, hold_hours
        """
        ...
```

### Acceptance Criteria

- [ ] Backtest bisa jalan end-to-end dari `edge_matrix` sample
- [ ] Output mencakup: total PnL, Sharpe ratio, winrate, profit factor, max drawdown
- [ ] Setiap trade tercatat: entry time, exit time, PnL, hold duration
- [ ] Cost model realistis: spread + gas + slippage
- [ ] Time-boxed exit: force close setelah 2 jam regardless profit/loss

### Test File

`tests/test_backtest.py`
- Test dengan synthetic edge_matrix (5 trades, 2 win, 3 loss)
- Assert PnL calculation matematis benar
- Assert Sharpe formula benar

---

## 2. Data Quality Monitor (P1 — 2 jam)

### Purpose
Setelah weekly sync dari VPS, cek apakah data yang diterima lengkap dan tidak corrupt sebelum training.

### Files to Create

| File | Action | Description |
|------|--------|-------------|
| `dashbox_ml/quality/checker.py` | **CREATE** | Quality check logic |
| `scripts/check_data_quality.py` | **CREATE** | CLI report |

### Checks to Implement

```python
def check_city(db_path: Path) -> dict:
    return {
        "ticks_per_day": count_ticks_last_24h(),
        "observations_per_day": count_obs_last_24h(),
        "forecasts_per_day": count_fc_last_24h(),
        "null_rate": pct_null_in_last_day(),
        "timestamp_gaps": max_gap_minutes(),
    }
```

### Acceptance Criteria

- [ ] Report per kota: PASS / WARN / FAIL
- [ ] FAIL kalau: ticks < 100/hari OR observations < 200/hari OR null > 10%
- [ ] Output: `logs/quality_report_YYYYMMDD.json`
- [ ] Di-integrasi ke `DashBox_Weekly_Run.ps1` (setelah scp, sebelum training)

---

## 3. Feature Importance Tracker (P2 — 2 jam)

### Purpose
Setiap kali training selesai, save feature importance. Minggu depan bisa compare — apakah feature yang pentin tetap sama atau drift.

### Files to Create

| File | Action | Description |
|------|--------|-------------|
| `dashbox_ml/training/importance_tracker.py` | **CREATE** | Save & compare feature importance |

### Acceptance Criteria

- [ ] Setelah training, auto-save `feature_importance.csv` ke `models/{version}/`
- [ ] Script `scripts/compare_importance.py` bisa bandingkan week N vs week N-1
- [ ] Alert kalau top-5 feature berubah drastis (>50% importance drop)

---

## Execution Order

### Day 1–2: Backtest Engine v1
1. Buat `backtest/engine.py` — core loop
2. Buat `backtest/metrics.py` — PnL calculations
3. Test dengan synthetic data

### Day 3: Data Quality Monitor
1. Buat `quality/checker.py`
2. Integrasi ke weekly run (setelah scp, sebelum training)

### Day 4: Feature Importance Tracker
1. Buat `training/importance_tracker.py`
2. Test compare 2 week dummy data

### Day 5: Integration & Polish
1. Test end-to-end: align → label → feature → backtest
2. Update `README.md` DashBox-ML dengan instruksi baru

---

## Dependencies

```bash
# Tambah ke requirements.txt kalau belum ada
scipy          # untuk Sharpe ratio
pyarrow        # parquet I/O
```

---

## Definition of Done (Week 1)

- [ ] `pytest tests/test_backtest.py` — pass
- [ ] `python scripts/run_backtest.py --sample` — menghasilkan summary JSON
- [ ] `python scripts/check_data_quality.py` — report lengkap untuk semua kota
- [ ] Feature importance tersimpan otomatis setelah training
- [ ] Semua file di-commit ke `DashBox-ML` repo

---

*Plan version: 1.0.1*  
*Auditor: Kimi*  
*Date: 2026-05-15*
