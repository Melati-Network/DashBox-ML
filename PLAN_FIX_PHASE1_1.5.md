# Plan Implementasi Fix — DashBox-ML Phase 1 & 1.5

**Berdasarkan:** `docs/AUDIT_REPORT_FULL_PHASE1_1.5.md` (Auditor: Claude Opus 4.7)  
**Auditor reviewer:** AI Auditor (Kimi Code CLI)  
**Date:** 2026-05-16  
**Target commit:** Post-`8b18f68`, branch `main`  
**Verdict audit:** 🔴 FAIL — 2 CRITICAL wajib fix sebelum training apa pun dipercaya

---

## Sprint 0: CRITICAL — Label Index Misalignment + Test Oracle (Blocker Mutlak)

**Estimasi:** 1 hari  
**Scope:** `dashbox_ml/labels/generator.py`, `tests/test_pipeline.py`

### Task 0.1: Fix `_lookup_future_price` index alignment

**File:** `dashbox_ml/labels/generator.py`, baris 34-63 & 99-105

**Bug:** `pd.merge_asof` mereset index ke RangeIndex dalam urutan `target_time`. Saat assign kembali ke `df`, alignment by label memasangkan baris yang salah (kota/bin/waktu berbeda).

**Fix:**
```python
def _lookup_future_price(self, df, horizon, price_col="best_bid"):
    lookup = df[["city", "bin", "timestamp", price_col]].copy()
    lookup = lookup.rename(columns={"timestamp": "lookup_time", price_col: "future_price"})
    lookup = lookup.sort_values("lookup_time")

    targets = df[["city", "bin", "timestamp", "best_ask"]].copy()
    targets["target_time"] = targets["timestamp"] + horizon
    targets = targets.sort_values("target_time")
    
    # Simpan index asli sebelum merge
    original_index = targets.index.copy()
    
    merged = pd.merge_asof(
        targets, lookup,
        left_on="target_time", right_on="lookup_time",
        by=["city", "bin"], direction="backward",
    )
    
    # RESTORE index asli supaya alignment dengan df benar
    merged.index = original_index
    return merged["future_price"].sort_index()
```

### Task 0.2: Tambah test oracle nilai-diketahui

**File:** `tests/test_pipeline.py`

**Test baru:** `test_label_generator_value_correctness`

Data sintetis 2 kota × 2 bin × 4 timestamps, dengan harga yang diketahui persis. Assert `label_realized_return_2h` exact value (bukan hanya `in columns`).

```python
def test_label_generator_value_correctness():
    """CRITICAL regression guard: label values must align by (city, bin, timestamp)."""
    df = pd.DataFrame({
        "city":     ["A", "A", "A", "A", "B", "B", "B", "B"],
        "bin":      [ 1,   1,   2,   2,   1,   1,   2,   2 ],
        "timestamp": pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 00:00", "2024-01-01 02:00",
            "2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 00:00", "2024-01-01 02:00",
        ], utc=True),
        "best_bid": [0.18, 0.20, 0.15, 0.17, 0.10, 0.12, 0.08, 0.09],
        "best_ask": [0.20, 0.22, 0.17, 0.19, 0.11, 0.13, 0.09, 0.10],
    })
    # ... setup known future prices at t+2h
    gen = LabelGenerator(return_horizons=["2h"])
    labeled = gen.generate(df)
    
    # Assert exact expected values per (city, bin, timestamp)
    # City A, bin 1, t=00:00: buy@0.20, sell@future_bid → known return
    assert labeled.loc[0, "label_realized_return_2h"] == pytest.approx(0.20, abs=1e-6)
    # City B, bin 1, t=00:00: buy@0.11, sell@future_bid → known return
    assert labeled.loc[4, "label_realized_return_2h"] == pytest.approx(0.10, abs=1e-6)
```

### Task 0.3: Backtest test multi-kota/multi-bin

**File:** `tests/test_backtest.py`

Test baru dengan decisions dari ≥2 kota yang berselang-seling (bukan semua 1 kota), memastikan `run()` tidak asumsikan single-group.

### Task 0.4: Jalankan test suite

```bash
python -m pytest tests/ -v --tb=short
```

Harus: 17 existing + 2 new = **19/19 PASS**.

---

## Sprint 1: CRITICAL — Hapus Artefak Invalid + Retrain M4/M5/M8

**Estimasi:** 0.5 hari (setelah Sprint 0 selesai)  
**Scope:** `models/baseline_v1/`

### Task 1.1: Hapus model artefak M4/M5/M8

```bash
rm models/baseline_v1/m4_*.pkl
rm models/baseline_v1/m5_*.pkl
rm models/baseline_v1/m8_*.pkl
rm models/baseline_v4/m4_*.pkl
# ... dsb
```

### Task 1.2: Hapus feature importance CSV invalid

```bash
rm models/baseline_v1/*_feature_importance.csv
```

### Task 1.3: Update config untuk menandai model perlu retrain

Di `config/config.yaml`, tambah comment:
```yaml
models:
  baseline_v1:
    status: "invalidated_2026-05-16"  # CRITICAL-1 fix, retrain required
```

---

## Sprint 2: MEDIUM — Imputation Leakage Fix

**Estimasi:** 0.5 hari  
**Scope:** `dashbox_ml/training/trainer.py`

### Task 2.1: Per-fold imputation

**File:** `trainer.py:240-260` (walk_forward_splits loop)

Current:
```python
all_train = pd.concat([train_df for train_df, _ in splits]).drop_duplicates()
self.fit_imputation(all_train)  # ← look-ahead: fold 1 melihat data fold N
```

Fix: Pindahkan `fit_imputation` ke **dalam loop per-fold**:
```python
for fold_idx, (train_df, test_df) in enumerate(splits):
    self.fit_imputation(train_df)  # ← hanya dari train fold ini
    X_train, y_train, _ = self.prepare_data(train_df, fit=True)
    X_test, y_test, _ = self.prepare_data(test_df, fit=False)
    # ... train & evaluate
```

### Task 2.2: Model final imputation eksklusif val

**File:** `trainer.py:280-290`

Current:
```python
self.fit_imputation(df)  # df includes val_full
```

Fix:
```python
self.fit_imputation(train_full)  # ← exclude val_full
```

---

## Sprint 3: MEDIUM — Inference Legacy Imputation Skew

**Estimasi:** 0.25 hari  
**Scope:** `dashbox_ml/inference/engine.py`

### Task 3.1: Load imputation JSON di InferenceEngine

**File:** `engine.py:70-77`

Current:
```python
for col in X.columns:
    if X[col].isna().any():
        X[col] = X[col].fillna(X[col].median())  # ← batch median, not training median
```

Fix:
```python
import json

# Load training imputation values
imp_path = self.model_path.replace(".pkl", "_imputation.json")
if os.path.exists(imp_path):
    with open(imp_path) as f:
        imputation_values = json.load(f)
    for col, val in imputation_values.items():
        if col in X.columns and X[col].isna().any():
            X[col] = X[col].fillna(val)
else:
    # Fallback with warning
    logger.warning("No imputation file found, using batch median")
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
```

---

## Sprint 4: MEDIUM — Observation Window Review

**Estimasi:** 0.25 hari (analisis) + 1 hari (implementasi jika berubah)  
**Scope:** `config/config.yaml`, `dashbox_ml/aligner/core.py`

### Task 4.1: Kuantifikasi dampak window

Script analisis:
```python
# Hitung retensi tick per window [2, 5, 10, 15, 30, None] menit
for window in [2, 5, 10, 15, 30, None]:
    aligned = aligner.process_all(window=window)
    print(f"window={window}: {len(aligned)} rows, {len(aligned)/total_ticks*100:.1f}% retention")
```

### Task 4.2: Keputusan

| Window | Retensi | RAM 1 tahun | Rekomendasi |
|--------|---------|-------------|-------------|
| 2m (current) | ~7% | ~1.6 GB | ❌ Buang 93% data |
| 6m | ~50% | ~11 GB | ⚠️ Borderline 16 GB |
| 10m | ~70% | ~16 GB | ❌ Pecah RAM |
| ∞ (no filter) | ~100% | ~23 GB | ❌ Perlu refactor skala |

**Rekomendasi auditor:** Naikkan ke **6 menit** sambil parallel mulai Sprint 5 (refactor skala). Kalau 6m masih terlalu banyak, pertimbangkan **obs_lag_minutes sebagai fitur** (model belajar sendiri staleness) daripada hard-filter.

---

## Sprint 5: MEDIUM — Performance Hotspot (Skala 1 Tahun)

**Estimasi:** 1-2 hari  
**Scope:** `dashbox_ml/labels/generator.py`, `dashbox_ml/features/factory.py`

### Task 5.1: Vektorkan `_calc_max_drawdown`

**File:** `generator.py:144-162`

Replace loop Python dengan rolling time-based:
```python
def _calc_max_drawdown(self, df, window="2h"):
    # Vectorized: groupby + rolling time-based
    grouped = df.groupby(["city", "bin"]).apply(
        lambda g: g.set_index("timestamp")["best_bid"]
        .rolling(window, min_periods=2)
        .apply(lambda x: (x / x.cummax() - 1).min())
    )
    return grouped.reset_index(level=[0,1], drop=True).reindex(df.index)
```

### Task 5.2: Satukan pass rolling di FeatureFactory

**File:** `factory.py`

Current: ~12× `groupby().apply()` terpisah → 12× overhead concat/sort.

Fix: Buat **satu** `groupby("city", "bin")` pass yang menghitung semua rolling features sekaligus:
```python
def _compute_all_rolling(self, df):
    results = []
    for (city, bin_val), group in df.groupby(["city", "bin"]):
        g = group.set_index("timestamp").sort_index()
        g["roll_mean_1h"] = g["mid_price"].rolling("1h", min_periods=2).mean()
        g["roll_std_1h"] = g["mid_price"].rolling("1h", min_periods=2).std()
        g["roll_slope_1h"] = ...
        # ... all 12 features in one pass
        results.append(g)
    return pd.concat(results).sort_index()
```

---

## Sprint 6: MEDIUM — Market_type Handling

**Estimasi:** 0.5 hari  
**Scope:** `dashbox_ml/inference/engine.py`, `dashbox_ml/inference/fusion.py`

### Task 6.1: Percabangan per market_type di engine

```python
if row["market_type"] == "LOW":
    # P(Tmin <= bin) — lower temp means higher probability for low market
    model_prob = 1 - norm.cdf(z)
elif row["market_type"] == "HIGH":
    model_prob = norm.cdf(z)
else:
    model_prob = 0.5  # neutral for unknown
```

### Task 6.2: Atau filter eksplisit HIGH-only

Kalau Phase 1 memang hanya HIGH:
```python
df = df[df["market_type"] == "HIGH"].copy()
if len(df) == 0:
    logger.warning("No HIGH markets in decisions")
```

Dokumentasikan di `docs/ARCHITECTURE.md`.

---

## Sprint 7: MINOR — Cleanup

**Estimasi:** 0.5 hari  
**Scope:** Berbagai file

| # | File | Fix |
|---|------|-----|
| 7.1 | `backtest/engine.py` | Hapus `default_hold_hours` param yang tidak dipakai, atau implementasikan hold duration dinamis |
| 7.2 | `backtest/engine.py` | Force-exit impossible: `realized_return = -entry_price` (jath ke 0), bukan 0.0 |
| 7.3 | `backtest/metrics.py` | Ganti Sharpe anualisasi ke `sqrt(trades_per_day * 252)` atau hapus anualisasi sama sekali |
| 7.4 | `fusion.py:70` | `m8_positive = (class == 1)` bukan `(class == class.max())` |
| 7.5 | `model_registry.py:52` | `datetime.now(timezone.utc)` bukan `datetime.utcnow()` |
| 7.6 | `pyproject.toml` | Pin `pandas>=2.0.0,<3.1.0`, `numpy>=1.24.0,<2.5.0` |

---

## Sprint 8: Arsitektur Skala (Future — Pasca Semua Sprint Di Atas)

**Estimasi:** 3-5 hari  
**Scope:** Pipeline refactor

| Task | Detail |
|------|--------|
| 8.1 | **Per-kota pipeline**: align→label→feature per kota → parquet partisi. Training baca via PyArrow dataset iterator. |
| 8.2 | **Downcast dtype**: `float64`→`float32`, category columns → `category`. Hemat ~2× RAM. |
| 8.3 | **Hindari `drop_duplicates()` matriks penuh** di `train_cv`: dedup hanya pada keys `[timestamp, city, bin]`. |
| 8.4 | **DuckDB out-of-core** untuk join/agregasi alih-alih pandas in-memory. |
| 8.5 | **LightGBM num_threads=12** eksplisit; batasi `num_boost_round` adaptif. |

---

## Dependensi Antar Sprint

```
Sprint 0 (CRITICAL label fix)
    ↓ REQUIRED BY
Sprint 1 (Hapus artefak invalid)
    ↓ REQUIRED BY
Sprint 2-7 (MEDIUM/MINOR fixes) — bisa parallel
    ↓ REQUIRED BY
Sprint 8 (Arsitektur skala)
```

**Tidak boleh skip Sprint 0.** Semua model M3/M4/M5/M8 dan backtest tidak valid sampai CRITICAL-1 fix + retrain.

---

## Checklist Deploy per Sprint

| Sprint | Test | Verifikasi |
|--------|------|------------|
| 0 | 19/19 PASS (17 existing + 2 new oracle) | Label values exact match known data |
| 1 | N/A | Artefak M4/M5/M8 dihapus dari disk |
| 2 | 17/17 PASS | CV metrics tidak naik drastis (leakage removed) |
| 3 | Inference test | Imputation values match training JSON |
| 4 | Retention script | % retensi terukur per window |
| 5 | Benchmark | `_calc_max_drawdown` <1s untuk 10k rows |
| 6 | Inference test | market_type LOW/ HIGH produces correct direction |
| 7 | All tests PASS | No deprecation warnings |
| 8 | Memory benchmark | Peak RAM <12 GB untuk 1 tahun data |

---

*Plan by: AI Auditor (Kimi Code CLI)*  
*Based on: AUDIT_REPORT_FULL_PHASE1_1.5.md by Claude Opus 4.7*
