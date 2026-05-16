# PLAN REFACTOR — DuckDB + Per-City Architecture
**Auditor**: Kimi Auditor Agent  
**Target**: Developer Agent  
**Date**: 2026-05-16  
**Scope**: ML Pipeline only. Collector untouched.

---

## 🚫 COLLECTOR GUARANTEE

> **Zero changes** to `D:\dashbox` repo. Collector continues to emit `data/<city>.db` SQLite files with identical schema. No new API, no new dependency, no new config on collector side.
>
> This refactor lives **entirely** inside `D:\DashBox-ML`.

---

## 🎯 OBJECTIVES

| # | Objective | Why |
|---|-----------|-----|
| 1 | **Per-city training** | 1 model per city (60 → ~50 valid cities). Climate-local, timezone-local, debuggable. |
| 2 | **DuckDB ingestion** | Replace "load full SQLite into pandas" with DuckDB streaming queries. RAM flat regardless of history length. |
| 3 | **Incremental feature cache** | Recompute features only for *new* rows since last run. O(delta) not O(full history). |
| 4 | **O(n) drawdown** | SQL window function or numpy deque — eliminate O(n²) loop in `_calc_max_drawdown`. |
| 5 | **Laptop-viable @ 1 year** | 16 GB RAM must handle 365 days without swap. |

---

## 🏗️ TARGET ARCHITECTURE

```
Collector VPS (unchanged)
    │  data/<city>.db  (SQLite, 15-min snapshots)
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ML PIPELINE (local / VPS)                    │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  1. INGESTION LAYER — DuckDB per city                     │  │
│  │     Read: data/<city>.db                                  │  │
│  │     Write: pipeline/db/<city>.duckdb (columnar, compressed)│  │
│  │     Mode: incremental (detect new timestamps, append only) │  │
│  └───────────────────────────────────────────────────────────┘  │
│                          │                                      │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  2. FEATURE ENGINE — SQL Window + Cache                   │  │
│  │     Input: pipeline/db/<city>.duckdb                      │  │
│  │     Output: pipeline/features/<city>_features.parquet     │  │
│  │     Logic: compute only rows where features.parquet       │  │
│  │            is missing (incremental)                       │  │
│  │     Drawdown: O(n) via SQL OVER (ROWS BETWEEN ...)        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                          │                                      │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  3. LABEL GENERATOR — Per city, per run                   │  │
│  │     Input: featured rows + resolution data                │  │
│  │     Output: pipeline/labels/<city>_labels.parquet         │  │
│  │     Note: edge effects handled locally per city           │  │
│  └───────────────────────────────────────────────────────────┘  │
│                          │                                      │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  4. TRAINING — Per city model                             │  │
│  │     Input: <city>_labels.parquet                          │  │
│  │     Output: models/<city>/m1.pkl ... m8.pkl               │  │
│  │     RAM: ~500 MB per city (float32, 280k rows)            │  │
│  │     Parallel: 4–6 cities concurrent on 16 GB laptop       │  │
│  └───────────────────────────────────────────────────────────┘  │
│                          │                                      │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  5. INFERENCE — City-dispatcher                           │  │
│  │     Input: live snapshot row (city known)                 │  │
│  │     Load: models/<city>/*.pkl + <city>_imputation.json    │  │
│  │     Output: decision per city                             │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 DIRECTORY STRUCTURE (Target)

```
DashBox-ML/
├── pipeline/
│   ├── db/                    # DuckDB files per city (compressed columnar)
│   │   ├── amsterdam.duckdb
│   │   ├── ankara.duckdb
│   │   └── ...
│   ├── features/              # Cached featured Parquet per city
│   │   ├── amsterdam_features.parquet
│   │   └── ...
│   ├── labels/                # Cached labels per city
│   │   ├── amsterdam_labels.parquet
│   │   └── ...
│   └── registry/              # Last-run timestamps per city
│       └── last_featured.json   # { "amsterdam": "2026-05-15T23:45:00Z", ... }
├── models/
│   ├── amsterdam/
│   │   ├── m1.pkl
│   │   ├── m3.pkl
│   │   ├── m3_imputation.json
│   │   └── ...
│   ├── ankara/
│   │   └── ...
│   └── global_meta/           # Optional ensemble meta-model
│       └── meta_ensemble.pkl
├── data/                      # Symlink or copy from collector
│   └── (SQLite .db files — read-only for pipeline)
└── config/
    └── pipeline.yaml          # DuckDB path, cache path, city whitelist
```

---

## 🔧 IMPLEMENTATION PHASES

### Phase 1: Ingestion + DuckDB Adapter
**Files**: `pipeline/ingestion.py`, `tests/test_ingestion.py`

| Task | Detail |
|------|--------|
| 1.1 | `DuckDBIngestor(city, sqlite_path)` class. Creates/updates `pipeline/db/<city>.duckdb`. |
| 1.2 | Incremental detect: query `MAX(timestamp)` from DuckDB, read only `timestamp > max` from SQLite. |
| 1.3 | Schema alignment: ensure SQLite columns map 1:1 to DuckDB typed columns (`TIMESTAMP`, `DOUBLE`, `INTEGER`). |
| 1.4 | Batch append: `INSERT INTO ... SELECT * FROM read_sqlite(...)` or pandas `.to_sql()` fallback. |
| 1.5 | **First-run**: full copy. **Subsequent**: delta only. |

**Guardrails**:
- Test: full ingestion 1 city → then append 10 new rows → verify row count exact.
- Test: re-run ingestion (no new data) → verify no duplicate rows.

---

### Phase 2: Feature Engine — SQL Window + Incremental Cache
**Files**: `pipeline/features.py` (refactor `factory.py`), `tests/test_features_duckdb.py`

| Task | Detail |
|------|--------|
| 2.1 | `CityFeatureEngine(city, duckdb_path, cache_path)` class. |
| 2.2 | Detect last cached timestamp from `pipeline/features/<city>_features.parquet`. |
| 2.3 | Query DuckDB: `SELECT * FROM snapshots WHERE timestamp >= (last_cached - 6h)` (overlap window for rolling). |
| 2.4 | Compute features via **DuckDB SQL window functions** where possible:
```sql
SELECT 
  timestamp, city, bin, best_bid, best_ask,
  AVG(mid_price) OVER win1h AS price_mean_1h,
  STDDEV(mid_price) OVER win1h AS price_volatility_1h,
  MAX(best_bid) OVER win2h AS peak_2h,
  (best_bid - MAX(best_bid) OVER win2h) / MAX(best_bid) OVER win2h AS drawdown_2h
FROM snapshots
WINDOW win1h AS (PARTITION BY city, bin ORDER BY timestamp RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW),
       win2h AS (PARTITION BY city, bin ORDER BY timestamp RANGE BETWEEN CURRENT ROW AND INTERVAL 2 HOUR FOLLOWING)
``` |
| 2.5 | Fallback to numpy/pandas for features not expressible in SQL (interactions, ratios). |
| 2.6 | Append new featured rows to cache Parquet. Overwrite overlap rows (deduplicate on `city,bin,timestamp`). |
| 2.7 | Save `last_featured.json` registry. |

**Guardrails**:
- Oracle test: SQL-drawdown output vs old `_calc_max_drawdown` on same data → `max_diff < 1e-9`.
- Incremental test: compute full → compute incremental (add 100 rows) → compare tail → identical.
- RAM test: process 1 year data 1 city, measure peak RAM < 2 GB.

---

### Phase 3: Label Generator — Per City
**Files**: `pipeline/labels.py` (adapt `generator.py`), `tests/test_labels_percity.py`

| Task | Detail |
|------|--------|
| 3.1 | `CityLabelGenerator(city, feature_cache, resolution_source)` class. |
| 3.2 | Read featured cache per city. Merge with resolution data (winning bin, actual temp). |
| 3.3 | `_lookup_future_price` operates on **single city data** — `merge_asof` by `(bin, timestamp)` only, no `city` column needed. Simpler & faster. |
| 3.4 | Edge-effect logging per city. |
| 3.5 | Output: `pipeline/labels/<city>_labels.parquet`. |

**Guardrails**:
- Test: label values identical to old `LabelGenerator.generate()` on same single-city input.
- Cross-city leakage impossible by design (data already split by city).

---

### Phase 4: Training — Per City Orchestrator
**Files**: `pipeline/training/orchestrator.py`, `tests/test_training_percity.py`

| Task | Detail |
|------|--------|
| 4.1 | `CityTrainer(city, label_path, model_dir)` class. Trains M1-M8 for 1 city. |
| 4.2 | Load labels for city → float32 → LightGBM. RAM < 1 GB. |
| 4.3 | Save models to `models/<city>/`. Each file: `{m1,m2,m3,m4,m5,m6,m7,m8}.pkl` + `*_imputation.json`. |
| 4.4 | `MultiCityOrchestrator(city_list, max_workers=4)` — parallel training with `concurrent.futures.ProcessPoolExecutor`. Limit workers to `RAM/2GB` (laptop 16 GB → 6 workers max, use 4 for safety). |
| 4.5 | Per-city metrics logged: `metrics/<city>_training.json`. |

**Guardrails**:
- Test: train 3 cities serial → train 3 cities parallel → output models identical (deterministic).
- Test: model files loadable by inference engine.
- Benchmark: 1 city 1 year → training time < 3 minutes. 50 cities serial → < 2.5 hours. 50 cities parallel (6 workers) → < 25 minutes.

---

### Phase 5: Inference — City Dispatcher
**Files**: `pipeline/inference/dispatcher.py`, `tests/test_dispatcher.py`

| Task | Detail |
|------|--------|
| 5.1 | `CityDispatcher(model_root)` — loads model registry (which cities have trained models). |
| 5.2 | `predict(city, snapshot_row)` — loads `models/<city>/*.pkl` on first call for that city, caches in memory. |
| 5.3 | Fallback: if city model missing, log warning and skip (do not use global fallback). |

**Guardrails**:
- Test: predict for city with model → returns decision. Predict for city without model → warning, no crash.
- Test: model caching — 1000 calls same city → load once only.

---

## 📋 ACCEPTANCE CRITERIA (Definition of Done)

- [ ] **Collector untouched**: `git diff` in `D:\dashbox` = empty after this refactor.
- [ ] **All existing tests pass**: 21/21 tests from Sprint 0-7 remain green.
- [ ] **New tests pass**: ingestion, feature SQL oracle, label per-city, training parallel, dispatcher.
- [ ] **RAM < 2 GB peak**: processing 1 year data for 1 city (measured with `tracemalloc` or `psutil`).
- [ ] **Incremental correct**: adding 1 day of data to existing 90 days → feature cache append produces identical result as full recompute.
- [ ] **Speed benchmark**: feature engineering 1 year 1 city < 30 seconds. Training 1 year 1 city < 3 minutes.
- [ ] **No data loss**: row count before = row count after (ingestion), feature row count = label row count.

---

## ⚠️ RISKS & MITIGATIONS

| Risk | Mitigation |
|------|------------|
| DuckDB dependency new to project | Pin version `duckdb>=1.0,<2.0`. Add to `requirements.txt`. |
| SQL window function edge cases (uneven intervals) | Test with synthetic gaps (30m, 2h, 8h) → verify NaN handling matches old behavior. |
| Incremental cache corruption | Keep `.parquet` + `.parquet.bak` on each write. Recovery = restore from `.bak`. |
| Parallel training OOM | `max_workers` auto-calculated from `psutil.virtual_memory().available // 2GB`. |
| Model proliferation (60 cities × 8 models = 480 files) | Organized directory `models/<city>/`. Cleanup script for stale models (>30 days unused). |

---

## 📎 DEPENDENCIES TO ADD

```
duckdb>=1.0,<2.0
pyarrow>=15.0          # (sudah ada via parquet, verify)
psutil>=5.9            # RAM monitoring & worker limit
```

---

**Prepared by**: Auditor Agent  
**Next step**: User approval → Developer execution phase-by-phase.
