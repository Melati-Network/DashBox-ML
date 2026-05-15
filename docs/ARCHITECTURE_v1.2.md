# DashBox-ML Architecture v1.2 — Phase 1.5 (Multi-Task + Fusion)

> **Status**: ACTIVE  
> **Scope**: Multi-task training, decision fusion engine, walk-forward CV, per-city toggle, structured logging  
> **Version**: v1.1.0 (tagged)  
> **Input**: `D:\dashbox\data\{city}.db` (51 SQLite DBs)  
> **Output**: 7 trained models + fused trading decisions + backtest report

---

## 1. Pipeline Overview

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  51 City    │───►│  Aligner    │───►│  Label      │───►│  Feature    │───►│  Multi-     │
│   DBs       │    │  (as-of)    │    │  Generator  │    │  Factory    │    │  Trainer    │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘    └──────┬──────┘
                                                                                     │
                                                                                     ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Backtest   │◄───│  Backtest   │◄───│  Decisions  │◄───│   Fusion    │◄───│  Registry   │
│  Report     │    │  Engine     │    │  (parquet)  │    │  Engine     │    │  (JSON)     │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

---

## 2. Model Zoo (7 Models)

| Model | Type | Target | Status | Guard |
|-------|------|--------|--------|-------|
| M1 | Regression | `label_actual_temp_c` | ✅ Enabled | — |
| M2 | Multiclass | `winning_bin` | ✅ Enabled | — |
| M3 | Regression | `label_realized_return_2h` | ⏸️ Disabled | ≥15 days data |
| M4 | Binary | `label_prob_positive` | ✅ Enabled | — |
| M5 | Multiclass | `label_regime` | ✅ Enabled | — |
| M6 | Binary | `label_is_winning` | ✅ Enabled | — |
| M7 | Binary | `label_is_impossible` | ✅ Enabled | — |
| M8 | Multiclass | `label_return_2h_sign` | ✅ Enabled | — |

**LabelEncoder**: M2, M5, M8 encode non-contiguous labels to [0, N-1] during training. Encoder saved to `<model>_label_encoder.pkl`.

---

## 3. Training

### 3.1 CV Strategy

| Data Span | Strategy | Folds |
|-----------|----------|-------|
| < 14 days | Time split (70/30) | 1 |
| 15–79 days | Walk-forward, adaptive train window | 1 → fallback to time split |
| ≥ 80 days | Walk-forward, true rolling window | 2+ |

**Adaptive window formula**:
```
train_days = min(60, max(7, data_span - test_days - 1))
```

**Purged walk-forward**: Each fold's train set excludes all previous test data to prevent leakage.

### 3.2 Per-City Toggle

Config: `training.model_scope = "global" | "per_city"`

- **global** (default): Single model trained on all cities combined.
- **per_city**: Separate model per city. Cities with < 50 rows auto-skipped.

⚠️ Per-city inference not yet supported by FusionEngine (raises `NotImplementedError`).

---

## 4. Inference & Fusion

### 4.1 Multi-Model Inference

`MultiModelInference` loads all `is_active=1` models from `registry.json` and generates per-row predictions.

### 4.2 Fusion Strategy

```
fusion_score = m1_edge
  × (M4_prob_positive  if ≥ threshold else 0)
  × (1 + M6_is_winning × weight)
  × (M8_positive_sign  if class == max else 0)
  × (1 + M2_match × weight)
```

**Risk filters** (set score to -999):
- M7 impossible > 0.5
- spread > 15% or depth < 100

**Final decision**: `BUY_YES` if `fusion_score ≥ threshold` (default 0.08).

### 4.3 Signal Selectivity

With 2 days of data:
- Total rows: ~20,868
- After M1 edge: ~8,986
- Blocked by M4: ~11,040
- Blocked by M8: ~8,321
- Blocked by M7: ~14,648
- Blocked by spread/depth: ~16,338
- Final BUY_YES: ~56

Target at scale (30+ days): 10–50 signals/day across 51 cities.

---

## 5. Data Flow & Storage

| Stage | Format | Location |
|-------|--------|----------|
| Raw | SQLite | `D:\dashbox\data\*.db` |
| Aligned | Parquet | `data/aligned/aligned_snapshots.parquet` |
| Labels | Parquet | `data/labels/labels.parquet` |
| Featured | Parquet | `data/featured/featured_v1.parquet` |
| Decisions | Parquet | `data/decisions/decisions_v1.parquet` |
| Backtest | Parquet + JSON | `data/backtest/backtest_v1.parquet` |
| Models | Pickle + JSON | `models/baseline_v1/*.pkl` |
| Registry | JSON | `models/baseline_v1/registry.json` |
| Logs | JSONL | `logs/pipeline_YYYYMMDD_HHMMSS.jsonl` |
| Signal Breakdown | JSON | `data/decisions/signal_breakdown.json` |

---

## 6. Imputation Consistency

Training: fill NaN with **median per feature** (stored in `<model>_imputation.json`).
Inference: fill NaN with **training median** (loaded from JSON, fallback to 0).

This ensures train/inference consistency and prevents distribution shift.

---

## 7. Backtest Out-of-Sample

| CV Used | OOS Period |
|---------|-----------|
| Time split | Last 30% of decisions |
| Walk-forward (≥2 folds) | Last `rolling_test_days` before data end |

Backtest NEVER uses train-set decisions (lookahead bias guard).

---

## 8. Tech Stack

| Component | Choice |
|-----------|--------|
| Language | Python 3.14 |
| ML Framework | LightGBM |
| Data Processing | pandas, numpy |
| Storage | Parquet (pyarrow) |
| Config | YAML |
| Tests | pytest |
| Logging | JSONL structured logs |

---

## 9. Known Limitations

1. **Rolling windows are count-based**, not time-based (`window_map = {"1h": 10, ...}`).
2. **M2 winning_bin** performance is poor with < 30 days (24 classes, data-hungry).
3. **Per-city inference** not yet supported by FusionEngine.
4. **M6/M7 AUC suspiciously high** (~0.94) on 2-day data — will re-evaluate at 30+ days.
5. **Time split by row count**, not timestamp — acceptable for < 7 days.
