# DashBox-ML Architecture v1.0 — Baseline Phase

> **Status**: DRAFT — pending discussion & approval  
> **Scope**: Feature engineering + baseline model training (LightGBM)  
> **Input**: `D:\dashbox\data\{city}.db` (51 SQLite DBs)  
> **Output**: Trained model artifact + aligned snapshot dataset

---

## 1. Problem Formulation

**Market**: Polymarket binary weather markets per city.  
**Types**: `HIGH` (will temp exceed bin X?) and `LOW` (will temp stay below bin X?).

### Candidate Formulations

| # | Approach | Target | Pros | Cons |
|---|----------|--------|------|------|
| A | **Regression** | Predict `actual_temp_c` | Continuous, interpretable, works for both HIGH/LOW | Need post-processing to bin probabilities |
| B | **Classification (bin-level)** | Predict `winning_bin` directly | Direct mapping to market structure | Less granular, HIGH/LOW need separate models or combined |
| C | **Binary per-bin** | For each bin, predict P(yes) | Exact match to market mechanics | 11× more models, data-hungry per bin |

**Draft recommendation**: **Approach A (Regression)** for baseline.  
- Train single model to predict `actual_temp_c` for a city+date.  
- Convert prediction to bin probabilities by comparing against each bin threshold.  
- Works for both HIGH and LOW markets simultaneously.

---

## 2. Pipeline Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌─────────────┐
│ 51 City DBs     │────►│   Aligner    │────►│ Feature Factory  │────►│  Dataset    │
│ (ticks, obs,    │     │ (join + res) │     │ (extract + eng)  │     │ (parquet)   │
│  forecasts)     │     │              │     │                  │     │             │
└─────────────────┘     └──────────────┘     └──────────────────┘     └──────┬──────┘
                                                                             │
                                                                             ▼
┌─────────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌─────────────┐
│  Trained Model  │◄────│  Trainer     │◄────│  Time-Split CV   │◄────│  Dataset    │
│  (lightgbm)     │     │ (lightgbm)   │     │  (walk-forward)  │     │             │
└─────────────────┘     └──────────────┘     └──────────────────┘     └─────────────┘
```

---

## 3. Module Breakdown

### 3.1 Aligner (`dashbox_ml/aligner/`)
**Goal**: Create `aligned_snapshots` — rows where tick, observation, and forecast exist within a small time window (e.g., ±2 minutes).

**Per-city process**:
1. Read `ticks`, `observations`, `forecast_snapshots`, `forecast_hourly`, `market_info`.
2. For each tick timestamp, find nearest observation (within `observation_window = 2 min`).
3. For each tick timestamp, find active forecast snapshot (latest `fetched_at` before tick).
4. Join with `market_info` to attach `condition_id`, `total_bins`, bin thresholds.
5. Output: `aligned_snapshots` table per city (or single global parquet).

**Schema draft**:
```
aligned_snapshots
- city_slug
- timestamp
- best_bid, best_ask, bid_depth, ask_depth
- temp_c, humidity, wind_kph, apparent_temp_c, ...
- ecmwf_peak, gfs_peak, icon_peak, forecast_age_hours
- target_date, market_type, condition_id, total_bins
- label_actual_temp_c (from resolutions, joined by target_date)
```

### 3.2 Label Generator (`dashbox_ml/labels/`)
**Goal**: Attach ground-truth labels to aligned snapshots.

**Labels**:
- `actual_temp_c`: from `resolutions` table (HIGH = MAX(obs), LOW = MIN(obs))
- `winning_bin`: from `resolutions.winning_bin`
- `bin_probabilities`: derived from `actual_temp_c` vs each bin threshold

### 3.3 Feature Factory (`dashbox_ml/features/`)
**Goal**: Transform raw aligned data into model-ready features.

**Feature categories**:

#### A. Price Features
- `mid_price` = (best_bid + best_ask) / 2
- `spread` = best_ask - best_bid
- `spread_bps` = spread / mid_price
- `price_velocity` = delta mid_price over last N ticks
- `price_acceleration` = delta of velocity
- `book_imbalance` = bid_depth / (bid_depth + ask_depth)
- `trading_intensity` = ticks per minute (rolling)

#### B. Weather Features
- `temp_c` (latest obs)
- `temp_delta_1h`, `temp_delta_3h`, `temp_delta_6h`
- `humidity`, `wind_kph`, `apparent_temp_c`
- `dew_point_delta` = temp_c - apparent_temp_c
- `observation_recency` = minutes since last obs

#### C. Forecast Features
- `ecmwf_peak`, `gfs_peak`, `icon_peak`
- `forecast_age_hours`
- `forecast_error_ecmwf` = ecmwf_peak - temp_c
- `forecast_consensus` = mean(ecmwf, gfs, icon)
- `forecast_spread` = max(peak) - min(peak)
- `forecast_trend` = delta consensus vs earlier snapshot

#### D. Cross Features
- `price_weather_corr` = correlation(price_velocity, temp_delta) over window
- `mkt_temp_distance` = |mid_price - (temp_c / max_temp)| — rough heuristic
- `time_to_close` = hours until market end_date

#### E. Temporal Features
- `hour_of_day`, `day_of_week`
- `is_weekend`
- `hours_since_market_open`
- `hours_until_market_close`

### 3.4 Training (`dashbox_ml/training/`)
**Goal**: Train LightGBM baseline with proper time-series CV.

**CV Strategy** (critical for time-series):
- **No random shuffle**. Data must be chronological.
- **Walk-forward validation**: Train on [t0, t_split], validate on [t_split+1, t_split+N].
- Multiple splits: 50%, 60%, 70%, 80% of data for training.

**Model config (draft)**:
```python
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
}
```

**Metrics**:
- RMSE (primary) — how far from actual temp
- MAE — robust to outliers
- Binned accuracy — % of time predicted bin == actual winning bin

---

## 4. Data Flow & Storage

| Stage | Format | Location |
|-------|--------|----------|
| Raw | SQLite | `D:\dashbox\data\*.db` |
| Aligned | Parquet | `D:\DashBox-ML\data\aligned\{city}.parquet` |
| Featured | Parquet | `D:\DashBox-ML\data\featured\{city}.parquet` |
| Model | Pickle/JSON | `D:\DashBox-ML\models\baseline_v1.pkl` |

---

## 5. Open Questions (Need Your Input)

1. **Problem formulation**: Regression (predict temp) vs Classification (predict winning bin)?  
   → Draft: Regression. Confirm?

2. **Model scope**: Per-city model or single global model?  
   → Draft: Start per-city (51 models). Easier to debug. Global can come later. Confirm?

3. **Feature store**: Recompute features every run or cache featured parquet?  
   → Draft: Cache featured parquet. Aligner runs once per "batch", Feature Factory reads aligned + writes featured. Confirm?

4. **Training frequency**: One-shot baseline on existing data, then daily retrain?  
   → Draft: One-shot now on 2-3 days data for skeleton. Daily retrain hook for later. Confirm?

5. **Inference target**: Predict `actual_temp_c` → convert to bin edge? Or predict probability for each bin directly?  
   → Draft: Predict temp, then derive bin probabilities post-hoc. Confirm?

---

## 6. Tech Stack

| Component | Choice |
|-----------|--------|
| Language | Python 3.11 |
| ML Framework | LightGBM |
| Data Processing | pandas, numpy |
| Storage | Parquet (pyarrow) |
| Config | YAML |
| Tests | pytest |
| Notebook | Jupyter (exploration) |

---

**Next step**: Approve/discus architecture → scaffold skeleton code → implement Aligner v1 → implement Feature Factory v1 → train first baseline.
