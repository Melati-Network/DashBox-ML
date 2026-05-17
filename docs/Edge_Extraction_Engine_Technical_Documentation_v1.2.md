# Edge Extraction Engine (EEE) — Technical Documentation
## DashBox Aggregator v2.0 & Machine Learning Architecture

**Version:** 1.2.0  
**Date:** 2026-05-14  
**Classification:** Internal Technical Reference  
**Status:** Data Collection Phase — Design Finalization

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Philosophy & Paradigm Shift](#2-philosophy--paradigm-shift)
3. [Hybrid Strategy: Time-Boxed + Hold-to-Resolve](#3-hybrid-strategy-time-boxed--hold-to-resolve)
4. [System Architecture Overview](#4-system-architecture-overview)
5. [Data Layer Specification](#5-data-layer-specification)
6. [Time-Series Alignment Engine](#6-time-series-alignment-engine)
7. [Feature Engineering (2000+ Dimensions)](#7-feature-engineering-2000-dimensions)
8. [Machine Learning Layer: 9-Label Multi-Task](#8-machine-learning-layer-9-label-multi-task)
9. [Edge Detection & Decision Matrix](#9-edge-detection--decision-matrix)
10. [Execution Layer: Spread, Slippage & Liquidity](#10-execution-layer-spread-slippage--liquidity)
11. [Risk Management & Execution](#11-risk-management--execution)
12. [Aggregated Database Schema](#12-aggregated-database-schema)
13. [Training Pipeline & MLOps](#13-training-pipeline--mlops)
14. [Evaluation Metrics (PnL-Based)](#14-evaluation-metrics-pnl-based)
15. [Roadmap & Implementation Phases](#15-roadmap--implementation-phases)
16. [Appendix A: SQL Query Library](#16-appendix-a-sql-query-library)
17. [Appendix B: Mathematical Formulas](#17-appendix-b-mathematical-formulas)
18. [Appendix C: Glossary](#18-appendix-c-glossary)

---

## 1. Executive Summary

### 1.1 Purpose

This document defines the architecture, technical specification, and implementation roadmap for the **Edge Extraction Engine (EEE)**, a machine learning system designed to discover and exploit market inefficiencies in Polymarket temperature prediction markets.

**Critical Distinction:** This is NOT a weather forecasting system. It is a **financial edge detection system** that uses weather data as one of many input signals to predict **price movements** (returns) across 51 cities and thousands of probability bins. More precisely, it is a **behavioral prediction engine** that forecasts how other market participants (bots) will react to weather information.

### 1.2 Current Status: Data Collection Phase

The system is currently in **Phase 0: Data Collection**. DashBox v1.0.1 is actively collecting:
- Order book ticks (sub-second) for 51 cities
- Weather observations every 5 minutes
- Forecast snapshots every 3 hours (ECMWF + GFS + ICON)
- End-of-day and mid-day resolutions

**Target:** 3–6 months of continuous data before full ML deployment. Minimum viable dataset: 60 days for initial training, 30 days for validation.

### 1.3 Key Principles

| Principle | Description |
|-----------|-------------|
| **Probability Flow, Not Exact Prediction** | We trade the *direction of probability redistribution* across bins, not the exact temperature. |
| **Return as Label** | ML models predict `return_2h`, `return_4h`, and `sharpe`, not `temperature_c`. |
| **Combinatorial Discovery** | The system generates 2,000+ features automatically and learns non-linear interactions humans cannot conceive. |
| **Per-Bin, Per-City, Per-Time** | Every observation triggers a recalculation of edge across ~510 bin-city combinations. |
| **Hybrid Exit Strategy** | Default: time-boxed 2–4 hours. Extended hold only when confidence > threshold. |
| **Premier City Focus** | High-volume premier cities (NYC, Chicago, London) provide richer behavioral data and more predictable bot patterns than secondary cities. |
| **Behavioral Prediction** | We do not predict weather; we predict *how other bots will react* to weather information. |

### 1.4 Expected Performance (Realistic Targets)

| Metric | Conservative | Realistic | Optimistic |
|--------|-------------|-----------|------------|
| MAE Tmax | 0.8–1.2°C | 0.5–0.8°C | 0.3–0.5°C |
| Calibration (Brier) | 0.18–0.25 | 0.12–0.18 | 0.08–0.12 |
| Gross Winrate (Blended) | 55–60% | **62–68%** | 70–75% |
| High-Confidence Subset | 70–75% | **75–82%** | 85–90% |
| Net EV / Trade | 1–3% | **3–6%** | 6–10% |
| Sharpe (monthly) | 0.5–1.0 | **1.0–1.5** | 1.5–2.5 |
| Max Drawdown | 20–30% | 15–25% | 10–20% |
| Profit Factor | 1.2–1.4 | **1.5–1.8** | 2.0+ |

**Critical Note:** Targeting 80% blended winrate is dangerous and indicates overfitting. Elite performance is 65% blended winrate with high expectancy and profit factor, not 80% with low frequency.

---

## 2. Philosophy & Paradigm Shift

### 2.1 The Old Paradigm (Wrong)

```
Question: "What will the temperature be?"
Answer: "32.5°C"
Action: Buy YES 32, hold until resolution
Risk: Boundary effect (32.5 -> round 33), heat burst, sudden storm
```

### 2.2 The New Paradigm (Correct)

```
Question: "Which bin will experience probability inflow in the next 2–4 hours?"
Answer: "Bin 33 will reprice from 0.15 -> 0.40 as the market realizes the forecast was wrong"
Action: Buy YES 33 at 0.15, sell at 0.38 within 3 hours
Risk: Time decay, illiquidity, bot front-running
```

### 2.3 Information Evolution Theory

Market price is a **Bayesian belief distribution** over temperature outcomes. When new information arrives (observation, forecast update, midday elimination), the distribution is updated. The market is often **slow** to update because:

1. Most participants rely on stale forecast data.
2. Bots may not ingest real-time observational data.
3. Human traders react emotionally to weather news.
4. Liquidity constraints prevent instant repricing.

**Our edge is speed and combinatorial depth:** we process 2,000+ feature interactions sub-minute to detect mispricings before the market corrects.

### 2.4 The Three Layers of Edge

| Layer | Description | Example |
|-------|-------------|---------|
| **Information Edge** | We have better/faster data. | Observation shows 32°C at 10am while market still prices 34°C from 00z forecast. |
| **Analytical Edge** | We process data better. | We know cloud cover 85% + solar radiation 200 W/m2 means no heat build-up, while market only sees "32°C". |
| **Behavioral Edge** | We exploit market psychology. | Market overreacts to "heatwave" headlines; we fade the overreaction using climatology baseline. |

### 2.5 Game Theory: Predicting Bot Behavior (Level 3)

**Key Insight:** We do not trade against the weather. We trade against *other bots' interpretation of the weather.*

Polymarket weather markets are dominated by automated systems. The competitive landscape:

| Level | Bot Type | Strategy | Edge Window |
|-------|----------|----------|-------------|
| **Level 1** | Forecast Arbiters | Compare ECMWF/NOAA vs market price | 5–30 min |
| **Level 2** | Observational Traders | React to NOAA updates, midday resolves | 15–60 min |
| **Level 3** | Behavioral Predictors | Predict how L1/L2 bots will reprice | 30 min – 4 hours |

**EEE operates at Level 3.** We predict the *reaction function* of other bots:
- Bot A triggers on ECMWF update (every 6/12h) -> reprice within 3 min
- Bot B triggers on NOAA observation (8am, 11am, 2pm) -> reprice within 8 min
- Bot C triggers on price momentum (>10% move) -> FOMO entry
- Bot D triggers on midday resolution -> panic sell impossible bins

**Our model learns these trigger-response patterns from historical tick data.** We front-run the collective behavior of Level 1/2 bots by detecting their activation signals before they fully reprice.

### 2.6 Keynesian Beauty Contest

> "It is not a case of choosing those [faces] which, to the best of one's judgment, are really the prettiest, nor even those which average opinion genuinely thinks the prettiest. It is about anticipating what average opinion expects average opinion to be."

In Polymarket weather:
- **Not:** "What will the temperature be?"
- **But:** "What will the average bot think the temperature will be?"
- **And:** "What will the average bot think the average bot thinks?"

This recursive reasoning is why **premier cities** (high bot density) are superior to secondary cities. More bots = more predictable collective behavior = richer data for behavioral prediction.

---

## 3. Hybrid Strategy: Time-Boxed + Hold-to-Resolve

### 3.1 The Core Tension

Two strategies exist in tension:

| Strategy | Time Horizon | Risk | Reward | Best For |
|----------|-------------|------|--------|----------|
| **Time-Boxed (EEE)** | 2–4 hours | Time decay, missed resolve | Consistent, compoundable | Most trades (80%) |
| **Hold-to-Resolve (Hermes)** | 12–24 hours | Boundary effect, black swan | Higher payout, certainty | High-confidence only (20%) |

**Resolution:** Use both. Default = time-boxed. Extend = only when confidence exceeds threshold.

### 3.2 Confidence Thresholds for Hold Extension

```python
def determine_hold_time(state, predictions):
    # Default: time-boxed exit
    hold_time = 2  # hours
    strategy = "TIME_BOXED"
    
    # Check for hold-to-resolve conditions
    if (predictions['is_winning'] > 0.85 and
        predictions['is_impossible'] < 0.10 and
        predictions['prob_positive'] > 0.80 and
        state['hours_to_resolve'] > 6 and
        state['spread_pct'] < 0.08):
        
        # HIGH CONFIDENCE: Bin ini akan menang, harga masih naik trend
        hold_time = min(state['hours_to_resolve'], 8)
        strategy = "EXTENDED_HOLD"
    
    # Check for early exit (Hermes impossible signal)
    if predictions['is_impossible'] > 0.90:
        hold_time = 0
        strategy = "FORCE_EXIT"
    
    return hold_time, strategy
```

### 3.3 Decision Matrix: 4 Possible Outcomes

| Scenario | is_winning | is_impossible | return_2h | Decision | Hold Time |
|----------|-----------|--------------|-----------|----------|-----------|
| **Strong Momentum + Fundamental** | > 0.85 | < 0.10 | > +0.15 | BUY + EXTEND HOLD | 4–8h |
| **Momentum Only** | 0.40–0.60 | < 0.10 | > +0.15 | BUY + TIME BOXED | 2h |
| **Weak Signal** | 0.40–0.60 | < 0.10 | +0.05–0.15 | SMALL SIZE or HOLD | 2h or skip |
| **Impossible / Trap** | Any | > 0.90 | Any | FORCE EXIT / NO TRADE | 0h |
| **Reverse Regime** | < 0.30 | < 0.10 | < -0.05 | NO TRADE | — |

### 3.4 Risk of Extended Hold

Extended hold introduces **boundary risk** and **black swan exposure**:

```
Skenario Extended Hold:
  10:00 — Beli YES 33 @ 0.35. is_winning = 0.88. Hold extended 6 jam.
  12:00 — Harga naik ke 0.65. Floating profit +85%.
  13:30 — Heat burst tiba-tiba. Suhu spike 33.5°C.
  14:00 — Harga YES 33 crash ke 0.15 (market now fears 34°C).
  23:00 — Resolve: Tmax = 32.8°C -> round 33°C. YES 33 = 1.0.
  
  Result: Kalau hold sampai resolve = menang besar.
  Tapi kalau panic exit jam 14:00 = loss besar.
  
  Psikologis: Floating profit 85% -> -60% = devastating.
```

**Mitigasi Extended Hold:**
1. **Trailing stop:** Kalau harga turun 15% dari peak, exit immediately.
2. **Max extended hold:** 8 jam (tidak pernah sampai resolve untuk Tmax).
3. **Size reduction:** Extended hold = 50% size dari time-boxed trade.
4. **Midday check:** Kalau midday resolve eliminate bin di atas/bawah, re-evaluate.

### 3.5 Philosophical Stance

**Default = Time-Boxed. Extended Hold = Privilege, Not Right.**

Time-boxed adalah strategi yang **always works** karena:
- Exit sebelum resolve = boundary risk eliminated
- Profit dari perjalanan harga = tidak peduli rounding
- Capital turnover tinggi = compound lebih cepat
- Drawdown terkontrol = psikologis stabil

Extended hold hanya untuk:
- Signal fundamental sangat kuat (is_winning > 85%)
- Market microstructure mendukung (spread tipis, depth tebal)
- Trader punya experience dan mental untuk handle volatility

**Rekomendasi untuk fase data collection:**
- 0–60 hari: **100% time-boxed.** Jangan pernah extended hold.
- 60–120 hari: **90% time-boxed, 10% extended hold** (high confidence only).
- 120+ hari: **80% time-boxed, 20% extended hold** (setelah model validated).

---

## 4. System Architecture Overview

### 4.1 High-Level Diagram

```
INPUT LAYER: DashBox Per-City SQLite (51 databases)
  observations (5-min) | forecast_snapshots (3hr) | ticks (sub-sec) | resolutions (end-of-day)
         |
         v
ALIGNER MODULE (Time-Series Fusion)
  -> As-of join: obs + forecast + ticks aligned to single timeline
  -> Lag detection: cross-correlation (0-60 min windows)
  -> Snapshot generation: one row per (timestamp, city, bin)
         |
         v
FEATURE FACTORY (Automated Generation)
  -> Raw weather: 50 features
  -> Derived weather: 200 features
  -> Market microstructure: 100 features
  -> Cross-interactions: 1,000+ features (auto-generated)
  -> Temporal/contextual: 50 features
  -> Total state vector: ~2,000 dimensions
         |
         v
ML LAYER (9-Label Multi-Task)
  PRIMARY (Trading):
    -> realized_return_1h, realized_return_2h, realized_return_4h
    -> prob_positive, max_drawdown_2h, regime
  AUXILIARY (Hermes Fusion):
    -> is_winning, is_impossible, return_2h_sign
         |
         v
HYBRID DECISION ENGINE
  -> HERMES OVERRIDE: is_impossible -> FORCE_EXIT
  -> EEE PRIMARY: return_2h + regime -> BUY/HOLD
  -> CONFIDENCE FUSION: is_winning -> EXTEND_HOLD or TIME_BOXED
         |
         v
EXECUTION & RISK LAYER
  -> Liquidity filter (depth > $100, spread < 15%)
  -> Slippage estimation (size vs depth)
  -> Order type selection (market vs limit vs TWAP)
  -> Kelly sizing (fractional, capped)
  -> Time stop (default 2h, extended max 8h)
  -> Trailing stop (15% from peak for extended hold)
  -> Drawdown circuit breaker (daily max -10%)
         |
         v
AGGREGATED STORE (DuckDB / SQLite)
  aligned_snapshots | edge_matrix | backtest_results | model_registry
```

### 4.2 Data Flow Per Observation Cycle

```
Every 5 minutes (observation trigger):
  1. Fetch latest observations for 51 cities
  2. For each city:
     a. Load latest forecast snapshot (as-of)
     b. Load latest ticks for all bins (as-of)
     c. Generate 2,000+ feature vector per bin
     d. Run ML inference: 9 labels
     e. HERMES OVERRIDE: Check is_impossible -> FORCE_EXIT if true
     f. EEE PRIMARY: Calculate edge vs market price (NET, after costs)
     g. CONFIDENCE FUSION: is_winning > 0.85 -> EXTEND_HOLD
     h. Filter: liquidity, spread, slippage, daily drawdown limit
     i. Rank all (city, bin) by EV
     j. Emit top-N signals to execution layer
  3. Log all decisions to edge_matrix
```

---

## 5. Data Layer Specification

### 5.1 Input Sources (DashBox v1.0.1)

| Source | Table | Frequency | Schema Key Fields |
|--------|-------|-----------|-------------------|
| **Observations** | `observations` | 5 min | `timestamp, temp_c, humidity, wind_kph, cloudcover, shortwave_radiation, precipitation, pressure_msl` |
| **Forecast Snapshots** | `forecast_snapshots` | 3 hr | `fetched_at, target_date, ecmwf_peak, gfs_peak, icon_peak, peak_hour, run_hour, age_hours` |
| **Forecast Hourly** | `forecast_hourly` | 3 hr (24 rows) | `snapshot_id, hour, ecmwf_temp, gfs_temp, icon_temp` |
| **Market Ticks** | `ticks` | Sub-second | `timestamp, token_id, bin, side, best_bid, best_ask, bid_depth, ask_depth` |
| **Resolutions** | `resolutions` | End-of-day | `target_date, winning_bin, actual_temp_c, best_forecast_error` |
| **Midday Resolutions** | `midday_resolutions` | Every 30 min | `bin, outcome (0=lost, 1=won)` |
| **Climatology** | `climatology` | Static (annual refresh) | `city, month, mean_tmax, std_tmax, p90_tmax, p10_tmax` |

### 5.2 Required Data Enhancements (P0)

| Enhancement | Priority | Implementation | Impact |
|-------------|----------|----------------|--------|
| Add `cloudcover`, `shortwave_radiation_instant`, `precipitation`, `pressure_msl` to `observations` | **P0** | Modify `observation_adapter.py` Open-Meteo URL | Explains Tmax dynamics |
| Add `run_hour`, `age_hours` to `forecast_snapshots` | **P0** | Parse Open-Meteo response metadata | Uncertainty calibration |
| Create `climatology` table | **P1** | Fetch Open-Meteo Historical API (10–20 years) | Prior probability baseline |
| Add `obs_fetch_time`, `ws_receive_time`, `db_write_time` latency logging | **P1** | Modify `collector.py` and `ws_adapter.py` | Lag analysis accuracy |

### 5.3 Open-Meteo URL Enhancement (P0)

Current URL only fetches `temperature_2m,relative_humidity_2m,wind_speed_10m`.

**Enhanced URL:**
```
GET https://api.open-meteo.com/v1/forecast
  ?latitude={lat}&longitude={lon}
  &current=temperature_2m,relative_humidity_2m,wind_speed_10m,
           cloudcover,shortwave_radiation_instant,
           precipitation,rain,showers,pressure_msl
  &timezone=UTC
```

---

## 6. Time-Series Alignment Engine

### 6.1 Problem Statement

Three data streams with different frequencies must be fused into a single analytical timeline:

| Stream | Frequency | Timestamp Precision |
|--------|-----------|---------------------|
| Ticks | Event-driven (sub-second) | Microsecond |
| Observations | 5 minutes | Second |
| Forecasts | 3 hours | Second |

### 6.2 Alignment Method: As-Of Join (Backward)

For every tick, find the **most recent** observation and forecast that occurred **before or at** the tick timestamp.

```sql
-- Pseudocode for aligned snapshot per tick
SELECT 
    t.timestamp AS tick_timestamp,
    t.city,
    t.bin,
    t.best_bid,
    t.best_ask,
    
    -- Most recent observation (as-of)
    o.temp_c AS obs_temp,
    o.cloudcover AS obs_cloud,
    o.shortwave_radiation AS obs_radiation,
    o.precipitation AS obs_precip,
    o.pressure_msl AS obs_pressure,
    julianday(t.timestamp) - julianday(o.timestamp) AS obs_lag_minutes,
    
    -- Most recent forecast snapshot (as-of)
    f.ecmwf_peak,
    f.gfs_peak,
    f.icon_peak,
    f.forecast_consensus,
    f.forecast_disagreement,
    f.run_hour,
    f.age_hours,
    julianday(t.timestamp) - julianday(f.fetched_at) AS forecast_lag_hours,
    
    -- Hourly forecast for current hour
    fh.ecmwf_temp AS ecmwf_hourly,
    fh.gfs_temp AS gfs_hourly,
    fh.icon_temp AS icon_hourly,
    
    -- Climatology baseline
    c.mean_tmax AS clim_mean,
    c.std_tmax AS clim_std

FROM ticks t
LEFT JOIN observations o 
    ON o.city = t.city 
    AND o.timestamp = (
        SELECT MAX(timestamp) FROM observations 
        WHERE city = t.city AND timestamp <= t.timestamp
    )
LEFT JOIN forecast_snapshots f
    ON f.city = t.city
    AND f.fetched_at = (
        SELECT MAX(fetched_at) FROM forecast_snapshots
        WHERE city = t.city AND fetched_at <= t.timestamp
    )
LEFT JOIN forecast_hourly fh
    ON fh.snapshot_id = f.id
    AND fh.hour = CAST(strftime('%H', t.timestamp, t.tz_offset || ' hours') AS INTEGER)
LEFT JOIN climatology c
    ON c.city = t.city
    AND c.month = CAST(strftime('%m', t.timestamp) AS INTEGER);
```

### 6.3 Lag Detection Engine

Cross-correlation between weather changes and price changes to measure **market reaction delay**.

```python
import pandas as pd
import numpy as np

def calculate_lag(df, city, bin, event_col, price_col, max_lag=60):
    df['event_delta'] = df[event_col].diff()
    df['price_delta'] = df[price_col].diff()
    correlations = []
    for lag in range(0, max_lag + 1):
        corr = df['event_delta'].corr(df['price_delta'].shift(-lag))
        correlations.append(corr)
    best_lag = np.argmax(correlations)
    return best_lag, correlations[best_lag]
```

**Expected Output:**

| City | Event Type | Best Lag (min) | Correlation | Interpretation |
|------|-----------|----------------|-------------|--------------|
| New York | obs_temp_delta | 8 | 0.72 | Market reacts in ~8 minutes |
| London | forecast_peak_change | 45 | 0.61 | Market slow to trust ECMWF |
| Jakarta | midday_resolve | 2 | 0.89 | Midday resolve instantly absorbed |

---

## 7. Feature Engineering (2000+ Dimensions)

### 7.1 Feature Taxonomy

#### Tier 1: Raw Weather (50 features)

| Feature | Source | Description |
|---------|--------|-------------|
| `obs_temp` | observations | Current temperature (C) |
| `obs_humidity` | observations | Relative humidity (%) |
| `obs_wind_kph` | observations | Wind speed (km/h) |
| `obs_cloudcover` | observations | Cloud cover (%) — P0 |
| `obs_radiation` | observations | Shortwave radiation (W/m2) — P0 |
| `obs_precipitation` | observations | Precipitation (mm) — P0 |
| `obs_pressure` | observations | Sea level pressure (hPa) — P0 |
| `fc_ecmwf_peak` | forecast_snapshots | ECMWF daily max prediction |
| `fc_gfs_peak` | forecast_snapshots | GFS daily max prediction |
| `fc_icon_peak` | forecast_snapshots | ICON daily max prediction |
| `fc_consensus` | derived | Mean of 3 models |
| `fc_disagreement` | derived | Std of 3 models (uncertainty proxy) |
| `fc_age_hours` | forecast_snapshots | Hours since model run — P0 |
| `fc_run_hour` | forecast_snapshots | 00, 06, 12, or 18 UTC — P0 |

#### Tier 2: Derived Weather (200 features)

| Feature | Formula | Interpretation |
|---------|---------|----------------|
| `delta_obs_fc` | `obs_temp - fc_consensus` | Reality vs model gap |
| `delta_obs_bin` | `obs_temp - bin_threshold` | Reality vs market threshold |
| `delta_fc_bin` | `fc_consensus - bin_threshold` | Forecast vs threshold |
| `obs_velocity_1h` | `(obs_now - obs_1h_ago) / 1.0` | Temperature trend (C/h) |
| `obs_velocity_3h` | `(obs_now - obs_3h_ago) / 3.0` | Smoothed trend |
| `obs_acceleration` | `obs_velocity_now - obs_velocity_1h_ago` | Rate of change of trend |
| `fc_trend_3h` | `fc_current - fc_3h_ago` | Forecast revision direction |
| `fc_reliability` | `1 / (1 + fc_disagreement)` | Higher = models agree |
| `heat_budget_proxy` | `obs_radiation * (1 - obs_cloud/100) - obs_wind * 0.5` | Estimated surface heating |
| `climatology_zscore` | `(obs_temp - clim_mean) / clim_std` | How unusual is this temperature? |
| `climatology_percentile` | `norm.cdf(climatology_zscore)` | Historical rarity |
| `precip_cooling_signal` | `obs_precipitation * (obs_temp - 25)` | Rain on hot day = cooling |
| `pressure_trend_6h` | `obs_pressure - obs_pressure_6h_ago` | Falling pressure = front incoming |

#### Tier 3: Market Microstructure (100 features)

| Feature | Formula | Interpretation |
|---------|---------|----------------|
| `market_prob` | `best_bid_yes` or `(best_bid + best_ask) / 2` | Market-implied probability |
| `spread_pct` | `(best_ask - best_bid) / mid_price` | Cost + uncertainty proxy |
| `depth_imbalance` | `(bid_depth - ask_depth) / (bid_depth + ask_depth)` | Sentiment (-1 = bearish, +1 = bullish) |
| `price_velocity_1h` | Slope of price over 1 hour | Momentum |
| `price_acceleration` | Change in price_velocity | Acceleration/deceleration |
| `price_volatility_1h` | Std dev of price over 1 hour | Uncertainty |
| `ticks_per_minute` | Count of ticks in last 60s | Activity level |
| `volume_proxy` | `SUM(size * price)` from last 100 ticks | Estimated flow |
| `last_trade_size` | Size of most recent fill | Whale signal |
| `bid_ask_ratio` | `bid_depth / ask_depth` | Liquidity asymmetry |
| `market_implied_vol` | `spread_pct * sqrt(hours_to_resolve)` | Time-decay adjusted uncertainty |
| `price_vs_fc` | `market_prob - norm_cdf((fc_consensus - bin) / fc_sigma)` | Market vs forecast gap |
| `price_vs_obs` | `market_prob - norm_cdf((obs_temp - bin) / obs_sigma)` | Market vs reality gap |

#### Tier 4: Cross-Interactions (1000+ features — Auto-Generated)

These are generated via **symbolic regression** or **deep feature synthesis**.

| Feature | Formula | Hypothesis |
|---------|---------|------------|
| `obs_vel_x_price_lag` | `obs_velocity_1h * price_velocity_1h` | Weather momentum x market momentum |
| `fc_disagreement_x_spread` | `fc_disagreement * spread_pct` | Model uncertainty x market uncertainty |
| `cloud_x_radiation_x_fc_age` | `obs_cloudcover * obs_radiation * fc_age_hours` | Old forecast + cloudy = very unreliable |
| `clim_zscore_x_depth_imb` | `climatology_zscore * depth_imbalance` | Extreme weather + market conviction |
| `pressure_drop_x_price` | `pressure_trend_6h * market_prob` | Front incoming but market hasn't priced |
| `precip_x_obs_temp_x_bin` | `obs_precipitation * obs_temp * (obs_temp - bin)` | Rain + hot + above bin = impossible |
| `sin_hour_x_radiation` | `sin(2pi * hour/24) * obs_radiation` | Diurnal cycle interaction |
| `fc_age_squared_x_cloud` | `fc_age_hours^2 * obs_cloudcover` | Non-linear decay of forecast value |

#### Tier 5: Temporal / Contextual (50 features)

| Feature | Formula | Interpretation |
|---------|---------|----------------|
| `hour_sin` | `sin(2pi * hour / 24)` | Time of day (cyclic) |
| `hour_cos` | `cos(2pi * hour / 24)` | Time of day (cyclic) |
| `day_of_year_sin` | `sin(2pi * doy / 365)` | Season (cyclic) |
| `days_to_resolve` | `resolve_date - today` | Time decay |
| `is_weekend` | `weekday IN (6,7)` | Lower liquidity |
| `is_morning` | `hour BETWEEN 6 AND 12` | Forecast uncertainty highest |
| `is_afternoon` | `hour BETWEEN 12 AND 18` | Tmax window |
| `days_since_rain` | Days since `obs_precipitation > 0` | Soil moisture / evaporative cooling |
| `consecutive_obs_same` | Count of identical obs readings | Stuck sensor or real plateau |
| `forecast_update_count_today` | Count of forecast snapshots today | Volatility of model confidence |

### 7.2 Automated Feature Generation Code

```python
import featuretools as ft

es = ft.EntitySet(id="weather_market")

es = es.add_dataframe(
    dataframe_name="snapshots",
    dataframe=df_snapshots,
    index="snapshot_id",
    time_index="timestamp"
)

feature_matrix, feature_defs = ft.dfs(
    entityset=es,
    target_dataframe_name="snapshots",
    agg_primitives=["mean", "std", "max", "min", "trend", "count"],
    trans_primitives=[
        "add_numeric", "multiply_numeric", "divide_numeric",
        "diff", "absolute", "square", "sqrt"
    ],
    max_depth=3,
    verbose=True
)

# Prune to top 2000 by mutual information
from sklearn.feature_selection import mutual_info_regression
mi_scores = mutual_info_regression(feature_matrix, y_returns)
top_idx = np.argsort(mi_scores)[-2000:]
feature_matrix_selected = feature_matrix.iloc[:, top_idx]
```

---

## 8. Machine Learning Layer: 9-Label Multi-Task

### 8.1 Philosophy

**We do not predict temperature. We predict returns.**

The model learns a mapping from high-dimensional state space to expected financial outcomes. Labels must be **realized returns after spread and slippage**, not mid-price theoretical returns.

**Fusion with Hermes:** Hermes provides 3 auxiliary labels (`is_winning`, `is_impossible`, `return_2h_sign`) that enhance confidence calibration and enable hybrid exit strategies. These are **not** primary trading labels but serve as override and confidence boosters.

### 8.2 The 9 Labels

#### PRIMARY LABELS (EEE — Trading)

| # | Label | Type | Formula | Model | Purpose |
|---|-------|------|---------|-------|---------|
| 1 | `realized_return_1h` | Regresi | `(bid_1h - ask_now) / ask_now` | Return Predictor (aux) | Short window edge detection |
| 2 | `realized_return_2h` | Regresi | `(bid_2h - ask_now) / ask_now` | **Return Predictor (primary)** | Main trading target |
| 3 | `realized_return_4h` | Regresi | `(bid_4h - ask_now) / ask_now` | Return Predictor (aux) | Longer hold evaluation |
| 4 | `prob_positive` | Biner | `1` if `realized_return_2h > 0` else `0` | Probability Calibrator | Confidence calibration |
| 5 | `max_drawdown_2h` | Quantile Regresi | `min((price - peak) / peak)` dalam 2h | Risk Estimator | Position sizing & stop loss |
| 6 | `regime` | Multi-class (4) | Dari magnitude `realized_return_2h` | Regime Classifier | Market behavior filter |

#### AUXILIARY LABELS (Hermes — State)

| # | Label | Type | Formula | Model | Purpose |
|---|-------|------|---------|-------|---------|
| 7 | `is_winning` | Biner | `1` if `bin == resolved_winning_bin` else `0` | Winner Predictor | Confidence for extended hold |
| 8 | `is_impossible` | Biner | `1` if `midday_resolution.outcome == 0` else `0` | Impossible Detector | **Hard override: FORCE_EXIT** |
| 9 | `return_2h_sign` | Multi-class (-1/0/1) | `+1` if `return_2h > 0.02`, `-1` if `< -0.02`, else `0` | Direction Classifier | Validation layer for primary regressor |

### 8.3 Model A: Return Predictor (Primary)

**Type:** LightGBM Regressor (Multi-Output)
**Labels:** `realized_return_1h`, `realized_return_2h`, `realized_return_4h`, `max_drawdown_2h`
**Critical:** Labels use **realized returns** (after spread + slippage)
**Loss:** RMSE for return, Huber for drawdown
**Features:** 2,000+ dimensional state vector

```python
import lightgbm as lgb

# Multi-output: return + confidence + risk
y = df[['realized_return_1h', 'realized_return_2h', 'realized_return_4h', 'max_drawdown_2h']]

# Primary model: realized_return_2h
params_return = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.03,
    'num_leaves': 127,
    'max_depth': 8,
    'feature_fraction': 0.6,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_data_in_leaf': 50,
    'lambda_l1': 0.1,
    'lambda_l2': 1.0,
    'verbose': -1
}

train_data = lgb.Dataset(X, label=y['realized_return_2h'])
model_return = lgb.train(
    params_return,
    train_data,
    num_boost_round=2000,
    valid_sets=[val_data],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
)
```

### 8.4 Model B: Regime Classifier

**Type:** LightGBM Classifier
**Label:** `regime` (fast_reprice / slow_reprice / no_reprice / reverse)
**Purpose:** Filter — only trade in `fast_reprice` or `slow_reprice` regimes.

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_regime = le.fit_transform(df['regime'])

params_regime = {
    'objective': 'multiclass',
    'num_class': 4,
    'metric': 'multi_logloss',
    'learning_rate': 0.05,
    'num_leaves': 63,
}

model_regime = lgb.train(
    params_regime,
    lgb.Dataset(X, y_regime),
    num_boost_round=1000
)
```

### 8.5 Model C: Probability Calibrator

**Type:** LightGBM Binary Classifier
**Label:** `prob_positive` (1 if realized_return_2h > 0, else 0)
**Purpose:** Calibrate confidence. If Return Predictor says +15% but Prob Positive says only 55%, model is overconfident.

```python
params_prob = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'feature_fraction': 0.7,
}

y_binary = (y['realized_return_2h'] > 0).astype(int)
model_prob = lgb.train(params_prob, lgb.Dataset(X, y_binary), num_boost_round=1000)
```

### 8.6 Model D: Hermes Auxiliary (3 Models)

```python
# Model D1: is_winning
y_win = (df['bin'] == df['resolved_winning_bin']).astype(int)
model_win = lgb.train({'objective': 'binary', 'metric': 'auc'}, lgb.Dataset(X, y_win), 1000)

# Model D2: is_impossible
y_imp = df['midday_outcome'].apply(lambda x: 1 if x == 0 else 0)
model_imp = lgb.train({'objective': 'binary', 'metric': 'auc'}, lgb.Dataset(X, y_imp), 1000)

# Model D3: return_2h_sign
def sign_label(r):
    if r > 0.02: return 1
    elif r < -0.02: return -1
    else: return 0
y_sign = df['realized_return_2h'].apply(sign_label)
model_sign = lgb.train({'objective': 'multiclass', 'num_class': 3}, lgb.Dataset(X, y_sign), 1000)
```

### 8.7 Fusion Inference Engine

```python
def fused_decision(X_live, models, city, bin, state):
    # Predict all 9 outputs
    pred_return_1h = models['return_1h'].predict(X_live)[0]
    pred_return_2h = models['return_2h'].predict(X_live)[0]
    pred_return_4h = models['return_4h'].predict(X_live)[0]
    pred_prob_pos = models['prob_pos'].predict(X_live)[0]
    pred_max_dd = models['max_dd'].predict(X_live)[0]
    pred_regime = models['regime'].predict(X_live)[0]
    pred_is_winning = models['is_winning'].predict(X_live)[0]
    pred_is_impossible = models['is_impossible'].predict(X_live)[0]
    pred_return_sign = models['return_sign'].predict(X_live)[0]
    
    # HERMES OVERRIDE LAYER
    if pred_is_impossible > 0.90:
        return "FORCE_EXIT", 0, "Hermes impossible - certainty override"
    
    # EEE PRIMARY LAYER
    if (pred_return_2h > 0.12 and 
        pred_prob_pos > 0.65 and 
        pred_regime in [1, 2] and  # fast/slow reprice
        pred_max_dd < 0.15):
        
        # HYBRID EXIT DECISION
        if (pred_is_winning > 0.85 and
            state['spread_pct'] < 0.08 and
            state['hours_to_resolve'] > 6):
            hold_time = min(state['hours_to_resolve'], 8)
            strategy = "EXTENDED_HOLD"
            confidence = "HIGH"
        else:
            hold_time = 2
            strategy = "TIME_BOXED"
            confidence = "MEDIUM"
        
        # VALIDATION: return_2h_sign should agree with return_2h magnitude
        if pred_return_2h > 0.15 and pred_return_sign == -1:
            # Conflict: magnitude positive but direction negative
            return "HOLD", 0, "Model conflict - validation failed"
        
        return "BUY_YES", hold_time, confidence
    
    return "HOLD", 0, "No edge"
```

---

## 9. Edge Detection & Decision Matrix

### 9.1 Per-Bin Evaluation Formula

For every `(timestamp, city, bin)`:

```python
# Step 1: Model Probability (from Gaussian or ML)
z_score = (predicted_tmax - bin_threshold) / sigma_model
model_prob = norm.cdf(z_score)

# Step 2: Market Probability
market_prob = current_best_bid_yes  # or mid-price

# Step 3: Gross Edge
gross_edge = model_prob - market_prob

# Step 4: Cost Adjustment (CRITICAL)
spread_cost = (best_ask - best_bid) / mid_price
gas_cost = 0.01  # 1% estimated on-chain + slippage
slippage_estimate = (target_size / ask_depth) * 0.5  # rough estimate
net_edge = gross_edge - spread_cost - gas_cost - slippage_estimate

# Step 5: Expected Value
prob_win = model_prob if gross_edge > 0 else (1 - model_prob)
ev = (prob_win * (1 - market_prob)) - ((1 - prob_win) * market_prob)

# Step 6: Confidence Filter
predicted_return = model_return.predict(state_vector)
prob_positive = model_prob.predict(state_vector)
max_dd = model_risk.predict(state_vector)
regime = model_regime.predict(state_vector)
is_winning = model_win.predict(state_vector)
is_impossible = model_imp.predict(state_vector)

# Step 7: Decision
if is_impossible > 0.90:
    signal = "FORCE_EXIT"
elif (net_edge > 0.15 
    and prob_positive > 0.65 
    and max_dd < 0.15 
    and regime in ['fast_reprice', 'slow_reprice']
    and bid_depth > 100 
    and spread_pct < 0.15
    and slippage_estimate < 0.05
    and daily_drawdown < 0.10):
    
    if is_winning > 0.85 and hours_to_resolve > 6:
        signal = "BUY_YES_EXTENDED"
        hold_time = min(8, hours_to_resolve)
    else:
        signal = "BUY_YES"
        hold_time = 2
    
    size = kelly_sizing(net_edge, prob_positive, max_dd)
else:
    signal = "HOLD"
```

> **Implementation note — unit/space contract (D13.5 decision, 2026-05-17).**
> All quantities in Step 1–5 above (`model_prob`, `market_prob`,
> `gross_edge`, every cost term, `net_edge`) are kept in **price-point
> space** — USDC per $1 share, i.e. probability/price points — exactly as
> written here and in `DEVELOPER_DEBT.md` D14 (the trading fee subtracted
> from `net_edge` is therefore `feeRate·p·(1−p)`, *not* `feeRate·(1−p)`;
> see D14 "Unit correction").
> **The decision gate, however, is evaluated in return-on-capital space:**
> `net_return = net_edge / entry_price` (`entry_price ≈ best_ask`), and a
> trade is taken when `net_return ≥ min_net_return`. Rationale: a fixed
> price-point threshold is *not* bin-invariant (0.12 pt ≡ ~82 % return at
> p≈0.15 but ~24 % at p≈0.50), brutal exactly on the cheap bins this
> system trades; a return threshold has consistent economic meaning and
> matches the "+X % in 2 h" intent (`DEVELOPER_DEBT.md` D13.5).
> The numeric thresholds in this doc (`net_edge > 0.12/0.15/0.20`,
> §9.1 Step 7 / §11.1) are to be **re-interpreted as `min_net_return`
> and recalibrated** — the actual number is deliberately deferred to
> D14 #5 / post-D6 (`DEVELOPER_DEBT_PLAN.md` Phase 4); do not hardcode it
> from this doc's legacy figures. Internal EEE cost math is unchanged.

### 9.2 Decision Matrix Output

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | ISO 8601 | Decision time |
| `city` | string | Target city |
| `bin` | integer | Target bin |
| `market_prob` | float | Current market price |
| `model_prob` | float | Model-implied probability |
| `gross_edge` | float | Raw edge before cost |
| `net_edge` | float | Edge after spread + gas + slippage |
| `predicted_return_2h` | float | ML predicted realized return |
| `prob_positive` | float | Probability realized return > 0 |
| `max_drawdown_2h` | float | Expected worst drawdown |
| `regime` | string | Market regime classification |
| `is_winning` | float | Probability bin wins at resolve |
| `is_impossible` | float | Probability bin is impossible |
| `signal` | string | BUY_YES / BUY_YES_EXTENDED / BUY_NO / FORCE_EXIT / HOLD |
| `strategy` | string | TIME_BOXED / EXTENDED_HOLD |
| `size_usd` | float | Recommended position size |
| `hold_hours` | float | Maximum hold time |
| `entry_price` | float | Execution price (ask for buy, bid for sell) |
| `exit_price` | float | Target exit (bid for sell, ask for buy) |
| `stop_loss` | float | Hard stop price |
| `trailing_stop` | float | Trailing stop % (for extended hold) |

### 9.3 Cross-Bin Arbitrage Detection

Sometimes the market misprices the **entire distribution**, not just one bin.

```python
# Sum of YES probabilities across all bins should ~= 1.0 (with tolerance)
yes_probs = [tick.best_bid_yes for tick in all_bins]
sum_yes = sum(yes_probs)

if sum_yes > 1.3:  # Market overpricing everything
    # Arbitrage: SELL YES on overpriced bins
    overpriced_bins = [b for b in all_bins if b.best_bid_yes > model_prob[b] + 0.10]
    
if sum_yes < 0.7:  # Market underpricing everything
    # Arbitrage: BUY YES on underpriced bins
    underpriced_bins = [b for b in all_bins if b.best_bid_yes < model_prob[b] - 0.10]
```

---

## 10. Execution Layer: Spread, Slippage & Liquidity

### 10.1 Spread as Cost (Not Just a Feature)

**Critical Rule:** Labels for ML training must be **realized returns after spread**, not mid-price returns.

```python
# WRONG — do not use this as label
label = (mid_price_future - mid_price_now) / mid_price_now

# CORRECT — realized return after spread
entry_price = best_ask_now  # You buy at ask
exit_price = best_bid_future  # You sell at bid
label = (exit_price - entry_price) / entry_price
```

**Why this matters:**
- Bin with mid-price return +20% but spread 12% = realized return -4%
- ML will automatically learn that wide-spread bins are unprofitable
- Without this, model will recommend trades that are mathematically losing

### 10.2 Slippage Estimation

For sizes > $100 in illiquid bins:

```python
def estimate_slippage(size_usd, order_book):
    remaining = size_usd
    total_cost = 0
    for level in order_book.asks:  # or bids depending on side
        if remaining <= 0:
            break
        fill_size = min(remaining, level.size)
        total_cost += fill_size * level.price
        remaining -= fill_size
    avg_fill_price = total_cost / size_usd
    slippage = avg_fill_price - order_book.best_ask
    return slippage / order_book.best_ask  # as percentage
```

**Example:**
```
Order book (Ask side):
  0.30 | $50
  0.32 | $100
  0.35 | $200

Buy $150:
  -> $50 fills at 0.30
  -> $100 fills at 0.32
  -> Average fill = 0.313
  -> Slippage = 4.3% above best ask

Sell $150 later:
  Order book (Bid side):
    0.38 | $30
    0.37 | $80
    0.35 | $200
  -> Average fill = 0.364
  -> Slippage = 4.2% below best bid

Total round-trip cost = spread + slippage + gas ~= 12–15%
```

### 10.3 Execution Strategies

| Strategy | When | Risk/Reward |
|----------|------|-------------|
| **Market Order** | Urgent, edge window < 5 min | Guaranteed fill, pay full spread + slippage |
| **Limit Order** | Window 15+ min, not urgent | May not fill. If filled, lower spread cost. |
| **TWAP** | Size > $500, illiquid bin | Split over 5–10 min. Minimize market impact. |
| **Scale In** | Building position gradually | 30% at ask, 40% at mid, 30% with limit. |

### 10.4 Liquidity Filter (Non-Negotiable)

```python
def liquidity_ok(bin_data, size_usd):
    if bin_data.spread_pct > 0.15:
        return False  # Spread too wide
    if bin_data.bid_depth < 100 or bin_data.ask_depth < 100:
        return False  # Not enough depth
    if estimate_slippage(size_usd, bin_data) > 0.05:
        return False  # Slippage too high
    if bin_data.ticks_per_minute < 2:
        return False  # Too illiquid / dead market
    return True
```

---

## 11. Risk Management & Execution

### 11.1 The Five Guards

Every trade must pass five filters:

| Guard | Rule | Purpose |
|-------|------|---------|
| **Liquidity Guard** | `bid_depth > $100` AND `ask_depth > $100` AND `spread_pct < 15%` | Can enter and exit without moving market. |
| **Edge Guard** | `net_edge > 12%` (minimum), `net_edge > 20%` (preferred) | After all costs, still positive EV. |
| **Confidence Guard** | `prob_positive > 65%` AND `regime != 'reverse'` | High probability of profit, not a trap. |
| **Drawdown Guard** | `max_drawdown_2h < 15%` AND `daily_drawdown < 10%` | Single trade and daily loss limits. |
| **Time Guard** | `hold_hours <= 4` (default) OR `<= 8` (extended) AND `hours_to_resolve > 2` | Exit before resolution, avoid time decay. |

> **Edge Guard unit (D13.5).** `net_edge` is computed in price-point space
> but the Edge Guard is applied in **return space**:
> `net_return = net_edge / entry_price ≥ min_net_return`. The `12%/20%`
> figures above are legacy price-point values to be re-interpreted as
> `min_net_return` and recalibrated post-D6 — see the §9.1 implementation
> note and `DEVELOPER_DEBT.md` D13.5/D14.

### 11.2 Position Sizing: Fractional Kelly

```python
def kelly_sizing(edge, prob_win, max_dd, fraction=0.25, cap=0.10):
    b = edge / (1 - prob_win)  # odds
    kelly = (prob_win * b - (1 - prob_win)) / b
    
    if kelly <= 0:
        return 0  # No trade
    
    sized = kelly * fraction
    
    # Risk cap: don't risk more than max_dd allows
    risk_cap = 0.05 / max_dd  # Risk 5% of capital max
    
    return min(sized, cap, risk_cap)
```

### 11.3 Exit Strategies

| Strategy | Trigger | Use Case |
|----------|---------|----------|
| **Time Stop** | `hold_time >= 2h` (default) or `>= 8h` (extended) | Default exit. Prevents resolution boundary risk. |
| **Target Exit** | `current_price >= entry * 1.25` | Take profit at 25% gain. |
| **Trailing Stop** | `price <= peak * 0.85` (extended hold) | Exit if price drops 15% from local peak. |
| **Hard Stop** | `price <= entry * 0.85` | Cut loss at 15%. |
| **Information Stop** | `new_observation contradicts thesis` | Exit immediately if reality changes. |
| **Hermes Force Exit** | `is_impossible > 0.90` | Override everything. Bin is dead. |

### 11.4 Daily Circuit Breakers

```python
class RiskManager:
    def __init__(self):
        self.daily_pnl = 0.0
        self.daily_max_drawdown = 0.0
        self.consecutive_losses = 0
        
    def can_trade(self):
        if self.daily_pnl < -0.10 * capital:  # Down 10%
            return False  # STOP TRADING TODAY
        if self.consecutive_losses >= 3:
            return False  # STOP, model may be wrong today
        if self.daily_max_drawdown > 0.15:
            return False  # STOP, tail risk event
        return True
```

---

## 12. Aggregated Database Schema

### 12.1 Centralized Store: `aggregated.db`

While DashBox uses per-city SQLite, the Aggregator uses a **single centralized DuckDB or SQLite** for analytics.

#### `aligned_snapshots` (Primary Fact Table)

```sql
CREATE TABLE aligned_snapshots (
    snapshot_id INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,           -- UTC
    city TEXT NOT NULL,
    bin INTEGER NOT NULL,
    
    -- Market state
    best_bid_yes REAL,
    best_ask_yes REAL,
    best_bid_no REAL,
    best_ask_no REAL,
    mid_price REAL,
    spread_pct REAL,
    bid_depth REAL,
    ask_depth REAL,
    depth_imbalance REAL,
    ticks_per_minute INTEGER,
    
    -- Weather state
    obs_temp REAL,
    obs_humidity REAL,
    obs_wind_kph REAL,
    obs_cloudcover REAL,               -- P0
    obs_radiation REAL,                -- P0
    obs_precipitation REAL,            -- P0
    obs_pressure REAL,                 -- P0
    obs_lag_minutes REAL,
    
    -- Forecast state
    fc_ecmwf_peak REAL,
    fc_gfs_peak REAL,
    fc_icon_peak REAL,
    fc_consensus REAL,
    fc_disagreement REAL,
    fc_age_hours REAL,                 -- P0
    fc_run_hour INTEGER,               -- P0
    fc_hourly_ecmwf REAL,
    fc_hourly_gfs REAL,
    fc_hourly_icon REAL,
    
    -- Derived deltas
    delta_obs_fc REAL,
    delta_obs_bin REAL,
    delta_fc_bin REAL,
    delta_ecmwf_gfs REAL,
    
    -- Momentum
    obs_velocity_1h REAL,
    obs_velocity_3h REAL,
    obs_acceleration REAL,
    fc_trend_3h REAL,
    price_velocity_1h REAL,
    price_acceleration REAL,
    
    -- Climatology
    clim_mean REAL,
    clim_std REAL,
    clim_zscore REAL,
    
    -- Temporal
    hour INTEGER,
    hour_sin REAL,
    hour_cos REAL,
    day_of_year_sin REAL,
    day_of_year_cos REAL,
    days_to_resolve INTEGER,
    
    -- Metadata
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX idx_snap_ts_city ON aligned_snapshots(timestamp, city);
CREATE INDEX idx_snap_bin ON aligned_snapshots(city, bin, timestamp);
CREATE INDEX idx_snap_edge ON aligned_snapshots(delta_obs_fc, delta_obs_bin);
```

#### `edge_matrix` (Decision Log)

```sql
CREATE TABLE edge_matrix (
    edge_id INTEGER PRIMARY KEY,
    snapshot_id INTEGER,
    timestamp TEXT,
    city TEXT,
    bin INTEGER,
    
    -- Model outputs
    model_prob REAL,
    model_sigma REAL,
    predicted_return_2h REAL,
    predicted_return_4h REAL,
    prob_positive REAL,
    max_drawdown_2h REAL,
    regime TEXT,
    is_winning REAL,
    is_impossible REAL,
    
    -- Market comparison
    market_prob REAL,
    gross_edge REAL,
    net_edge REAL,
    ev REAL,
    
    -- Decision
    signal TEXT,  -- BUY_YES, BUY_YES_EXTENDED, BUY_NO, FORCE_EXIT, HOLD
    strategy TEXT, -- TIME_BOXED, EXTENDED_HOLD
    size_usd REAL,
    hold_hours REAL,
    
    -- Execution
    executed INTEGER DEFAULT 0,  -- 0 = paper, 1 = live
    entry_price REAL,
    exit_price REAL,
    realized_return REAL,
    
    -- Resolution (for backtest)
    resolved_outcome INTEGER,  -- 0 or 1 (for exact bin)
    resolved_tmax REAL,
    
    FOREIGN KEY (snapshot_id) REFERENCES aligned_snapshots(snapshot_id)
);

CREATE INDEX idx_edge_signal ON edge_matrix(signal, timestamp);
CREATE INDEX idx_edge_backtest ON edge_matrix(city, bin, resolved_outcome);
```

#### `backtest_results` (Performance Tracking)

```sql
CREATE TABLE backtest_results (
    id INTEGER PRIMARY KEY,
    test_date TEXT,
    model_version TEXT,
    
    -- Aggregate metrics
    total_trades INTEGER,
    winrate REAL,
    avg_return REAL,
    sharpe REAL,
    max_drawdown REAL,
    profit_factor REAL,
    
    -- Per-city breakdown (JSON)
    city_performance TEXT,
    
    -- Per-regime breakdown
    regime_performance TEXT,
    
    -- Per-strategy breakdown
    strategy_performance TEXT,
    
    -- Feature importance (JSON)
    top_features TEXT
);
```

#### `model_registry` (MLOps)

```sql
CREATE TABLE model_registry (
    model_id INTEGER PRIMARY KEY,
    model_name TEXT,
    model_version TEXT,
    trained_at TEXT,
    metrics TEXT,  -- JSON: {mae, brier, sharpe}
    feature_count INTEGER,
    params TEXT,   -- JSON
    file_path TEXT,
    is_active INTEGER DEFAULT 0
);
```

---

## 13. Training Pipeline & MLOps

### 13.1 Daily Pipeline (00:05 Local)

```
00:05 — Day Transition Complete
  ├─ [EXTRACT] Read all 51 city DBs from data/
  ├─ [ALIGN] Run Time-Series Aligner -> aligned_snapshots
  ├─ [FEATURE] Run Feature Factory -> 2,000+ dimensions
  ├─ [LABEL] Calculate 9 labels:
  │     PRIMARY:
  │       • realized_return_1h, realized_return_2h, realized_return_4h
  │       • prob_positive (return > 0 ? 1 : 0)
  │       • max_drawdown_2h (worst peak-to-trough)
  │       • regime (fast/slow/no/reverse reprice)
  │     AUXILIARY (Hermes):
  │       • is_winning (bin == resolved winner ? 1 : 0)
  │       • is_impossible (midday resolved lost ? 1 : 0)
  │       • return_2h_sign (+1 / 0 / -1)
  ├─ [TRAIN] Incremental retrain:
  │     • LightGBM Return Predictor (500 rounds, early stopping)
  │     • LightGBM Regime Classifier (300 rounds)
  │     • Quantile Risk Estimator (300 rounds)
  │     • Hermes Auxiliary Models (300 rounds each)
  ├─ [VALIDATE] Walk-forward validation:
  │     • Train: last 60 days
  │     • Test: yesterday
  │     • Metrics: Sharpe, winrate, max drawdown, profit factor
  ├─ [CALIBRATE] Isotonic regression on prob_positive
  ├─ [REGISTER] Save model to model_registry
  ├─ [COMPARE] If new model beats active model -> promote
  └─ [DEPLOY] Update inference model for today's session
```

### 13.2 Walk-Forward Validation (WFA)

```python
# Rolling window backtest
windows = []
for i in range(0, len(data_days) - 90, 7):
    train = data_days[i:i+60]
    test = data_days[i+60:i+67]
    
    model.fit(train)
    pnl = simulate(test, model)
    windows.append(pnl)

# Consistency check
sharpe_by_window = [calculate_sharpe(w) for w in windows]
cv_sharpe = np.std(sharpe_by_window) / np.mean(sharpe_by_window)

if cv_sharpe > 0.5:
    print("WARNING: Model unstable across windows. Do not deploy.")
```

### 13.3 Label Generation Code (9 Labels)

```python
def generate_labels(aligned_df):
    labels = []
    
    for idx, row in aligned_df.iterrows():
        ts = row['timestamp']
        city = row['city']
        bin_val = row['bin']
        entry_ask = row['best_ask_yes']  # REALIZED: buy at ask
        
        # PRIMARY: Look forward 1h, 2h, 4h (sell at bid)
        future_1h = get_price_at(city, bin_val, ts + timedelta(hours=1))
        future_2h = get_price_at(city, bin_val, ts + timedelta(hours=2))
        future_4h = get_price_at(city, bin_val, ts + timedelta(hours=4))
        
        exit_1h = future_1h['best_bid_yes'] if future_1h else None
        exit_2h = future_2h['best_bid_yes'] if future_2h else None
        exit_4h = future_4h['best_bid_yes'] if future_4h else None
        
        ret_1h = (exit_1h - entry_ask) / entry_ask if exit_1h else None
        ret_2h = (exit_2h - entry_ask) / entry_ask if exit_2h else None
        ret_4h = (exit_4h - entry_ask) / entry_ask if exit_4h else None
        
        # Max drawdown within 2h window
        prices_2h = get_prices_between(city, bin_val, ts, ts + timedelta(hours=2))
        if prices_2h:
            peak = np.maximum.accumulate(prices_2h)
            drawdowns = (prices_2h - peak) / peak
            max_dd_2h = np.min(drawdowns)
        else:
            max_dd_2h = None
        
        # Regime classification
        price_change_2h = ret_2h if ret_2h else 0
        if price_change_2h > 0.10:
            regime = 'fast_reprice'
        elif price_change_2h > 0.03:
            regime = 'slow_reprice'
        elif abs(price_change_2h) < 0.03:
            regime = 'no_reprice'
        else:
            regime = 'reverse'
        
        # AUXILIARY (Hermes)
        winning_bin = get_resolution(city, date(ts))
        is_winning = 1 if bin_val == winning_bin else 0
        
        midday_outcome = get_midday_resolution(city, date(ts), bin_val)
        is_impossible = 1 if midday_outcome == 0 else 0
        
        if ret_2h and ret_2h > 0.02:
            return_sign = 1
        elif ret_2h and ret_2h < -0.02:
            return_sign = -1
        else:
            return_sign = 0
        
        labels.append({
            'snapshot_id': row['snapshot_id'],
            'realized_return_1h': ret_1h,
            'realized_return_2h': ret_2h,
            'realized_return_4h': ret_4h,
            'max_drawdown_2h': max_dd_2h,
            'prob_positive': 1 if ret_2h and ret_2h > 0 else 0,
            'regime': regime,
            'is_winning': is_winning,
            'is_impossible': is_impossible,
            'return_2h_sign': return_sign
        })
    
    return pd.DataFrame(labels)
```

---

## 14. Evaluation Metrics (PnL-Based)

### 14.1 Primary Metrics

| Metric | Formula | Target | Frequency |
|--------|---------|--------|-----------|
| **Cumulative PnL** | `SUM(realized_return * size)` | Upward sloping | Daily |
| **Sharpe Ratio** | `mean(return) / std(return) * sqrt(252)` | > 1.0 | Monthly |
| **Calmar Ratio** | `CAGR / MaxDrawdown` | > 1.5 | Monthly |
| **Winrate (Blended)** | `count(return > 0) / count(trades)` | **62–68%** | Weekly |
| **Winrate (High-Conf)** | `count(return > 0) / count(trades)` for net_edge > 20% | **75–82%** | Weekly |
| **Profit Factor** | `sum(profits) / sum(abs(losses))` | > 1.5 | Weekly |
| **Expectancy** | `(winrate * avg_win) - (lossrate * avg_loss)` | > 3% | Per trade |
| **Max Drawdown** | `max(peak - trough)` | < 20% | Monthly |
| **Max Consecutive Loss** | Longest losing streak | < 5 | Monthly |
| **Recovery Time** | Days to recover from max DD | < 30 days | Per DD event |

### 14.2 Why 80% Blended Winrate is Dangerous

Targeting 80% winrate for the entire system leads to:
- **Overfitting:** Model becomes too selective, trades only 'gift' setups
- **Low frequency:** 1–2 trades per week, capital underutilized
- **Fragility:** One regime change or new bot entry crashes performance
- **Asymmetric risk:** High winrate often bought with poor risk/reward (win $10, lose $200)

**Elite performance is 65% blended winrate with 1.5+ profit factor and Sharpe 1.2+**, not 80% with low expectancy.

### 14.3 Per-Strategy Performance

```sql
SELECT 
    strategy,
    COUNT(*) as trades,
    ROUND(100.0 * SUM(CASE WHEN realized_return > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) as winrate,
    ROUND(AVG(realized_return), 4) as avg_return,
    ROUND(SUM(realized_return), 4) as total_pnl,
    ROUND(AVG(hold_hours), 1) as avg_hold
FROM edge_matrix
WHERE executed = 1
GROUP BY strategy
ORDER BY total_pnl DESC;
```

**Expected:** TIME_BOXED should contribute 70–80% of total PnL. EXTENDED_HOLD contributes 20–30% but with higher variance.

### 14.4 Secondary Metrics

| Metric | Purpose |
|--------|---------|
| **Calibration (Brier)** | `mean((model_prob - outcome)^2)` — Is our probability accurate? |
| **MAE Temperature** | `mean(|predicted_tmax - actual_tmax|)` — Stage 1 accuracy |
| **Feature Stability** | Top 20 features should not change >30% month-to-month |
| **Regime Accuracy** | % correct regime classification |
| **Latency Profit Correlation** | Do faster signals = more profit? |
| **Spread Cost Ratio** | `avg(spread_pct) / avg(net_edge)` — Are we capturing edge after costs? |

### 14.5 Per-City Performance Matrix

```sql
SELECT 
    city,
    COUNT(*) as trades,
    ROUND(AVG(realized_return), 4) as avg_return,
    ROUND(100.0 * SUM(CASE WHEN realized_return > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) as winrate,
    ROUND(SUM(realized_return), 4) as total_pnl,
    ROUND(AVG(max_drawdown_2h), 4) as avg_dd,
    ROUND(AVG(gross_edge), 4) as avg_edge,
    ROUND(AVG(spread_pct), 4) as avg_spread
FROM edge_matrix
WHERE executed = 1
GROUP BY city
ORDER BY total_pnl DESC;
```

**Action:** Disable trading for cities with `winrate < 50%` or `avg_return < 0` for 20+ consecutive trades.

---

## 15. Roadmap & Implementation Phases

### Phase 0: Foundation (Week 1–2) — DO THIS NOW

| Task | Deliverable | Effort |
|------|-------------|--------|
| P0 Data Enhancement | Patch `observation_adapter.py` and `forecast_adapter.py` | 4 hours |
| Climatology Fetcher | Script to populate `climatology` table | 6 hours |
| Aligner Module v1 | Single script: read 51 DBs -> `aligned_snapshots` | 8 hours |
| Label Generator v2.0 | Calculate all 9 labels | 8 hours |

**Output:** One `aggregated.db` with 30 days of aligned data + 9 labels.

### Phase 1: Baseline ML (Week 3–4)

| Task | Deliverable | Effort |
|------|-------------|--------|
| Feature Factory v1 | 200 hand-crafted features | 8 hours |
| LightGBM Trainer | Train 6 primary + 3 auxiliary models | 8 hours |
| Fusion Engine | Hybrid decision logic (Hermes override + EEE primary) | 6 hours |
| Backtest Engine | Walk-forward simulation | 8 hours |
| Metric Dashboard | SQL queries for Sharpe, winrate, PnL per strategy | 4 hours |

**Output:** First trained model. Paper trade only. 100% TIME_BOXED (no extended hold yet).

### Phase 2: Automated Discovery (Week 5–8)

| Task | Deliverable | Effort |
|------|-------------|--------|
| Featuretools Integration | Auto-generate 2,000+ features | 8 hours |
| Feature Selection | Mutual information + SHAP pruning | 6 hours |
| Multi-Model Ensemble | 9 models with shared backbone | 8 hours |
| Hyperparameter Optimization | Optuna search | 12 hours |

**Output:** Production-ready model with automated feature discovery.

### Phase 3: Execution Layer (Week 9–12)

| Task | Deliverable | Effort |
|------|-------------|--------|
| Decision Matrix | Real-time edge calculation per bin | 8 hours |
| Risk Manager | Kelly sizing + circuit breakers | 6 hours |
| Paper Trade Bot | Simulated execution using historical data | 8 hours |
| Hybrid Strategy Test | Enable 10% EXTENDED_HOLD after 60 days validation | 4 hours |
| Live Connector | Integration with Polymarket CLOB (if ready) | 12 hours |

**Output:** Live trading with small size ($10–50/trade). 90% TIME_BOXED, 10% EXTENDED_HOLD.

### Phase 4: Advanced (Month 4–6)

| Task | Deliverable | Effort |
|------|-------------|--------|
| RL Agent (PPO) | Sequence optimization | 40 hours |
| Cross-Bin Arbitrage | Distribution imbalance detection | 16 hours |
| Multi-City Joint Model | TFT or Graph Neural Network | 40 hours |
| Dynamic Regime Switching | Auto-disable cities/models based on performance | 12 hours |

**Output:** Fully autonomous edge extraction system. 80% TIME_BOXED, 20% EXTENDED_HOLD.

---

## 16. Appendix A: SQL Query Library

### A.1. Calibration Curve (Binned)

```sql
WITH binned AS (
  SELECT 
    CASE 
      WHEN model_prob BETWEEN 0.00 AND 0.10 THEN '0-10%'
      WHEN model_prob BETWEEN 0.10 AND 0.20 THEN '10-20%'
      WHEN model_prob BETWEEN 0.20 AND 0.30 THEN '20-30%'
      WHEN model_prob BETWEEN 0.30 AND 0.40 THEN '30-40%'
      WHEN model_prob BETWEEN 0.40 AND 0.50 THEN '40-50%'
      WHEN model_prob BETWEEN 0.50 AND 0.60 THEN '50-60%'
      WHEN model_prob BETWEEN 0.60 AND 0.70 THEN '60-70%'
      WHEN model_prob BETWEEN 0.70 AND 0.80 THEN '70-80%'
      WHEN model_prob BETWEEN 0.80 AND 0.90 THEN '80-90%'
      WHEN model_prob BETWEEN 0.90 AND 1.00 THEN '90-100%'
    END as prob_bin,
    CASE WHEN realized_return > 0 THEN 1 ELSE 0 END as win
  FROM edge_matrix
  WHERE realized_return IS NOT NULL
)
SELECT 
  prob_bin,
  COUNT(*) as n,
  ROUND(100.0 * SUM(win) / COUNT(*), 1) as actual_winrate,
  ROUND(AVG(model_prob) * 100, 1) as predicted_prob
FROM binned
GROUP BY prob_bin
ORDER BY prob_bin;
```

### A.2. Top Edge Combinations (Feature Importance Proxy)

```sql
SELECT 
  feature_combo,
  COUNT(*) as signals,
  SUM(CASE WHEN realized_return > 0 THEN 1 ELSE 0 END) as wins,
  ROUND(100.0 * SUM(CASE WHEN realized_return > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) as winrate,
  ROUND(AVG(realized_return), 4) as avg_return,
  ROUND(AVG(gross_edge), 4) as avg_edge
FROM edge_matrix
WHERE signal != 'HOLD'
GROUP BY feature_combo
HAVING COUNT(*) > 20
ORDER BY avg_return DESC
LIMIT 20;
```

### A.3. Lag Analysis: Market Reaction Time

```sql
SELECT 
  city,
  event_type,
  lag_minutes,
  COUNT(*) as n,
  ROUND(AVG(correlation), 3) as avg_corr
FROM lag_analysis
GROUP BY city, event_type, lag_minutes
HAVING n > 10
ORDER BY avg_corr DESC;
```

### A.4. Daily PnL Tracker

```sql
SELECT 
  date(timestamp) as day,
  COUNT(*) as trades,
  ROUND(SUM(realized_return * size_usd), 2) as pnl_usd,
  ROUND(100.0 * SUM(CASE WHEN realized_return > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) as winrate,
  ROUND(AVG(realized_return), 4) as avg_return,
  ROUND(MAX(cumulative_pnl), 2) as peak_pnl,
  ROUND(MIN(cumulative_pnl - peak_pnl), 2) as drawdown
FROM edge_matrix
WHERE executed = 1
GROUP BY day
ORDER BY day;
```

### A.5. Per-Strategy Performance

```sql
SELECT 
  strategy,
  signal,
  COUNT(*) as trades,
  ROUND(100.0 * SUM(CASE WHEN realized_return > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) as winrate,
  ROUND(AVG(realized_return), 4) as avg_return,
  ROUND(AVG(hold_hours), 1) as avg_hold,
  ROUND(SUM(realized_return), 4) as total_pnl
FROM edge_matrix
WHERE executed = 1
GROUP BY strategy, signal
ORDER BY total_pnl DESC;
```

---

## 17. Appendix B: Mathematical Formulas

### B.1. Model Probability (Gaussian)

For bin with threshold `b`:

```
z = (predicted_tmax - b) / sigma_model
model_prob = Phi(z)   # Standard normal CDF

For "or higher" bins: model_prob = 1 - Phi(z)
For exact bins: model_prob ~= phi(z) * delta  # PDF approximation
```

### B.2. Edge Calculation (Net)

```
gross_edge = model_prob - market_prob
net_edge   = gross_edge - spread_cost - gas_cost - slippage_estimate
           = gross_edge - (ask - bid)/mid - 0.01 - slippage

where:
  market_prob = best_bid_yes (conservative) or mid_price (aggressive)
  spread_cost = (best_ask - best_bid) / mid_price
  slippage_estimate = (target_size / ask_depth) * 0.5
```

### B.3. Expected Value

```
EV = (prob_win * payoff_win) - (prob_loss * payoff_loss)

For BUY_YES:
  prob_win  = model_prob
  payoff_win   = 1 - entry_price
  payoff_loss  = entry_price
  EV = model_prob * (1 - entry) - (1 - model_prob) * entry
     = model_prob - entry

For BUY_NO:
  prob_win  = 1 - model_prob
  payoff_win   = 1 - entry_price_no
  EV = (1 - model_prob) - entry_no
```

### B.4. Kelly Criterion (Fractional)

```
b = odds = net_edge / (1 - prob_win)
f* = (prob_win * b - (1 - prob_win)) / b

position_size = f* * fraction * capital
              = f* * 0.25 * capital  (Half-Kelly)
```

### B.5. Sharpe Ratio

```
Sharpe = (mean(daily_returns) - risk_free_rate) / std(daily_returns) * sqrt(252)

For prediction markets, risk_free_rate ~= 0.
```

### B.6. Brier Score

```
Brier = mean((model_prob - outcome)^2)

outcome = 1 if bin won, 0 if bin lost
Perfect = 0.0
Random  = 0.25
Good    < 0.15
```

### B.7. Heat Budget Proxy

```
heat_budget = solar_radiation * (1 - cloudcover/100) - wind_speed * 0.5

Interpretation:
  > 600 W/m2  -> Strong heating, Tmax likely above forecast
  300-600     -> Moderate heating
  < 300       -> Weak heating, Tmax likely below forecast
```

---

## 18. Appendix C: Glossary

| Term | Definition |
|------|------------|
| **Aggregator** | Module that fuses multi-frequency time-series into aligned snapshots. |
| **As-Of Join** | Database join that finds the most recent record before a given timestamp. |
| **Brier Score** | Metric for probability calibration. Lower is better. |
| **Edge** | Difference between model-implied probability and market-implied probability, after costs (spread + gas + slippage). |
| **Extended Hold** | Strategy to hold position up to 8 hours when confidence > 85%. Default is 2 hours. |
| **Feature Factory** | Automated system that generates thousands of derived features from raw data. |
| **Hermes** | Auxiliary model layer providing `is_winning`, `is_impossible`, and `return_2h_sign` labels. |
| **Information Evolution** | Theory that market prices update gradually as information arrives, creating temporary mispricings. |
| **Midday Resolve** | Polymarket's practice of eliminating impossible bins during the day before final resolution. |
| **Net Edge** | Gross edge minus spread, gas, and slippage. The true tradable edge. |
| **Premier City** | High-volume city (NYC, Chicago, London) with dense bot activity and rich tick data. |
| **Probability Flow** | The redistribution of probability mass across bins as new evidence arrives. |
| **Realized Return** | Actual return after buying at ask and selling at bid, including all costs. |
| **Regime** | Classification of market behavior: fast_reprice, slow_reprice, no_reprice, reverse. |
| **Return Label** | The financial outcome (e.g., +15% in 2 hours) used as the target variable for ML. Must be realized return. |
| **Sigma Model** | Uncertainty estimate for the temperature prediction, derived from forecast disagreement or quantile regression. |
| **Slippage** | Additional cost beyond spread when order size exceeds available depth at best price. |
| **Time-Boxed** | Default strategy: maximum hold time 2 hours. Exit before resolution. |
| **Walk-Forward Analysis** | Backtesting method using rolling training/test windows to simulate real-world deployment. |

---

**Document End.**

*Prepared for DashBox Aggregator v2.0 / Edge Extraction Engine implementation.*
*Version 1.2.0 incorporates: Hermes 3-label fusion, 9-label multi-task architecture, hybrid exit strategy (time-boxed + extended hold), premier city focus, and realized return labels.*