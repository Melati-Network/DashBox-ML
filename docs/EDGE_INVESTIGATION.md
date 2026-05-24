# Edge Investigation — Weather Forecasts, Real Observations, and Price Trajectories

> [!NOTE]
> **Status:** Preliminary findings (2026-05-19) based on ~3.5 calendar days of data.
> **Smoke-test/diagnostic only** — not a performance claim (under D10/D20 rules). All figures and charts are fully reproducible from `data/raw/*.db` via `scripts/generate_doc_charts.py`.

## Core Hypothesis
Does a tradeable statistical link exist across this 4-variable chain, and can models m1–m8 capture it?

```mermaid
flowchart LR
    F["Forecast<br/>(meteorological model)"] --> O["Observation<br/>(actual temperature)"]
    O --> W["Winning Bin<br/>(resolved settlement)"]
    T["Time"] --> P["Market Price"]
    F --> P
    W --> P
    classDef sig fill:#E3F2FD,stroke:#1565C0,color:#000
    classDef out fill:#E8F5E9,stroke:#2E7D32,color:#000
    classDef pri fill:#FFF3E0,stroke:#FB8C00,color:#000
    class F,T sig
    class O,W out
    class P pri
```

- **The Objective**: If forecasts are highly accurate, we can identify the winning bin before the market adjusts, enter at underpriced levels, and capture risk-adjusted returns at settlement.
- **Edge Definition**: $Edge = P(Outcome \mid Forecast, Time) - MarketPrice$. This edge must be tradeable in real order books with meaningful liquidity before resolution.

---

## Data Sample Overview

| Dimension | Value |
|---|---|
| Active Monitored Cities | **51** |
| Observation Window | **2026-05-15 → 2026-05-18** (~3.5 calendar days) |
| Resolved Markets (Labels) | **147 total** (~3 per city) — highly correlated |
| Total Quotes/Ticks | **~1.01 Million** |

Because this sample spans only 3.5 days, **no metrics in this document represent actual trading performance.** Instead, we are verifying if the structural transmission mechanism exists.

---

## 1. Forecast to Observation (Weather Model Accuracy)

![Weather forecast skill](charts/forecast_skill.png)

- **Verdict: STABLE & ACCURATE.** The median peak-temperature forecast error is **0.20 °C**.
- 83% of resolved markets had forecasts within $\le 1\text{ °C}$ of actual peak temperature. Only ~7% deviated by $> 2\text{ °C}$.
- Multi-model consensus (ECMWF + GFS + ICON) strongly determines the winning bin for the majority of cities.

---

## 2. Observation to Outcome (Market Resolution Structure)

![One-hot resolution structure](charts/one_hot_resolution.png)

- **Verdict: Deterministic & Mutually Exclusive.** Peak temperature settles inside exactly one bin, driving its YES contract to $1.00$ (settlement).
- **All adjacent bins immediately resolve to $0.00$.**
- This is a roulette-style single-winner market, not a ladder-style (e.g., "$\ge X$ °C") contract.
- *Implication*: An "impossible bin" represents a non-winning outcome where YES converges to $0.00$ and **NO converges to $1.00$**.

---

## 3. Time × Forecast to Price (The Edge Bottleneck)

### 3.1 Book Liquidity is Chronically Absent

![Dead-quote share per city](charts/deadquote_share.png)

Out of ~1.01 million ticks analyzed across 51 cities:
- **~79% are dead quotes** (`bid <= 0.02` and `ask >= 0.98`), reflecting empty books with maximum spreads. The mid-price calculation $mid = (bid+ask)/2 = 0.50$ in this state is a **computational artifact**, not a tradeable price.
- Only **~12.5%** of ticks are **live and tradeable** (spread $\le 10\text{¢}$, not pegged to extremes). Even in highly active cities, live ticks do not exceed ~16%.
- `edge_events_detected` (the collector's built-in mispricing counter) registered exactly **0** events across all 147 resolved markets.

### 3.2 Price Discovery Occurs Late

![Price trajectory London HIGH 2026-05-16](charts/price_trajectory_london_2026-05-16.png)

For the London HIGH market on 2026-05-16, bin 15 won (actual temperature $14.0\text{ °C}$, forecast error was $0\text{ °C}$):
- **T-24h to T-2h**: Books were completely empty at $0.01 / 0.99$ (dead quotes).
- **~T-2h to T-0 (90-minute window)**: Active price discovery commenced. The mid-price leaped from $0.38 \to 0.65 \to 0.69 \to 0.84 \to 0.96$. This discovery occurred **precisely while the peak temperature was realized** (peak hours ~13:00–15:00).
- **T-0**: Market settled at $1.00$.

> [!WARNING]
> **The Core Mismatch**: When the predictive model is highly confident (e.g., forecast locked at T-24h), there is no order book. By the time the order book becomes liquid, price discovery has already occurred because the actual temperature is physically visible to the market. Pure outcome-predictive models (m1) have negligible room to exploit YES-side pricing.

---

### 3.3 NO-Side Opportunities in Boundary Bins

An audit query on 2026-05-20 prompted an investigation into NO-side pricing. While YES-side edges on winning bins are compressed, the NO-side of **boundary bins** (adjacent to the expected winner) presents a very different liquidity and pricing dynamic.

![NO-side per bin](charts/no_side_opportunity.png)

In an 11-bin market, 1 bin wins and **10 bins resolve to 0**. Bins that resolve to 0 see their NO contracts settle at $1.00$. We categorize the tradeability of these 10 losing bins below:

| Bin Category | Example (Winner=15) | Cheapest NO Ask | Verdict |
|---|---|---|---|
| **Boundary** ($|dist|=1$) | Bins 14, 16 | **0.42–0.71** (Depth $1.4k–$2.3k) | ✅ **Genuine Edge** (+40% to +138% returns) |
| **Mildly Impossible** ($|dist|=2$) | Bins 12, 17 | 0.96–0.98 | ⚠️ Thin margins (2–4%), highly sensitive to fees |
| **Far Impossible** ($|dist| \ge 3$) | Bins 10, 11, 18, 19, 20 | ❌ No NO book liquidity | Untradeable |

- **Boundary Bin 14 Highlight**: Entering NO at $0.42$ with $1,480 depth yields a **+138% net return** upon settling at $1.00$ within 24 hours. Bins 16 (+52%, depth $2,292) and 13 (+40%, depth $1,435) show similar profiles. Total liquid depth across these boundary bins exceeded ~$5,200.

#### Rationale for Boundary Underpricing
Why is the NO contract for bin 14 priced at $0.42$? The market is pricing in the high physical uncertainty of the actual temperature ($14.0\text{ °C}$) landing right on the boundary between bin 14 and bin 15. The market's implied 58% probability that bin 14 might win is rational. 

To extract positive expected value (EV), the ML model must achieve a **higher precision than the market** in separating bin 14 from bin 15 (a granularity of $< 0.4\text{ °C}$). Possible edges include:

| Potential Edge Source | Realistic for DashBox-ML? |
|---|---|
| Finer multi-model forecast consensus | ❓ Market may also aggregate GFS/ECMWF/ICON |
| Real-time physical temperature feed latency | ⚠️ Speed game, not purely ML-driven |
| Microstructure and order-flow signals | ⚠️ m3/m4/m5/m8 + L2 features (unvalidated) |
| Local meteorological models | ❓ Genuine moat if proprietary |

If the model's predictive precision does not exceed the market's, the $0.42$ entry price represents $EV \approx 0$.

#### Key Structural Findings
- **No Far-Impossible Book**: Bins far from the forecast center have no active quotes on either side; no edge can be extracted from them.
- **Vast NO-Side Liquidity**: NO-side boundary contracts offer significantly higher tradeable depth and wider margins than the YES-side winner.
- **Optimal Boundary Strategy**: Direct resources toward **NO-side boundary contracts**. High-precision forecasting and microstructure triggers are necessary to verify edge before execution.

---

### 3.4 Cross-Market Validation

A cross-market audit was executed across all 50 active cities (156 resolved markets) to verify whether the boundary bin pricing anomalies generalize beyond London.

![NO-side cross-market](charts/no_side_cross_market.png)

| Bin Category (Distance to Winner) | Total Count | % with active NO book | Median NO Ask | Median Return on Settlement |
|---|---:|---:|---:|---:|
| **Boundary** ($|dist|=1$) | 227 | **81%** | **0.60** | **+40%** |
| **Mildly Impossible** ($|dist|=2$) | 267 | 63% | 0.83 | +17% |
| **Far Impossible** ($|dist| \ge 3$) | 1,067 | **11%** | 0.92 | +8% |
| **Winner** ($dist=0$) — sanity check | 155 | 85% | 0.03 | +97% *(Winner: Do Not Buy NO)* |

#### Cross-Market Synthesis

| Claim in §3.3 (London-only) | Cross-Market Audit Verdict |
|---|---|
| Boundary bins are cheap & liquid | ✅ **Confirmed** — 81% have books, median NO Ask at 0.60 |
| Far impossible bins lack books | ✅ **Confirmed** — only 11% have books |
| Mildly impossible has thin margins | ✅ **Confirmed** — median return is +17%, highly fee-sensitive |
| "~3 boundary bins per market" | ❌ **Overestimated** — average is **1.46 bins/market** |
| "+138% return on boundary" | ❌ **Overestimated** — median return is **+40%** |
| "Total ~$5.2k depth per market" | ❌ **Overestimated** — median depth is $841/bin (realistically ~$1k/market) |

#### Implied Probability Flatness vs. Forecast Quality
We grouped the boundary NO Ask prices against the magnitude of forecast errors (n=183 boundaries with active books):

| Forecast Error | n | Median NO Ask | Median Return |
|---|---:|---:|---:|
| $\le 0.5\text{ °C}$ | 138 | 0.60 | +40% |
| $0.5\text{–}1.0\text{ °C}$ | 24 | 0.65 | +35% |
| $1.0\text{–}2.0\text{ °C}$ | 17 | 0.56 | +44% |
| $> 2.0\text{ °C}$ | 4 | 0.54 | +47% |

- **Observation**: Implied market pricing remains flat around **0.60** regardless of forecast accuracy.
- *Implication 1*: The market does not dynamically price in current forecast certainty. If our models can identify periods of high forecast confidence, we can harvest mispricings.
- *Implication 2*: The market correctly prices in sub-bin temperature volatility as an irreducible risk. If true, the $0.60$ pricing represents a fair fee-adjusted equilibrium ($EV \le 0$).

Pre-D6 data is insufficient to separate these two hypotheses. This statistical sharpness check is pre-registered under D20.

---

### 3.5 Polymarket Microstructure Anomalies (D25 — original audit + 2026-05-24 amendment)

During a line-by-line raw database audit on **2026-05-23** across all active city databases (including `london.db`, `nyc.db`, `tokyo.db`, `jakarta.db`, `singapore.db`), we measured four microstructure patterns and initially classified all four as manipulation:

1. **Locked Books & Spread-0 Ticks (~19.9% of quotes).**
2. **Extreme Bid/Ask Spreads (> $0.80) (~74% to 77% of quotes).**
3. **Extreme Price Jumps (> $0.40).**
4. **Depth Imbalance Spoofing (> 1000× ratio).**

**Initial mitigation (2026-05-23, `60a1c47`):** strict spread filtering inside `CityFeatureEngine` to `0.0 < (best_ask - best_bid) <= 0.80`, `bid_ask_ratio` clamped to `[0.1, 10.0]` in `FeatureFactory`, and a `ticks_hourly_resampled` view in DuckDB.

#### 2026-05-24 amendment — three of four claims were misdiagnosed

A training-failure investigation on 2026-05-24 (`train_cities.py` → 1/13 cities succeeded) triggered a re-audit of the same raw data. Time-pattern + spatial-pattern + price-fingerprint tests showed the manipulation interpretation was wrong for the first three patterns; they are structural illiquidity signatures of Polymarket weather markets (11 bins × low retail volume → mostly only floor/ceiling sentinel orders persist in the book):

- **Zero-spread (claim 1):** 66% of zero-spread ticks are real mid-range consensus prints (0.30, 0.65, 0.95...); only ~15% have <1s inter-arrival that would look bot-like. Wash trading would be >80% sub-second.
- **Wide-spread (claim 2):** flat ~75–80% across every hour of day, ~71–76% at every bin distance from the eventual winner — even the winning bin is 71% wide. Manipulation would be time-bursty and asymmetric.
- **Price jumps (claim 3):** avg 189 s inter-tick (not "<1s"); 76% are transitions INTO dead-book sentinel state — a mid-price computation artifact when one side has only floor/ceiling orders.
- **Depth imbalance (claim 4):** confirmed. Only ~0.6% of ticks (not "thousands per city") but the `bid_ask_ratio ∈ [0.1, 10.0]` cap is still the correct mitigation.

The strict spread filter dropped 99.7% of YES ticks (154 trainable rows across 13 cities → all below the 50-row trainer threshold → training collapsed). Rolling it back restored **1,430× more data** (220,197 rows; 51/51 cities trained, 305 models).

**Current mitigation (2026-05-24, `87ff8fd`):**
- **Spread filtering: REMOVED.** The two clauses `(best_ask - best_bid) > 0` and `(best_ask - best_bid) <= 0.80` are dropped from `CityFeatureEngine` and `ticks_hourly_resampled`. Models now consume the orderbook-state flags listed below instead of losing rows.
- **Depth capping: RETAINED.** `bid_ask_ratio ∈ [0.1, 10.0]` in `FeatureFactory` is the one mitigation the re-audit confirmed.
- **Hourly resampling: RETAINED** with relaxed filter (the view still aggregates raw ticks to one row per `(hour, token, bin, side)` with depth-weighted mid-price).
- **Orderbook-state flags: ADDED.** `FeatureFactory._price_microstructure` emits `is_floor_bid`, `is_ceiling_ask`, `is_dead_quote`, `is_zero_spread`, `is_wide_spread`. Registered in `feature_policy.py` `contract_price` group → firewalled away from outcome (price-exogenous) models; consumed only by return-microstructure models (m3, m4, m5, m8) that can legitimately use contract state.
- **Data-conservation tripwire: ADDED.** `tests/test_d25_manipulation_mitigation.py::TestD25DataConservation` asserts ≥80% YES-tick survival on an audit-shape synthetic distribution. A future strict-filter re-introduction would fail CI instead of silently killing training.

---

## Implications for Models m1–m8

1. **Can models predict the winning bin?**
   - **Yes.** Forecasts translate to actual temperatures with low noise. m1 (price-free outcome regression) can learn this relationship effectively.
2. **Does predicting the winning bin guarantee trading profits?**
   - **No.** The market prices the winning YES bin efficiently as soon as book liquidity appears.
3. **Where is the tradeable edge?**
   - The edge lies in **order-book dynamics and microstructure behaviors during the T-2h price discovery window**, which are captured by return/regime models (m3, m4, m5, m8) and L2 microstructure signals (D18).

---

## Why D6 (≥80 Days of Data) Remains Mandatory

D6 is not needed to prove weather forecasting capabilities — that is verified in 3.5 days. Instead, D6 is required to answer:
> *Are forecast-to-price discrepancies tradeable with sufficient liquidity, frequency, and stability to overcome transaction costs after spread, slippage, and fees?*

The 3.5-day sample suggests that pure weather-predictive edges are thin, shifting our focus to microstructure features. 80 calendar days of data are required to provide statistical significance for these findings (D20 diagnostic protocol).

---

## Data Hygiene: The Dead-Quote Risk

A naive calculation of mid-price as $mid = (bid+ask)/2$ yields a **false price of 0.500 in ~79% of all quotes** due to empty order books. Feeding these artifacts into GBDT models causes severe training corruption.
- The `is_dead_quote` label in **D15** was built to clean this data.
- Every feature calculation and training pipeline stage **must** filter out dead quotes. This constraint is enforced by the D20 integrity assertions.

---

## References

All detailed specifications and execution rules are cross-referenced to [`docs/DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md):
- **D4** — Price-feature firewall (protects outcome models from circular leaks).
- **D10** — Plumbing-only rule (restricts performance claims on < D6 data).
- **D18** — Derived feature specifications (L2, NO-side, and early resolutions).
- **D20** — Day-30 pre-registered integrity protocol ([`docs/D20_PROTOCOL.md`](D20_PROTOCOL.md)).
- **EEE Strategy** — Conceptual EEE v1.3 strategy document ([`docs/EEE_v1.3.md`](EEE_v1.3.md)).
