# Polymarket Complementary-Token Arbitrage — Opportunity Analysis

**Status**: Investigation complete (2026-05-26). Findings ready for ML/executor integration design.
**Scope**: 51 cities × 14 days of tick data in `data/raw/*.db`.
**Author**: dashbox-ml team.

---

## 1. Executive Summary

Polymarket's NegRiskAdapter contract lets anyone:

- **Mint**: deposit `1 USDC` → receive `1 YES + 1 NO` token for one bin
- **Merge**: deposit `1 YES + 1 NO` of the same bin → receive `1 USDC`

This creates two arbitrage primitives:

| Type | Trigger | Action | Profit per token |
|---|---|---|---|
| **BID arb** | `YES_bid + NO_bid > 1` | mint $1, sell both into bids | `sum − 1 − fees` |
| **ASK arb** | `YES_ask + NO_ask < 1` | buy both at asks, merge to $1 | `1 − sum − fees` |

After three scan iterations and a full replay validation:

- **~1,400 BID-arb events and ~1,400 ASK-arb events exist in 14 days** of our 51-city tick data — measured directly from the order-book JSON. ~200 events/day total.
- **Median state is no-arb**: `bid_sum` median = 0.96, `ask_sum` median = 1.04. Arbs are rare 1%-tail events.
- **90% of events close in the next tick we capture** (10s sampling). Real lifetime is much shorter — likely sub-second for the modal event.
- **The most actionable cells** are the few dozen events per week with edge ≥ 5% AND lifetime > 30s (illiquid bins, weak MM presence). Estimated 3–5 per day, $10–50 capacity each.
- **A critical data-quality issue was discovered** during validation: the collector's scalar `best_bid` / `best_ask` columns are a noisy mix of `last_trade_price` and individual price-level updates — *they are not the top of the book*. The first two scan iterations all reported inflated arbs that did not exist when verified against the full book.

This document covers methodology, what we measured, what is real, and how to integrate the signal into the existing ML pipeline.

---

## 2. Mechanism Reference (official Polymarket sources)

Cited so future-you doesn't re-derive these.

- Split: *"For every $1 pUSD you split, you receive 1 Yes token and 1 No token."* — [docs.polymarket.com/developers/CTF/split](https://docs.polymarket.com/developers/CTF/split)
- Merge: *"For every 1 Yes token and 1 No token you merge, you receive $1 pUSD."* — [docs.polymarket.com/developers/CTF/merge](https://docs.polymarket.com/developers/CTF/merge)
- NegRiskAdapter contract: `ctf.splitPosition(address(wcol), bytes32(0), _conditionId, Helpers.partition(), _amount);` — mints `_amount` YES + `_amount` NO per `_amount` USDC.

Per-bin behaviour for our temperature markets is identical to standard binary CTF: 1:1:1 ratio. There is no `0.5 YES + 0.5 NO` variant — that was a common misconception worth correcting (a hedged $1 portfolio is `1 YES + 1 NO`, where each leg cost a fraction of $1 *on the open market*, but mint/merge always exchange `1 USDC ↔ 1 YES + 1 NO`).

The neg-risk system additionally permits cross-bin conversions (`convertPositions`: e.g. `NO_bin_5 → YES_bins{0..4} + USDC_residual`), which opens a separate arb family discussed in §8.

---

## 3. Investigation Methodology

Three iterations, each tightening the validity bar:

### 3.1 Pairing scan (scalar-based, initial)
- Walked all ticks chronologically per `(condition_id, bin)`.
- Maintained "latest YES" and "latest NO" scalar quotes.
- Detected arb when `YES_bid + NO_bid ≥ 1.005` or `YES_ask + NO_ask ≤ 0.995`.
- Window: pair valid only if YES and NO tick timestamps within 60s.
- Result: **1,381 BID + 1,149 ASK hits**. Looked extremely promising.

Pairing-window sensitivity confirmed the signal wasn't just a stale-pairing artefact:

```
window    pairs       bid_arb  ask_arb  hit_rate
 1.0s     890,195      1,102      996   0.236%
 5.0s     948,034      1,231    1,074   0.243%
60.0s   1,111,775      1,540    1,211   0.247%
```

### 3.2 Lifetime scan
For each arb-state entry, tracked when the paired state returned to neutral. Result:

```
BID arb (1,395 events)            ASK arb (1,018 events)
  instantaneous: 90.3%              instantaneous: 87.5%
  p95: 12ms                         p95: 5ms
  p99: 2.3min                       p99: 1.1s
  max: 7.9min                       max: 2.3min
```

**Caveat (important)**: "instantaneous" here means "gone by the next tick we observed". Inter-tick gap is ~10s per market, so true lifetime is bounded above by that. Real lifetime for the modal event is somewhere between 0 and 10 seconds.

### 3.3 Book-replay validation
For the top-10 extreme outliers (edge > 10%) on each side, pulled the **full `bids_json` / `asks_json`** snapshots from the same time window. Compared against the scalar values.

**This is the iteration that broke the previous findings.** See §4.

---

## 4. Critical Data-Quality Discovery

### 4.1 What we found

For every one of the top-10 BID outliers:

| Event | Scalar reported | Real book top |
|---|---|---|
| istanbul bin 22 | `YES_bid=0.543, NO_bid=0.987, sum=1.53` | `YES_bid=0.001, NO_bid=0.001, sum=0.002` |
| warsaw bin 27 | `0.640 + 0.860 = 1.50` | `0.640 + 0.010 = 0.65` |
| manila bin 37 | `0.460 + 0.980 = 1.44` | `0.010 + 0.010 = 0.02` |
| hong-kong bin 24 | `0.503 + 0.748 = 1.25` | `0.001 + 0.001 = 0.002` |

**Verdict from replay**: 10/10 BID outliers were "scalar misled" — the apparent arb did not exist in the real order book. Among ASK outliers, 5/10 were artefacts; the other 5 were degenerate cases (one side's ask book completely empty, so "arb" was nominally true but unexecutable).

### 4.2 Root cause (collector bug)

`collector.py:537` defines `_on_ws_tick(token_id, best_bid, best_ask)` which writes a tick row to SQLite. It is wired up at line 449 as `self.ws_feed.on_price_update = self._on_ws_tick`.

In `adapters/ws_adapter.py`, that callback fires from **two different events**:

1. **`price_change`** (lines 105–120) — for each individual price-level update in the changes list:
   ```python
   for ch in changes:
       price = float(ch["price"])
       if side == "bid":
           self.on_price_update(asset_id, price, None)   # arbitrary level, not top
       elif side == "ask":
           self.on_price_update(asset_id, None, price)
   ```
   The `price` here is an arbitrary level being updated — *not* the new top-of-book.

2. **`last_trade_price`** (lines 122–129):
   ```python
   self.on_price_update(asset_id, float(price), float(price))   # bid = ask = trade price
   ```
   The last executed trade price is passed as **both** `best_bid` and `best_ask`. This is why we see so many rows with `bb == ba` — that's the signature of this codepath.

The `_on_book_snapshot` handler at line 100 *does* correctly compute `best_bid = bids[0]` from the actual book, but writes a separate row. The cached `bids_json`/`asks_json` is only updated by `_on_book_snapshot`, so any subsequent `price_change` or `last_trade_price` event writes a row with **stale book JSON + non-top-of-book scalars**.

Net effect: the `best_bid` and `best_ask` columns are not what their names suggest. They are a noisy mix of:
- True top-of-book (when the row came from `book` event)
- An arbitrary level that just changed (when from `price_change`)
- Last-trade price duplicated to both sides (when from `last_trade_price`)

For ML feature engineering this matters too — any model trained on these scalar columns is consuming corrupted signal.

### 4.3 Filed debt items

- **C42** in `D:\dashbox\DEVELOPER_DEBT.md` — collector writes three signals into the same two columns (book top, level updates, last-trade tape). 🔴 surfaced 2026-05-26.
- **D33** in `D:\DashBox-ML\docs\DEVELOPER_DEBT.md` — ML pipeline downstream blast radius: ~30% contamination across aligner, features, labels, inference, backtest. 🔴 surfaced 2026-05-26.

D33 lists the 13 ML modules affected and the 5-step fix plan. The fastest mitigation is a one-line tightening of the aligner filter (`& (best_bid != best_ask)`) — removes ~30% of training/inference rows but eliminates the entire ghost-quote class without touching upstream.

---

## 5. True Book-Derived Findings

Using `MAX(price) for bid`, `MIN(price) for ask` over parsed `bids_json` / `asks_json` (the correct top-of-book), 14 days, 5s pairing window:

```
Total YES/NO pairs sampled:    1,855,691
BOOK-derived BID arb hits:     1,412
BOOK-derived ASK arb hits:     1,409
Effective hit rate:            ~0.15% pairs
```

### 5.1 Sum distribution (the underlying market structure)

```
BID sum (book): median = 0.9600   p90 = 0.9960   p99 = 0.9990   max = 1.0900
ASK sum (book): median = 1.0400   p10 = 1.0040   p01 = 1.0010   min = 0.4000
```

Reading: the books spend almost all of their time in a healthy `bid_sum ≈ 0.96 / ask_sum ≈ 1.04` (4¢ implied spread). Arbs are the long left/right tails. Real BID arbs are modest (max 9% edge); real ASK arbs are wide (min 0.40 = 60% edge) but extremely rare and capacity-limited.

### 5.2 Top genuine BID-side arbs

```
city        bin   timestamp           YES_bid/size       NO_bid/size      sum     edge
jeddah       36   2026-05-25T11:00    0.8400 / 10        0.7000 / 25      1.540   54.0%
manila       37   2026-05-23T06:05    0.8600 / 118       0.6800 / 22      1.540   54.0%
sao-paulo    27   2026-05-16T18:55    0.8910 / 432       0.5250 / 17      1.416   41.6%
chengdu      27   2026-05-16T07:59    0.7000 / 304       0.7000 / 20      1.400   40.0%
miami        74   2026-05-17T14:36    0.7640 / 158       0.6300 / 4       1.394   39.4%
```

Note the capacity asymmetry: the deeper side often has 100+ tokens at top, but the shallower side has 4–25. **Effective capacity per event is bounded by the thin side** — typically $10–$25 of fillable size before slippage.

### 5.3 Top genuine ASK-side arbs

```
city            bin  timestamp           YES_ask/size       NO_ask/size      sum     edge
warsaw           27  2026-05-24T12:32    0.0100 / 1370      0.1400 / 70      0.150   85.0%
austin           82  2026-05-20T22:55    0.0100 / 935       0.3900 / 3732    0.400   60.0%
moscow           23  2026-05-24T11:09    0.2400 / 48        0.2100 / 37      0.450   55.0%
cape-town        21  2026-05-16T11:50    0.0100 / 591       0.4600 / 5       0.470   53.0%
san-francisco    64  2026-05-18T01:45    0.0020 / 493       0.4900 / 7       0.492   50.8%
```

These cluster in bins that are **wildly off the predicted temperature** (essentially zero probability of resolving YES). One side trades at ~$0.01 (correctly priced as "nearly impossible"), the other side has stray ask orders that haven't been swept yet. Capacity is ≤ thin side: typically 5–70 tokens = $1–$30 per event.

### 5.4 Why these inefficiencies exist

The Polymarket temperature markets we track exhibit a specific microstructure:

1. **One synthetic MM dominates pricing**: real BID and ASK book tops at the extremes (~$0.001 bid, ~$0.999 ask). All real orders sit far from mid.
2. **Last-trade price is the "consensus"**: actual transactions cluster around the forecasted-temperature bin, but no one is *resting* limit orders near consensus — they cross the wide spread when they need fills.
3. **Stale stray orders**: when a market maker withdraws (or a model updates), their old asks at $0.01 on the "wrong" bin can sit for seconds before being swept. Same for stale bids at $0.85 on a bin that became unlikely.
4. **Polygon block time (~2s)**: even sophisticated arb bots need ~1–3 seconds per round-trip transaction. Arbs of < 1s lifetime are uncapturable.

This is also why our scan shows so many arbs: most are real momentary gaps, but most are *not capturable* by anyone who isn't co-located with the Polymarket gateway.

---

## 6. Extraction Strategies (Tiered by Execution Capability)

### 6.1 Tier A — HFT (sub-second, WS-direct, pre-funded)
- Scope: ~150 events/day
- Required infrastructure:
  - Direct WS subscription to `gamma-ws.polymarket.com` (no DB roundtrip)
  - Order placement < 200ms via `clob-py` SDK or signed orders to CLOB REST
  - Pre-funded position: ~$5,000 USDC + ~50 of each token pre-minted per active market
  - Polygon RPC with private mempool routing (Flashbots equivalent on Polygon) — optional but cuts MEV theft
- Expected economics: 1–3% edge × $20–100 capacity per event × 150 events/day = $30–450/day gross. Net after fees and gas: $20–350/day.
- **Risk**: capital tied up across 51 cities × N bins; competing with at least 1–2 other HFT bots; race conditions on partial fills.

### 6.2 Tier B — Fast bot (1–30s window)
- Scope: ~3–5 events/day (the rare lifetime > 30s ones; ~50 in 14 days)
- Required infrastructure:
  - DB-poll-based or WS-buffered alerting (1s latency tolerated)
  - Programmatic order placement, no human in loop
  - Pre-funded same as Tier A but smaller
- Expected economics: 2–10% edge × $50–200 capacity × 4 events/day = $4–80/day gross.
- **This is the realistic target for a single-developer build.** Lower capital, more forgiving on latency, doesn't compete head-on with HFT bots.

### 6.3 Tier C — ML-augmented (forecast-edge driven)
- Scope: not "arb" in the strict sense — *information arbitrage*
- Idea: use the ML forecast (mean + bin probability distribution) to identify Polymarket prices that are mispriced relative to our model's prediction. Place resting limit orders on the side we expect to favour.
- Example: if our model gives bin 22 a 35% probability but YES_ask is $0.20 (implied 20%), we have +15pp edge. Place a buy at $0.20 or below — fills cheap when an MM panics, otherwise the order sits.
- **Capacity is much higher** (no need to race; willing to wait). Risk is also higher: model can be wrong, position can sit unfilled for hours.
- Edge measurement: backtestable from existing data (forecast snapshots + tick data). See `docs/EDGE_INVESTIGATION.md` for prior analysis.

---

## 7. Recommendations & Next Steps

### 7.1 Immediate (this sprint)
1. **Fix collector data quality** — see **C42** in `D:\dashbox\DEVELOPER_DEBT.md` for two options (clean schema split vs. preserve-and-restrict). Future ML features must derive from `bids_json` / `asks_json` until C42 lands.
2. **Tighten ML aligner filter** — see **D33** step 1: add `& (best_bid != best_ask)` to `aligner/core.py:71-73`. One line removes the 30% ghost-quote contamination without touching upstream.
3. **Add book-derived helpers** to `dashbox_ml.features`: `top_bid(bids_json)`, `top_ask(asks_json)`, `book_sum_bid(yes_bj, no_bj)`, `book_sum_ask(yes_aj, no_aj)`. Use these everywhere instead of the raw scalars (D33 step 2).
4. **Backfill audit** — run §5's scan on the full archive (not just 14 days) to confirm the distribution shape is stable over time and isn't driven by a few outlier days.

### 7.2 Short-term (next 1–2 sprints)
1. **Build Tier-B executor skeleton** in `dashbox-ml` (or a sibling repo). Components:
   - WS listener for `bids_json` / `asks_json` updates (or read DB tail with < 1s latency)
   - Arb detector module — pure function `(yes_book, no_book) → ArbSignal | None`
   - Order placement adapter (CLOB REST or `clob-py`)
   - Risk gate: max-capital-per-event, max-events-per-hour, blacklist if 3+ losses in a row
   - Backtest harness: replay historical book ticks through the detector and simulate fills against the observed book + 200ms latency
2. **Document the cross-bin neg-risk arb family** (sum of YES across bins should = $1; if < 1, mint full-set arb across all bins). This is a separate, potentially larger opportunity — outside the scope of this doc.

### 7.3 Longer-term (ML integration)
The eventual system is **Tier C**, where the ML pipeline drives the arb executor instead of treating it as a separate concern:

```
                        weather forecasts (NOAA, OM, ECMWF)
                                    │
                                    ▼
                          dashbox_ml model
                                    │
                          ┌─────────┴─────────┐
                          ▼                   ▼
                 predicted bin pdf       confidence interval
                          │                   │
                          └────────┬──────────┘
                                   ▼
                    expected-value table per bin
                                   │
                                   ▼
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼
   classic arb detector (book sum)      EV-vs-price detector (Tier C)
                 │                                   │
                 └─────────────────┬─────────────────┘
                                   ▼
                          unified order router
                                   │
                                   ▼
                              Polymarket CLOB
```

Integration touchpoints with existing code:
- `dashbox_ml.predictor` should emit a per-(city, target_date, bin) probability distribution, not just a point estimate.
- `pipeline/registry/forecast_snapshots` already captures per-(city, target_date, model, run_time, bin_prob) — this is the input feature stream for the EV-vs-price detector.
- The executor lives outside `dashbox_ml` (separate process / repo) but consumes the same `bids_json`/`asks_json` updates the ML training set uses.

Open questions to resolve before building Tier C:
1. **Calibration**: how well-calibrated are our bin probabilities? If the model says 35% and reality says 20%, Tier C bleeds money. Need a calibration report against resolved markets.
2. **Sample size**: with 51 cities × ~150 days of data, we have ~7,500 resolved bins. Sufficient for marginal calibration, marginal for conditional (e.g. by forecast lead time).
3. **Adversarial selection**: if our orders are visible to other bots, they may pick off the ones where their info is fresher. Mitigation: small order sizes, randomized placement, possibly hidden orders if Polymarket supports them.

---

## 8. Out of Scope (Future Work)

- **Cross-bin neg-risk arb**: `convertPositions` lets you swap `NO_bin_k → ∪{YES_bin_j, j≠k} + USDC_diff`. There is a second arb family here when `sum(YES_ask_j) < 1`. Not measured in this analysis.
- **Cross-city correlation**: temperature bins for neighbouring cities (e.g. shanghai + chengdu) are highly correlated. A model that knows shanghai resolved at 25°C should update its chengdu prior. This is information arb across markets, not within a market.
- **Polymarket-vs-Open-Meteo discrepancy**: if Polymarket's implied temperature diverges from OM forecast, the divergence itself is a tradable signal — though one we already chase via §7.3 Tier C.

---

## 9. Source Artifacts

Reproduce all findings in this doc from:

- `D:\dashbox\scripts\arb_lifetime_scan.py` — §3.2 lifetime distribution
- `D:\dashbox\scripts\arb_replay_validator.py` — §4 validation against full book
- `D:\dashbox\scripts\arb_scan_from_book.py` — §5 true book-derived scan
- Raw data: `D:\DashBox-ML\data\raw\*.db` (14-day window as of 2026-05-26)

All scripts are idempotent and read-only against the SQLite archive. Re-run them whenever the data window updates to refresh §5 numbers.
