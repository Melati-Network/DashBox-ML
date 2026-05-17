# Developer Debt — DashBox-ML

Tracked backlog of **known, deliberately deferred** work. Each item is a
real defect or strategy gap with evidence, not a nice-to-have. Nothing
here is "done"; do not treat affected outputs as trustworthy until the
item is closed. Cross-refs: `docs/Edge_Extraction_Engine_Technical_Documentation_v1.2.md`
(EEE doc, line refs below) and `docs/archive/AUDIT_LABEL_LEAKAGE_2026-05-17.md`
(audit §7/§8).

Status legend: 🔴 not started · 🟡 partially mitigated · 🟢 done (move out).

---

## D1 — Re-spine the model zoo to return / mispricing 🟢 (2026-05-17)

**RESOLVED.** `fusion.py` rewritten: spine = m1→price-free `model_prob`,
`gross_edge = model_prob − market_prob`; m3 predicted-return, m4
prob_positive, m5 regime are the confidence/regime gates; m7
is_impossible is a hard block; m6 is_winning only selects EXTENDED hold;
m2 demoted (unused). Verified on real data (clean run, honest 0 trades on
edgeless 2-day data) + synthetic positive/negative cases. Original
analysis kept below for context.



**What.** The de-facto signal spine is outcome/temperature classifiers
(m1 temp, m2 winning_bin, m6 is_winning, m7 is_impossible). The EEE doc
explicitly states this is **NOT a weather-forecasting system** but a
financial edge engine whose labels must be **realized returns after
spread** (EEE doc lines 40, 56, 603, 882, 889–891) and whose decision is
`gross_edge = model_prob − market_prob` then net of cost (788–797).

**Why it matters.** Predicting the resolved outcome is not the product;
predicting *mispricing/return vs the price* is. Outcome models also
inherit the per-market-constant-label group-leak risk (audit §7).

**Acceptance.** Realized-return-after-spread target (m3) + `prob_positive`
+ `regime` become the spine; `gross_edge = model_prob − market_prob`
computed explicitly; m6/m7/m2 demoted to auxiliary or reframed. Group-
disjoint eval (already implemented) + ≥~80 days data.

## D2 — Replace heuristic multiplicative fusion with EV / net_edge / Kelly 🟢 (2026-05-17)

**RESOLVED.** Heuristic `fusion_score = (1+m6·w)(1+m2·w)…` removed.
Decision now per EEE §9.1: `net_edge = gross_edge − spread − gas −
slippage`, `prob_win`, `ev`, the Five Guards (§11.1), and fractional
Kelly sizing with cap (§11.2). Emits the full §9.2 schema **plus** the
columns the backtest engine consumes (`best_bid/ask`, `bid/ask_depth`,
`spread_pct`, `net_edge`, `label_realized_return_2h`) — the prior code
never emitted `net_edge`, so the backtest's `net_edge>0.12` filter could
*never* pass; that contract gap is now closed. Synthetic test proves a
crafted positive-edge row → BUY_YES with correct net_edge & capped Kelly
size; negative-edge / illiquid rows correctly rejected. Original analysis
kept below for context.



**What.** `fusion.py` builds `fusion_score` by multiplying ad-hoc
`(1 + m6_prob·w)`, `(1 + m2_match·w)`, … and treats spread/depth as a
binary *filter*. The EEE doc requires
`net_edge = gross_edge − spread_cost − gas − slippage` (lines 794, 882,
977) and Kelly sizing `b = edge/(1−prob_win)` (985), i.e. an EV
quantity comparable to the doc's 12 %/20 % thresholds.

**Why it matters.** The current score has no EV interpretation; marginal
trades whose edge < cost can still pass (`fusion_score>0` and
`spread<15 %`). Cost is gated, not subtracted from expected value.

**Acceptance.** Decision driven by `net_edge` (cost subtracted) and
calibrated `prob_win`, sized by Kelly, vs the doc thresholds.

## D3 — Backtest on realized-return-after-spread, m3-centric 🔴

**What.** Backtest must use **realized return after spread**
(`entry=best_ask`, `exit=best_bid`), per EEE doc 882/889–891 — not
mid-price returns and not is_winning. Confirm the backtest path consumes
the return label and the re-spined decision (depends on D1/D2).

**Acceptance.** Backtest PnL computed from realized-return-after-spread on
group-disjoint, ≥~80-day data; documented.

## D4 — Single source-of-truth price-feature taxonomy 🟡

**What.** Implemented #1 hardcodes a `PRICE_FEATURE_COLS` set in
`trainer.py` and a per-model `price_exogenous` flag. This should become a
documented feature-group contract (which model class may consume which
group: outcome/model_prob vs return/microstructure/behavioral), enforced
in one place, ideally dropped at the feature stage.

**Why.** Hardcoded substring/exact lists have repeatedly under/over-matched
(see the `winning_bin`/`actual_temp_c` audit). A single typed contract
prevents the recurring "price used in two places" bug family.

**Acceptance.** One declarative feature-group registry; models declare the
groups they may use; CI/test asserts no out-of-policy column reaches a
model. (Partially mitigated by #1 + #3 below.)

## D5 — model_prob ↔ market_prob guard at the fusion/inference layer 🟡

**What.** Implemented #3 adds a `test_model_vs_market_corr` guard for
**binary** models in training. The same circularity check must also cover
the **regression→`norm.cdf(z)`→model_prob** path that `fusion.py`
actually uses for M1, and run at inference/decision time, not only in
training.

**Acceptance.** Fusion logs/records corr(`m1_model_prob`, `market_prob`)
on the live decision set; high corr → flag/suppress signal.

## D6 — Data sufficiency: ≥ ~80 days before any metric is trusted 🔴

**What.** All current numbers are on ~1.7 days → single split, no real
walk-forward, no calendar/seasonal coverage. Group-disjoint eval is
implemented but cannot validate anything on 1.7 d.

**Acceptance.** Re-run + re-audit on ≥ ~80 days with walk-forward over
market groups (audit §7 open item 1). Until then, m1/m2/m6/m7 are **not
validated**.

## D7 — Corrupt `taipei.db` (1/51 cities silently dropped) 🔴

**What.** `taipei`: `database disk image is malformed` in both aligner and
ingestion. The synced/archived `data/raw/taipei.db` is corrupt.

**Acceptance.** Re-pull taipei from the VPS (or repair via
`.recover`); confirm aligner + ingestion succeed; document in
`WEEKLY_MAINTENANCE.md` how to detect/repair a corrupt city DB.

## D8 — Stale-model / registry hardening 🔴

**What.** A failed training run leaves the previous `models/baseline_v1/*`
and `registry.json` in place; inference then silently runs **stale**
models (this exact trap produced misleading backtest numbers on
2026-05-17). No pre-train backup/versioning exists.

**Acceptance.** Pre-train atomic snapshot + retention; inference refuses
or loudly warns if a model artifact is older than its data / registry is
inconsistent.

## D9 — m2 `winning_bin` framing is weak 🔴

**What.** 39-class classification; under the correct group-disjoint split
it is near-chance on 1.7 d and structurally redundant with the
distributional view. Revisit as part of D1 (likely subsumed by a
distribution/return formulation), not maintained as a standalone target.

## D10 — Pipeline integration smoke-test on time-rescaled data 🔴

**What.** There is no single test that runs the **global** pipeline
(aligner→labels→features→training→inference→backtest) end-to-end with
walk-forward multi-fold + m3 enabled + group-disjoint + price firewall +
the corr guard, asserting invariants. The 80-day/15-day gates are
*validation* guards, NOT prerequisites to *run* the code — so codebase
correctness must be testable in seconds, decoupled from calendar data.

**Why it matters.** Today the only way to "see m3 / walk-forward / a
non-zero backtest" is to wait months OR hand-hack guards (as done for
the 2026-05-17 manual test). The backtest engine's trade math (PnL,
winrate, Sharpe, drawdown) is currently NOT exercised end-to-end because
the live funnel yields 0 trades on small/edgeless data (it IS unit-tested
in `tests/test_backtest.py`, but never via the real pipeline).

**Acceptance.** A pytest that builds a fixture from the real 2-day data
with **timestamps rescaled** so the span > 80 days (and a forced/synthetic
signal path so ≥1 BUY_YES reaches the backtest), asserting: 8/8 (or
expected skips); 0 leak/price cols; group OVERLAP=0; corr recorded;
artifacts+registry written; backtest produces a numeric (non-error)
summary. Then "is the codebase healthy?" = run pytest in seconds, anytime,
while real data accrues. Results from rescaled data are PLUMBING ONLY —
never quote as performance.

## D11 — Full L2 order-book (`bids_json`/`asks_json`) memory/usage plan 🔴

**What.** The collector stores the full Level-2 book per tick
(`bids_json`/`asks_json`). The local append-only archive keeps them at
full fidelity (correct — needed for slippage/depth, EEE doc §10 /
lines ~907–914); DuckDB/training currently DROP them (`DROP_COLUMNS`).
There is no defined plan for *how* to use them, and at 51 cities × ~thousands
of bins × 15-min ticks × a year the raw JSON is very large — a memory/cost
risk once data grows, with "no idea what to build" today.

**Why it matters.** Deferring with no plan means either (a) the data is
collected forever and never used, or (b) someone naively loads all JSON
into RAM later and OOMs. Decide the usage contract *now*, before the data
is huge.

**Suggested usage (recommendation, not yet built).**
1. **Keep raw JSON ONLY in the append-only archive** (already the design).
   Never put `bids_json`/`asks_json` into DuckDB, parquet, or any model
   input.
2. **One-off / incremental extractor job** that *streams* the archive
   per `(city, time-window)` and derives **compact scalar** features —
   never materialising all books in memory:
   - depth at N levels, cumulative size to move price X bps,
   - **realized slippage for a $Y order** (walk the book → fill price −
     best price), feeding cost-aware `net_edge` and Kelly sizing
     (EEE doc 907–914, 985; ties to D2),
   - book-imbalance beyond top-of-book, microprice.
3. Training/inference consume **only the derived columns** (bounded
   width), produced incrementally like the existing DuckDB ingest.
4. Retention: VPS ticks already pruned by `prune_vps.py`; the local
   archive keeps raw JSON but feature derivation is incremental and
   memory-bounded, so growth is disk-only, never RAM.

**Acceptance.** A documented order-book feature contract + a
memory-bounded incremental extractor; training never touches raw JSON;
slippage feeds the (future) net-edge/Kelly path (D2). Revisit when the
return-spine work (D1) lands.

## D12 — EEE risk/sizing completeness (spun off from D1/D2) 🔴

D1/D2 implemented the core net-edge/Kelly decision. These EEE pieces were
deliberately **NOT faked** (no model / portfolio state available) and
remain open:

1. **Risk model for `max_drawdown_2h`.** The §11.1 Drawdown Guard and the
   §11.2 Kelly `risk_cap = 0.05/max_dd` are SKIPPED — no model predicts
   max_dd and the label is forward-looking (leakage). Needs a trained
   risk model; until then Kelly uses `min(kelly·frac, cap)` only.
2. **Daily circuit breakers (§11.4)** — `daily_drawdown < 10%` is
   portfolio/live state, not a per-row feature; belongs in an execution
   `RiskManager`, not the per-row decision.
3. **`prob_win` calibration** — currently `prob_win = model_prob` (the m1
   Gaussian), exactly per §9.1 step 5; revisit with a calibrated
   classifier when the return spine matures (ties to D6 data).
4. **BUY_NO / short side & cross-bin arbitrage (§9.3)** — Phase-1
   inference is long-YES only; the doc's overpriced-bin SELL and
   distribution arbitrage are not implemented.
5. **m3/m8 wiring** — m3 predicted-return is now an output + the m8
   sign-conflict veto is applied, but m3 magnitude is not yet a primary
   sizing input (subsumed by D6: needs a trustworthy m3 first).

## D13 — Strategy intent vs implementation (capture before data grows) 🔴

Recorded so the trading thesis is not lost while we wait for data (D6).
The **core PnL concept is correct and already implemented**: profit from
*pre-resolution repricing* within ~2 h driven by forecast-edge vs market
price (`net_edge`, exit time-boxed) — the bin need NOT win; being
less-wrong than the market and the market correcting toward us is what
pays. The pieces below are intended behaviour that the current code does
NOT do (or only does implicitly) and must not be forgotten:

1. **Bin focusing is continuous, not a hard 5-bin lock.** Today every
   bin is scored independently each tick; focusing emerges from
   `model_prob = norm.cdf((pred_tmax − bin)/sigma)` + edge + guards, and
   re-scores as the forecast updates. Optional future knob: a forecast
   window (±k bins, k from `sigma`/forecast error) to cut noise/compute —
   but it must not blind us to mispriced far bins (EEE §9.3). Decide if
   this is worth a config gate after D6.
2. **Timing intelligence is learned, not engineered.** "Market gets busy
   < n h before peak", "impossible bins resolve < n h before peak",
   "enter only near the peak" — the doc supports this via regime,
   `hours_to_resolve`, `fc_peak_hour`, m7 is_impossible, behavioural
   features, but the model can only LEARN it with enough calendar data
   (D6). Until then it is NOT guaranteed; do not assume the model times
   entries. Revisit/validate this explicitly at the ~30-day and
   ~80–90-day checkpoints.
3. **Basket / distribution play (long winner YES + NO/short the rest)**
   — the user's intended structure. NOT built: Phase-1 is long-YES,
   single-bin only. This is the same scope as **D12.4** (BUY_NO/short +
   cross-bin arbitrage, EEE §9.3). Keep the basket framing on record:
   it expresses a *distribution-collapse* bet, distinct from the
   per-bin edge loop; design it as a portfolio layer on top of the
   per-bin `net_edge`, not a replacement.
4. **"Winning" vs "repricing" must stay explicit** in docs/UX: signals
   are mispricing bets exited before resolution, not bin-win bets.
   Guard against future code/feature work that quietly optimises for
   resolution outcome (that path is exactly the leakage we removed).

**Acceptance.** When D6 data exists: (a) validate that timing behaviour
(point 2) actually emerges (regime/`hours_to_resolve` carry signal on a
group-disjoint holdout); (b) prototype the basket/distribution layer
(point 3) on top of D2's `net_edge`; (c) decide the forecast-window
knob (point 1). Until then this item only *preserves intent*.

---

## Done / implemented (kept for traceability)

- ✅ Training crash fixes (`itertools.chain`, multiclass `log_loss`).
- ✅ Column label-leak guard (`LEAK_COLS` exact-name + tripwire) — audit §1–§6.
- ✅ Group-disjoint purged split (`training.group_split`) — audit §8.
- ✅ #1 Price-feature firewall (`price_exogenous` per outcome model).
- ✅ #3 Binary model ↔ market-price correlation guard
  (`test_model_vs_market_corr` + warn threshold).
- ✅ Ingestion mixed-ISO8601 `obs_valid_time` parse fix.
- ✅ D1 re-spine to return/mispricing + D2 EEE net-edge / EV / fractional
  Kelly decision engine (`fusion.py` rewrite; EEE §9.1/§9.2/§11). Residual
  EEE risk/sizing pieces spun off to **D12**.

*Owner: ML/dev. Reviewed when training behaviour or strategy changes.
Linked from README.*
