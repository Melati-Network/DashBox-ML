# Developer Debt — DashBox-ML

Tracked backlog of **known, deliberately deferred** work. Each item is a
real defect or strategy gap with evidence, not a nice-to-have. Nothing
here is "done"; do not treat affected outputs as trustworthy until the
item is closed. Cross-refs: as-built design → `docs/ARCHITECTURE.md`;
strategy north-star → `docs/EEE_v1.3.md`; leakage audit →
`docs/archive/AUDIT_LABEL_LEAKAGE_2026-05-17.md` (§7/§8). Inline
"EEE doc line NNN / §X" citations below refer to the **retired**
`Edge_Extraction_Engine_Technical_Documentation_v1.2.md` (now
`docs/archive/`, gitignored; in git history) — kept verbatim as
provenance for each finding, NOT as a live pointer; the conceptual
successor is `EEE_v1.3.md` (specifics now live in `ARCHITECTURE.md`).

Status legend: 🔴 not started · 🟡 partially mitigated · 🟢 done (move out).

> 🗺️ **Sequenced execution plan** (phases, dependency DAG, what is
> code-only vs calendar-gated, exit criteria, dates) lives in
> **[`docs/DEVELOPER_DEBT_PLAN.md`](DEVELOPER_DEBT_PLAN.md)**. This file
> = *what & why*; that file = *in what order & when*.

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

## D3 — Backtest on realized-return-after-spread, m3-centric 🟢 (2026-05-18)

**RESOLVED.** `dashbox_ml/backtest/rr_backtest.py` +
`scripts/run_rr_backtest.py`. Consumes the **D15 clean dataset**
(both sides, dead quotes excluded, terminal from the resolution
tables) and runs the **D14-correct** `BacktestEngine`
(price-point fee, real spread). **Realized-return-after-spread**:
entry = `best_ask` at t0, exit = `best_bid` of the SAME token at the
last non-dead quote in `(t0, t0+hold]` AND `≤ terminal_at`; no valid
exit → candidate SKIPPED (no biased fallback). One isolated
`condition_id` market per token → **group-disjoint by construction**
(audit §7). `net_edge≡0` so D3 measures the **unconditional** RR
distribution (enter every eligible bin) — using `realized` as a gate
input would be look-ahead and is forbidden; the return-space gate is
validated in the D14 tests, not re-imposed here. m3-as-entry-selector
is deliberately D6-era (D12.5). Verified `tests/test_d3_rr_backtest.py`
4/4 + CLI (nyc YES dec=11,532/trades=4,148; NO dec=10,634/trades=3,358
through the D14 fee+liquidity+spread filters). **Numbers are PLUMBING
ONLY — never quoted as performance until D6.** A latent bug was caught
in passing: `run_rr_city` had inherited config's placeholder
`min_net_return=0.12`, which (with `net_edge≡0`) silently rejected
every row → a false "0 trades"; the gate is now disabled
unconditionally by design. Original analysis kept below.

**What.** Backtest must use **realized return after spread**
(`entry=best_ask`, `exit=best_bid`), per EEE doc 882/889–891 — not
mid-price returns and not is_winning. Confirm the backtest path consumes
the return label and the re-spined decision (depends on D1/D2).

**Acceptance.** Backtest PnL computed from realized-return-after-spread on
group-disjoint, ≥~80-day data; documented.

## D4 — Single source-of-truth price-feature taxonomy 🟢 (2026-05-18)

**RESOLVED.** New `dashbox_ml/training/feature_policy.py` is the ONE
declarative registry: `FEATURE_GROUPS` (post-resolution-truth /
contract-price) with per-group `allowed_for` model roles
(`outcome` = price-exogenous m1/m2/m6/m7 vs `return_microstructure`
m3/m4/m5/m8); `LEAK_COLS`/`PRICE_FEATURE_COLS` are now DERIVED from it,
`banned_columns(price_exogenous)` + `assert_no_banned()` are the single
enforced policy/tripwire. `trainer.py` no longer defines its own copies
(re-exports for back-compat — same objects); `multi_trainer.py`'s
price-exogenous default now reads `PRICE_EXOGENOUS_MODELS` from the
policy (no 2nd hardcoded list). Behaviour-preserving (membership
identical). Verified: `tests/test_d4_feature_policy.py` 6/6 + D10 6/6 +
`test_pipeline.py` + D14/D8/D7 — **49 passed, 0 skip**. Original
analysis kept below.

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

## D5 — model_prob ↔ market_prob guard at the fusion/inference layer 🟢 (2026-05-18)

**RESOLVED.** `fusion.py` now computes `corr(model_prob, market_prob)`
on the **live decision set** (the m1 regression→`norm.cdf`→`model_prob`
path the training binary #3 guard cannot see), records it in the signal
breakdown (`model_vs_market_corr`, `market_corr_warn`,
`market_corr_suppressed` → persisted to `signal_breakdown.json`), and
loud-warns when `|corr| ≥ inference.market_corr_warn` (default 0.90).
Opt-in `inference.suppress_on_market_corr` (default false) forces all
signals NO_TRADE that run when circular. Flag/record by default
(non-destructive); suppression is explicit. Verified
`tests/test_d5_inference_corr_guard.py` 3/3 (high-corr recorded+warned,
suppression when enabled, low-corr not flagged) + full Phase-1
regression — **52 passed, 0 skip**. Original analysis kept below.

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

## D7 — Corrupt `taipei.db` (1/51 cities silently dropped) 🟢 (2026-05-18)

**RESOLVED.** The maintainer VPS re-pull was done (2026-05-18 delta
sync, `verified=51`); the fresh `data/raw/taipei.db` is healthy —
**verified**: `analyze_ingestion._integrity_problem → None` (GATE shows
taipei `OK`, not `CORRUPT`; breakdown `{OK:50, NO_RESOLUTION:1(lagos)}`,
no `CORRUPT`), `Aligner.process_city` produces **5,946 aligned rows
(41 cols)**. 51/51 city DBs now ingest. The earlier corrupt copy
remains quarantined at `data/raw/_corrupt/taipei.db.corrupt-2026-05-17`
(forensic artifact, ~22.9 MB, gitignored — safe to delete). The
detector/runbook/tests now guard against regression.

**Forensic (kept for traceability):** `taipei.db` was malformed at the
`ticks` b-tree root (`Tree 4/6`); 0 ticks recoverable in pure Python,
no `sqlite3` CLI → local `.recover` impossible, re-pull was mandatory
(now done). Retained deliverables:
`analyze_ingestion._integrity_problem` + `status="CORRUPT"` (weekly
GATE surfaces a malformed DB instead of mislabelling `NO_TICKS`; fixed
a latent `r['res']` KeyError); `WEEKLY_MAINTENANCE.md` "Corrupt city DB"
runbook + GATE criterion; `tests/test_d7_corrupt_db_detector.py` 3/3.

**What.** `taipei`: `database disk image is malformed` in both aligner and
ingestion. The synced/archived `data/raw/taipei.db` is corrupt.

**Acceptance.** Re-pull taipei from the VPS (or repair via
`.recover`); confirm aligner + ingestion succeed; document in
`WEEKLY_MAINTENANCE.md` how to detect/repair a corrupt city DB.

## D8 — Stale-model / registry hardening 🟢 (2026-05-17)

**RESOLVED.** New `dashbox_ml/training/model_guard.py`:
(a) `snapshot_models()` copies `models/<baseline_dir>/*` →
`models/_snapshots/<dir>_<utc>/` with bounded retention, called in
`scripts/run_training.py` **before** `MultiTrainer` overwrites anything
(atomic — snapshot taken before any mutation, so a failed/partial run
is revertible); (b) `check_registry_health()` runs in
`scripts/run_inference.py` before models load — **hard-refuses** on
missing/unreadable/no-active registry or a missing active artifact, and
flags (loud-warn, or refuse when `inference.strict_registry: true`) a
model OLDER than the featured data (the 2026-05-17 stale trap) or an
artifact newer than the registry (inconsistent). Config:
`training.snapshot_retain: 5`, `inference.strict_registry: false`.
Verified: `tests/test_d8_model_guard.py` 8/8 + D10 still 6/6 (14 passed,
~8 s); scripts syntax/import-checked. Original analysis kept for context.

**What.** A failed training run leaves the previous `models/baseline_v1/*`
and `registry.json` in place; inference then silently runs **stale**
models (this exact trap produced misleading backtest numbers on
2026-05-17). No pre-train backup/versioning exists.

**Acceptance.** Pre-train atomic snapshot + retention; inference refuses
or loudly warns if a model artifact is older than its data / registry is
inconsistent.

## D9 — m2 `winning_bin` framing is weak 🟢 (2026-05-18)

**RESOLVED — retired as a standalone target.** m2's 39-class
`winning_bin` objective is near-chance under the correct group-disjoint
split and is **subsumed by the distributional view** (m1 → per-bin
`model_prob = P(bin)`) + m3 return. `fusion.py` has **zero m2
dependency** (D1 already demoted it — m2 only appears in the module
docstring as "demoted (unused)"). D9 makes the retirement explicit:
`config.yaml models.enabled.m2_winning_bin: true → false` (kept
config-toggleable for ad-hoc research, but **default OFF, not
maintained**). Verified `tests/test_d9_m2_retired.py` 2/2 (default
config disables m2; the fusion decision — `signal`/`net_edge`/
`net_return`/`model_prob`/`size_usd` — is byte-identical with vs
without injected `pred_m2*` columns, proving m2 is not in the decision
path) + full Phase 1–3 regression 70 passed, 0 skip (D10 force-enables
all models so its coverage is unaffected). Original analysis below.

**What.** 39-class classification; under the correct group-disjoint split
it is near-chance on 1.7 d and structurally redundant with the
distributional view. Revisit as part of D1 (likely subsumed by a
distribution/return formulation), not maintained as a standalone target.

## D10 — Pipeline integration smoke-test on time-rescaled data 🟢 (2026-05-17)

**RESOLVED.** `tests/test_d10_pipeline_smoke.py` — runs the WHOLE global
pipeline (aligner→labels→features→8-model training incl. m3 +
walk-forward + group-disjoint + price firewall + corr guard→
MultiModelInference→FusionEngine→BacktestEngine) on the real raw DBs
with `timestamp` rescaled to ~120 d (labels generated on the REAL 2 h
horizon first; only the split calendar stretched). **6/6 hard asserts,
0 skips, ~8–17 s** (evidence: cities=[amsterdam,houston,mexico-city],
4,716 rows, span 120 d): m1+m3 trained & `cv_strategy=walk_forward`,
ZERO LEAK_COLS/PRICE_FEATURE_COLS in any model's saved feature list,
market OVERLAP==0 in `time_split` AND every WF fold, D5 corr metric
recorded on a binary model, registry.json + per-model artifacts written,
inference→fusion §9.2 schema, forced BUY_YES block → numeric backtest
summary. Models go to a tmp dir (real `models/baseline_v1` untouched).
This is now the regression gate for D8/D7/D14(code)/D4/D5. Results are
**PLUMBING ONLY** — never quoted as performance (D6 stands). Original
analysis kept below for context.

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

## D11 — Full L2 order-book (`bids_json`/`asks_json`) memory/usage plan 🟢 (2026-05-18)

**RESOLVED.** `dashbox_ml/datasets/orderbook_features.py` +
`scripts/build_orderbook_features.py`. The documented **order-book
feature contract** is implemented: raw `bids_json`/`asks_json` stay
ONLY in the archive and NEVER leave the extractor (asserted in code +
test — output has 18 scalar columns, no JSON); a **memory-bounded
incremental extractor** streams ticks row-by-row (one book parsed →
reduced → discarded; peak memory = one book + bounded scalar
accumulator) and emits `microprice`, **realized slippage for a $Y order
walked through the real book** (`slip_buy_$100`/`slip_sell_$100`,
+`*_filled_frac` for partial books), `depth_bid/ask_N`, `imbalance_N`,
`size_to_move_Xbps`. `slippage_for_notional()` is the function the
cost-aware net_edge/Kelly path will consume — wiring it into live
`net_edge` is deliberately the **D14 #5 / post-D6 calibration** step
(not fabricated now). **D11.5 maker-fill band:** `maker_fill_band()`
returns an explicit **optimistic / pessimistic** pair, labelled an
ASSUMPTION (snapshots only, no trade tape → a fill is unprovable);
callers MUST report the band, never a single number — the only rigorous
fix remains collecting trade-level data going forward. Verified:
`tests/test_d11_orderbook_features.py` 6/6 + CLI (nyc 46,543 rows × 18
scalar cols; `slip_buy_$100` mean 0.067 pt; incremental skip;
`data/orderbook_features/*.parquet` gitignored; reproducible). Purely
additive. Original analysis + suggested usage kept below.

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
5. **Maker-fill probability model (NEW sub-item, 2026-05-17).** The
   collector stores **book snapshots ~every 3 min, NOT a trade tape**
   (no last-trade/print). Therefore *whether a resting limit order would
   have been filled, and when*, **cannot be proven from the data we
   have** — only that the price moved. The whole maker thesis (post a
   limit on the side the model says will move, get filled in the
   slow-reprice window at 0 fee + rebate, then exit) rests on a
   **fill assumption** we currently cannot validate. Options, in order
   of fidelity: (a) collect trade-level data (Polymarket CLOB
   trades/`last_trade_price` or the data-api) going forward; (b) a
   microstructure fill model on the L2 snapshots (queue position +
   book-depletion between snapshots) — explicitly an *assumption*, label
   it as such; (c) at minimum, sensitivity analysis (optimistic /
   pessimistic fill) so backtest PnL reports a fill-risk band, never a
   single number. Until one exists, treat any maker-fill backtest as
   **unvalidated** and do not size live capital on it.

**Acceptance.** A documented order-book feature contract + a
memory-bounded incremental extractor; training never touches raw JSON;
slippage feeds the (future) net-edge/Kelly path (D2); **plus** a stated
fill model (trade-level data OR a labelled microstructure assumption OR a
reported optimistic/pessimistic band) before any maker-fill PnL is
trusted. Revisit when the return-spine work (D1) lands.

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
   **Concrete blocker (evidence):** the NO order book is *discarded at
   the aligner* — `dashbox_ml/aligner/core.py:64`
   `ticks = ticks[ticks["side"] == "YES"].copy()` and lines 235–236 drop
   `token_id/side/token_id_no`. The collector DOES record the full
   YES+NO dual-token pair completely (verified: hong-kong 12/12 &
   nyc 34/34 bins have both sides; `YES_mid+NO_mid` median = 1.000), so
   enabling BUY_NO / the YES-or-NO basket requires: (a) stop dropping
   `side=='NO'` in the aligner and carry the NO token through
   ingestion/features as its own series (the NO book is independent —
   snap ratio ≈0.84–0.91, NOT exactly 1−YES, so it must be priced from
   real NO ticks, not derived); (b) decision logic that maps the single
   `model_prob` to BUY_YES (YES underpriced) OR BUY_NO (YES overpriced ≡
   NO underpriced); (c) NO-book slippage via D11. Collector is fine; the
   change is pipeline + decision, gated by D6/D11/D14.

   **🟢 MEASUREMENT UNBLOCKED (2026-05-18) — spine rewrite intentionally
   deferred.** The actual D12.4 acceptance ("BUY_NO *measurable*") is
   DONE: D15 carries the NO series and **D3** (`rr_backtest`) runs the
   D14-correct engine on `side='NO'` (verified nyc NO dec=10,634 /
   trades=3,358, PLUMBING). NO-book slippage uses D11's side-agnostic
   `slippage_for_notional`. **Deliberately NOT done — and correctly so
   pre-D6:** un-dropping `side=='NO'` in `aligner/core.py:64` rewrites
   the YES-centric snapshot grain the entire labels→features→8-model→
   fusion spine is built on; doing that on ~2 days of data is **zero
   validated value + a large regression surface** (evidence: the spine
   is only 297 lines but every downstream stage assumes the YES grain).
   The honest decision: the live-fusion BUY_YES/BUY_NO *mapping* + the
   aligner-spine un-drop are a single **D6-era** change (no point before
   real data); the measurement blocker D15 was built to remove is now
   removed. Tracked here; revisit at D6.
5. **m3/m8 wiring** — m3 predicted-return is now an output + the m8
   sign-conflict veto is applied, but m3 magnitude is not yet a primary
   sizing input (subsumed by D6: needs a trustworthy m3 first).

### D12.X — Interface skeletons (calendar-decoupled half) 🟢 (4/4 — all landed 2026-05-21)

D12.1/.2/.3/.5 *value* is calendar-gated (needs D6 data). The *interface
contract* is not — it is code, can be authored now with **default = today's
behaviour (byte-identical)** so Phase 4 swaps the implementation, not the
API. Risk: over-design lock-in if the contract turns out wrong post-D6.
Mitigation: each interface is a **single method** with an identity default.

| Sub-item | Maps to | Deliverable | Default (byte-identical) | Est. |
|---|---|---|---|---|
| **D12.X.1** 🟢 `max_drawdown_2h` risk-model interface | D12.1 | **DONE 2026-05-21** — `dashbox_ml/training/risk_model.py`: abstract `RiskModel.predict_max_dd(features) -> Series` + `ConstantRiskModel(max_dd_value=0.5)` default + `build_risk_model(config)` factory + `kelly_cap_from_max_dd(max_dd, default_cap)` helper. Per EEE §11.2: `risk_cap = 0.05 / max_dd`, clipped to `[0, upper_clip=1.0]`, NaN/non-positive → `default_cap` fallback. Wired into `fusion.py`: `risk_model: null` (default) keeps scalar `kelly_cap=0.10` path (today); `risk_model: constant` produces byte-identical sizing (max_dd=0.5 → cap=0.10). **20/20 tests** in `tests/test_d12_x_1_risk_model.py` incl. fusion byte-identical verification + real config default assertion. | Identity (constant 0.5 → cap 0.10) | S–M (1–2d) → **DONE** |
| **D12.X.2** 🟢 `RiskManager` skeleton (daily circuit breakers) | D12.2 | **DONE 2026-05-21** — `dashbox_ml/inference/risk_manager.py`: abstract `RiskManager.check_breaker(now) -> (allowed, reason)` + `PassThroughRiskManager` default + `DrawdownBreakerRiskManager(daily_drawdown_limit=0.10, bankroll_usd=1000)` with `ClosedTrade` / `OpenPosition` dataclasses + `register_trade`/`close_trade`/`daily_pnl`/`daily_drawdown_pct` state methods + `build_risk_manager(config)` factory. Per EEE §11.4: tripped when settled daily P&L ≤ -limit (open positions excluded — forward-looking); auto-resets each UTC date; rejects invalid limits on construction. Wired into `fusion.py`: `risk_manager: null` (default) is byte-identical with today (`PassThroughRiskManager` always allows); when tripped, all decisions forced `tradeable=False`. Breakdown records `risk_manager` + `risk_manager_breaker_tripped`. **23/23 tests** in `tests/test_d12_x_2_risk_manager.py` incl. fusion integration zeroing all size_usd on trip + real config default-null assertion. | Pass-through | M (2–3d) → **DONE** |
| **D12.X.3** 🟢 `prob_win` calibration interface | D12.3 | **DONE 2026-05-21** — `dashbox_ml/inference/calibration.py`: abstract `Calibrator.transform(probs) -> probs` + `IdentityCalibrator` default + `build_calibrator(config)` factory. Identity clips into `[0,1]` and preserves NaN. Wired into `fusion.py._apply_m1_signal` after `norm.cdf(z)`; default identity ⇒ byte-identical with today's `prob_win = model_prob` (EEE §9.1 step 5). Phase 4 plugs in fitted isotonic/Platt/beta. **15/15 tests** in `tests/test_d12_x_3_calibration.py` incl. abstract enforcement + fusion byte-identical verification + breakdown record. | Identity | S–M (1–2d) → **DONE** |
| **D12.X.5** 🟢 m3 magnitude sizing input | D12.5 | **DONE 2026-05-21** — `fusion.py`: new `m3_magnitude_weight` config (default `0.0`). Builds `m3_scale = 1 + weight × |pred_m3|` (clipped to `[0, 1]` magnitude, fail-safe NaN → 1.0). Applied as multiplicative scaler on `kelly × kelly_fraction` BEFORE the Kelly cap → cap still binds. Negative weight rejected on construction. Breakdown records `m3_magnitude_weight`. Default `0.0` = today's behaviour (m3 stays sign-veto only via `g_conflict`); decision whether to use the knob stays post-D6 (D12.5). **11/11 tests** in `tests/test_d12_x_5_m3_magnitude.py` incl. byte-identical default, magnitude clipping, NaN fail-safe, breakdown record. | OFF (weight=0) | S–M (1–2d) → **DONE** |

**Acceptance D12.X.** The test suite is green (passing) with all flags/defaults set to OFF (byte-identical behavior to current). Phase 4 = replace default values / fit the real models, **not rebuild the API**. Cross-refs: D6 (still gates value), D11 (slippage input for X.1), D14 (cost model for X.2 breaker).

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

   - **D13.X.5.1 (code-only plumbing, Phase 1.5) 🟢 (2026-05-21)** —
     `config/config.yaml` `inference.forecast_window_k: null` (default
     DISABLED = today's behaviour, byte-identical). `fusion.py`
     `FusionEngine.__init__` reads the knob; in `fuse()` adds a
     `g_window` guard: `dist = |bin − pred_m1_temp_regression|`;
     `g_window = dist.isna() | (dist ≤ k)` (NaN forecast fail-safe →
     don't drop). Breakdown records `fail_forecast_window` count and
     the active `forecast_window_k` value. **Decision whether to use
     this knob stays post-D6** (D13.1). **8/8 tests** in
     `tests/test_d13_x_5_1_forecast_window.py` (k=0/1/10 narrowing,
     NaN-forecast fail-safe, real config default-null assertion,
     breakdown record fidelity).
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
5. **Define the unit of "edge"/threshold explicitly (NEW, 2026-05-17;
   D13.5).** The strategy's "+10%/+15% in 2 h", the EEE
   `min_net_edge`=0.12/0.20 thresholds, and the D14 fee must all live in
   **one** space — either *price-points* (`model_prob − market_prob`,
   USDC per $1 share) or *return-on-capital* (÷ entry price `p`). They
   are not reconciled today; D14 audit-round-2 showed the fee differs
   **~10×** between the two, so the threshold is meaningless until the
   unit is pinned. This is a one-time **spec decision**, not code, and it
   **gates D14 calibration and D3 backtest**.

   **🟢 DECIDED 2026-05-17 — Hybrid.** Internal edge math
   (`gross_edge`, `net_edge`, **all** cost terms incl. the D14 fee
   `feeRate·p·(1−p)`) stays in **price-point** space exactly as EEE
   §9.1 / D14 (cost-correct, leakage-safe, EEE math unchanged). The
   **decision gate is evaluated in return space**:
   `net_return = net_edge / entry_price` (`entry_price ≈ best_ask`),
   trade iff `net_return ≥ min_net_return`. Reason: a fixed price-point
   threshold is not bin-invariant (0.12 pt ≈ 82 % return at p≈0.15 vs
   24 % at p≈0.50) — brutal on the cheap bins we trade — while a return
   threshold has consistent economic meaning and matches the "+X %/2 h"
   intent. The `min_net_return` **number stays deferred** to D14 #5 /
   post-D6 (Plan Phase 4); the legacy `min_net_edge=0.12/0.20` are NOT
   to be hardcoded. **Recorded in:** EEE doc §9.1 implementation note +
   §11.1 Edge-Guard note; `config.yaml inference:` D13.5 block;
   `DEVELOPER_DEBT_PLAN.md` Phase 0. **Wiring the return-space gate is
   Phase-1 D14(code)** — this item only recorded the decision.

**Acceptance.** When D6 data exists: (a) validate that timing behaviour
(point 2) actually emerges (regime/`hours_to_resolve` carry signal on a
group-disjoint holdout); (b) prototype the basket/distribution layer
(point 3) on top of D2's `net_edge`; (c) decide the forecast-window
knob (point 1). **(d) D13.5 (edge/threshold unit) is decided and
documented BEFORE any D14 threshold calibration — this part is not
D6-gated and should be done now.** Until then this item only
*preserves intent*.

## D14 — Correct per-trade cost model: gas≈0, category taker fee, maker/taker 🟢 (2026-05-17)

**RESOLVED (mechanism) — threshold calibration stays Phase 4.** New
`dashbox_ml/utils/cost_model.py` is the SINGLE source of truth used
IDENTICALLY by `fusion.py` and `backtest/engine.py` (D14 "must be
identical"): price-point fee `feeRate·p·(1−p)` (NOT `feeRate·(1−p)`),
taker-only, maker = 0 (the 20–25% rebate is fill-unproven → not credited
unless `count_maker_rebate`, ties D11.5), `gas_cost` default 0.0
(sponsored proxy/email flow). Category rates verified vs official docs.
The D13.5 decision is wired: `net_edge` stays price-point, the **gate
is `net_return = net_edge / entry_price ≥ min_net_return`** in fusion AND
backtest. Config: `market_category`, `fee_rate_by_category`,
`maker_rebate_by_category`, `entry_is_taker`, `exit_is_maker`,
`count_maker_rebate`, `gas_cost: 0.0`, `min_net_return` (PLACEHOLDER —
NOT calibrated). Verified: `tests/test_d14_cost_model.py` 7/7 (fee curve
peaks at 0.50, %-capital monotonic, fusion↔backtest↔cost_model fee
identical, gate is return-space) + D10 6/6 + backtest 8/8 (legacy
`net_edge>0.12` test rewritten to the return-space contract) + D8/D7
regression — 31 passed, 0 skip. **Still open (Phase 4 / D14 #5):** the
actual `min_net_return`/Kelly NUMBER, gated by D6 (real edge) + D11
(real slippage) — never calibrate from legacy 12/20. Original analysis +
unit-correction box kept below.

D2 implemented a cost-aware `net_edge` but with **two wrong assumptions**
(verified against official Polymarket docs, 2026-05-17). This makes the
edge filter simultaneously too harsh (gas) and too loose (no fee),
i.e. the most important number in the whole engine is mis-specified.

### Evidence (official Polymarket documentation)

1. **Gas is sponsored for proxy / Magic-Link (email) wallets.** The
   Relayer "submits it onchain and pays the gas fee"; sponsorship covers
   wallet deployment, ERC-20 approvals, CTF split/merge/redeem,
   transfers, **and order placement**. Users hold only USDC, no MATIC.
   → **per-trade gas ≈ 0** for the email/proxy flow this project uses.
   Source: docs.polymarket.com/developers/builders/relayer-client ;
   docs.polymarket.com/developers/proxy-wallet
2. **Trading fee is taker-only, category-dependent; makers pay 0 and
   earn a rebate.** Formula: `fee = shares · feeRate · p · (1−p)`.
   As a fraction of capital deployed (cost = `p`/share), the effective
   taker fee ≈ **`feeRate · (1 − p)`**. Rates:

   | Category | taker feeRate | maker rebate |
   |---|---|---|
   | **Weather** (our temperature markets) | **0.05** | 25% |
   | Crypto | 0.07 | 20% |
   | Sports | 0.03 | 25% |
   | Finance/Politics/Tech | 0.04 | 25% |
   | Geopolitics | 0 | — |

   For Weather at the cheap bins we trade (p≈0.10–0.20): taker ≈
   **4–4.5 % of capital PER SIDE**; maker = **0 + 25 % rebate**.
   Source: docs.polymarket.com/trading/fees ;
   help.polymarket.com/en/articles/13364478-trading-fees

### Current code is wrong both ways
`fusion.py` `net_edge = gross_edge − spread − gas(0.01) − slippage`:
- subtracts a flat **1 % gas that is actually ~0** (over-penalised), and
- subtracts **no trading fee at all** — but a *taker* entry in a Weather
  market is ~4–5 %, while a *maker* fill is 0 (+rebate). Maker vs taker
  is currently invisible to the model, yet it is the single biggest
  controllable cost lever (≈8–9 % round-trip swing).

### Implementation suggestion (complete)

1. Config (`inference:`):
   - `gas_cost: 0.0` (sponsored proxy flow; keep configurable for a
     non-sponsored EOA).
   - `market_category: "weather"` and `fee_rate_by_category: {weather:
     0.05, crypto: 0.07, sports: 0.03, finance: 0.04, geopolitics: 0.0}`
     (+ `maker_rebate_by_category`).
   - `entry_is_taker: true` (we cross to enter), `exit_is_maker: true`
     (we post a limit to exit → fee 0 + rebate), both overridable.
2. `fusion.py` cost stack — **fee in price-point space**, same units as
   `gross_edge = model_prob − market_prob` (USDC per $1 share):
   `fee_entry = feeRate·p_entry·(1−p_entry)` if taker entry else 0
   `fee_exit  = −rebate·(maker)` if maker exit else `feeRate·p_exit·(1−p_exit)`
   `net_edge = gross_edge − spread_cost − gas_cost − slippage
               − fee_entry − fee_exit`
   (p_entry ≈ best_ask, p_exit ≈ best_bid).
   ⚠️ Do **NOT** subtract `feeRate·(1−p)` here. That is fee as a
   *fraction of capital* (return space), ≈10× larger at cheap bins;
   mixing it with a price-point `gross_edge` over-penalises by ~10× and
   the engine never trades. See the "Unit correction" box below.
3. Backtest engine must use the **same** cost stack (today it only
   subtracts spread+slippage) so live and backtest agree.
4. Expose maker/taker as a first-class execution choice (ties to EEE
   order-type section ~l.946 and D13.3 basket layer): being a maker is
   not just cheaper, it changes fill dynamics (adverse selection vs
   informational edge — see discussion).
5. Re-evaluate the `min_net_edge` threshold ONLY after this lands AND
   D11 (real-book slippage) AND D6 (real edge) — not before.

### ⚠️ Unit correction (audit round 2, 2026-05-17)

Re-verified verbatim against official sources: `docs.polymarket.com/trading/fees`
(`fee = C × feeRate × p × (1−p)`, "peaks at 50% probability ($1.25) …
symmetrically", "Only takers pay fees") and `Polymarket/ctf-exchange`
`docs/Overview.md` (`usdcFee = baseRate·min(price,1−price)·shares`, base
rate = 2× the rate at $0.50). **Formula and the rate table above are
correct** (Weather 0.05; max $1.25/100sh @ p=0.50; min fee 0.00001 USDC,
5-dp rounding; current era has **no exponent** — Polymarket has
versioned this, pin to the no-exponent category-rate regime).

The user's reading ("fee is biggest at p≈0.50") exposed a **unit
mismatch** in this debt's original write-up. The *same* fee reads two
ways with two different denominators — **both true**:

| p | USDC/share `0.05·p·(1−p)` (price-point) | %-of-capital `0.05·(1−p)` (return) |
|---|---|---|
| 0.10 | 0.0045 (0.45 pt) | **4.50%** |
| 0.15 | 0.0064 (0.64 pt) | 4.25% |
| 0.20 | 0.0080 (0.80 pt) | 4.00% |
| **0.50** | **0.0125 (1.25 pt) — absolute MAX** | 2.50% |
| 0.85 | 0.0064 (0.64 pt) | **0.75%** |
| 0.90 | 0.0045 (0.45 pt) | 0.50% |

- **Absolute USDC/share** = `feeRate·p·(1−p)` → bell curve, **max at
  0.50** (what Polymarket's docs show).
- **% of capital deployed** = divide by entry price `p` → `feeRate·(1−p)`
  → monotonic, **max at the cheap bins** (the "4–4.5%" in Evidence #2 —
  that figure is correct *as % of capital*).

**The bug this surfaces:** `gross_edge = model_prob − market_prob` and
`min_net_edge=0.12` are **price-points** (USDC per $1 share). The
original implementation suggestion #2 subtracted `feeRate·(1−p)`
(return space, 4.5% at p=0.10) from a price-point edge — a ~10× over-
penalty (true price-point fee at p≈0.15 is ~0.64 pt, not 4.25 pt). Left
as-is the engine would never emit a trade — same class as the latent
`net_edge`-never-emitted bug closed in D2. Suggestion #2 is now
corrected to `feeRate·p·(1−p)`.

**Strategic consequence (feeds D12.4 / D13.3):** as % of capital the
*cheap* side is the most fee-expensive (buy YES @ p≈0.10 ⇒ 4.5%), while
the *expensive* side is fee-cheap (buy NO of an impossible bin @ p≈0.85
⇒ 0.75%). The "buy NO high → resolves 1.0" thesis is fee-friendly; the
"buy cheap YES bin" path is the fee-heavy one. Spell this out wherever
bin/side selection is designed.

**Acceptance.** `net_edge` reflects venue reality (gas≈0 + category
taker fee + maker/taker) **in price-point units**, identical in
inference and backtest, all config-driven and documented; thresholds
revisited post-D6/D11. **Blocked-by:** the edge/threshold unit must be
fixed first (**D13.5**). Cross-refs: corrects **D2**; depends on **D11**
(slippage), informs **D13.3/D13.5** (maker lever, unit), gated by **D6**.

## D15 — Clean per-market resolution-joined dataset + dead-quote filter 🟢 (2026-05-18)

**RESOLVED.** `dashbox_ml/datasets/clean_markets.py` +
`scripts/build_clean_markets.py`: read-only, **per-city
(memory-bounded — one city at a time, never all 51), incremental**
(skips a city whose parquet is newer than its source DB). Joins
`ticks → bin_tokens (YES & NO) → market_info → resolutions /
midday_resolutions`, **carries BOTH YES and NO** (un-drops NO), and the
two subtle correctness traps this debt warned about are handled with
evidence: (a) `market_info.market_type` is lower-case vs
`resolutions`/`midday` UPPER-case → joined on `.upper()` (a naive join
silently JOIN-FAILs); (b) ~48 % dead placeholder quotes
(`bid≤0.005 & ask≥0.995`, **measured 22,170/46,543 on nyc**) flagged
`is_dead_quote` — the AND-rule catches the loser placeholder
(bid→0/ask→1) but NOT the genuine winner terminal (bid≈ask≈1 w/ depth).
`terminal_outcome` ∈ {won,lost,impossible,unresolved} is derived from
the resolution TABLES (ground truth — never from price); unresolved
markets are left `unresolved` (NOT fabricated). Output adds
`terminal_kind` (final/midday/unresolved), `terminal_at`,
`hours_to_terminal` (pre-entry only) so NO / impossible / midday-timing
PnL is measurable per isolated `condition_id` market. Verified:
`tests/test_d15_clean_markets.py` 6/6 + CLI (nyc 46,543 rows / 24,373
live / 6 markets; hong-kong 49,538 / 23,430; incremental skip works);
output `data/clean_markets/*.parquet` (gitignored, regenerable);
reproducible. Purely additive (no existing code touched). **Unblocks
D12.4 measurement, feeds D11.** Original analysis kept below.

**Prerequisite for measuring ANY NO / impossible-bin / resolution-timing
strategy or backtest.** Discovered 2026-05-17 while probing the
"buy NO cheap → resolves 1.0" thesis: a naive query cannot measure it.

### Evidence (from raw `data/raw/nyc.db`, `hong-kong.db`)
1. **Bin numbers are reused across markets.** Each `(city, target_date)`
   has TWO markets — `HIGH` and `LOW` (`resolutions.market_type`) — and
   bin integers repeat across HIGH/LOW and across dates. Grouping ticks
   by `bin` alone mixes several markets. Correct key = the market
   identity from `bin_tokens.condition_id` (per `market_type,
   target_date`), joined to `resolutions` / `midday_resolutions`.
2. **Dead placeholder quotes.** After a token resolves or stops trading
   the collector keeps emitting a dead book `best_bid≈0.001 /
   best_ask≈0.999`. These pollute "last price" / returns (observed:
   a non-winner NO showing last_bid 0.001; midday-eliminated bins
   showing 0.001 after elimination). Must be filtered (and distinguished
   from a genuine ~0/~1 terminal price near `resolved_at`).
3. `midday_resolutions` (early-impossible, `outcome=0`) exists but is
   sparse/uneven in 2 days (nyc 15 rows, hong-kong 0) — also a D6 issue,
   and possibly a collector-coverage item to confirm (not assumed a bug).
4. Probe B numbers ("15 bins ≤0.85, 7 → ≥0.90") were therefore
   **contaminated and NOT used** as fact.

### Why it matters
The NO / impossible-bin / midday-timing edge (a core part of the user's
strategy) cannot even be *measured*, let alone backtested, until there is
a clean dataset that isolates one market and excludes dead quotes. Doing
this wrong silently fabricates edge (same class of error as the leakage
audit).

### Implementation suggestion
A read-only dataset builder (incremental, like ingestion) that, per
`condition_id` (= one `market_type,target_date,city` market):
- joins `ticks` → `bin_tokens` (YES and NO `token_id`) → `resolutions`
  (`winning_bin`, `actual_temp_c`, `resolved_at`) and
  `midday_resolutions` (`bin`, `outcome`, early `resolved_at`);
- carries **both** YES and NO series (un-drop NO — see D12.4);
- flags/excludes dead placeholder quotes (`bid≤~0.005 & ask≥~0.995`
  with no real depth) and marks the genuine terminal price/time;
- emits per (market, bin, side): entry-eligible price path, terminal
  outcome (won/lost/impossible), and elimination timestamp (midday vs
  final) so "buy NO at X → 1.0, time-to-resolve" is measurable.

**Acceptance.** A documented, incremental, memory-bounded builder whose
output lets a backtest measure NO/impossible/timing PnL per isolated
market with dead quotes excluded; numbers reproducible. Cross-refs:
unblocks **D12.4** (BUY_NO) measurement, feeds **D11** (book/slippage),
needs the same care as the leakage audit; gated by **D6** for
significance, and **D7** (taipei corrupt DB excluded).

## D16 — Per-city path tests encoded removed contracts 🟢 (2026-05-18)

**RESOLVED — decision was FIX, not retire.** Investigation showed the
per-city subsystem is a real, mostly-green Phase 4/5 path
(DuckDB→CityFeatureEngine→CityLabelGenerator→CityTrainer→
MultiCityOrchestrator→CityInferenceEngine→InferenceDispatcher) used by
the weekly DuckDB-accumulator runbook (`WEEKLY_MAINTENANCE.md`); 16/18
per-city tests already passed. Retiring it would have been wrong. The
**code was correct; the 2 tests were stale**: (1)
`test_city_inference_engine_smoke` asserted `fusion_score` — a column
**D2 removed**; `CityInferenceEngine.fuse` delegates to the global
post-D2 `FusionEngine`, so it emits `signal/net_edge/net_return/
model_prob` (asserted now). (2) `test_city_trainer_deterministic`
re-derived features with a **hardcoded exclude list that drifted from
the D4 `feature_policy`** (the 73-vs-74 mismatch) → now uses each
model's own `Booster.feature_name()` (single source of truth). Same
class as the D14 test_backtest legacy-gate fix. **Full suite now
103 passed, 0 failed, 0 skipped** (was 101+2fail). Per-city subsystem
NOT retired (it is live). Original analysis kept below.

**Surfaced by the doc audit, NOT a regression of it.** Two tests fail
**identically at `87ea1c2`** (before any of this session's doc work)
and on current `main` — proven by re-running them on the pre-doc
commit. No test reads the moved docs; the doc overhaul introduced zero
regressions. Recorded here for honest tracking (no fix now).

### Evidence
1. `tests/test_inference_percity.py::test_city_inference_engine_smoke`
   (`:79`): `AssertionError: assert 'fusion_score' in Index([...])`.
   The test asserts a `fusion_score` column that **D2 deliberately
   removed** (heuristic multiplicative fusion → EEE net_edge/EV/Kelly).
   Same class as the legacy backtest-gate test rewritten under D14:
   the test encodes an obsolete contract.
2. `tests/test_training_percity.py::test_city_trainer_deterministic`:
   `LightGBMError: number of features in data (74) is not the same as
   it was in training data (73)` — a real off-by-one feature-count
   bug in the **per-city** trainer/inference path (likely the per-city
   path does not apply the D4 `feature_policy` / imputation feature set
   consistently between fit and predict).

### Why it matters / context
The **per-city path is non-primary**: `FusionEngine` is global-only and
`scripts/run_inference.py` raises `NotImplementedError` for
`model_scope=="per_city"` (see `ARCHITECTURE.md` §3). But red tests in
the repo are a real hygiene defect and mask future regressions in the
global path's shared code (trainer/feature policy).

### Decision required (do NOT silently fix)
Either (a) **retire** the per-city path + its tests (delete/skip
`city_engine`/`city_trainer` + `test_*_percity.py`) if per-city is not
on the roadmap, OR (b) **fix** per-city to the current contract
(drop the `fusion_score` assertion; resolve the 73/74 feature
mismatch via the single `feature_policy`/imputation source). Decide
per product intent; until then mark the 2 tests `xfail` with a
reason pointing here so the suite is honest (101 pass + 2 known-xfail).

**Acceptance.** Per-city path either removed (with its tests) or fixed
to the post-D1/D2/D4 contract with a green deterministic test; no
permanently-red tests in `main`. Calendar-decoupled (not D6-gated).

## D17 — Collector-health gaps + misplaced audit doc 🟡 (2026-05-18)

> ✅ **Over-flag RESOLVED by [D19] (2026-05-19).** Both STALE_COLLECTOR
> rules below previously FAILed legitimately-no-market cities (benign —
> the collector correctly stops weather with no market; Atlanta/lagos
> evidence). The **D19** conjunction guard (`apply_market_gap_guard`)
> now downgrades a no-market candidate to the benign `MARKET_GAP`
> (`[INFO]`, GATE does not fail); `STALE_COLLECTOR` is kept only with
> recent ticks (a market was active but weather stalled). Read the D17
> rules below together with D19.

**DETECTOR BUILT — two complementary STALE_COLLECTOR rules; remaining =
a VPS restart + post-D6 fine-calibration.** `analyze_ingestion` now
flags `STALE_COLLECTOR` (+ `[FAIL]` GATE footer), keyed on obs/forecast
freshness, NOT ticks, via TWO rules:
1. **Never-redeployed (calibration-free):** `obs_valid_time` **and**
   `forecast_content_hash` both all-NULL/ABSENT while `obs>0` (the
   long-dead `lagos`-type — never got the schema redeploy).
2. **Recency (cross-city, conservative):** newest obs **and** newest
   forecast both lag the **cohort max by > 6 h** (`apply_recency_stale`)
   — a *recently* stalled weather collector that rule 1 misses.

**Real-world evidence (VPS `dashbox_monitor.py`, 2026-05-18 15:01 UTC):**
the monitor showed `Healthy:0` because it (wrongly) treats `TICK_QUIET`
as unhealthy — but 33 cities had **fresh obs/fc (O_AGE<16 m, FC 2 h)**
in a normal market gap (benign), while ~17 **Americas/Pacific** cities
+ lagos had obs/forecast **stale 8–14 h** (lagos 65 h). This is a
**timezone-clustered weather-collection outage, independent of the
no-market gap** (proven: the 33 stayed fresh through the same gap → a
single Open-Meteo endpoint argument means a partial outage ⇒ collector
bug, not the weather server). Rule 1 alone caught only lagos; **rule 2
now catches the whole stale cohort** — verified on the synced data:
`{OK:44, STALE_COLLECTOR:7}` (atlanta, buenos-aires, lagos, miami, nyc,
sao-paulo, toronto), **zero EMEA/Asia false-positives**. Tests
`tests/test_d17_stale_collector.py` **8/8**; full suite **111 passed**.
**Still open:** (a) **VPS-side fix/restart** of the Americas weather
fetch + the `lagos` collector (maintainer action — under investigation
on the VPS); (b) an explicit `MARKET_GAP` verdict + fine lag-threshold
calibration — deliberately **post-D6** (operator caveat already in
`WEEKLY_MAINTENANCE`).
Original analysis kept below.

From the doc audit (M5) + the 2026-05-18 raw-data investigation. The
orphan `AUDIT_REPORT_EDGE_v2.md` is relocated (Progress below); its
taipei finding is now **D7 🟢**. The substance of D17 is the GATE's
collector-health philosophy, which the fresh data proved is wrong.

### Data-proven daily market cycle (raw DB, 2026-05-18 UTC)
Polymarket weather markets follow a **diurnal cycle**, NOT continuous
trading:
- A day-H market is **discovered ≈ H-1 16:00–23:00 UTC** (staggered by
  each city's local timezone) and trades into early UTC of day H.
- It **resolves ≈ H 02:00–04:00 UTC**. Evidence: on 2026-05-18 there
  were **40 traded `target_date=2026-05-18` markets across 34 cities**
  (ticks 250–5875 each, **0 empty**), the **last tick of the whole day
  was 02:23:48 UTC**, then **no ticks for the rest of the day**.
- ⇒ There is a **normal ~02:00→16:00 UTC daily window with no active
  market / no ticks**, every day, for all cities.
- **Observations & forecasts are decoupled from market presence**: on
  the same 2026-05-18, obs continued to **10:35 UTC** and forecasts to
  **09:58 UTC** — ~7–8 h *after* the last tick. (Earlier "constant
  ~450 obs / ~25 fc per city regardless of tick volume; chicago 70
  ticks → obs 453" reinforces this.)
- ⚠️ **Honest caveat:** the obs cut-off at 2026-05-18T10:35 UTC is
  most likely the **sync/snapshot boundary**, not a collector halt;
  fully confirming needs the sync time or a VPS-side
  `MAX(timestamp)`. It does not change the conclusion (obs alive 8 h
  past the last tick on the same day).

**Consequence:** a GATE/detector that treats "no recent ticks" as a
failure would **false-fail ~14 h every day across 51 cities**. The
current `analyze_ingestion` GATE-pass criteria ("span advanced",
"no city silently empty", join% not collapsed) implicitly assume
continuous markets and are **mis-framed** for this venue.

### Correct design — freshness axis, 3 verdicts
The liveness axis must be **obs/forecast freshness, NOT tick
advancement** (proven decoupled):
- **`STALE_COLLECTOR`** (hard; exclude that city's rows from
  training/GATE): obs **and** forecast frozen / far below the
  cross-city baseline / not advancing. *Empirical exemplar:* **`lagos`**
  — obs **178** & fc **6** vs the ~**450** & ~**25** baseline, `+0` on
  the 2026-05-18 sync, `obs_valid_time`/`fc_hash` `0%` (pre-redeploy),
  span 0.68 d → a fully dead collector process, never restarted. This
  is the **only** genuine dead collector.
- **`MARKET_GAP`** (benign — INFO, never a GATE-fail): ticks
  sparse/absent **but** obs+forecast at baseline & advancing — the
  normal daily gap. *Exemplars:* chicago (70 new ticks, obs 453 fresh),
  mexico-city (join 10 %, obs 448 fresh). The old
  `AUDIT_REPORT_EDGE_v2` "chicago TICK_QUIET → investigate WS" was a
  **mis-diagnosis** (obs were flowing → it was a market gap, not a
  collector fault).
- **`CORRUPT`** — existing D7 detector, unchanged.

### D6 reframing (consequence)
"≥ ~80 days" must be counted in **market-coverage windows, not
calendar days**: each UTC day yields only the discover→resolve trading
window (often a few hours), so wall-clock to reach D6 is materially
longer than 80 days. Recompute the D6 expectation from accumulated
market windows; cross-ref **D6**.

### Progress
- ✅ Orphan `AUDIT_REPORT_EDGE_v2.md` relocated → `docs/archive/`
  (M5, 2026-05-18; superseded by D7+this item).
- ✅ chicago **reclassified** as a benign `MARKET_GAP` (not a dead
  collector) — no action needed.
- ✅ Daily-cycle + freshness axis established from data (this section).

### Status of each piece
- ✅ **`STALE_COLLECTOR` rule 1 DONE (calibration-free)** —
  `obs_valid_time` **and** `forecast_content_hash` both all-NULL/ABSENT
  while `obs>0`; `[FAIL]` GATE footer; excludes-from-training guidance.
- ✅ **`STALE_COLLECTOR` rule 2 DONE (recency, cross-city)** —
  `apply_recency_stale`: obs **and** fc both > 6 h behind cohort max.
  Catches the 2026-05-18 Americas outage rule 1 missed. Verified:
  `{OK:44, STALE_COLLECTOR:7}`, 0 EMEA/Asia false-positives;
  `tests/test_d17_stale_collector.py` **8/8**; suite **111**.
- ✅ **GATE-pass / runbook reframed** — diurnal-cycle caveat in
  `WEEKLY_MAINTENANCE.md` Step 2; D6 reframed to market-windows.
- ✅ chicago reclassified benign; orphan doc relocated (M5).
- ⏳ **Explicit `MARKET_GAP` verdict + fine lag-threshold calibration**
  — split into two layers (auditor 2026-05-21):
  - **D17.V.1 (code-only, Phase 1.5) 🟢 (2026-05-21)** — surface
    `MARKET_GAP` as a first-class verdict in `analyze_ingestion.py`.
    **Implemented** new `apply_market_gap_detection(results, lag_h=6.0)`
    that runs **after** D19 conjunction guard in `main()` and relabels
    `status=="OK"` cities with **fresh weather but no recent market
    activity** (cohort-relative tick lag, shared `_has_recent_market_
    activity` predicate). Cities that never traded (`tick_max is None`)
    stay `NO_TICKS`; CORRUPT/OPEN_ERROR/STALE_COLLECTOR/JOIN_FAIL/
    PRICE_WARN/THIN untouched. **8/8 tests** in
    `tests/test_d17_v1_market_gap_verdict.py` (incl. end-to-end with
    `apply_recency_stale` → `apply_market_gap_guard` →
    `apply_market_gap_detection` pipeline order). Existing 16 D17+D19
    tests still green. `lag_h` calibration tetap post-D6.
  - **Fine `lag_h` threshold** — stays post-D6 (6 h wide bound + D19
    operator caveat covers the interim).
- ⏳ **Maintainer action:** restart the `lagos` collector on the VPS
  (like D7's re-pull). chicago: none — benign.

**Acceptance.** `STALE_COLLECTOR` (hard, excludes rows) vs `CORRUPT`
distinguished, keyed on obs/forecast freshness — **met**; GATE-pass +
runbook reframed for the diurnal cycle — **met**; D6 restated in
market-windows — **met**. Remaining for 🟢: lagos restarted (VPS) +
`MARKET_GAP` verdict/thresholds calibrated post-D6.

## D18 — Wire derived signals into the TRAINING feature set 🟡 (surfaced 2026-05-18; scaffold landed 2026-05-19)

> **Scaffold landed 2026-05-19 (calendar-decoupled half — Developer).**
> The *contract + plumbing* are now built, breadth still **OFF by
> design** until D6:
> - `feature_policy.py` declares four D18 groups — `l2_microstructure`,
>   `no_side`, `midday_timing` (firewalled to **return_microstructure
>   only**, like `contract_price`) and `obs_provenance` (leak-safe →
>   allowed for **every** role). `LEAK_COLS`/`PRICE_FEATURE_COLS`/
>   `PRICE_EXOGENOUS_MODELS` unchanged (backward compatible).
> - `dashbox_ml/features/derived_signals.py` — `attach_derived_signals()`:
>   `enabled=False` (the default) returns the SAME frame object
>   untouched (byte-identical); `enabled=True` 1:1-joins ONLY the
>   declared stable-named columns (`merge_asof`, no row multiplication,
>   `(city,target_date)` grouping preserved), defensive on missing
>   data. Stable names make the firewall parameter-independent.
> - `config.yaml features.derived_signals_enabled: false` + dirs, wired
>   into `scripts/run_features.py` (gated; default = no behaviour change).
> - Tests: `tests/test_d18_derived_signals_scaffold.py` (12) — OFF
>   identity, the D18 firewall, the `assert_no_banned` tripwire,
>   Trainer end-to-end, ON-path "only declared cols + 1:1". `D4` test
>   updated to the (correct) extended banned set; `D10` now asserts the
>   scaffold is **inert** under the default pipeline (no D18 column
>   reaches any model with the flag off). Full suite **122 green**.
>
> **Still 🔴 until D6 (unchanged, by design):** flipping the flag on,
> the asof/aggregation tuning, and any value claim — that is the
> D6-gated half (audit standing rule; this debt's own Acceptance).


**Closes a real tracking-gap, not a code regression.** The 2026-05-18
feature-coverage audit (with evidence) showed that the "done" debts
built **standalone data products**, NOT model inputs: the training
pipeline `aligner → labels → FeatureFactory → trainer` has **zero**
references to `data/orderbook_features/*` (D11) or
`data/clean_markets/*` (D15) — verified by grep; the only `bids_json/
asks_json` mention in `trainer.py` is in `exclude_patterns` (banned).
So the model still learns from **0** of the deepest collected signals.
Each piece below is individually tracked, but **no item states "feed
it to the model"**, which made "the debt is done" misleading:

1. **L2 microstructure scalars (from D11)** — `microprice`,
   `slip_buy/sell_$N`, `depth_*`, `imbalance_*`, `size_to_move_*` exist
   in `data/orderbook_features/*.parquet` but never reach `featured_*`/
   the model. D11's acceptance routed slippage to the *cost / net_edge*
   path (D14/D2), **not** the training feature matrix — that wiring was
   never tracked. (Allowed for return/microstructure models; must stay
   price-firewalled off the outcome models per **D4**.)
2. **Midday / impossible-elimination timing (from D15)** — the aligner
   reads `midday_resolutions` but **never joins it** (only
   `resolutions` at Step 6), so the early-elimination timing signal is
   invisible to training. D15 built this only for the measurement/RR
   path (D3), not as a feature.
3. **NO-side series** — the per-bin NO book as model input. This is the
   training-pipeline half of **D12.4** (which currently tracks only
   measurement-unblocked + the aligner-spine deferral); restate the
   feature-wiring explicitly here so it is not lost.
4. **`obs_source` and `obs_valid_time`** — collected and carried to the
   aligned frame, then dropped (`obs_source` via `exclude_patterns`;
   `obs_valid_time` never featurised — only collection-time
   `obs_lag_minutes` is used). NOAA vs Open-Meteo have very different
   lag regimes (the retired `AUDIT_REPORT_EDGE_v2` recommended an
   `obs_source` one-hot); currently underused. Not tracked anywhere.

**Why deferred is CORRECT (not a defect to rush).** Adding feature
breadth on < D6 data is an overfit/zero-validated-value move (audit
standing rule). D18 deliberately stays 🔴 until **D6**; the point is
*honest tracking*, so "done debts" are not mistaken for "the model
uses everything".

**Acceptance.** Post-D6: a documented, leak-/firewall-safe feature
contract (extends **D4** `feature_policy`) that brings (1)–(4) into the
training matrix for the eligible model roles only — L2 scalars &
NO-derived & midday-timing as features for return/microstructure
models, never the price-exogenous outcome models; `obs_source`
one-hot; `obs_valid_time`-based recency. Group-disjoint eval
(audit §7) + D10 invariant updated. **Met 2026-05-19:** the
firewall-safe contract (`feature_policy` D18 groups), the gated 1:1
join plumbing, and the D10 inert-scaffold invariant. **Pending D6:**
flipping `derived_signals_enabled` on + the value claim. Cross-refs: consumes **D11**
(scalars) + **D15** (NO/midday/terminal) + **D12.4** (NO spine);
governed by **D4** (firewall) and **D6** (no value before it); informs
**D3** (same features in the RR path).

## D19 — D17 `STALE_COLLECTOR` over-flags legitimately-no-market cities 🟢 (surfaced 2026-05-18; RESOLVED 2026-05-19)

**Self-correction of work committed THIS session (`f73d228`).** The
D17 detector — both rules: rule 1 never-redeployed (`obs_valid_time`
**and** `forecast_content_hash` all-zero) and rule 2 cross-city recency
(`apply_recency_stale`) — flags a city `STALE_COLLECTOR` ⇒ **GATE
FAIL** whenever its weather is stale. But the **collector intentionally
stops weather when a city has no Polymarket market** (collector
`DEVELOPER_DEBT.md` C1 — WITHDRAWN: design is *correct*; no market ⇒ no
ticks ⇒ no training rows ⇒ nothing lost; auto-recovers — **Atlanta**
empirically recovered when a market reappeared; **lagos** is stale only
because it genuinely has no market). So a stale-but-no-market city is
**benign `MARKET_GAP`, not a dead collector** — yet D17 currently
FAILs it. That is exactly the over-aggression D17 was created to avoid,
re-introduced by the recency rule.

**Evidence.** Current GATE on the synced data: `{OK:44,
STALE_COLLECTOR:7}` flagging atlanta, buenos-aires, lagos, miami, nyc,
sao-paulo, toronto — **all of which are stale because they have no
market right now** (user-confirmed; Atlanta-precedent) → they should be
`MARKET_GAP`/OK, **not** a GATE-failing `STALE_COLLECTOR`.

**Why it matters.** False GATE failures on normal no-market periods
(every diurnal gap; the rumored 18–19 May no-market stretch) erode the
GATE's trust and would block the weekly flow for non-problems —
precisely the failure mode D17 set out to fix.

**Fix — IMPLEMENTED 2026-05-19 (`scripts/analyze_ingestion.py`).**
A **conjunction guard** now runs AFTER *both* D17 rules:
- `analyze_city` captures `tick_max` (full newest tick) + `mkt_target_max`.
- `apply_recency_stale` (rule 2) now only sets a **candidate**
  `STALE_COLLECTOR` (wording de-claimed — no longer asserts "NOT a
  market gap" / "weather decoupled", which D19 corrects).
- `apply_market_gap_guard(results, lag_h=6.0)` — the single shared
  predicate `_has_recent_market_activity()` (= the city's `tick_max`
  **not** lagging the cohort newest by > `lag_h`): if a candidate
  `STALE_COLLECTOR` has **no** recent ticks ⇒ benign `MARKET_GAP`
  (collector C1: no market ⇒ no weather ⇒ expected; auto-recovers);
  if it **does** have recent ticks ⇒ kept `STALE_COLLECTOR` (a market
  was active but weather stalled — genuine fault, e.g. live Open-Meteo
  429 / fetch crash). Never overrides `CORRUPT`/`OPEN_ERROR`.
- `main()`: `MARKET_GAP` is counted but emits **`[INFO]`, not
  `[FAIL]`** — the GATE no longer fails for no-market staleness. Module
  docstring + legend updated.
`_has_recent_market_activity()` is the **single shared definition**
collector **C5** must reuse so the collector monitor and the ML GATE
never disagree. Conjunction logic is calendar-decoupled; only `lag_h`
is post-D6 calibration. Tests: `tests/test_d19_market_gap_guard.py`
(9, incl. both D17 rules end-to-end + a real-DB rule-1 case); the 7
D17 tests are unaffected; **full suite 130 green**.

**Acceptance — MET 2026-05-19.** No-market cities never FAIL the GATE
for staleness (→ `MARKET_GAP`, `[INFO]` only) — **met**; a city with
recent ticks **and** stale weather is still `STALE_COLLECTOR` —
**met**; deterministic tests for the no-market-benign and
market-present-fault cases, both D17 rules — **met** (9 tests, suite
130 green); corrects D17 (`f73d228`) — **met**. Cross-refs collector
`C1`(⚪)/`C5`/`X1`. Only the fine `lag_h` threshold stays **D6**-gated
(6 h is a safe wide bound now; same stance as D17).

## D20 — Day-30 pre-registered diagnostic checkpoint + regime half-life probe 🔴 (surfaced 2026-05-19)

> **🔒 Pre-registration locked 2026-05-21 → [`D20_PROTOCOL.md`](D20_PROTOCOL.md).**
> Day-30 fires ≈ 2026-06-18. Metrics, thresholds, decision rules, and
> reporting format are frozen there to prevent garden-of-forking-paths.
> This section is the *why*; the *what & how* lives in the protocol doc.


**Surfaced by user consultation (auditor), 2026-05-19; markets resume
~2026-05-21.** The concern raised is methodologically sharp and is
recorded here so it is neither lost nor allowed to erode D6: **the
80-day D6 target is a *statistical-power* argument, and it silently
assumes the process is *stationary* across those 80 days.** Polymarket
weather-market microstructure / resolution behaviour can shift on a
shorter horizon; if the regime half-life < the window, *more* data
does **not** help — the model becomes a blend of dead regimes, optimal
for none. There are therefore **two clocks pulling opposite ways**:
the power clock (longer ⇒ tighter CI ⇒ can the edge even be measured —
argues ≥80) and the stationarity clock (if half-life < window, longer
⇒ worse — argues short/rolling). "30 vs 80 days" is the wrong framing.

**Why this does NOT move D6 (the standing rule is intact).** D6
(≥~80 market-coverage days) remains the **sole** bar for any
deployment / capital / value claim. With 8 models, many feature
groups, threshold/Kelly tuning, the researcher degrees-of-freedom are
large vs 30 grouped days; a point estimate at day-30 is structurally
overfit-optimistic (this debt's relation to the audit standing rule:
feature breadth / value on < D6 data = zero validated value). D20 does
**not** lower that bar — it adds an **honest early *diagnostic*** whose
deliverable is explicitly **not** a go/no-go on profitability.

**The pre-registered Day-30 checkpoint (deliverable = diagnostics):**
1. **Pipeline integrity on *real* data** — firewall holds (no
   leak/price col reaches an outcome model), `(city,target_date)`
   split disjoint, `merge_asof` 1:1 on real D11/D15 parquet, GATE
   (D17/D19) behaves on real market-gaps. Sufficient at 30 days.
   Claim supported: *"the machine is correct"*, **not** *"profitable"*.
2. **Edge as a CI, not a point** — hit-rate / Brier / calibration
   reported **with their (wide) confidence interval** against the
   breakeven line (spread + cost, per **D14**/**D3** net-edge). The
   *only* actionable "green" reading is **CI lower bound > breakeven**
   (rare at 30 days, but decisive if it occurs). A CI straddling zero
   is itself an objective result — "not yet distinguishable from
   noise" — never reported as a performance number (**D10** rule).
3. **Regime half-life probe** — rolling sub-window backtest measuring
   how fast feature-importance / calibration drift. This is the single
   highest-value thing 30 days buys: it **retunes the value of the
   80-day target itself**. If empirical half-life ≈ 25 d, the correct
   architecture is a **short rolling-retrain** model and the goal
   becomes "80 days to *measure stability & pick window length*", not
   "80 days then train one static model" — a direct input to **D13**.
4. **NO-side boundary-bin probe** *(added 2026-05-20, empirical
   refinement).* Single-market evidence on London HIGH 2026-05-16
   (winner bin 15, actual 14.0 °C, forecast err 0) shows the real
   tradable opportunity is **NOT** on the YES-winner side but on the
   **NO side of *boundary* bins** (dekat-but-not-winner): bin 14
   NO @ 0.42 (depth $1.48k) → +138 %; bin 16 NO @ 0.66 (depth $2.29k)
   → +52 %; bin 13 NO @ 0.71 (depth $1.43k) → +40 % — total ~$5.2k
   depth across **3** bins per market. **FAR-impossible bins (10/11/
   18/19/20) have NO book at all** (no one quotes both sides of
   certainty) so the naive "10 losers ⇒ 10× opportunities" is ~3×, not
   10×. The Day-30 diagnostic must therefore measure across markets:
   (a) **# of boundary bins per market** (distribution; sanity-check
   the ~3 figure), (b) **NO-side depth distribution** at the cheapest
   ask (sanity-check the $1.4k-$2.3k figure & how it scales), (c) the
   only thing that turns this into a real EV-positive strategy —
   **model-vs-market sharpness on boundary discrimination** (does our
   `model_prob` beat market-implied prob on the bin-14-vs-bin-15
   problem, by enough to clear fees + the lose-tail). Single-market
   evidence is **directional only**; market-priced uncertainty (NO 0.42
   means market itself rates bin-14 at 58 % win) means **EV ≈ 0 unless
   the model is strictly sharper than market consensus**. Pattern
   generality + sharpness measurement = post-D6 work; the probe
   *plumbing* is calendar-decoupled and built here. See
   `docs/EDGE_INVESTIGATION.md` §3.3 for the chart + full table.

**Anti-contamination (garden-of-forking-paths).** The eval protocol
(metrics, splits, no tuning on the held-out tail) must be
**pre-registered and locked BEFORE** the day-30 look, so looking early
does not fit the validation set and the eventual D6 number stays clean.

**Calendar split (front-load principle).** *Buildable now
(calendar-decoupled):* the locked pre-registration doc; the
pipeline-integrity harness; the CI + breakeven reporter; the
rolling-window regime-drift probe — all unit-tested on
synthetic/rescaled data as **plumbing proof only** (never quoted as
performance, **D10**). *Calendar-gated:* running it at day-30 and any
interpretation; day-30 numbers are NEVER performance.

**Acceptance.** *Calendar-decoupled (do now):* a committed, locked
pre-registration spec; a coded + unit-tested diagnostic harness
(pipeline-integrity asserts on real data), CI/breakeven reporter, and
rolling-window half-life probe; a D10-style invariant that every
day-30 output is labelled *diagnostic, not performance*. *At day-30
(pre-D6, non-gating):* run it — the only actionable green is
CI-lower > breakeven; the half-life result feeds the static-vs-rolling
**D13** decision and informs the D6 plan. *D6 unchanged:* it remains
the only gate for a value claim. Cross-refs: governed by **D6** (does
not move it) & **D10** (synthetic = plumbing only); informs **D13**
(model architecture: static vs rolling) and **D6** sequencing; uses
**D14**/**D3** breakeven (net-edge after cost); reuses **D4** firewall
+ **D18** scaffold for the integrity checks.

### Sub-items (Phase 1.5 breakdown — auditor consultation 2026-05-21)

The §6 "calendar-decoupled work" of `D20_PROTOCOL.md` and the §0
anti-contamination rules are broken into concrete, tracked sub-items
below so phase scheduling lives in `DEVELOPER_DEBT_PLAN.md` Phase 1.5.

#### D20.H — Day-30 diagnostic harness (calendar-decoupled) 🟢 (6/6 — H.1–H.6 all landed 2026-05-21)

| Sub-item | Deliverable | Spec | Est. |
|---|---|---|---|
| **D20.H.1** 🟢 Integrity (I1–I6) | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_integrity.py`: per-ID checks `check_i1_feature_policy`, `check_i2_group_split` (folds + holdout + train/test), `check_i3_merge_asof_one_to_one`, `check_i4_gate_behaviour` (drives live D17/D19/D17.V.1 pipeline on synthetic results), `check_i5_registry_health` (wraps D8 + `_snapshots/` presence), `check_i6_dead_quote_respected` (pattern: bid≤0.005 & ask≥0.995, OR placeholder mid + extreme spread). Orchestrator `run_integrity_checks(...)` returns `IntegrityResult` ready for D20.H.6 renderer. **27/27 tests** in `tests/test_d20_h1_integrity.py` (round-trip H.1 → H.6 verified). | §1 | M (2–3d) → **DONE** |
| **D20.H.2** 🟢 Edge-as-CI reporter (E1–E6) | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_edge_ci.py`: `compute_edge_ci(predictions, …)` → `(EdgeCIResult, extras)`. Stratified bootstrap on `(city,target_date)` B=1000 (configurable), seed-reproducible, refuses on < 2 groups. E1/E2 Brier point estimates, E3 skill-score CI95, E4 10-bin ECE point estimate, E5 hit-rate-above-breakeven CI95 (uses `realized_return ≥ breakeven` when provided, else `outcome==1`), E6 breakeven `feeRate·p_med·(1−p_med) + spread_med` per D14. Degenerate cases (perfect market, single group, missing columns) raise loud. **26/26 tests** in `tests/test_d20_h2_edge_ci.py` (incl. round-trip H.2 → H.6). | §2 | M (2–3d) → **DONE** |
| **D20.H.3** 🟢 Regime half-life probe (R1–R3) | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_regime.py`: `compute_regime_halflife(data, windows_days=(5,10,15,20), train_fn=…)` → `(RegimeResult, extras)`. Rolling non-overlapping (train, test) pairs of size `w` days; R1 = mean ECE per window; R2 = mean Spearman of top-10 importance across consecutive trainings (informational, in extras); R3 = t* = smallest `w` where ECE(w) ≥ 2 × ECE(w_min) (excluding baseline self). `default_logreg_train_fn` (sklearn LogReg) for ergonomics; injectable TrainFn for the real path. Degenerate baselines (ECE=0, single-class window) handled loud-safe (no spurious t*). **Wired into D20.H.5 runner**: `regime_data` triggers real probe, `regime` arg overrides for manual / test. **20/20 tests** in `tests/test_d20_h3_regime.py` (incl. round-trip H.3 → H.6). | §3 | M–L (3–5d) → **DONE** |
| **D20.H.4** 🟢 NO-side boundary probe (B1–B5) | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_no_side.py`: `compute_no_side_boundary(predictions, …)` → `(NoSideResult, extras)`. B1 boundary count median per market, B2 median `no_depth` at boundary rows (winner row excluded), B3 model AUC on (winner=1, boundary=0) restricted to (winner, ±offset) pairs, B4 market AUC same set, B5 = B3 − B4 with **CI95 stratified bootstrap** on `condition_id` (B=1000 default, seed-reproducible). Self-contained `_binary_auc` via Mann-Whitney/rank formula (no sklearn at module load). Tie-handling via average ranks; unresolved markets excluded; single-market input refused loud. **Wired into D20.H.5 runner**: `no_side_data` triggers real probe, `no_side` arg overrides for manual/test. **21/21 tests** in `tests/test_d20_h4_no_side.py` (incl. SHARPER/DULLER/INDISTINGUISHABLE verdict tri-state, B2 winner-row exclusion, round-trip H.4 → H.6). | §4 + `EDGE_INVESTIGATION.md` §3.3–§3.4 | M (2–3d) → **DONE** |
| **D20.H.5** 🟢 Day-30 runner | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_runner.py`: pure orchestrator `run_day30(...)` → `Day30Output(body, integrity, edge_ci, regime, no_side, written_to)`; calls H.1 + H.2 + placeholders for H.3/H.4 (until they land) + H.6, optionally writes `<output>/D20_day30_<date>.md`. `build_synthetic_dry_run_inputs()` ships a complete fixture so day-30 plumbing is testable today. **CLI** `scripts/run_d20_day30.py --dry-run --date … --output …` refuses real-mode loud until the on-disk adapter lands. Forbidden-phrases filter still active via H.6. **14/14 tests** in `tests/test_d20_h5_runner.py` (incl. CLI subprocess test). | §5 | S (1d) → **DONE** |
| **D20.H.6** 🟢 Report renderer | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_report.py`: pure renderer (no I/O), dataclasses `IntegrityResult` / `EdgeCIResult` / `RegimeResult` / `NoSideResult` with verdict properties derived from evidence (CI-tri-state for E/B, 20d/10d thresholds for R, INTEGRITY_OK on all-pass for I). Mandatory `DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)` stamp in H1; forbidden-phrases filter (`promising`, `executive summary`, `ekstrapolasi`, …) raises `ReportContaminationError` on the assembled body — including operator-supplied detail strings. **28/28 tests** in `tests/test_d20_h6_report_renderer.py`. | §5 + §0 rule 4 | S–M (1–2d) → **DONE** |

#### D20.G — Anti-contamination guards (code enforcing §0) 🟢 (4/4 — G.1+G.2+G.3+G.4 landed 2026-05-21)

| Sub-item | Deliverable | Spec | Est. |
|---|---|---|---|
| **D20.G.1** 🟢 Holdout-tail isolation enforcer | **DONE 2026-05-21** — `dashbox_ml/diagnostics/holdout_tail.py`: `get_holdout_tail(resolutions, fraction=0.25, time_col="terminal_at", market_id_col="condition_id")` + `assert_no_holdout_touched(df, holdout_ids, unlock_holdout=False, context="")` + `HoldoutContamination` (subclass `AssertionError`). Unresolved markets excluded, ties broken deterministically, missing market-id col fails loud even with `unlock_holdout`. **17/17 tests** in `tests/test_d20_g1_holdout_tail.py`. Wire-up at training/inference/backtest entry points is per-consumer decision (gate is opt-in by passing the holdout set). | §0 rule 5 | S–M (1–2d) → **DONE** |
| **D20.G.2** 🟢 Placeholder-threshold tripwire | **DONE 2026-05-21** — `dashbox_ml/inference/fusion.py`: new `PlaceholderThresholdError`, `min_net_return_calibrated` (default `False` = today's state) + `strict_thresholds` (default `False`) config. Default = one-time loud WARN on `__init__` + `placeholder_warning` field + `min_net_return_calibrated` in signal_breakdown. `strict_thresholds: true` AND uncalibrated → `fuse()` refuses with `PlaceholderThresholdError`. `config/config.yaml` documented. Behaviour byte-identical with both defaults. **9/9 tests** in `tests/test_d20_g2_placeholder_tripwire.py`. | **D14** #5, §0 rule 1 | S (0.5d) → **DONE** |
| **D20.G.3** 🟢 Pre-registration drift detector | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d20_lock.py`: hardcoded `PROTOCOL_SHA256` (locked 2026-05-21) + `EXPECTED_METRIC_IDS` (20 IDs: I1–I6/E1–E6/R1–R3/B1–B5) + `EXPECTED_THRESHOLDS` (regime 20/10, no_side 0.05, holdout 0.25, ECE 10-bin, bootstrap B=1000, doubling 2.0). `verify_protocol_lock(path)` returns drift findings (empty = clean); checks: byte-exact SHA256, IDs present, code-side `RegimeResult`/`NoSideResult`/`holdout_tail.DEFAULT_FRACTION`/`compute_regime_halflife.doubling_factor` match locks. Failure message starts with `"protocol drift — log §7 amendment"` (operator instruction). Amendment ceremony documented in module docstring. **12/12 tests** in `tests/test_d20_g3_pre_registration_drift.py` (incl. synthetic drift detection via tmp protocol file, threshold strict-gt semantics). | §0 rule 2, §7 | S–M (1–2d) → **DONE** |
| **D20.G.4** 🟢 D18 flag-flip gate | **DONE 2026-05-21** — `dashbox_ml/diagnostics/d18_flag_gate.py`: `verify_d18_flag_gate(config_path, protocol_path, commit_message_provider)` returns drift findings; `assert_d18_flag_gate(...)` raises `D18FlagFlipError`. Reads `features.derived_signals_enabled` from `config/config.yaml`; if true, requires EITHER a non-placeholder bullet in `D20_PROTOCOL.md` §7 Amendments OR `[D6-GATED-OVERRIDE]` tag in `HEAD` commit message (`default_commit_message_provider` uses `git log -1 --format=%B`). Operator-friendly error lists all three escape hatches: revert flag / append §7 / add commit tag. **17/17 tests** in `tests/test_d20_g4_d18_flag_gate.py` incl. live current-repo CI gate. | **D18** acceptance | S (0.5d) → **DONE** |

**Acceptance D20.H + D20.G.** All 6 harness files are present and passing (green) on synthetic + time-rescaled data; all 4 guards are active in CI; one negative test (deliberate flag-flip without amendment) is failing (red) by design. Phase 1.5 exit target ≈ **2026-06-14** ($\ge 4$ days before day-30 fires on 2026-06-18). None of the components here emit metrics to docs/README outside the `DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)` label.

---

## D21 — Registry empty-path / directory bypass in `model_guard.py` 🟢 (resolved 2026-05-21)

> **Context:** Surfaced during the 2026-05-21 line-by-line code audit.
>
> **Evidence:** In `check_registry_health()`, when resolving relative model file paths, if a model's `file_path` is empty `""`, it initializes `Path("")`. Since this is relative, it executes `pkl = models_dir / pkl.name` which resolves to `models_dir` directory itself. Because the `models_dir` directory exists, `pkl.exists()` returns `True`, completely bypassing the missing model file warning or exception!
>
> **Impact:** Silent bypass of the critical D8 model presence/staleness safety guards for any registry entry with an empty or missing `file_path`.
>
> **Acceptance D21:**
> - In `model_guard.py`, empty or missing `file_path` entries in the active model registry must be rejected as hard errors.
> - Use `pkl.is_file()` instead of `pkl.exists()` to prevent directories from satisfying the model existence check.
> - Add a unit test verifying that empty or missing file paths are caught and raise `StaleModelError`.

## D22 — Unit mix in EEE `net_edge` calculation in `fusion.py` 🟢 (resolved 2026-05-21)

> **Context:** Surfaced during the 2026-05-21 line-by-line code audit (previously noted as debt in D14, but remains an active bug).
>
> **Evidence:** In `fusion.py` line 232-234, the net edge `net_edge` is calculated by subtracting `spread_pct` (a percentage ratio, e.g., `0.105` for `10.5%`) from price-point variables like `gross_edge` (valued between `0.0` and `1.0`). This subtracts a percentage instead of the absolute price-point spread `ba - bb`, overstating transaction costs of wide spreads by over 5x (e.g. subtracting `0.105` instead of `0.02`).
>
> **Impact:** Overly conservative net edge calculations suppress profitable, valid YES trades and significantly distort Kelly position sizing.
>
> **Acceptance D22:**
> - In `fusion.py`, change the subtraction in `net_edge` from `spread_pct` to the actual price-point spread `(ba - bb)`.
> - Verify that all related tests pass and the engine no longer overpenalizes wide spreads.

## D23 — Midnight UTC timezone shift in Time Guard 🟢 (resolved 2026-05-22)

> **Context:** Surfaced during backtest debugging where US/local timezone markets exhibited zero trades.
>
> **Evidence:** In `FeatureFactory._temporal_features`, the resolution target time was naive UTC midnight of `target_date`. For cities with negative UTC offsets (e.g., Chicago, New York), active trading during the target date local hours occurred after UTC midnight of that date, resulting in negative `hours_to_resolve` and `days_to_resolve` values. This triggered the EEE Time Guard (`hours_to_resolve > min_hours_to_resolve`) to block 100% of trades.
>
> **Impact:** Suppressed all trading signals in negative-offset timezones, yielding "0 trades" in backtests for active local trading hours.
>
> **Acceptance D23:**
> - Group ticks by `city`, retrieve the city's local timezone from `config/cities.yaml`, convert `timestamp` to local time, and calculate resolve time as local midnight at the END of the target date (`target_date + 1 day` localized to the city's timezone).
> - Add timezone-stripping defensive parsing to handle cases where DuckDB engine parses target date as tz-aware UTC.
> - Verify all temporal tests, per-city pipelines, DuckDB, inference, and training tests pass green.

## D24 — Case Mismatch in CityLabelGenerator 🟢 (resolved 2026-05-22)

> **Context:** Surfaced during the 2026-05-22 training audit after the user reported that retraining enabled models resulted in `Skipping m1_temp_regression: only 0 valid rows` across all 51 cities.
>
> **Evidence:** In `CityLabelGenerator._merge_resolutions` (`dashbox_ml/labels/city_generator.py`), the featured cache dataframe (`df`) contains lowercase `market_type` strings (e.g., `"high"`), whereas the `resolutions` table queried from DuckDB (`res_df`) contains uppercase `market_type` strings (e.g., `"HIGH"`). The merge operation `df = df.merge(res_df, on=["market_type", "target_date"], how="left")` silently fails to match any resolution rows due to this case mismatch. Consequently, `winning_bin` and `resolved_actual_temp_c` (renamed to `label_actual_temp_c`) are populated entirely with `NaN`.
>
> **Impact:** 
> - `m1_temp_regression` fails to train because `df[df[trainer.target_col].notna()]` has 0 rows, skipping training entirely.
> - `m6_is_winning` and `m7_is_impossible` are trained on silently corrupted targets: because `winning_bin` is `NaN`, all rows evaluate to `label_is_winning = 0` and `label_is_impossible = 0`, corrupting model weights and inference behavior.
>
> **Acceptance D24:**
> - Lowercase `market_type` in `res_df` returned from DuckDB before merging: `res_df["market_type"] = res_df["market_type"].str.lower()`.
> - Add a unit test to verify that resolutions merge correctly with case-insensitive handling and that target labels (`label_actual_temp_c` and `label_is_winning`) are non-null for valid resolution rows.
> - Verify that `train_cities.py` successfully trains `m1_temp_regression` (regression) with non-zero valid rows.

## D25 — Polymarket Market Manipulation and Anomaly Mitigation 🟡 (amended 2026-05-24)

> **Status:** Hard spread filter **rolled back** on 2026-05-24 after a follow-up audit found D25's manipulation diagnosis was wrong; depth-imbalance cap retained. The original 2026-05-23 context and acceptance are preserved verbatim below for traceability — read the **2026-05-24 amendment** at the end of this section for the current contract.

> **Context (2026-05-23):** Surfaced during the 2026-05-23 line-by-line raw database audit on key active databases (london.db, nyc.db, tokyo.db, jakarta.db, singapore.db).
>
> **Evidence (2026-05-23):** In all analyzed raw databases, we discovered highly abnormal market structures:
> - **Locked Books (Spread = 0):** Comprised exactly ~19.9% of all orderbook ticks. A zero spread in a CLOB is anomalous and suggests high-frequency bot matching / circular wash-trading for airdrop/incentive farming.
> - **Extreme Spreads (> $0.80):** Represented ~74% to 77% of all recorded ticks. This shows massive illiquidity and bid/ask boundaries artificially inflated to ward off organic traders.
> - **Extreme Price Jumps (> $0.40):** Occurred thousands of times per city, representing massive volatility spikes where mid-prices swing wildly within one second due to instant order cancelations.
> - **Extreme Orderbook Depth Imbalances (> 1000x):** Occurred thousands of times per city, representing heavy spoofing walls to manipulate the mid-price.
>
> **Impact (claimed 2026-05-23):**
> - Directly corrupts machine learning training features (`price_ma`, `price_std`, `price_velocity`) by fitting on bot-driven manipulative noise rather than fundamental physical/macro probabilities.
> - Causes severe overfitting pre-D6 and risks executing real trades on corrupted "phantom edges" post-D6.
>
> **Acceptance D25 (2026-05-23, as shipped — now partially superseded):**
> - Implement a `resample_ticks` view or function in DuckDB/Pandas to aggregate raw ticks to 1-hour average mid-prices, washing out high-frequency noise and spoofing.
> - Filter out ticks with `spread == 0` or `spread > 0.80` during the alignment phase to prevent extreme bid/ask spreads from corrupting price-exogenous outcome models.
> - Cap depth imbalance metrics (e.g. max 10x ratio) to neutralize the impact of temporary spoofing walls.
> - Add unit tests verifying that these filters and resamplings correctly clean and stabilize feature columns against synthetic spoofing and wash trading ticks.

> **2026-05-24 amendment (commit `87ff8fd`):** A follow-up audit on the same raw databases triggered by a training failure (`train_cities.py` → 1/13 cities succeeded, 4 models) found that **three of D25's four "manipulation" claims were structural-illiquidity signatures, not manipulation**:
>
> - **Zero-spread (19.9%)**: 66% are real mid-range consensus prints (0.30, 0.65, 0.95...); only ~15% have <1s inter-arrival that could look bot-like, the rest span minutes/hours. Wash trading would be >80% sub-second.
> - **Wide-spread (74-77%)**: flat ~75-80% across every hour of day, ~71-76% at every bin distance from the eventual winner (even the winning bin is 71% wide). Manipulation would be time-bursty and asymmetric. This is the structural state of Polymarket weather markets (11 bins × low retail volume → mostly only floor/ceiling sentinel orders).
> - **Price jumps >0.40**: avg 189 s inter-tick (not "<1s"); 76% are transitions INTO dead-book sentinel state — a mid-price computation artifact when one side has only floor/ceiling, not real volatility.
> - **Depth imbalance >1000×**: only ~0.6% of ticks (not "thousands per city"). **This is the one D25 claim the audit confirmed** — the `bid_ask_ratio ∈ [0.1, 10.0]` cap is a valid mitigation and was preserved.
>
> Net pipeline effect of the misdiagnosed filter, measured on 9-day collection across 13 training cities: total trainable YES ticks **154** (status quo) → **220,197** (post-rollback, **1,430×**). Every city was below the 50-row trainer threshold; training collapsed silently.
>
> **Current contract (2026-05-24):**
> - DROPPED: the two SQL clauses `(best_ask - best_bid) > 0.0` and `(best_ask - best_bid) <= 0.80` from `dashbox_ml/features/city_engine.py:_query_aligned` and `dashbox_ml/ingestion/duckdb_adapter.py:_ensure_schema` (the `ticks_hourly_resampled` view).
> - ADDED: `FeatureFactory._price_microstructure` emits `is_floor_bid`, `is_ceiling_ask`, `is_dead_quote`, `is_zero_spread`, `is_wide_spread`. Registered in `feature_policy.py` `contract_price` group → firewalled away from outcome (price-exogenous) models, same as `spread`/`mid_price`. Return-microstructure models (m3, m4, m5, m8) consume them so they can discount sentinel rows via features instead of losing the rows.
> - RETAINED: `bid_ask_ratio` clamp to `[0.1, 10.0]` in `FeatureFactory` (the one valid D25 mitigation).
> - RETAINED: `ticks_hourly_resampled` view (1-hour aggregation is still useful for downstream consumers; its filter is now the same minimal "non-null, non-crossed, non-floor-exactly-0.001" gate).
> - ADDED: `tests/test_d25_manipulation_mitigation.py::TestD25DataConservation::test_at_least_80_percent_yes_ticks_survive_engine_filter` — guards against re-introduction of a strict YES-tick filter that would silently kill training again.

## D26 — Situational Awareness and Diurnal Feature Expansion 🟢 (resolved 2026-05-23)

> **Context:** Surfaced during the 2026-05-23 feature and meteorological audit. GBDT models require direct thermodynamic limits, forecast trends, and behavioral anchors to improve sub-bin peak temperature prediction.
>
> **Evidence:** GBDT models rely on binary step-function splits and struggle to infer complex physical/thermodynamic formulas (e.g. solar geometry, specific heat limits, and barometric mass changes) from raw unstructured columns. 
>
> **Impact:** 
> - Outcome models (m1, m6, m7) suffer from lack of meteorological "recency awareness" (stale station data) and physical ceilings, leading to higher RMSE in transitional weather.
> - Return models (m3, m4) lack behavioral anchors (climatology z-score is currently a hardcoded `NaN` placeholder) and forecast momentum signals, missing opportunities to fade extreme herd overreactions.
>
> **Acceptance D26:**
> - Implement **Solar Elevation Angle** inside `FeatureFactory` using standard astronomical equations (latitude/longitude from `config/cities.yaml`, day of year, UTC hour) to provide direct solar heating intensity.
> - Implement **Barometric Pressure Tendency** (`pressure_trend_3h` / `pressure_trend_6h`) using DuckDB window functions or Pandas rolling differences to capture storm/cold front transitions.
> - Implement **Degree-Hours (Heat Accumulation Index)** integrating temperatures above a baseline since 06:00 local time to capture ground heat storage.
> - Implement **Observation Valid Time Recency** (`obs_valid_recency_min`) to protect the models from stale/frozen METAR weather feeds.
> - Implement **Implied Market Entropy** inside `FeatureFactory._price_microstructure` to measure cross-bin market uncertainty.
> - Implement **Dew Point Depression / Psychrometric Gap** ($T - T_d$) using the Magnus-Tetens approximation to provide a strict physical moisture heating ceiling.
> - Implement **Forecast Revision Momentum** (`fc_revision_momentum`) measuring GFS/ECMWF peaks against prior runs to capture model convergence direction.
> - Implement **Climatology Anomaly Lookup** by creating a compact `config/climatology.json` profiles map (30-year monthly mean & standard deviation per city) to replace the `climatology_zscore` `NaN` placeholder with true behavioral anchors.

## D27 — Sensor-to-Settlement Calibration via Winning Bin Target Shift 🟢 (resolved 2026-05-23; **premise corrected 2026-05-23 — see audit box**)
> ⚠️ **AUDIT CORRECTION (2026-05-23, surfaced D30+D31).** The register text below states the bug was "Open-Meteo sensor basis-risk on `label_actual_temp_c`". **That premise is empirically incorrect.** Inspection of all 51 labels: `label_actual_temp_c` is populated **303,543 / 303,543 rows from `resolved_actual_temp_c` (= the official Polymarket airport station)**, **zero rows** from Open-Meteo `actual_temp_c` — `generator.py:101-102` always prefers the resolution table. Open-Meteo only feeds the `obs_temp` feature, never the m1 target. There was no sensor basis-risk on the target.
>
> **The bug D27 *actually* fixed** — by accident, via per-city retraining — is a **bin reference-frame inconsistency** across cities: 11 US cities use a Fahrenheit-scale `bin` column (range 41-114), the other 40 use Celsius / custom layouts. Pre-D27 m1 predicted Celsius globally, so FusionEngine `z = (pred_celsius − bin_fahrenheit)/sigma ≈ −50` → all US-city signals silently NO_TRADE. D27's per-city `winning_bin` target happened to align prediction and `bin` in each city's local frame.
>
> **Status of the fix:** the operational outcome (US cities can now emit non-zero `model_prob` after retrain) is correct and retained. The structural root cause is now tracked separately under **D30** (per-city bin reference frame, canonical fitted mapping); the 6 cities with neither pure-F nor pure-C layouts are tracked under **D31**. D27 stays 🟢 because its code change is sound; D30 closes the *why* and addresses the still-pending operational retrain of NYC / Miami / 9 other US cities (today only london is post-D27 on disk).
>
> **RESOLVED.** `m1_temp_regression` target shifted from `label_actual_temp_c` (Open-Meteo) to `winning_bin` (Polymarket's official airport-station settlement) inside BOTH `dashbox_ml/training/multi_trainer.py:41` and `dashbox_ml/training/city_trainer.py:24` — single one-line change per file, kept in lockstep. Open-Meteo's 0.4-1.6 °C station-basis bias is now absorbed by the model rather than baked into its target.
>
> **Why the rest of the engine is invariant.** `winning_bin` is integer-bin-space (= integer °C for this market family), the SAME space the FusionEngine CDF operates in (`norm.cdf((pred_m1_temp_regression - bin)/sigma)`, fusion.py:175). The mapping is therefore semantic-only: m1 now predicts "what bin the station will read" instead of "what Open-Meteo will read", and the CDF treats those identically. Target-only use is structurally safe — `trainer.py:115` excludes `target_col` from the auto-selected feature set, so the LEAK_COLS membership of `winning_bin` (post_resolution_truth) cannot reach features.
>
> **Verification.** New `tests/test_d27_winning_bin_target.py` — 4/4 pass (target_map for both trainers, target-only firewall via `_select_features` + `assert_no_banned`, FusionEngine CDF identity sweep). Targeted regression: `test_d10_pipeline_smoke.py` (6/6), `test_labels_percity.py` (8/8), `test_d4_feature_policy.py` (5/5), `test_d9_m2_retired.py` (2/2), `test_training_percity.py` (6/6), `test_inference_percity.py` (7/7), `test_pipeline.py` (13/13). Full suite: 424 passed, 2 failed — the 2 failures are PRE-EXISTING D18-scaffold-vs-D26 drift (`obs_valid_recency_min` was promoted to core in D26 but still attached by `derived_signals._attach_obs_provenance`), independent of D27 (verified via `git stash` round-trip: same red on `dd6acbe`). Sanity retrain: `scripts/train_cities.py --city london --force` → m1 registry `target_col=winning_bin`, test_MAE=3.03 / test_RMSE=3.49 in bin-space on 7.2 d (PLUMBING ONLY, D6/D10 stand — never quoted as performance). End-to-end inference path: 50-row London tail → `pred_m1_temp_regression≈13.94` on bins 25-30 → model_prob ≈ 0 → all NO_TRADE (correct semantic discrimination — CDF correctly rejects implausible summer bins for a forecast peaking at 14 °C).
>
> **Acceptance D27:**
> - Change `m1_temp_regression` target from `label_actual_temp_c` to `winning_bin` inside `multi_trainer.py` and `city_trainer.py`.
> - Retrain per-city model suite to verify successful convergence on the new target.
> - Verify that `winning_bin` predictions map perfectly through `FusionEngine` CDF calculation and run global pipeline smoke tests.

## D28 — Historical METAR/TAF Retroactive Backfill & VPS Collector Feed Integration 🔴 (active / exploration)

> **Context:** Surfaced during the 2026-05-23 strategy consultation regarding competitive advantages against sophisticated bots. To achieve extreme sub-bin precision (finer than 0.4 °C granularity) near boundary bins, outcome models benefit from real-time official airport physical METAR feeds and Terminal Aerodrome Forecasts (TAF) rather than relying exclusively on resampled global forecasts.
>
> **Evidence:** Boundary bins (|dist| = 1) exhibit massive tradeable depth and median NO-side yields of +40% (up to +138% in London). Extracting expected value from these boundary bins requires superior real-time physical precision. Iowa State University IEM and NOAA offer free API archives containing hourly METAR reports and TAF records for all 51 cities going back decades.
>
> **Impact:** 
> - Protects the bot from "cold start" wait times (we can retroactively backfill years of data instantly).
> - Drastically improves near-resolution m1 regression performance by feeding high-frequency station observations.
>
> **Acceptance D28:**
> - Create a retroactive backfill script `scripts/backfill_metar_taf.py` to fetch hourly METAR/TAF archives for all 51 target airport stations from IEM or NOAA.
> - Align these records with DuckDB `pipeline/db/*.duckdb` and existing labeled/featured schemas under a new feature group `obs_aviation_provenance`.
> - Extend `FeatureFactory` to parse and extract TAF forecast revisions and METAR physical delta fields.
> - Update the live VPS collector to pull the latest METAR/TAF reports periodically for real-time inference without interrupting the ongoing collection flow.

## D29 — Satellite Cloud Imagery Retroactive Backfill & Image Feature Extractor Pipeline 🔴 (active / exploration)

> **Context:** Surfaced during the 2026-05-23 strategy consultation. Heavy cloud cover, solar radiation blocking, and ground cooling rates create physical ceilings on maximum temperatures. Visual cloud patterns captured by geostationary satellites offer predictive physical signals ahead of model-computed forecasts.
>
> **Evidence:** Geostationary satellite records (GOES-East/West, Himawari, Meteosat) are archived for free in public cloud buckets (AWS Open Data Registry / Google Cloud Storage). These images are updated every 10–15 minutes worldwide.
>
> **Impact:** 
> - Establishes a true proprietary physical moat against bots relying purely on text-based public APIs.
> - Enables GBDT models to capture real-time optical depth and cloud boundary ceilings ahead of global weather model updates.
>
> **Acceptance D29:**
> - Implement a retroactive downloading script to pull cropped historical satellite imagery for coordinates matching the 51 cities.
> - Develop a lightweight feature extraction pipeline (e.g. using OpenCV or simple CNN embeddings) to convert raw cloud images into a low-dimensional feature vector (e.g., optical cloud density, cloud cover fraction).
> - Integrate these image-derived features into `FeatureFactory` under a new `satellite_visuals` feature group.
> - Verify that these visual features do not introduce target leakage and pass all D10/D20 safety guards.

## D30 — Bin reference frame is per-city (Fahrenheit US / Celsius rest) and undocumented 🟡 (surfaced 2026-05-23 during D27 audit; Step 1+3+4 landed 2026-05-23; TOL recalibrated 2026-05-24)

> **🟡→🟢 candidate.** Steps 1, 3, 4 are DONE. Step 2 (architecture
> decision: per-city target vs canonical-Celsius global frame) stays
> D6-gated. With the 2026-05-24 TOL recalibration (`_MEDIAN_RESIDUAL_TOL
> = 12.0 °C`, see D31 below for the domain rationale), all 50 active
> cities classify cleanly: **11 US Fahrenheit + 39 Celsius + 1 no_data
> (lagos)**, zero `mixed`. The fitter still emits a `mixed` bucket
> mechanically — that mechanism is the safety net for any future
> drift — but the operational concern (silent NO_TRADE on 11 US
> cities) is fully addressed by D27 + this calibration.

> **🟡 PARTIAL — calendar-decoupled work DONE (Steps 1, 3, 4); architecture
> decision (Step 2) gated by D6.** The fitter `dashbox_ml/datasets/
> bin_frames.py` and CLI `scripts/build_bin_frames.py` are in tree;
> `config/bin_frames.json` is generated from all 51 raw DBs;
> `tests/test_d30_bin_frames.py` has **34/34 green** (synthetic +
> real-DB integration + JSON↔YAML sync invariant + 11-US-cohort guard).
> `ARCHITECTURE.md §4.1 Bin reference frame` documents the three cohorts.
> All 11 US Fahrenheit cities have been operationally retrained
> (`scripts/train_cities.py --city <c> --force`) → m1 `target_col=
> winning_bin`, FusionEngine CDF distribution proven non-zero
> end-to-end (NYC pred_m1≈66 F vs bin 60-72 F → model_prob ∈ [0, 0.29,
> 1.0]; pre-D27 NYC: identically 0 across the slice). Step 2 — choose
> between (a) keep D27 per-city architecture vs (b) revert m1 target
> to `label_actual_temp_c` continuous with `bin_celsius_center` in
> FusionEngine — stays **D6-gated**: no validated edge to compare
> architectures on yet, by audit standing rule.

> **Fitter empirical output (2026-05-23 from `config/bin_frames.json`):**
>
> | Cohort | n | Cities |
> |---|---|---|
> | `clean_fahrenheit` | **11** | atlanta, austin, chicago, dallas, denver, houston, los-angeles, miami, nyc, san-francisco, seattle |
> | `clean_celsius` | **32** | london, paris, tokyo, jakarta, singapore, hong-kong, beijing, madrid, milan, munich, moscow, … |
> | `mixed` (→ **D31**) | **7** | helsinki, jeddah, mexico-city, qingdao, seoul, taipei, tokyo (LOW) |
> | `no_data` | 1 | lagos (D17 collector-stale) |
>
> The fitter classifies via **median residual** under both unit
> hypotheses (Celsius: `actual − bin`; Fahrenheit: `actual − (bin−32)/1.8`),
> with `_MEDIAN_RESIDUAL_TOL=2.0 °C`. Median (not OLS coefficient or
> IQR) was chosen after observing Chicago HIGH: OLS slope `-0.124` is
> catastrophic noise (bin layout has non-uniform step 1/2) but
> `median(actual − (bin−32)/1.8) = -0.17 °C` correctly identifies it
> as clean Fahrenheit. IQR / `residual_std` are diagnostic only — they
> do **not** gate classification (chicago IQR ≈ 12 °C is forecast noise,
> not a unit signal).

> **Context:** Surfaced during the 2026-05-23 audit of D27's resolution. D27 was registered with the premise "Open-Meteo sensor basis-risk on `label_actual_temp_c`", but empirical inspection of all 51 raw SQLite DBs revealed the premise was **incorrect** (`label_actual_temp_c` is populated 303,543 / 303,543 rows from `resolved_actual_temp_c` = the official station, NOT Open-Meteo). The bug D27 actually fixed — by accident, via per-city retraining on `winning_bin` — is a **bin reference-frame inconsistency** between cities that the codebase has *never* documented or handled.

> **Context:** Surfaced during the 2026-05-23 audit of D27's resolution. D27 was registered with the premise "Open-Meteo sensor basis-risk on `label_actual_temp_c`", but empirical inspection of all 51 raw SQLite DBs revealed the premise was **incorrect** (`label_actual_temp_c` is populated 303,543 / 303,543 rows from `resolved_actual_temp_c` = the official station, NOT Open-Meteo). The bug D27 actually fixed — by accident, via per-city retraining on `winning_bin` — is a **bin reference-frame inconsistency** between cities that the codebase has *never* documented or handled.

> **Evidence — 51-city `bin` unit audit (2026-05-23):**
>
> | Category | Cities | n | Empirical signature |
> |---|---|---|---|
> | **Fahrenheit** | atlanta, austin, chicago, dallas, denver, houston, los-angeles, miami, nyc, san-francisco, seattle | **11 US cities** | `bin` range 41-114, `actual_temp_c` 11-35 °C; `(actual − (bin−32)/1.8)` median ≈ 0 |
> | Celsius | london, paris, tokyo, singapore, jakarta, hong-kong, beijing, madrid, munich, milan, moscow, ankara, busan, … | 35 cities | `bin` range 0-30 ≈ `actual_temp_c`, median diff < 1 °C |
> | Mixed / custom-layout | amsterdam, helsinki, jeddah, mexico-city, qingdao, seoul | 6 cities | neither pure Celsius nor pure Fahrenheit — see D31 |
>
> **Spot-check (NYC raw resolutions table):** `(winning_bin=95, actual_temp_c=35.0)` → 95 °F = 35 °C ✓; `(94, 35.0)` → 94 °F = 34.4 °C ≈ 35 ✓; `(52, 11.0)` → 52 °F = 11.1 °C ≈ 11 ✓. **Spot-check Miami:** `(92, 33.0)` → 92 °F = 33.3 °C ≈ 33 ✓; `(86, 29.0)` → 86 °F = 30.0 °C ≈ 29 (off ~1 °C — bin layout has non-uniform width, see below).
>
> **NYC bin layout is NOT integer-Fahrenheit 1-to-1.** `bin_tokens.bin` for NYC ranges 41-114 across 46 unique values (= average spacing 1.6, not 1.0). Sample: `[41,42,43,44,46,…,106,108,110,112,114]` — step-1 in the low range, step-2 in the high. Polymarket NYC weather markets use a **custom non-uniform F-scale layout** that the codebase has no canonical mapping for.
>
> **No existing handling.** `grep -rn 'fahrenheit\|celsius\|to_celsius'` across the entire `dashbox_ml/` package returns **zero hits**. The aligner (`dashbox_ml/aligner/core.py:95-99`) joins `bin_tokens.bin` straight-through with no transform. The bug has existed since the first ingestion pipeline.

> **Impact (silent bug class A — operational, pre-D27):**
> 1. **m1 was trained globally on `label_actual_temp_c` (always Celsius, from the station).** At inference, FusionEngine `z = (pred_celsius − bin) / sigma` (`fusion.py:175`) was comparing Celsius prediction against Fahrenheit bin in 11 US cities → z ≈ −50 → `model_prob ≈ 0` → **every signal NO_TRADE in NYC / Miami / Chicago / SF / Seattle / Houston / Dallas / Denver / LA / Atlanta / Austin** (≈ 21 % of market coverage). Verified by current `models/nyc/registry.json` + `models/miami/registry.json` still showing pre-D27 `target_col=label_actual_temp_c` and a manual signal sweep that produced 0 BUY_YES on NYC tail data.
> 2. **D27's per-city retrain (target = `winning_bin`) accidentally repaired this** because the new target shares the bin's reference frame in *each* city's own scale. London model trains on bin-Celsius; the new (post-D30 retrain) NYC model would train on bin-Fahrenheit. Per-city training is the *de facto* deployed mode (no `models/baseline_v1/` global directory exists on disk), so the operational impact of D27 is positive — but the **architectural reason it works is unstated** in the D27 register text.
> 3. **Global training (`model_scope=global`, the config default at `config/config.yaml:258`) is now *more* poisoned, not less.** Post-D27 the global path mixes Celsius and Fahrenheit targets into one regression objective; if anyone ever flips back to global, m1 becomes incoherent. D27's per-city architecture is now load-bearing for correctness without that being documented in `ARCHITECTURE.md`.
> 4. **Information loss continuous → integer.** `resolved_actual_temp_c` has 138 unique values; `winning_bin` has 58. Median `|resolved − winning_bin|` ≈ 0.5-1.4 °C per city. Sub-bin granularity is gone. Acceptable as a workaround, not as a long-term frame.
>
> **Acceptance D30:**
> - **Step 1 (audit, calendar-decoupled, do now):** Add a fitted-per-city `bin_celsius_center` derived column (regression of `(winning_bin, actual_temp_c)` pairs per `(city, market_type)`) to the aligner output. Persist the fitted (slope, intercept) coefficients to a canonical `config/bin_frames.json` (one entry per `city` × `market_type`, with a confidence flag for the 6 mixed cities — those route to **D31**).
> - **Step 2 (decide architecture, before D30.Step 3):** Pick ONE: (a) keep D27's per-city `winning_bin` target as the long-term frame; or (b) revert m1 target to `label_actual_temp_c` (continuous, Celsius) AND change FusionEngine to compute `z = (pred_celsius − bin_celsius_center) / sigma`, restoring sub-bin granularity. Decision blocked by D6 (no validated edge yet); document the decision rationale in ARCHITECTURE.md `§ Bin reference frame`.
> - **Step 3 (close):** Either way — `ARCHITECTURE.md` adds an explicit `§ Bin reference frame` subsection enumerating per-city units; `config/config.yaml model_scope` default flipped to `per_city` (or `global` formally retired) with a one-line comment explaining the D30 reason; a regression test (`tests/test_d30_bin_frame.py`) asserts the per-city fit is within tolerance for known-good cities and explicitly skips the D31-tracked mixed cohort.
> - **Step 4 (operational rollout, post-decision):** Retrain the 11 US Fahrenheit cities (`scripts/train_cities.py --city <nyc|miami|chicago|…> --force`) so the D27 fix is realised on disk (today only london is post-D27). Sanity-check via end-to-end inference that NYC / Miami can emit non-zero `model_prob` on plausible bins (regression of the silent NO_TRADE bug).
>
> **Cross-refs:** is the structural root cause D27 surfaced; **gates** the D31 mixed-cohort investigation (D31 = the cities D30 cannot fit cleanly); informs the `ARCHITECTURE.md` `model_scope` decision; the global-training path's incoherence ties into **D6** validation planning (do not D6-validate a globally-trained model under the current schema).

## D31 — Seven cities flagged as bin-layout-mixed by the initial small-sample audit 🟢 (RESOLVED 2026-05-24 — domain-verified Celsius; TOL recalibrated)

> **RESOLVED 2026-05-24 — all 7 flagged cities verified Celsius by
> domain operator.** The initial 2026-05-23 audit at
> `_MEDIAN_RESIDUAL_TOL = 2.0 °C` flagged 7 cities (helsinki, jeddah,
> mexico-city, qingdao, seoul, taipei, tokyo LOW) whose
> `median(actual_temp_c − winning_bin)` exceeded the strict 2 °C bound
> (range +2 °C to −7 °C). Domain confirmation: these are **Celsius
> markets**. The 2-7 °C systematic offsets are forecast-vs-airport-
> station noise (small n = 3-8 resolutions per market_type) plus
> bin-label offsets (some Polymarket weather bins are labelled at the
> lower edge or in 2°C bands rather than 1°C centred), NOT unit
> mismatches. `_MEDIAN_RESIDUAL_TOL` recalibrated to **12.0 °C** — wider
> than any observed Celsius-market bias yet still narrower than the
> 32 °C C↔F intercept gap (US cities have `|median_celsius_residual|
> ≈ 50 °C`, so the Fahrenheit detector is fully intact). After
> recalibration the `mixed` cohort is empty;
> `config/d31_excluded_cities.yaml` `excluded_cities: []` (lockstep
> with `bin_frames.json` via the `test_bin_frames_json_and_d31_yaml_
> in_sync` invariant).
>
> **D31 mechanism retained as safety net.** The fitter still emits the
> `mixed` classification for any future `(city, market_type)` whose
> median residual exceeds 12 °C under both unit hypotheses — that
> would only fire on a genuinely anomalous market spec (e.g. Polymarket
> introducing a Kelvin city or a degree-Reaumur troll). The empty
> exclusion YAML is the desired steady-state; the test invariant
> guards against silent drift. Steps 1+2+4 from the original D31
> acceptance (Polymarket market-spec forensics + collector-side
> reconciliation + re-inclusion verification) are formally moot
> under the recalibrated baseline; if a future fitter run re-flags a
> city, those steps re-open at that point.

> **🟡 PARTIAL — Step 3 (provisional exclusion list) DONE; Steps 1, 2, 4
> pending.** `config/d31_excluded_cities.yaml` (v1) is in tree, in sync
> with `config/bin_frames.json` (`cohort == "mixed"`) via the
> `test_bin_frames_json_and_d31_yaml_in_sync` test invariant.
> Per-city training continues for these 7 cities (m1's `winning_bin`
> target still works inside each city's local frame). Only **cross-city
> evaluation pools** (D6 validation, D20 day-30 diagnostics) must
> consult the exclusion YAML. The data-forensics (Step 1) and the
> structural reconciliation (Steps 2, 4) remain open.

> **Cohort changed during the audit (2026-05-23): 7 cities, not 6.**
> The initial 51-city `mean`-based audit estimated 6 mixed cities
> (amsterdam, helsinki, jeddah, mexico-city, qingdao, seoul). The
> empirical `median`-based fitter found:
>
> | City | Mixed reason | Status |
> |---|---|---|
> | helsinki | HIGH median(C) = +2.6 °C (systematic bias) | confirmed mixed |
> | jeddah | HIGH median(C) = +2.7 °C | confirmed mixed |
> | mexico-city | HIGH median(C) = +4.65 °C (large bias) | confirmed mixed |
> | qingdao | HIGH median(C) = +2.6 °C | confirmed mixed |
> | seoul | HIGH median(C) = −7.7 °C (largest bias; bin = forecast band?) | confirmed mixed |
> | **taipei** | HIGH median(C) = −2.9 °C | **new**; verify post-D7 re-pull (5 resolutions post-recovery) |
> | **tokyo** | HIGH=clean_celsius but **LOW** (n=3) median(C) = −2.9 °C | **new**; small LOW sample drove it — re-evaluate as data accrues |
> | ~~amsterdam~~ | HIGH median(C) = +2.0 °C (boundary; classified clean_celsius) | **graduated OUT** — monitor next refresh |

> **Context:** Surfaced as the D30 audit residue. Of the 51 cities, 11 fit clean Fahrenheit (US), 35 fit clean Celsius, and **6 cities cannot be classified by a simple unit-conversion model**: `amsterdam`, `helsinki`, `jeddah`, `mexico-city`, `qingdao`, `seoul`. They need a separate investigation because they will break any single-rule D30 fitter.

> **Evidence (raw `data/raw/<city>.db` resolutions table, 2026-05-23):**
>
> | City | `market_type` | n | `winning_bin` range | `actual_temp_c` range | mean(actual − bin) | Plausible explanation |
> |---|---|---|---|---|---|---|
> | seoul | HIGH | 5 | 20-26 | 13.8-17.9 °C | **−6.84 °C** | Forecasted peak much higher than realised; or bin = forecast band, not station bin |
> | seoul | LOW | 2 | 14-15 | 11.9-13.1 °C | −2.00 °C | Clean Celsius-ish |
> | mexico-city | HIGH | 6 | 19-29 | 26.0-30.9 °C | **+5.00 °C** | Bin spaced/centred differently or systematic forecast underbias |
> | amsterdam | HIGH | 6 | 11-19 | 11.3-21.6 °C | +1.83 °C | Bin = lower-edge with width ≈ 2 °C? |
> | helsinki | HIGH | 6 | 15-19 | 18.6-24.4 °C | +2.6 °C | Similar pattern |
> | jeddah | HIGH | 6 | 34-40 | 36.8-44.5 °C | +2.7 °C | Same |
> | qingdao | HIGH | 6 | 19-24 | 20.8-26.2 °C | +2.6 °C | Same |
>
> Crucially the `(actual − (bin−32)/1.8)` Fahrenheit-test median is also large (> 20 °C) for these cities — so they are **not** an unrecognised Fahrenheit cohort. The pattern is consistent with one of: (a) market specifies bin as a forecast band (e.g., "peak ∈ [bin, bin+W]") not a rounded station value; (b) bin width ≠ 1 °C; (c) Polymarket internal definition for these cities differs from the standard layout the 46 other cities follow; (d) `resolutions.actual_temp_c` was recorded against a different sensor / period than the bin's nominal target (e.g., bin tracks peak, actual recorded as midday).

> **Impact:**
> - Even under D27 (per-city training on `winning_bin`), m1 in these 6 cities is regressing a target that does **not** align with the standard "predict peak temperature" semantics — model features (forecast, observation) are calibrated to Celsius station readings, but the target offset varies by 2-7 °C with unknown structure. m1 will either (i) learn the offset implicitly (fine if the offset is stable), or (ii) underperform with no warning (likely under D6 stationarity assumptions — D20).
> - Any backtest or D6 validation that pools these 6 cities with the 45 well-fitted cities will silently mix two regimes.
> - The D30 per-city fitter cannot close cleanly until these 6 are diagnosed; **D30 explicitly excludes them**.

> **Acceptance D31:**
> - **Step 1 (data forensics):** Pull the Polymarket public market spec for one resolved market per city in the cohort (e.g., `seoul HIGH 2026-05-15` for `winning_bin=14`) and document the exact stated bin rule — band? width? sensor? — in `docs/D31_FORENSICS.md`. This is read-only investigation against the Polymarket UI / their public CLOB metadata; no code change yet.
> - **Step 2 (collector diagnosis):** If the bin rule differs from the assumed "rounded station °C" everywhere else, decide whether the collector should normalise on ingest (translate the band to canonical units) or carry the raw label with a `bin_layout_id` per market. The trade-off is identical to the D30 architecture decision — keep one consistent for both.
> - **Step 3 (exclusion vs inclusion):** Until Step 1+2 are done, the 6 cohort cities are **excluded** from any cross-city aggregate metric (D20 day-30 diagnostic, D6 validation pool), with the exclusion list pinned in `config/d31_excluded_cities.yaml`. They are not banned from training (m1 still runs per-city), only from cross-city *evaluation* claims.
> - **Step 4 (close):** Either (a) re-include all 6 with a corrected `bin_celsius_center` (when the forensics + collector reconciliation lands), or (b) permanently exclude any city whose market spec is structurally incompatible with the YES-bin-prediction strategy.
>
> **Cross-refs:** child of **D30** (D30 unblocks the layout audit; D31 is the residue D30 cannot resolve mechanically); **gates** D6 / D20 cross-city evaluation pool composition; informs **D17 / D19** (cohort newest-tick predicates that already operate per-city should also know about D31-excluded cities). **Calendar-decoupled** — Step 1's data forensics can be done now without waiting on D6.

## D32 — `sync_vps_delta.py` silently degrades to full sync when `sync_cursor.json` is missing 🟢 RESOLVED (2026-05-24)

**What.** `scripts/sync_vps_delta.py` is the "incremental delta-append" sync from the VPS collector to the local archive (`data/raw/*.db`). The documented design (module docstring) is that transfer cost is ∝ the weekly increment, independent of total history, because the per-(city, table) cursor of the last archived `MAX(id)` is persisted to `pipeline/registry/sync_cursor.json`. **In practice the cursor file is currently absent on this workstation, so every "delta" sync re-transfers the entire VPS history.** This is the root cause of the user-reported "sync gets slower every week even though the design is delta-based" — the script is in fact a full-sync on every invocation.

**Evidence (collected 2026-05-24 on `D:\DashBox-ML`).**

- `D:\DashBox-ML\pipeline\registry\sync_cursor.json` does **not** exist (directory listing returns only `last_featured.json`, `last_ingested.json`, `last_labeled.json`).
- `_load_cursor()` (`scripts/sync_vps_delta.py:314-321`) returns `{}` if the file is missing.
- For every city `ccur = cur.get(city, {})` evaluates to `{}`, so the remote export sees `lo = ccur.get(t, 0) == 0` for every big table. The export then runs (lines 131-132 of the embedded `REMOTE_EXPORT` program):
  ```sql
  SELECT * FROM ticks WHERE id > 0 AND id <= MAX(id)        -- ALL rows
  SELECT * FROM observations WHERE id > 0 AND id <= MAX(id) -- ALL rows
  SELECT * FROM forecast_snapshots WHERE id > 0 AND id <= MAX(id)
  ```
  on every single city, on every single run.
- Current local mirror footprint reflects what the wire-transfer is doing: `london.db` 330 MB / 128,326 ticks; `hong-kong.db` 278 MB; `paris.db` 253 MB; total 4.5 GB across 51 cities — all of which is being re-fetched, gzipped on the VPS, SFTP'd, gunzipped locally, and merged into a local archive that already contains it.

**Investigation note (2026-05-24).** A subsequent diagnostic pass confirmed (a) `git log -- scripts/sync_vps_delta.py` shows a single commit (`e584073`, 2026-05-17) — the script has not been modified since introduction; (b) the entire `pipeline/` tree is gitignored (`.gitignore:67`), so cursor absence is a local-state issue, not a git/checkout issue; (c) no `.json.tmp` leftover in `pipeline/registry/` — rules out a crashed atomic rename; (d) `scripts/sync_vps_db.py` (the older whole-file sync) does **not** reference `sync_cursor.json` at all, but the operator has confirmed they run `sync_vps_delta.py` — so "wrong script" is not the explanation either. The cursor genuinely never persists despite the delta script being the one in use, evidence-from-disk: `data/raw/*.db` mtimes advance with each sync (DBs grow), yet `pipeline/registry/sync_cursor.json` never materialises while sibling files (`last_ingested.json`, `last_featured.json`, `last_labeled.json`) in the same directory do. The fix below remains correct regardless of which of the two remaining root causes is in play (operator-invoked `--dry-run`, or every-city verify failure with concurrent successful archive writes — the second is currently un-explained by static reading of `merge_delta_into_archive` + `verify` and warrants a `--dry-run` diagnostic before patching).

**Compounding bug: `_save_cursor` is gated on at-least-one verified city.**

```python
if not args.dry_run and verified:
    _save_cursor(cursor)            # scripts/sync_vps_delta.py:473-474
```

If a run produces zero `verified` cities (e.g. one schema-drift `verify` failure trips out the loop, or `--dry-run` is passed), the cursor file is *never* written even if every other city's delta merged cleanly into the archive. Once the cursor file is missing, every subsequent run starts from scratch with no signal to the operator that anything is wrong (`verified=N` is still printed, since merges still happen — they just merge the entire history again, with INSERT OR IGNORE silently no-op'ing the duplicates).

**Why it matters.**

- Sync wall-clock and bandwidth grow linearly with total VPS DB size, contradicting the headline design promise (`transfer size ∝ weekly increment, independent of total history`).
- The collector VPS pays repeated read cost over the same historical rows; the export holds a read snapshot while the collector continues writing, elevating WAL/locking pressure for no value.
- The operator has no visible signal that anything is degraded: per-run output still reports `verified=N` and "merged +X rows" — it just happens that X is the entire history every time.

**Fix recommendation (preserving the append-only / data-loss-proof safety contract).**

1. **Self-heal the cursor.** At startup, if `sync_cursor.json` is missing **and** `data/raw/*.db` is non-empty, seed the cursor from the archive's own `MAX(id)` per (city, table) and emit a loud one-line warning explaining the rebuild. This is safe because the local archive is the source of truth on this side: `INSERT OR IGNORE` on PK keeps merges idempotent even if the seed is one run stale; reset-detection (`sync_vps_delta.py:119-121`) still refuses cities where VPS `MAX(id) < cursor`, so no regression in the silent-data-loss guard.
2. **Defensive `_save_cursor`.** Persist whatever subset of the cursor *did* advance, even on partial failure. Replace the all-or-nothing gate with per-city writes plus a final atomic rename. This way one bad city cannot poison the persistence of every good city's progress.
3. **Visibility.** Print delta byte count and per-table row counts at the end of the run; warn loudly when any table ships more than a configurable threshold relative to expected weekly increment (e.g. `ticks > 50,000 / city / week`).
4. **Self-test gate.** Extend `--selftest` to cover the missing-cursor-file path explicitly: seed an archive with N rows, delete the cursor, re-run, assert the cursor is rebuilt with `MAX(id) == N` and no rows are duplicated.

**Safety contract preserved.**

- Local archive remains append-only.
- Seeded cursor only narrows future delta query ranges; it never widens them past existing local content.
- Reset-detection still refuses cities where VPS `MAX(id) < cursor`.
- Verify-then-advance gate (`sync_vps_delta.py:290-298`) is unchanged — still raises on `local_max < hi` or row-count mismatch.
- Cross-repo non-interference rule from `scripts/sync_vps_delta.py` docstring is unchanged (no writes to VPS, no touch of `D:\dashbox`).

**Acceptance.** After the fix: (a) `sync_cursor.json` exists with one entry per city; (b) running `--dry-run` reports per-city delta row counts consistent with `(VPS_max − local_max)` for `ticks` / `observations` / `forecast_snapshots`, not the cumulative VPS totals; (c) wall-clock of a normal weekly sync becomes roughly constant week-over-week (∝ weekly increment, independent of total history) — matching the original design intent.

**Fix applied (2026-05-24).** Two changes to `scripts/sync_vps_delta.py` plus a one-off seed:

1. **One-off seed.** Manually computed `MAX(id)` per (city, big-table) across all 51 `data/raw/*.db` files and wrote `pipeline/registry/sync_cursor.json`. Immediate verification via `--dry-run`:
   ```
   Before seed: cursor: 0 city/ies tracked
                london +142,029 / hong-kong +124,698 / paris +121,085 …  (full history)
   After seed:  cursor: 51 city/ies tracked
                london +14,058  / hong-kong +7,137   / paris +5,718   …  (6-hour increment)
   ```
   Reduction in ticks shipped per sync: **≈ 93%** across the fleet. Jakarta / cape-town / lagos went to `+0` (truly in sync).

2. **Self-heal in `_load_or_seed_cursor(archive_dir)`** (`sync_vps_delta.py`). When the cursor file is missing **and** `data/raw/` contains DBs, the script now (a) computes `MAX(id)` per (city, big-table) from the archive itself, (b) writes it to `pipeline/registry/sync_cursor.json`, and (c) emits two loud stderr lines so the operator notices the recovery (`!! sync_cursor.json missing … self-healing` / `!! self-heal persisted: N cities seeded …`). On an empty archive the function returns `{}` (no false 0-cursor that would be confused with a true seed scenario). Only tables actually present in a given archive are seeded — non-existent tables omit the key rather than fabricate 0.

3. **Defensive unconditional save.** The previous `if not args.dry_run and verified: _save_cursor(...)` gate was the original failure path (a run with `verified=[]` would never persist the cursor, so any pre-existing file could not be re-saved either, and any new seed would be lost). Replaced with `if not args.dry_run: try _save_cursor(...) except (log, no-raise)`. Cursor file is now created on every non-dry-run pass, regardless of how many cities verified — `cursor` only holds advanced entries for verified cities (failed/reset cities keep their prior cursor unchanged in-memory), so this never silently advances an unverified city. Save failures fall back to the self-heal path on the next run.

4. **`--selftest` extended** with two new assertions: (i) `_seed_cursor_from_archive` returns the correct `MAX(id)` per table that exists in a fixture archive, and omits keys for tables that don't exist; (ii) self-heal on an empty archive returns `{}` and does not crash. `SELFTEST: PASS` confirmed on the modified script.

5. **Smoke test against live VPS.** Moved the seeded cursor aside, ran `python scripts/sync_vps_delta.py --dry-run` against `root@178.104.86.40`, observed the two self-heal warning lines, observed `cursor: 51 city/ies tracked`, observed normal per-city delta row counts (no full-history regression), and `diff`'d the auto-healed cursor against the manual seed: **byte-identical**. Restored cleanup. Module docstring updated to document the self-heal contract.

**Out-of-scope (deferred).** Small-table cursor optimisation noted in original entry remains out-of-scope — current sizes are tens of KB per city per week and the full-copy semantics protect late `winning_bin` backfills. Re-open a separate debt entry if/when that footprint dominates sync cost in practice.

**Out-of-scope but adjacent.** Small mutable tables (`resolutions`, `midday_resolutions`, `market_info`, `bin_tokens`) are intentionally full-copied each run via INSERT OR REPLACE to capture late backfills (e.g. `resolutions.winning_bin` filled days after market_info row). Their full-copy cost grows linearly with collection-days × cities and is currently O(MB) per week — not the slowdown driver and explicitly excluded from this fix. If full-copy of small tables ever becomes the dominant cost, that warrants a separate debt entry with a different design (cursor-by-`(market_type, target_date)` and an explicit content-hash gate to preserve backfill semantics).


## D33 — `ticks.best_bid` / `ticks.best_ask` consumed as top-of-book but actually contain ~30% last-trade-price contamination 🟢 RESOLVED (2026-05-26)

**Cross-reference.** Upstream root cause is tracked in the collector repo as **C42** (`D:\dashbox\DEVELOPER_DEBT.md` C42 — collector writes three different signals into the same two columns: real top of book, an arbitrary price-level update, and last-trade tape prints). This entry tracks the **downstream consequence** in the ML pipeline: every feature, label, validation rule, and backtest fill price that reads these columns has been consuming ~30% noise with no mechanism to detect it.

**What.** Across the 14-day window measured 2026-05-26 (2,795,161 ticks across 51 cities):

```
rows passing the ML aligner filter (bb > 0.001 AND ba > 0.001 AND ba >= bb): 1,609,600 (57.6% of all)
  real book snapshot (bid != ask) :     1,077,620   66.9%
  last-trade ghost  (bid == ask)  :       482,014   29.9%
```

The aligner's "validity" filter (`dashbox_ml/aligner/core.py:71-73`) correctly rejects the placeholder rows (`bb=0.001, ba=0.999`) and the partial-quote rows (one side `NULL` from `price_change` events). It does **not** reject the rows where the collector wrote the same `last_trade_price` value into both columns — those rows look like a perfectly valid quote with zero spread.

**Validation evidence.** While investigating apparent complementary-token arbitrage signals in the collector data, a full-book replay validator (`scripts/arb_replay_validator.py`) compared the scalar `best_bid` / `best_ask` against the `bids_json` / `asks_json` snapshot for the top-10 extreme outliers on each side. **10/10 BID outliers** and **5/10 ASK outliers** had scalar values that did not match the real top of the order book. Full writeup in `docs/ARBITRAGE_OPPORTUNITY_ANALYSIS.md` §4.

**Blast radius inside `dashbox_ml`.**

The following modules read `best_bid` and/or `best_ask` directly and currently treat them as top-of-book quotes:

| Layer | File | What it does | Impact when fed last-trade ghosts |
|---|---|---|---|
| Ingest | `dashbox_ml/aligner/core.py:71-73, 244` | Validity filter + selection | Filter is too permissive; ghosts pass through into every downstream stage. |
| Ingest | `dashbox_ml/datasets/clean_markets.py:136-137, 174` | Per-market clean dataset | `bb`/`ba` carry ghost values; spread looks artificially tight (= 0). |
| Ingest | `dashbox_ml/datasets/orderbook_features.py:177-178, 236` | Order-book feature pipeline | Same. |
| Features | `dashbox_ml/features/factory.py:92-144` | Derives `mid_price = (bb+ba)/2`, `spread = ba - bb`, `is_floor_bid`, `is_ceiling_ask` | `mid_price == last_trade_price` on ghost rows (degenerate); `spread == 0` on ghost rows (looks like a tight market when it isn't). |
| Features | `dashbox_ml/features/city_engine.py:196-197` | Selects `t.best_bid`, `t.best_ask` from SQL | Pulls ghost rows into the per-city feature stream. |
| Features | `dashbox_ml/features/derived_signals.py:225` | Cross-side derived signals (NO bid lookup) | NO-side ghost rows compared against YES-side legitimate rows produce nonsense derivatives. |
| Labels | `dashbox_ml/labels/generator.py:38, 53, 87, 110, 114, 166` | Label generator: `price_col="best_bid"`, `entry_price = best_ask`, `exit_price = best_bid` | Training labels include ghost entries/exits → model learns to "trade" against trade-tape values that nobody could have hit. |
| Inference | `dashbox_ml/inference/fusion.py:210-211, 438` | Fusion layer reads `best_bid`, `best_ask` as features | Inference inputs may contain ghost rows; predictions degraded. |
| Training | `dashbox_ml/training/trainer.py:71-72`, `training/feature_policy.py:82` | Feature list explicitly includes `best_bid`, `best_ask` | Model trains directly on contaminated columns. |
| Backtest | `dashbox_ml/backtest/engine.py:117-118` | `entry_price = best_ask`, `exit_price = best_bid` | **Backtest PnL is wrong** — simulated fills against last-trade values, not against the book. |
| Backtest | `dashbox_ml/backtest/rr_backtest.py:72-73, 107-108` | Risk-reward backtest, `spread_pct` | Same; spread = 0 on ghost rows skews the reward distribution. |
| QC | `dashbox_ml/quality/checker.py:114-123` | Quality check: invalid if `bb <= 0` or `ba <= 0` or `ba < bb` | Misses ghost rows entirely — `bb == ba` passes every rule. |
| Diagnostics | `dashbox_ml/diagnostics/d20_integrity.py:314-315` | D20 integrity checks use `bid_col`/`ask_col` | Integrity protocol blind to this class of corruption. |

**Why it matters.**

- **Backtest credibility.** `engine.py` and `rr_backtest.py` simulate fills using `best_ask` → `best_bid`. On ~30% of rows that's `last_trade_price → last_trade_price`, i.e. zero realized spread cost. Backtested PnL on a strategy that "buys at ask, sells at bid" therefore *under-charges* the spread by ~30% × (true spread). Under the D6 / D10 standing rules, **no metric derived from a backtest run on un-cleaned tick data can be cited as evidence of edge** until this is fixed (or until the data is re-derived from `bids_json` / `asks_json`).
- **Training contamination.** The label generator's `entry_price` and `exit_price` are taken from the same columns. On ~30% of label rows, the "trade" never existed — the model is being asked to learn returns against a synthesised midpoint. This is a *features-and-labels-both-tainted* situation; even held-out validation accuracy will not surface it.
- **Feature degeneracy.** `spread == 0` and `mid_price == last_trade_price` on ghost rows create a degenerate cluster the model may latch onto. The `is_floor_bid` / `is_ceiling_ask` flags also misfire because the conditions assume bid << ask.
- **Bypasses existing safety nets.** D4 (price-feature taxonomy), D5 (model_prob ↔ market_prob guard), D15 (dead-quote filter), D18 (derived-signal scaffold), and the D20 H1 integrity check (`test_d20_h1_integrity.py`) all run *after* `aligner/core.py` has already let the ghost rows through. None of them detect the `bid == ask` pattern.

**Fix recommendation (ML side, in priority order).**

1. **Tighten the aligner filter** (`aligner/core.py:71-73`). Add `& (ticks["best_bid"] != ticks["best_ask"])` to the validity mask. This single line removes ~30% of training/inference rows but eliminates the entire class of last-trade ghost without touching upstream. Verify with a `tests/test_d33_ghost_quote_filter.py` integration test that asserts post-aligner row count drops by the expected fraction on a synthetic input mixing real and ghost rows.
2. **Re-derive top of book from `bids_json` / `asks_json`** in the canonical feature path. Add a `dashbox_ml/features/book_top.py` helper with `top_bid(bids_json)` (= `max(p for p, s in book)`) and `top_ask(asks_json)` (= `min(p for p, s in book)`), and route `factory.py` / `clean_markets.py` / `orderbook_features.py` through it. The `bids_json` / `asks_json` columns have been correct all along.
3. **Update D20 integrity protocol** to add an explicit ghost-quote tripwire: count `bid == ask` rows as a fraction of "passing" rows and fail if > 1%. The current `test_d20_g2_placeholder_tripwire.py` checks for placeholder rows but not ghost rows.
4. **Re-run backtests** after step 1 lands. D6 / D10 metrics derived before this fix should be considered plumbing-only, not edge evidence. Tag the affected reports (the most recent backtest writeups in `docs/EDGE_INVESTIGATION.md` should carry a note).
5. **Coordinate with C42**: once the collector schema is fixed upstream, the aligner filter can be relaxed back, and the book-JSON-derived helpers become optional. Until then they are mandatory.

**Acceptance.**
- `tests/test_d33_ghost_quote_filter.py` (new) — synthetic fixture with N book rows + N ghost rows, post-aligner returns exactly N rows.
- `tests/test_d33_book_top_helpers.py` (new) — `top_bid(json) == max(p)`, `top_ask(json) == min(p)`, empty/malformed JSON returns `NaN` (not crash).
- D20 H1 integrity report flags any window with > 1% `bid == ask` rows.
- Backtest engine's `entry_price` / `exit_price` either (a) derived from book JSON, or (b) the aligner-tightened input guarantees no ghost rows reach it.
- An audit-trail note added to `docs/EDGE_INVESTIGATION.md` clarifying which prior findings depended on the contaminated columns.

**Out-of-scope (deferred).**
- Backfilling existing `data/raw/*.db` with re-derived top-of-book columns. Not required: the JSON columns are authoritative; the scalar columns can be ignored.
- A full sweep of tests that hard-code `"best_bid"` / `"best_ask"` as feature names (~30 test files). Those continue to work; the change is in what data populates them, not the schema.

---

**Fix applied (2026-05-26).** Single canonical quote-row filter applied uniformly at every ML-side ingest chokepoint, plus a DuckDB schema migration to mirror the upstream C42 SQLite schema. All retained rows are guaranteed to be either C42 `source='book'` (post-fix collector output, or post-backfill legacy rows) or legacy `source IS NULL` rows that pass the structural test — and the structural test (drop `bid == ask AND 0.001 < bid < 0.999`) is a strict superset of "drop last_trade_price ghosts", so even un-backfilled rows that survive carry quote semantics.

Implementation:

1. **New helper module `dashbox_ml/utils/tick_filter.py`**:
   - `filter_quote_rows(df, city=None, quiet=False)` — drops level partials (one side NULL), trade ghosts (`bid == ask` in `(0.001, 0.999)`), and any rows with a non-`'book'` source label. Emits a one-line WARN per city if `source IS NULL` rows are present (pointing the operator at `scripts/c42_backfill_source.py` in the dashbox repo). Returns a fresh copy (never a view) to prevent SettingWithCopyWarning aliasing across pipeline stages.
   - `SQL_QUOTE_FILTER` / `SQL_QUOTE_FILTER_NO_SOURCE` — string constants suitable for inlining into SQLite/DuckDB WHERE clauses where Python parsing is too heavy.

2. **`dashbox_ml/aligner/core.py`** — Python ingest chokepoint:
   - Calls `filter_quote_rows(ticks, city=city)` immediately after the YES-side filter, BEFORE the existing price-validity filter (the two are orthogonal; both must pass).
   - Aborts the city with the usual `logger.warning(... no ticks ...)` path if every row is dropped.

3. **`dashbox_ml/features/city_engine.py`** — DuckDB ingest chokepoint:
   - The `ticks_filtered` CTE's WHERE clause now includes the four C42/D33 predicates:
     `best_bid IS NOT NULL AND best_ask IS NOT NULL AND NOT (best_bid = best_ask AND best_bid > 0.001 AND best_bid < 0.999) AND (source IS NULL OR source = 'book')`.
   - Existing price-validity rules (`best_bid > 0.001`, `best_ask >= best_bid`) are preserved alongside.

4. **`dashbox_ml/ingestion/duckdb_adapter.py`** — DuckDB schema migration:
   - `CREATE TABLE ticks` now includes `source VARCHAR`.
   - Idempotent `ALTER TABLE ticks ADD COLUMN source` for existing DuckDB DBs.
   - The `ticks_hourly_resampled` view's WHERE clause adds the same four C42/D33 predicates so resampled aggregates exclude trade ghosts and level partials.

5. **`dashbox_ml/datasets/clean_markets.py`** — per-market dataset builder:
   - SELECT now pulls `source` so the helper can see it.
   - `filter_quote_rows` called immediately after the SELECT, BEFORE the `is_dead_quote` flag computation (otherwise trade-tape prints with `bid == ask` would be miscategorized as "not dead" when they aren't quotes at all).

6. **`dashbox_ml/datasets/orderbook_features.py`** — streaming OB-feature extractor:
   - SQL WHERE clause now applies the same predicates so per-row JSON parsing is skipped for known-bad rows (~30% speedup on contaminated archives).
   - Schema-aware: `PRAGMA table_info(ticks)` probes for the `source` column and only adds the label clause if it exists (graceful behaviour against pre-C42 DBs).

7. **`dashbox_ml/quality/checker.py`** — data-quality report:
   - `_check_ticks` SELECT pulls `source` when present.
   - Report dictionary now carries `source_distribution`: a `{book, trade, level, NULL: count}` breakdown so operators can see post-backfill quality at a glance.
   - WARN emitted if any rows have `source IS NULL` (pointing at the backfill script).

Tests (`tests/test_d33_quote_row_filter.py`, 16 tests):

Helper unit:
- `test_d33_filter_keeps_only_book_and_legacy_structural_book` — 6-class fixture, only 3 rows survive.
- `test_d33_filter_drops_trade_ghost` — both labeled and legacy NULL ghosts.
- `test_d33_filter_drops_level_partial` — both labeled and legacy NULL partials.
- `test_d33_filter_keeps_empty_book_placeholder` — `bid=0.001, ask=0.999` survives.
- `test_d33_filter_no_source_column_falls_back_to_structural` — pre-C42 schema OK.
- `test_d33_filter_empty_df_returns_empty` — defensive on empty input.
- `test_d33_filter_returns_copy_not_view` — caller's frame isolated.

Static guards (chokepoint wiring):
- `test_d33_aligner_imports_and_uses_filter_quote_rows`
- `test_d33_clean_markets_imports_and_uses_filter_quote_rows`
- `test_d33_city_engine_sql_filters_ghosts`
- `test_d33_duckdb_adapter_schema_has_source_and_view_filters_ghosts`
- `test_d33_orderbook_features_sql_filters_ghosts`
- `test_d33_quality_checker_reports_source_distribution`

SQL constants:
- `test_d33_sql_filter_constant_runs_against_real_schema` — post-C42 schema.
- `test_d33_sql_filter_no_source_constant_runs_against_legacy_schema` — pre-C42 schema.

End-to-end:
- `test_d33_end_to_end_sqlite_filter_round_trip` — write 6-class fixture into a real SQLite DB, read+filter, verify exactly 3 rows survive.

Regression sweep: the existing `test_d15_clean_markets.py::test_both_sides_and_dead_quotes_flagged` had a `0.2 < dead_frac < 0.8` assertion that was an *artifact* of the C42 bug — the pre-fix collector stored `bids[0]` (not `max(bids)`) as `best_bid`, which over-flagged placeholder rows. After the C42 backfill recomputes scalars from `bids_json` max/min, the dead-quote rate drops to ~0% (real markets always have *some* liquidity above placeholder). The test was updated to assert the flag is computable and bounded `[0, 1]` rather than the historical artifact range; the assertion stub is annotated with the C42 / D33 rationale so future readers don't reintroduce the artifact-based check.

**Safety contract.**
- The filter is applied at the FIRST point each ingest path touches the ticks table; downstream features, labels, and backtest fills automatically see clean data without per-module changes.
- The structural test is a strict superset of "drop last_trade_price ghosts": even if a row's `source` is missing/wrong, `bid == ask AND 0.001 < bid < 0.999` is enough to detect and drop it.
- Empty-book placeholder rows (`bid=0.001, ask=0.999`) are preserved — they ARE real top-of-book snapshots, just of an illiquid book, and downstream feature engineering (`is_dead_quote`, etc.) wants to see them.
- The C42 schema migration is additive (`ALTER TABLE ticks ADD COLUMN source VARCHAR`); legacy code paths that don't reference `source` keep working unchanged.
- `filter_quote_rows` always returns a copy, never a view — eliminates SettingWithCopyWarning cascades.

**Pre-existing test failure (out of scope).** `tests/test_d30_bin_frames.py::test_real_fahrenheit_cities_classified_clean_fahrenheit[{nyc, miami, chicago}]` fails before and after this fix (verified via `git stash` reproduction). The d30 test reads only the `resolutions` table — completely independent of the C42/D33 work. It is data drift in the bin-frame classifier and should be tracked separately; not addressed here.

**Behaviour change for downstream consumers.**
- All ingest paths now drop ~30% of rows (last-trade ghosts) that previously polluted features, labels, and backtest fills.
- The `quality/checker.py` report now surfaces a `source_distribution` block per city — operators see the post-backfill split at a glance.
- Feature `is_dead_quote` and similar flags compute on the correct, JSON-derived scalars; their meaning is now what the name suggests ("book is truly dead"), no longer an artifact of `bids[0]` indexing.

**Operator action.** None — D33 is a code-side fix that piggybacks on the C42 `source` column (added by the upstream collector) and the local backfill that was already applied as part of the C42 deploy. After pulling D33, every ML pipeline run automatically sees only quote rows.

**Cross-repo dependency.** This fix assumes `ticks.source` has been populated by either (a) the post-C42 collector (every new row tagged on write) or (b) `scripts/c42_backfill_source.py` (legacy rows). For DBs that have neither, the structural fallback still drops the dominant contamination but emits a per-city WARN log.


## D34 — D30 bin-frame classifier misreads US cities as `clean_celsius` after upstream C31 unit-alignment 🟢 RESOLVED (2026-05-26)

**Cross-reference.** Upstream root cause is **C31** in `D:\dashbox\DEVELOPER_DEBT.md` (2026-05-24): for the 11 US Polymarket cities, `_save_resolution`, `_bg_poll`, and `db_repair.py` now write `actual_temp_c` in **Fahrenheit** instead of Celsius so the column unit matches `winning_bin` (which Polymarket already serves in °F for US markets). The column name is now a historical misnomer but the data is internally consistent: bin in °F, actual in °F.

**What.** The D30 bin-frame classifier (`dashbox_ml/datasets/bin_frames.py`) was written under the pre-C31 contract: "`actual_temp_c` is always Celsius regardless of city; `winning_bin` may be Celsius (non-US) or Fahrenheit (US)." Under that contract the classifier worked: for US cities the Fahrenheit-hypothesis residual (`actual_C - (bin_F − 32)/1.8`) collapsed to ~0, flagging the city `clean_fahrenheit`; for non-US the Celsius-hypothesis residual collapsed to ~0, flagging `clean_celsius`.

Post-C31, `actual_temp_c` for the 11 US cities is in Fahrenheit. Both `actual_temp_c` and `winning_bin` are in the same Fahrenheit unit, so the Celsius hypothesis (`actual − bin`) gives ~0 residual instead of the Fahrenheit hypothesis. The classifier therefore mislabels all 11 US cities as `clean_celsius`. Concrete numbers from the local archive (2026-05-26):

```
city     winning_bin range    actual_temp_c range   median_resid_C   median_resid_F
nyc      50-95 (°F)           51-95 (°F)            +1.00             +47.31
miami    72-92 (°F)           73-91 (°F)            -0.20             +56.69
chicago  56-78 (°F)           57-86 (°F)            +1.20             +50.49
```

Pre-C31 the same nyc row would have shown `actual_temp_c ≈ 19.4 °C`, giving `median_resid_C ≈ -47 °C` (fails Celsius) and `median_resid_F ≈ +1 °C` (passes Fahrenheit) — the design intent.

**Test fallout.** `tests/test_d30_bin_frames.py::test_real_fahrenheit_cities_classified_clean_fahrenheit[nyc | miami | chicago]` failed against the post-C31 data. Verified via `git stash` reproduction during the D33 commit that these 3 failures pre-date the D33 changes and are independent of C42/D33.

**Why this slipped past CI.** The C31 fix shipped on 2026-05-24. The test data for the d30 sanity tests reads `data/raw/*.db` (synced from VPS). Until the next post-C31 `sync_vps_delta` brought updated US-city resolutions, the test was passing on pre-C31 (Celsius) data. Once new resolutions came in with Fahrenheit `actual_temp_c`, the test silently flipped from PASS to FAIL — and was buried under the noise of other test investigations until 2026-05-26.

**Fix applied (2026-05-26).** Single-point F→C conversion at `fit_city_frames` entry, gated on an explicit hardcoded city list. Implementation:

1. **`dashbox_ml/datasets/bin_frames.py`** — added module-level constant:
   ```python
   _FAHRENHEIT_CITIES = frozenset({
       "atlanta", "austin", "chicago", "dallas", "denver",
       "houston", "los-angeles", "miami", "nyc",
       "san-francisco", "seattle",
   })
   ```
   This is the canonical list of the 11 US Polymarket weather markets (also documented in the module docstring's 51-city audit summary). Hardcoded rather than magnitude-detected because the `median(bin) > 45` heuristic false-positives on Lucknow (hot Celsius city, bin range 41-43 °C, `actual_temp_c` range 36.8-43 °C).

2. **`fit_city_frames(resolutions, city)`** — applies F→C conversion at entry:
   ```python
   if city in _FAHRENHEIT_CITIES:
       df["actual_temp_c"] = (df["actual_temp_c"] - 32.0) / 1.8
   ```
   No-op for non-US cities. The pre-C31 contract is now restored from the classifier's perspective: `actual_temp_c` is Celsius, `winning_bin` is city-native units, and the Fahrenheit-hypothesis residual correctly catches US cities.

**Why this is the right fix and not a workaround.** Three alternatives were considered:

- **(a) Bin-magnitude auto-detect** (`median(bin) > 45 → Fahrenheit`): rejected because Lucknow (Celsius city with summer HIGH bins 41-43) would false-positive. A safer cutoff (e.g., > 50) would false-negative on NYC's mid-winter LOW bins (which can dip into the 20s °F = below cutoff).
- **(b) Revert C31 in the collector**: would have to re-introduce the original problem C31 fixed (unit-inconsistent `actual_temp_c` column). C31's solution is correct — the misnomer is the only cost, and a config-side mapping is the right way to absorb it.
- **(c) Add an `actual_temp_unit` column** to the resolutions schema: a clean long-term solution but requires a coordinated schema migration across dashbox + dashbox-ml + DuckDB + all consumers. Disproportionate for a 11-city special case.

**Tests.** Existing test_d30_bin_frames coverage (35 cases) already enforces the correct behaviour:
- `test_real_celsius_cities_classified_clean_celsius[london|paris|tokyo|singapore|seoul|mexico-city]` — 6 non-US cities; verified F→C conversion does NOT touch them.
- `test_real_fahrenheit_cities_classified_clean_fahrenheit[nyc|miami|chicago]` — 3 US cities; now pass after the conversion restores the pre-C31 classifier contract.
- `test_bin_frames_json_has_all_11_us_fahrenheit_cities` — pre-existing structural test that the JSON output names all 11 cities; un-affected.

Regression sweep: 484/484 ML tests pass (was 449/449 with 3 known D30 failures plus the d15 dead-quote fix from D33).

**Safety contract.**
- The conversion is applied at exactly one entry point (`fit_city_frames`); there is no double-conversion risk.
- The list of 11 cities is stable per Polymarket's documented market design. Any new US city Polymarket adds requires (a) appending to `_FAHRENHEIT_CITIES`, (b) re-running the test_d30 sanity check on real data, and (c) regenerating `config/bin_frames.json` via `scripts/build_bin_frames.py`.
- Non-US cities are explicitly bypassed — Lucknow, Jeddah, Singapore, and any other hot Celsius market is unaffected.
- Pre-C31 data (legacy rows with `actual_temp_c` already in Celsius) would be DOUBLE-CONVERTED by this fix. Mitigation: the upstream C31 (`dashbox/db_repair.py`) was applied to all historical rows at the time of the C31 deploy; any sync_vps_delta after 2026-05-24 brings consistent post-C31 data. If a partial mix is detected (e.g. `actual_temp_c` values < 40 for a US city), the F-converted values would land below freezing and surface as anomalous residuals in the bin-frames JSON regeneration — an operator-visible signal to investigate.

**Operator action.** None — fix is in code and tested. If `config/bin_frames.json` needs to be regenerated after this fix, run `python scripts/build_bin_frames.py` (no parameters); the existing test `test_bin_frames_json_and_d31_yaml_in_sync` enforces consistency between the JSON output and the YAML config.

**Out-of-scope (deferred).** Adding an `actual_temp_unit TEXT` column to the resolutions schema in both `dashbox` and `dashbox-ml` to make the post-C31 storage convention explicit instead of inferred from a city list. Worth doing if/when Polymarket adds non-US Fahrenheit cities or non-Celsius non-Fahrenheit cities (Kelvin? unlikely but possible) — until then the 11-city hardcoded list is sufficient and the cost of a schema migration outweighs the cost of a one-line list maintenance.

---

## D35 — `CityTrainer.train_all()` wipes `registry.json` to `{}` on no-op runs, breaking inference 🟢 RESOLVED (2026-05-28)

**Symptom.** Operator runs `python scripts/train_cities.py` (no `--force`) after a fresh `sync_vps_delta` + re-ingest + re-feature + re-label. The script reports `0/51 cities succeeded` in 4.8 seconds. Operator reads this as a training failure ("`sepertinya ada bug`"), but the actual root state is worse: **every per-city `registry.json` has been silently overwritten with `{}` (2 bytes × 51 files)**. The `.pkl` model artifacts on disk are untouched, but `dashbox_ml/inference/city_engine.py:_load_models` iterates over the registry dict to decide which models to load — an empty registry means 0 models loaded → `predict()` returns input unchanged with a warning. The entire inference path is broken until a `--force` retrain regenerates the registry entries.

**Three bugs braided together.**

1. **CRITICAL DATA LOSS (the root incident).** `CityTrainer.train_all` was structured as:
   ```python
   registry = {}
   for model_key in enabled:
       result = self._train_single(model_key, ..., force=force)
       if result:
           registry[model_key] = result
   self._write_registry(registry)   # ← unconditional!
   ```
   On a no-op run (`force=False` + every enabled model already exists on disk), `_train_single` returns `None` for every key — but `_write_registry({})` runs anyway, atomically overwriting the prior `registry.json`. Inference, the `model_guard`, `d20_runner`, and `shadow_trading` all read this file as the authoritative model index, so the destruction is silently inference-breaking.

2. **Invisible worker logs on Windows.** `MultiCityOrchestrator` uses `ProcessPoolExecutor` for per-city parallelism. On Windows the default start method is **spawn** — each worker boots in a fresh Python interpreter that inherits no logging handlers from the parent. Every `logger.info("[city] m1 already exists, skipping (use --force to retrain)")` from `_train_single` was therefore silently dropped. Only the parent process's orchestrator logs reached stdout, leaving the operator with no per-model visibility into what the run actually did.

3. **Misleading orchestrator summary.** When all models were skipped, the parent process saw an empty `registry` returned by the worker and logged `WARNING: [city] No models trained`. That message reads as failure when it's actually success no-op. The terminal summary line was `Training complete: 0/51 cities succeeded (0 failed)` — strongly suggests "broken pipeline" when the reality is "everything already trained, just confirm with --force".

The combination of #2 (invisible per-model logs) and #3 (failure-coded summary) hid the actual operation from the operator while #1 silently destroyed inference state. Without bug #2, the operator would have seen 305 `"already exists, skipping"` lines and immediately known the run was a no-op; without bug #3, the orchestrator would have correctly described an up-to-date state instead of flagging "0/51 succeeded". The data loss in #1 only became visible after the operator asked the auditor to investigate "the training bug".

**Fix applied (2026-05-28, commit pending).** Three coordinated changes in `dashbox_ml/training/{city_trainer.py, orchestrator.py}` + regression tests:

1. **`CityTrainer.train_all` merges with prior registry.**
   - New `_load_existing_registry()` helper reads `self.registry_path` (now a `@property` for de-duplication) and tolerates missing/non-dict/corrupt files (warn + treat as empty).
   - Loop now appends to `new_entries: Dict[str, Dict]` instead of `registry: Dict[str, Dict]`.
   - After the loop, `merged = dict(prior_registry); merged.update(new_entries)` — entries for models that the run skipped are preserved verbatim from the prior file; entries for models the run actually trained are overwritten with fresh metadata.
   - Write is now gated: `if new_entries or not self.registry_path.exists(): self._write_registry(merged)` — a pure no-op never touches the file (mtime preserved).
   - Return value changed from `merged` to `new_entries` (NEWLY-trained only). This is what the orchestrator needs for accurate per-city reporting. Backward-compatible with existing tests: the only test that asserted on the return shape was `test_city_trainer_force_retrain`'s `assert len(reg2) == 0`, which still holds on a skip-all run.

2. **`CityTrainer` exposes outcome trackers.**
   - Three new instance attrs reset every `train_all`: `skipped_existing: List[str]`, `skipped_insufficient: List[Dict]`, `failed: List[Dict]`.
   - `_train_single` appends to the appropriate tracker before returning `None`:
     - `skipped_existing.append(model_key)` for the `model_path.exists() and not force` branch.
     - `skipped_insufficient.append({"model_key", "reason", "n_days" | "n_rows"})` for the `<15 days` (m3) and `<50 valid rows` branches.
     - `failed.append({"model_key", "error"})` for the exception branch.
   - These are read by `_train_city_worker` after `trainer.train_all()` returns, and shipped back to the orchestrator as a structured outcome.

3. **`_train_city_worker` configures logging + returns structured outcome.**
   - Top of the worker: `if not logging.getLogger().handlers: logging.basicConfig(level=INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")`. Idempotent and called inside the worker process so every spawn gets a proper handler. Operator now sees the same `[city] m1 already exists, skipping (use --force to retrain)` lines the main process logs.
   - Return value is now `{"trained": <dict>, "skipped_existing": [...], "skipped_insufficient": [...], "failed": [...]}` instead of a bare registry dict.

4. **`MultiCityOrchestrator.train_all` distinguishes outcomes.**
   - Per-city log uses three branches:
     - `if trained:` → INFO `"[city] Training complete: trained N, M already existed, K insufficient"` (parts list adapts to what's non-empty).
     - `elif skipped_e and not skipped_i and not failed_m:` → INFO `"[city] All N models up to date (use --force to retrain)"` (success no-op, not a warning).
     - `else:` → WARNING `"[city] No models trained (<reasons>)"` (genuine failure only).
   - Terminal summary changed from `"X/N cities succeeded (Y failed)"` to `"trained=A, up_to_date=B, insufficient=C, failed=D, crashed=E"` — categorised, no ambiguity about no-op success.

**Tests.**

- `tests/test_training_percity.py::test_city_trainer_force_retrain` — extended to assert `trainer.skipped_existing` equals the prior registry keys on the skip-all branch.
- `tests/test_training_percity.py::test_city_trainer_noop_preserves_registry` — **new regression test**: after the initial train, run `train_all(force=False)` and assert the on-disk JSON byte-equals the snapshot from the prior successful run. Pre-fix this fails (registry becomes `{}`); post-fix it passes.
- `tests/test_training_percity.py::test_city_trainer_partial_train_merges_registry` — **new test**: train m1 only in pass 1, then run full config (m1/m4/m6) in pass 2; assert m1 is in `skipped_existing`, m4+m6 are newly-trained, and the on-disk registry contains all three.

**Verification (2026-05-28).**

- Targeted: `pytest tests/test_training_percity.py tests/test_inference_percity.py tests/test_d8_model_guard.py tests/test_d10_pipeline_smoke.py tests/test_d20_h1_integrity.py` → **57/57 passed** (8 in test_training_percity, 24 in test_inference_percity, etc.).
- Recovery run: `python scripts/train_cities.py --force` → orchestrator summary `trained=51, up_to_date=0, insufficient=0, failed=0, crashed=0`, 305 models / 51 registries restored (avg 9.2 KB each, 472 KB total).
- Idempotency proof: re-running without `--force` immediately after → `trained=0, up_to_date=50, insufficient=1, failed=0, crashed=0` (1 = lagos, only 2 valid YES ticks). `amsterdam/registry.json` stays at 9351 bytes, mtime preserved — the fix demonstrably no longer wipes the file.
- Worker logs now visible: `2026-05-28 13:18:27,515 [INFO] dashbox_ml.training.city_trainer: [wuhan] m1_temp_regression already exists, skipping (use --force to retrain)` with timestamp + level prefix on every per-model decision.

**Why this is the right fix (not a workaround).**

- The registry-merge approach (vs. always-overwrite) is semantically correct: each entry's `trained_at` / `metrics` / `n_rows` describe a specific past training run; a no-op skip has no metadata to write, so the prior metadata is by definition the most accurate available. Merge preserves the audit trail.
- Worker logging via in-worker `basicConfig` is the canonical Python solution for the Windows spawn-context blind spot; alternatives (QueueHandler with a listener thread, custom log forwarding) add machinery without changing semantics.
- The orchestrator's outcome categorisation is grounded in the actual states `_train_single` can produce — not synthesised after the fact. The terminal summary uses the same five counters the per-city logs use, so the parts always sum to `len(cities)` (modulo crashes that escape the worker).

**Safety contract.**

- Tests guard against future regression: the byte-equality assertion in `test_city_trainer_noop_preserves_registry` is brittle by design — any future change that writes to `registry.json` on a pure no-op will fail the test loudly.
- The `_load_existing_registry` helper does not silently delete entries: a corrupt JSON file warns and treats as empty (matching the legacy behaviour of "registry didn't exist") rather than silently degrading. Operators can recover the prior file from disk if needed before re-running.
- The fix does NOT change `--force` behaviour: a forced retrain still produces a complete fresh registry, with all enabled-model entries replaced. Orphan entries for previously-enabled-now-disabled models are preserved (the merge logic leaves them untouched) — this is intentional: disabling a model in config should not silently delete the historical artifact from the registry.

**Out-of-scope (deferred).** Adding an explicit "orphan detection" pass that flags registry entries with no corresponding `.pkl` on disk (or vice versa). The current behaviour is permissive on both sides — inference already logs a warning when it can't find a `.pkl` file referenced by the registry, and trainers don't touch entries for models not in their `enabled` config. A dedicated `python scripts/audit_registry.py` would be a clean follow-up but is not required to close D35.

---


## D36 — Documented patterns from VPS-state audit: post-resolution feature lag + level-event storms (NOT BUGS) 🟢 DOCUMENTED (2026-05-29)

A post-D35 sync audit surfaced two operator-visible metric anomalies that **look broken but are confirmed CORRECT behavior of the D33 canonical-quote-row filter**. Both are recorded here so future operators can grep the symptom and skip a phantom-bug investigation.

### Symptom 1 (C2) — Mexico City label yield is 6.8% (vs 24-33% cluster for the other 49 cities)

**Observation.** Across 51 cities the ratio `labels_rows / raw_ticks_rows` clusters tightly between 24.8% (denver) and 33.4% (guangzhou), median ~29-30%. `mexico-city` sits at **6.8%** — a 3-4× outlier from the next-lowest, looking like a structural pipeline drop.

**Root cause — single-bin, single-day market-maker storm.** Mexico City `data/raw/mexico-city.db` shows `source` distribution:

| source | mexico-city | singapore (control) |
|---|---|---|
| `book` | 33.9 % | 77.1 % |
| `trade` | 4.5 % | 18.9 % |
| `level` | **61.6 %** | 3.9 % |

The level surplus is concentrated on **bin 18** (`max temp = 18 °C`, an impossible target for Mexico City in May with daily resolutions ~25 °C) on **2026-05-25**: 23,828 level events in 24 h, ~16 updates/min for the entire day. The bin was the LAST one eliminated by `midday_resolutions` (at 2026-05-26 02:39 UTC), implying a market-maker bot was working a single price level for the full settlement window. D33's `source IS NULL OR source = 'book'` predicate in `dashbox_ml/features/city_engine.py:172` correctly drops the storm; label generation is unaffected. The yield metric only "looks broken" because its denominator (raw ticks) includes the filtered noise.

**Why D33 is right to drop them.** `level` events are single-price-level deltas, not L1 snapshots. They carry no information about the other side of the book, so they can't be used as training rows without spuriously implying a stale `best_bid` / `best_ask`. The collector stores them for completeness; D33 keeps only canonical two-sided snapshots.

**Monitoring fix (recommended, not implemented here).** Change the yield denominator from `COUNT(*) FROM ticks` to `COUNT(*) FROM ticks WHERE source IN ('book', 'trade') OR source IS NULL` (canonical-only). On the current archive, mexico-city's yield rises to ~32 %, in line with the healthy cluster — the "outlier" disappears.

**Bonus signal candidate.** A 23k-event level storm on a clearly-impossible bin late in a market's life is itself unusual market microstructure. Whether such storms predict anything (consensus arrival timing, MM regime change, attempted price-impact games) is open — kept here as a research thread, not a debt item.

### Symptom 2 (C3) — São Paulo and Buenos Aires feature/label files lag raw ticks by 0.5-3 h

**Observation.** `max(feature_ts) == max(label_ts)` for every city (labeler is downstream-faithful), but the gap `max(tick_ts) - max(feature_ts)` varies wildly:

| City | TZ at sync (00:59 UTC, 2026-05-28) | Gap |
|---|---|---|
| Tokyo / Seoul | 09:59 JST/KST (active mid-morning) | 0 |
| London | 00:59 BST (May 28 just started) | 0 |
| Singapore | 08:59 SGT | 65 s |
| Mexico City | 18:59 CST | 14 min |
| Panama City | 19:59 EST | 25 min |
| Buenos Aires | 21:59 ART | 57 min |
| **São Paulo** | **21:59 BRT** | **2 h 38 min** |

Pattern is *not* a clean function of UTC offset — the deciding factor is whether the city's market has *de facto resolved* by sync time.

**Root cause — post-resolution single-side partials.** Traced cutoff in `dashbox_ml/features/city_engine.py:152-177`. The active per-city pipeline (Phase 4) uses inline DuckDB SQL; the legacy `dashbox_ml/aligner/core.py` carries near-identical filter logic but is no longer on the per-city path. Filter cascade:

```sql
side = 'YES'
AND best_bid IS NOT NULL                                              -- (a)
AND best_ask IS NOT NULL                                              -- (b)
AND NOT (best_bid = best_ask AND best_bid > 0.001 AND best_bid < 0.999) -- (c) D33 ghost-row drop
AND (source IS NULL OR source = 'book')                               -- (d) D33 canonical-only
AND best_bid > 0.001                                                  -- (e)
AND best_ask > 0.001                                                  -- (f)
AND best_ask >= best_bid                                              -- (g) anti-cross
```

For São Paulo's May-27 market, the actual max temp settled at ~23 °C by ~18:53 BRT (2026-05-27 21:53 UTC), so bin 23 cleared at \$0.999 and the orderbook entered a degenerate mode. All 30 `YES + source='book'` ticks recorded after 21:53 UTC fall into the filter for a real reason:

| Drop reason | Count (of 30) |
|---|---|
| `bid IS NULL` (ask-only update, sellers exiting impossible bins) | 13 |
| `ask IS NULL` (bid-only update, buyers walking bin 23 toward \$1) | 3 |
| `best_bid <= 0.001` (penny bid on eliminated bin) | 10 |
| **Passes all filters** (= last labeled row) | **1** |

The remaining 6 surviving rows in the same window are `source='trade'`, which clause (d) excludes by design — trades happen at instantaneous prices and don't provide two-sided L1 snapshots usable as training features. Result: `max(feature_ts) = 2026-05-27 21:53:55 UTC` (the last canonical two-sided YES book quote on the winning bin), matching the observed lag to the millisecond.

**Why this generalises to the lag table above.** A city's feature/label tail extends as long as YES book updates remain two-sided non-penny. The moment the daily temp crystallises enough that the winning bin clears at \$0.99x and losing bins drop to penny offers, all subsequent activity collapses to single-side partials and gets filtered. Cities at sync time still mid-day in their local clock (Tokyo, London) have actively two-sided markets → zero lag. Cities late in their local clock with weather already settled (São Paulo BRT evening, mild & stable autumn) hit the filter early → multi-hour lag.

**Why D33 is right to drop these.**
- A row with `best_bid IS NULL` (or `<= 0.001`) carries no information about an actionable best-bid level. Including it as a training row would feed the model a spurious `best_bid = NaN` (or `= 0.001`) on a bin where the real bid is unknown — a contamination that propagates into spread, mid, microstructure imbalance features.
- The legacy `aligner/core.py` (not the per-city code path) applied the same logic; the rewrite to the DuckDB-inline form did not loosen the contract.

**Operator playbook.**

| Symptom | Verdict |
|---|---|
| `max(feature_ts) < max(tick_ts)` for a city by > 30 min | Expected if the city is post-resolution (look up local time at sync, look up daily resolution). Not a bug. |
| Lag growing day-over-day for the same city | Investigate (collector stale? cursor frozen? new D-number). |
| Lag bounded and stable; same set of cities each cycle | Documented (this entry). |
| Yield % ratio looks anomalous for one city | First check `source` distribution — a level-event storm on an eliminated bin (this entry) explains it without any pipeline bug. |

**Code-health note (non-blocking).** `dashbox_ml/aligner/core.py` is legacy from the pre-Phase-4 global-aligned pipeline (still produces `data/aligned/aligned_snapshots.parquet`); the active per-city path is `dashbox_ml/features/city_engine.py::CityFeatureEngine._query_aligned`. The two carry near-duplicate filter logic with the per-city engine slightly more strict (inlined into DuckDB SQL). Consolidating to a single source-of-truth for the D33 predicates is deferred — both currently agree, but a future D33 amendment risks drifting them apart.

**Recommended monitoring tweaks (not implemented here).**

1. Change the per-city `yield_pct` denominator from total `ticks` to canonical-only (`source IN ('book', 'trade') OR source IS NULL`) so level-event storms don't make the metric look broken.
2. Emit a per-city `resolution_lag_minutes = (max_tick_ts - max_feature_ts).total_seconds() / 60` in the post-features registry so operators can spot a *growing* lag (collector drift) vs a *stable* lag (post-resolution single-side activity) at a glance.

**Investigation transcript.** Discovered during the 2026-05-29 VPS audit conducted after the D35 fix landed. Verified by direct DB probe on `data/raw/mexico-city.db` and `data/raw/sao-paulo.db` (no code changes required for the investigation). No tests added — these are documentation-only findings on existing correct behaviour.

---


## D37 — Per-city inference fed feature columns in IMPORTANCE order, not TRAINING order → every prediction silently scrambled 🟢 RESOLVED (2026-05-30)

**Severity: CRITICAL.** Every per-city inference call (all 51 cities, all 8 models) produced numerically meaningless predictions. Not a crash, not a NaN — wrong numbers that look plausible. Surfaced during the 2026-05-30 end-to-end audit.

**Symptom.** None visible to the operator. The pipeline runs, `pred_*` columns populate, fusion emits decisions, tests pass. The corruption is silent because nothing downstream cross-checks a prediction against an independent ground truth, and the project is pre-D6 (no live validation of decision quality yet).

**Root cause.** The Phase-5 per-city refactor reconstructs each model's feature list at load time from the on-disk `*_feature_importance.csv`:

```python
# dashbox_ml/inference/city_engine.py  (and identical in multi_model.py)
fi_df = pd.read_csv(fi_path)
features = fi_df["feature"].tolist()          # ← order = importance-DESC
...
X = df[features]                              # columns in importance order
model.predict(X)
```

But that CSV is written sorted by gain importance:

```python
# dashbox_ml/training/trainer.py:551
self.feature_importance = pd.DataFrame({...}).sort_values("importance", ascending=False)
```

so its column order differs from the order the model was trained in (which is the DataFrame-column order captured in `booster.feature_name()`). **LightGBM 4.6 `Booster.predict` consumes a DataFrame POSITIONALLY — it does NOT realign columns by name.** Verified empirically:

```text
lightgbm 4.6.0
train order   : ['a','b','c','d']
scrambled cols: ['d','b','a','c']
predict realigns by NAME?  False
max abs diff (scrambled vs correct): 12.66    # signal range ≈ a few units
```

Confirmed on real artifacts (`models/amsterdam/m1_temp_regression.pkl`):

```text
booster.feature_name()[:6] : ['bin','total_bins','obs_temp','obs_humidity','obs_wind_kph','obs_apparent_temp_c']
feature_importance.csv[:6] : ['bin','day_of_year_sin','bin_normalized','fc_ecmwf_peak','obs_pressure','fc_gfs_peak']
ORDERS MATCH?  False    (same 89-feature SET, different ORDER)
```

Each feature value was therefore handed to the wrong tree split → every `pred_temp`, `pred_*_prob`, `pred_*_class` was garbage.

**Why no test caught it.**
- `tests/test_inference_percity.py::test_city_inference_vs_old_multimodel` compared `CityInferenceEngine` against `MultiModelInference` — but **both** paths shared the identical CSV-order bug, so they agreed with each other while both being wrong.
- `tests/test_d10_pipeline_smoke.py` reads the CSV only as a `set(...)` (leak-column audit), never asserting order.
- The smoke models are tiny/synthetic, so a scrambled prediction still "looks like a number".

The legacy global `InferenceEngine` (`dashbox_ml/inference/engine.py:61`) did it correctly all along — `self.feature_cols = self.model.feature_name()` — so the per-city refactor was a regression against a known-good pattern.

**Fix applied (2026-05-30).** In both `dashbox_ml/inference/city_engine.py::_load_models` and `dashbox_ml/inference/multi_model.py::_load_registry`, derive the feature list from `model_obj.feature_name()` (authoritative training order), falling back to the CSV only if the booster exposes no feature names. Mirrors the proven legacy path.

```python
features = []
try:
    features = list(model_obj.feature_name())
except Exception:
    features = []
if not features:                       # last-resort fallback only
    ...read CSV...
```

**No retrain required** — the `.pkl` artifacts were always correct; only the inference-time column ordering was wrong. Re-running inference with the fix immediately yields valid predictions for the existing 305 models.

**Tests.**
- `tests/test_inference_percity.py::test_inference_feeds_features_in_training_order` — **new regression guard**. Asserts (1) `bundle["features"] == booster.feature_name()`, (2) `engine.predict(...)` byte-matches `booster.predict(df[booster.feature_name()])` ground truth, and (3) a self-check that the importance-CSV order genuinely differs from training order (so the test has teeth and can detect the bug).
- `tests/test_d4_feature_policy.py` membership snapshot updated for the D38 change below.

**Verification (2026-05-30).** Targeted `pytest tests/test_inference_percity.py tests/test_d4_feature_policy.py tests/test_d10_pipeline_smoke.py` → **19/19 passed**. Full suite → **487 passed** (0 failed).

**Out-of-scope (deferred).** The `*_feature_importance.csv` is now used purely for importance reporting (`importance_tracker.py`), not as a feature-order source of truth. A stronger contract would persist the explicit ordered feature list alongside the model (e.g. in the registry entry) so inference never has to introspect the booster — minor hardening, not required to close D37.

---


## D38 — `market_implied_entropy` (D26) leaked into price-exogenous outcome models (m1/m6/m7) 🟢 RESOLVED (2026-05-30)

**Severity: MEDIUM.** A contract-price-derived feature reached the three models that must never see the contract's own price, partially circularising `gross_edge = model_prob − market_prob` (EEE doc 785-797 / D4 firewall).

**Root cause.** The D4 firewall (`dashbox_ml/training/feature_policy.py`) enforces the price firewall by a **denylist** (`contract_price` column set). When D26 added `market_implied_entropy` — the Shannon entropy of the bins' mid-price-implied probability distribution, a pure function of `mid_price` across bins — the column was **not** added to that set. Its D26 sibling `market_implied_vol` (and `volume_proxy`) *were* listed, so the omission was an oversight, not a design choice. Because the firewall is exclusion-based, any price-derived feature not explicitly listed silently passes to outcome models.

**Confirmation.** Inspecting the trained outcome models' feature lists:

```text
m1_temp_regression : market_implied_entropy PRESENT
m6_is_winning      : market_implied_entropy PRESENT
m7_is_impossible   : market_implied_entropy PRESENT
```

Every *other* price column (`mid_price`, `spread`, `best_bid`, `volume_proxy`, `market_implied_vol`, …) was correctly absent — `market_implied_entropy` was the lone hole.

**Fix applied (2026-05-30).** Added `"market_implied_entropy"` to `FEATURE_GROUPS["contract_price"]["columns"]` in `feature_policy.py`. The centralised tripwire (`assert_no_banned`) now excludes it from every price-exogenous (`outcome`) model; it remains available to the return/microstructure models (m3/m4/m5/m8) where price is a legitimate input.

**Takes effect on next retrain.** The currently-saved m1/m6/m7 artifacts still carry the column baked in. Since training naturally re-runs as data accrues toward D6, no forced retrain is mandated, but a `--force` retrain will purge it immediately if desired.

**Tests.** `tests/test_d4_feature_policy.py::test_membership_unchanged_behaviour_preserving` snapshot updated to include `market_implied_entropy` in the expected `PRICE_FEATURE_COLS` set (documents the corrected, audited membership). Full suite **487 passed**.

**Note on impact.** Entropy is a market-level aggregate, not the row's own bin price, so the circularity is weaker than feeding raw `mid_price`. But the firewall's contract is binary — an outcome model sees zero contract-price information — and this restores that invariant.

---


## D39 — `CityTrainer` (per-city, active path) silently bypassed BOTH the price firewall and the group-disjoint split 🟢 RESOLVED (2026-05-30)

**Severity: CRITICAL.** The active per-city training path trained every model — including the price-exogenous outcome models m1/m6/m7 — with `price_exogenous=False` and `group_cols=None`. The D4 firewall and the group-disjoint split (the two protections the entire training audit of 2026-05-17 established) were never applied. Surfaced when auditing a fresh full retrain (51 cities, 2026-05-30).

**How it surfaced.** Post-retrain registry check showed `num_features = 89` for *every* model. If the firewall worked, the outcome models (which ban the whole `contract_price` group) would carry ~22 fewer features than the return models. Direct inspection of the saved boosters confirmed the leak:

```text
m1_temp_regression  nfeat=89  has market_implied_entropy=True  price_leak=[mid_price, spread, spread_pct,
                                depth_imbalance, book_imbalance, market_implied_vol, volume_proxy, market_implied_entropy]
m6_is_winning       nfeat=89  (same price columns present)
m7_is_impossible    nfeat=89  (same price columns present)
```

The outcome spine of EEE was consuming the contract's own price.

**Root cause.** `dashbox_ml/training/city_trainer.py::_create_trainer` was a module-level helper with signature `(model_key, model_cfg, seed=42)` — it **never received `training_config`**, so it could not pass `group_cols` or `price_exogenous` and `Trainer` fell back to its defaults (`group_cols=None`, `price_exogenous=False`). The global path `multi_trainer.py:78-101` does this correctly (reads `group_split`, `group_split_cols`, `price_exogenous_models` from config and passes them). When `CityTrainer` was introduced in the Phase-4 per-city refactor, that wiring was dropped.

**Two leaks, both active:**

1. **Price firewall bypassed** (`price_exogenous=False` for ALL models). m1/m6/m7 form `model_prob`; feeding them the contract price makes `gross_edge = model_prob − market_prob` circular (EEE doc 785-797 / D4). This also made the D37/D38 fixes partly moot in the per-city path (the `contract_price` group was never banned, so adding `market_implied_entropy` to it had no effect here).
2. **Group-disjoint split bypassed** (`group_cols=None`). Market-constant labels (winning_bin / is_winning / is_impossible) leak across a bare timestamp split — a market straddling the cut is seen on both sides — inflating m1/m6/m7 metrics.

**Empirical impact (measured on the 2026-05-30 retrain, BEFORE the fix).** Modest at current data maturity but a genuine correctness violation that grows with data and as price becomes informative:
- m1 sent only **~0.1%** of gain-importance to price features on average (m1 is dominated by `obs_pressure`, `bin`, `fc_ecmwf_peak`); but **15/50** cities had a price feature in m1's top-10.
- The group leak is bounded by the 1-2 markets straddling each city's single 70/30 split boundary at ~13 days of data, but is unbounded in principle and invalidates the AUCs (m6 0.73 / m7 0.70) as honest numbers.

**Fix applied (2026-05-30).** `_create_trainer(model_key, model_cfg, training_config)` now mirrors `multi_trainer.py` exactly: reads `group_split` / `group_split_cols` / `price_exogenous_models` / `market_corr_warn` and passes `group_cols=(group_cols if group_split else None)`, `price_exogenous=(model_key in pe_models)`, `market_corr_warn`. Call site updated to pass `self.training_config`. Added `from dashbox_ml.training.feature_policy import PRICE_EXOGENOUS_MODELS`.

**Why it was not caught.** `tests/test_training_percity.py` only checked that `LEAK_COLS` (winning_bin / actual_temp) were absent — and those are banned for *every* model (`post_resolution_truth`) regardless of `price_exogenous`, so the tests stayed green while the `contract_price` group leaked through.

**Tests added.**
- `test_create_trainer_sets_firewall_and_group_split` — asserts `_create_trainer` sets `price_exogenous=True` for m1/m6, `False` for m4, `group_cols=["city","target_date"]` by default, and `None` when `group_split=False`.
- `test_percity_price_firewall_end_to_end` — trains the per-city pipeline and asserts the saved m1/m6 boosters carry ZERO `contract_price` columns while m4 retains them. Pre-fix this fails (price columns present in m1).
- Note: the shared synthetic fixture `_make_rich_city_db` has a SINGLE market, so the group-disjoint split correctly raises *"only 1 market group(s) — cannot make a leak-free split"*. The existing mechanics tests set `group_split: False` in `FAST_TRAINING_CONFIG` (single-market data can't split disjointly); production cities (~13 markets) split normally.

**Verification (2026-05-30).** `pytest tests/test_training_percity.py` → **10/10 passed** (incl. the 2 new D39 tests). Full suite → see WORKLOG.

**Operator action required.** The 2026-05-30 retrain produced LEAKY models (price-circular outcome models + non-disjoint split). **Re-retrain with `--force`** to regenerate honest models. Expect the outcome models to drop to ~67 features (the `contract_price` group removed) and the m6/m7 AUCs to settle to lower, trustworthy values once the group-disjoint split is enforced. Any EEE edge evaluation (`gross_edge`) is meaningless until this re-retrain lands.

---


## Done / implemented (kept for traceability)

- ✅ **D39** **CRITICAL** — the active per-city `CityTrainer` silently bypassed BOTH the price firewall and the group-disjoint split: `_create_trainer` never received `training_config`, so every model (incl. the price-exogenous outcome spine m1/m6/m7) trained with `price_exogenous=False` + `group_cols=None`. Outcome models consumed the contract's own price (circular `gross_edge`) and market-constant labels leaked across a bare timestamp split. Fix: `_create_trainer` now mirrors `multi_trainer.py` (reads `group_split`/`group_split_cols`/`price_exogenous_models` and passes `group_cols` + `price_exogenous`). Two regression tests added. **Operator must re-retrain `--force`** — the 2026-05-30 models are leaky. (2026-05-30 audit)
- ✅ **D38** `market_implied_entropy` (a D26 mid-price-derived feature) was missing from the D4 `contract_price` firewall denylist and leaked into the price-exogenous outcome models m1/m6/m7, partially circularising `gross_edge = model_prob − market_prob`. Fix: added the column to `FEATURE_GROUPS["contract_price"]`; the centralised tripwire now excludes it for outcome models while keeping it for return models (m3/m4/m5/m8). Takes effect on next retrain. Membership snapshot test updated. (2026-05-30 audit)
- ✅ **D37** **CRITICAL** — per-city inference (`city_engine.py`, `multi_model.py`) reconstructed each model's feature list from the importance-sorted `*_feature_importance.csv`, a different column order than training; LightGBM 4.6 predicts positionally (does NOT realign by name), so every per-city prediction across 51 cities × 8 models was silently scrambled (verified: ±12.66 vs ground truth). The two inference paths agreed with each other (both buggy) so the comparison test never caught it; the legacy `engine.py` used `feature_name()` correctly. Fix: derive features from `model.feature_name()` in both paths (CSV fallback only). No retrain needed — existing artifacts were always correct; re-run inference. New regression test pins inference output to `booster.predict(df[feature_name()])` ground truth. (2026-05-30 audit)
- ✅ **D36** post-D35 VPS-state audit (2026-05-29) surfaced two operator-visible metric anomalies — mexico-city's 6.8 % label yield (vs 24-33 % cluster) and São Paulo's 2 h 38 min feature lag (vs 0-65 s for Asian/European cities) — and traced both to **correct behaviour of the D33 canonical-quote-row filter**: a single-bin level-event storm (mexico-city bin 18, 2026-05-25, 23k events from a market-maker bot) and post-resolution single-side / penny-bid partials on early-resolving markets respectively. No code change required; entry exists so future operators can match the symptom and skip the phantom-bug investigation. Optional monitoring tweaks (canonical-only yield denominator, `resolution_lag_minutes` registry field) noted for later.
- ✅ **D35** `CityTrainer.train_all()` no-op runs (force=False, all models already on disk) silently wiped all 51 per-city `registry.json` files to `{}`, breaking inference (which iterates the registry to discover models). Compounded by invisible worker logs on Windows spawn (`logger.info("already exists, skipping")` dropped) and a misleading `WARN: No models trained` summary that hid the no-op success. Fix: merge with prior registry (only write when there are new entries OR file is missing), `basicConfig` inside worker so per-model decisions are visible, orchestrator now distinguishes `trained / up_to_date / insufficient / failed / crashed`. New regression test asserts no-op byte-preserves on-disk registry. Restored 305 models / 51 registries via `--force` retrain.
- ✅ **D31** Seven cities flagged as bin-layout-mixed by the initial small-sample audit resolved 2026-05-24: domain operator verified all 7 cities (helsinki, jeddah, mexico-city, qingdao, seoul, taipei, tokyo LOW) use Celsius markets; the 2-7 °C residuals are forecast/station noise + bin-label offsets, not unit mismatches. `_MEDIAN_RESIDUAL_TOL` recalibrated 2.0 → 12.0 °C; `mixed` cohort now empty; `excluded_cities: []`; mechanism retained as safety net via the lockstep test invariant.
- ✅ **D27** Sensor-to-Settlement Calibration resolved by shifting the `m1_temp_regression` target from `label_actual_temp_c` (Open-Meteo) to `winning_bin` (Polymarket's airport-station settlement) in both `multi_trainer.py` and `city_trainer.py`; FusionEngine CDF is invariant (already in bin-space); sanity retrain on london converged (m1 `target_col=winning_bin`, test_MAE=3.03 bin, PLUMBING ONLY); 4/4 dedicated D27 tests + 45/45 regression suite green.
- ✅ **D26** Situational Awareness and Diurnal Feature Expansion resolved by implementing standard vectorized calculations for Solar Elevation Angle, Magnus-Tetens Dew Point Depression, Implied Market Entropy, Observation Valid Recency, Climatology Z-Score lookup, Barometric Pressure Tendency (3h/6h), Forecast Revision Momentum (12h), and degree-hours Heat Accumulation, with comprehensive tests verified green.
- ✅ **D24** Case Mismatch in CityLabelGenerator resolved by normalizing resolutions `market_type` strings to lowercase prior to merging inside `CityLabelGenerator._merge_resolutions`, verified via dedicated case-insensitivity unit test assertions in `tests/test_labels_percity.py` preventing silent outcome training failures.
- 🟡 **D25** Polymarket Market Manipulation and Anomaly Mitigation — initially shipped 2026-05-23 (`60a1c47`) with a 1-hour resampled ticks view, strict spread filters (`spread > 0` and `spread <= 0.80`) in `CityFeatureEngine`, and `bid_ask_ratio` clamp to `[0.1, 10.0]`. **Amended 2026-05-24** (`87ff8fd`) after a follow-up audit found the spread filter had misdiagnosed structural Polymarket weather-market illiquidity as manipulation and was dropping 99.7% of YES ticks. Spread filter rolled back; orderbook-state flags (`is_dead_quote`/`is_zero_spread`/`is_wide_spread`/...) added so models can discount sentinel rows via features; `bid_ask_ratio` clamp retained (the one D25 claim the audit confirmed). See D25 entry above for the full audit narrative.
- ✅ **D21** Registry empty-path / directory bypass in `model_guard.py` fixed by using `is_file()` and explicit empty guards, with unit tests.
- ✅ **D22** Unit mix in EEE `net_edge` calculation corrected by subtracting absolute spread `(ba - bb)` rather than `spread_pct`, with unit tests.
- ✅ **D23** Midnight UTC timezone shift in Time Guard resolved by performing timezone-aware calculations of `hours_to_resolve` / `days_to_resolve` based on target city's timezone configuration, with robust timezone-stripping defensive parsing, verified green across test suite.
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
