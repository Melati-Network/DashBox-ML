# D20 — Day-30 Pre-Registration Protocol (LOCKED)

> [!IMPORTANT]
> **Status:** 🔒 LOCKED on 2026-05-21.
> **Day-30 Trigger Date:** 2026-06-18 (≈ T+30 from market resumption on 2026-05-21).
> **Auditor Standing Mandate**: This protocol is locked *before* day-30 data accumulates to prevent a *garden-of-forking-paths* methodological bias. Any modification after **2026-06-15** must be flagged as a **protocol drift** and logged under *Amendments* at the bottom of this document.
>
> **Smoke-Test/Diagnostic Only**: All metrics emitted under this protocol are strictly **diagnostic** and do not represent verified performance. They do not replace or accelerate the **D6** calendar gate (≥ ~80 days of market coverage; targeting ≈ 2026-08-03), in accordance with the D10 rule.

### Cross-References:
- **Context & Motivation**: [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) §D20.
- **Empirical Priors informing thresholds**: [`EDGE_INVESTIGATION.md`](EDGE_INVESTIGATION.md) §3.3 & §3.4.
- **Pre-D6 Standing Rule**: [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) §D10 + §D6.

---

## 0. Anti-Contamination Rules (LOCKED)

1. **No Hyperparameter Tuning**: Model architectures, objectives, and cost parameters are locked to the exact configurations *committed to the main branch* before 2026-06-15.
2. **Fixed Metric Registry**: No metrics can be added to or deleted from the protocol after day-30 data is unlocked. The final metrics are defined under §1–§4.
3. **Stratified 95% Confidence Intervals**: Point estimates are banned. All results must be reported with 95% confidence intervals derived from stratified bootstrapping by `(city, target_date)` with $B = 1000$.
4. **Diagnostic Labeling Requirement**: Every day-30 output report must be explicitly labeled `DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)`.
5. **Holdout-Tail Isolation**: The final 25% of chronological markets (sorted by `resolved_at`) must be set aside as an untouched holdout set until D6 is reached.
6. **Group-Disjoint Splitting**: Ensure zero overlap in `(city, target_date)` groups across all training, validation, and testing folds.

---

## 1. Sub-item (1) — Pipeline Integrity Diagnostic

**Core Question:** *"Is the machinery mathematically correct?"* (Verify correctness, not profitability).

### Metrics (All Boolean: PASS / FAIL)

| ID | Assertion | Source Module |
|---|---|---|
| **I1** | `feature_policy.assert_no_banned()` passes for all 8 models | `dashbox_ml/training/feature_policy.py` (**D4**) |
| **I2** | `group_split` produces **OVERLAP == 0** in `(city, target_date)` across time-split, walk-forward folds, and holdout-tail | `dashbox_ml/training/group_split.py` |
| **I3** | `merge_asof` joins D11 order books ↔ D15 clean markets ↔ features exactly **1:1** with zero duplicate or orphan rows | `dashbox_ml/aligner/*` |
| **I4** | GATE (D17 / D19) handles real day-30 market outages correctly (no false opens during outages, no false closes during recovery) | `dashbox_ml/gate/*` |
| **I5** | `model_guard.check_registry_health()` passes; `models/_snapshots/` holds active pre-run snapshots | `dashbox_ml/training/model_guard.py` (**D8**) |
| **I6** | `is_dead_quote` (D15) is enforced across every feature extraction path reading `mid_price` (zero mid=0.50 artifacts in parquets) | grep-audit + assertion tests (see §6) |

### Pre-Registered Thresholds
- **Pass**: All assertions **I1–I6** are `True`. Output: `INTEGRITY_OK`.
- **Fail**: One or more assertions are `False`. Output: `INTEGRITY_FAIL`.
  - *Action*: **Halt D20 day-30 evaluation** (sub-items 2-4 will not be evaluated). Open an immediate critical investigation. Resolving the integrity gap becomes a hard blocker before D6.

### Calendar-Decoupled Execution
The integrity harness (I1–I6) can be run and tested **at any time** using synthetic or time-rescaled datasets via `tests/test_d10_pipeline_smoke.py`. The day-30 execution is simply the same harness run on the real 30-day dataset.

---

## 2. Sub-item (2) — Edge Estimation with Confidence Intervals

**Core Question:** *"Does `model_prob` out-predict `market_prob` with sufficient statistical confidence to cover transaction costs?"* (A directional check, not a go-live decision).

### Metrics (Stratified 95% Confidence Intervals via Bootstrap)

| ID | Metric | Definition |
|---|---|---|
| **E1** | Brier Score `model_prob` | $\text{mean}((model\_prob - outcome)^2)$ across all evaluation window markets |
| **E2** | Brier Score `market_prob` (Baseline) | Same, using the prevailing market price (`market_prob`) at the decision tick |
| **E3** | Brier Skill Score (BSS) | $1 - E1 / E2$. A positive value indicates the model outperforms the market. |
| **E4** | Calibration ECE | Expected Calibration Error computed over 10 bins |
| **E5** | Out-of-sample Win Rate | % of executed decisions with $net\_edge \ge min\_net\_return$ that resolved as winners |
| **E6** | Breakeven Cost Line | $fee\_rate \cdot p \cdot (1-p) + \text{median\_spread}$ from `dashbox_ml/utils/cost_model.py` (**D14**) |

### Pre-Registered Action Thresholds

| Brier Skill Score (**E3**) 95% CI | Verdict | Action / Strategic Implications |
|---|---|---|
| **Lower Bound > 0** AND **E5 Lower Bound > E6** | 🟢 **GREEN** (Diagnostic only) | **Do not deploy capital.** Proceed to D6 calendar accumulation under default configurations. |
| **CI straddles 0** | 🟡 **YELLOW** (Expected day-30 behavior) | Continue to D6 calendar gate. Maintain the active design path without structural shifts. |
| **Upper Bound < 0** | 🔴 **RED** (Model underperforms market) | **Halt and Investigate.** Indication of a broken feature firewall (D4) or severe target contamination. |

### Evaluation Window (Locked)
- **Data Window**: All resolved markets settled between `start_date + 14d` and day-30, **minus** the 25% holdout-tail. Assuming markets resumed on 2026-05-21, the evaluation window runs from 2026-06-04 to 2026-06-18.
- **Validation Fold**: Single walk-forward validation fold (K-fold is disabled due to limited data span).
- **Bootstrap**: Stratified by `(city, target_date)`, $B = 1000$.

---

## 3. Sub-item (3) — Regime Stability and Half-Life Probe

**Core Question:** *"How long do model feature importances and calibrations remain stable before suffering dataset shift? Is a single static training model viable for D6, or must we employ rolling retraining?"*

### Metrics

| ID | Metric | Definition |
|---|---|---|
| **R1** | $ECE\_drift(w)$ | Calibration ECE calculated by training on window $w$ and predicting on the subsequent window $w$ (tested on 5d, 10d, 15d, and 20d widths) |
| **R2** | $feature\_corr(w)$ | Spearman rank correlation of top-10 feature importances between window $i$ and window $i+1$ |
| **R3** | $t^*$ (Half-life) | The smallest window width $w$ where $ECE\_drift(w) \ge 2 \cdot ECE\_drift(w_{min})$ (calibration error doubles) |

### Pre-Registered Decision Rules

| Half-life Result ($t^*$) | Verdict | Architectural Implication for Phase 4 (D13) |
|---|---|---|
| **$t^* \ge 20$ Days** | **STABLE** (Static model viable) | Train a single static model on full D6 history (current baseline default). |
| **$10 \text{ Days} \le t^* < 20$ Days** | **MODERATE DRIFT** (Rolling retraining needed) | Implement an automated rolling retrain window with a frequency $\le t^* / 2$. |
| **$t^* < 10$ Days** | **RAPID DRIFT** (Regime instability) | Re-evaluate the entire D13 strategy. Explore conditional regime-switching classifiers or segment models. |

### Note on day-30 data
$t^*$ derived from 30 days of data is a **noisy directional estimate**, not a definitive measurement. The definitive half-life audit will run post-D6. However, the day-30 directional signal is sufficient to guide the design of Phase 4 evaluations.

---

## 4. Sub-item (4) — NO-Side Boundary-Bin Probe

**Core Question:** *"Does `model_prob` achieve higher precision than the market in distinguishing the winner from adjacent boundary bins, yielding positive EV after fees?"* (Verifying sharpness, not immediate P&L).

### Empirical Priors from Cross-Market Audit (§3.4)

| Parameter | Cross-Market Value (~3.5 Days, 156 Markets) |
|---|---|
| Average boundary bins per market | 1.46 |
| % boundaries with active NO book | 81% |
| Median NO Ask price | 0.60 |
| Median liquid NO depth | $841 |
| Median return on successful settlement | +40% |

*These parameters are documented as prior context to size testing requirements; they do not serve as pass/fail thresholds.*

### Day-30 Metrics

| ID | Metric | Definition |
|---|---|---|
| **B1** | Median boundary count per market | Calculated over the day-30 evaluation window |
| **B2** | Median NO depth at cheapest ask | Calculated over the day-30 evaluation window |
| **B3** | Model AUC on boundary discrimination | ROC-AUC: `model_prob` vs. outcome (1 if bin won, 0 if boundary lost), restricted to (winner, winner $\pm 1$) pairs |
| **B4** | Market AUC on boundary discrimination | Same, replacing `model_prob` with `market_prob` |
| **B5** | Sharpness AUC Gap | $B3 - B4$ (measures model information edge over market consensus) |

### Pre-Registered Decision Rules

| B5 Sharpness Gap (95% CI) | Verdict | Strategic Action |
|---|---|---|
| **Lower Bound > 0.05** | 🟢 **SHARPER** (Distinct information edge) | Formally incorporate NO-side boundary execution into Phase 4 strategy design. Await D6. |
| **CI straddles 0** | 🟡 **INDISTINGUISHABLE** (No visible edge) | Exclude NO-side boundary models from active strategy designs. Re-evaluate post-D6. |
| **Upper Bound < 0** | 🔴 **DULLER** (Model underperforms market) | Eliminate the NO-side boundary strategy permanently. Market consensus pricing is highly efficient. |

### Strategic Context
- The market currently prices boundary NO contracts flatly around **0.60** regardless of forecast errors. If sub-bin temperature volatility is an irreducible physical risk, the market price is correct and $B5 \le 0$ (untradeable).
- If the market is failing to aggregate forecast quality, our models will exploit this mispricing, yielding $B5 > 0$ (tradeable).
- The day-30 sample is small, but its B5 directional indicator will determine whether we allocate engineering resources to NO-side execution modules during Phase 4.

---

## 5. Standard Reporting Format (LOCKED)

The day-30 evaluation must output a single markdown file matching the path `reports/D20_day30_<YYYY-MM-DD>.md` using this exact structure:

```
# D20 Day-30 Report — DIAGNOSTIC ONLY, NOT PERFORMANCE (D10)

## Sub-item 1 — Pipeline Integrity
- I1: PASS|FAIL ...
- I2: PASS|FAIL ...
- I3: PASS|FAIL ...
- I4: PASS|FAIL ...
- I5: PASS|FAIL ...
- I6: PASS|FAIL ...
- Verdict: INTEGRITY_OK | INTEGRITY_FAIL -> [details]

## Sub-item 2 — Edge as CI
- E3 Brier skill score CI95: [low, high]
- E5 Hit-rate above breakeven CI95: [low, high]
- E6 Breakeven line: <value>
- Verdict: GREEN | YELLOW | RED

## Sub-item 3 — Regime half-life
- R1 ECE_drift(5d|10d|15d|20d): [...]
- R3 t*: <value> days
- Verdict: STABLE | MODERATE | RAPID -> [Phase 4 structural implications]

## Sub-item 4 — NO-side boundary
- B1 Boundary/market: <n>
- B2 Depth median: $<n>
- B3 Model AUC: <n>
- B4 Market AUC: <n>
- B5 AUC gap CI95: [low, high]
- Verdict: SHARPER | INDISTINGUISHABLE | DULLER

## D6 Calendar Status
Unchanged. The D6 gate triggers on calendar maturity (≈ 2026-08-03) regardless of any day-30 outcomes.
```

No promotional vocabulary, extrapolation, or simulated P&L curves are permitted in the report.

---

## 6. Calendar-Decoupled Diagnostic Scaffolding

Under the D10 standing rule, codebase diagnostics can be built and verified using synthetic data before the day-30 calendar gate matures.

| Component | Target Path | Verification Coverage |
|---|---|---|
| Integrity harness (I1–I6) | `dashbox_ml/diagnostics/d20_integrity.py` | Verify feature policy compliance, group split overlap, and dead-quote exclusions in `tests/test_d20_integrity.py` |
| Edge bootstrap reporter (E1–E6) | `dashbox_ml/diagnostics/d20_edge_ci.py` | Verify bootstrap stratification and skill scores on synthetic inputs |
| Concept drift calculator (R1–R3) | `dashbox_ml/diagnostics/d20_regime.py` | Verify half-life calibration drift using simulated concept drift |
| Boundary sharpness calculator (B1–B5) | `dashbox_ml/diagnostics/d20_no_side.py` | Verify winner vs boundary AUC comparisons on synthetic order books |
| Day-30 execution script | `scripts/run_d20_day30.py` | Command line wrapper for diagnostic suite (tested via `--dry-run`) |
| Report generator | `dashbox_ml/diagnostics/d20_report.py` | Programmatic formatting of locked markdown structure |

*No diagnostic component above may write performance figures or P&L claims to public readmes or documentation files.*

---

## 7. Amendments

*This section is an append-only audit trail. Any changes made to §0–§5 after 2026-06-15 must be logged here with timestamp, author, and strategic justification. If this section is empty at day-30, the protocol remains strictly clean.*

- **2026-05-22**: Translated the entire protocol document to 100% English for linguistic alignment with the Bilingual Boundary Rule (100% English codebase and documentation). No methodological logic, metric IDs, pre-registered thresholds, or decision verdict rules were altered. Status remains locked.

---

*Owned by: AI Developer / AI Auditor. Locked by policy from 2026-05-21 to 2026-06-18.*
