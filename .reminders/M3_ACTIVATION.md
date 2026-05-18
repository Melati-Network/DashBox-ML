# Reminder: M3 (return_2h) activation vs trust

**Two different milestones — do not conflate them:**

| Milestone | When | Meaning |
|---|---|---|
| **m3 may TRAIN** | data span ≥ 15 days (≈ **2026-05-30**, data started ~2026-05-15) | the `n_days >= 15` guard in `multi_trainer._train_single` stops skipping m3. Flip `config/config.yaml` `models.enabled.m3_return_2h: false → true`. |
| **m3 output may be TRUSTED** | **D6**: ≥ ~80 days (≈ **2026-08-03**) | per `docs/DEVELOPER_DEBT_PLAN.md` Phase 4. Before D6 every metric/PnL is **plumbing only**. |

**Critical:** enabling m3 on 2026-05-30 does **NOT** make its
predictions usable — it only lets the pipeline exercise the m3 path.
Nothing is performance-validated until D6. Do not quote any m3 number
as performance before then.

After enabling (on/after the 15-day mark):
1. Run the pipeline (`python run_pipeline.py --stage all`) or the
   weekly runbook (`docs/WEEKLY_MAINTENANCE.md`).
2. Verify m3 appears in training output with the group-disjoint split
   active (D10 smoke-test is the codebase-health oracle either way).
3. Treat results as PLUMBING until D6.

Authoritative status/sequencing: **`docs/DEVELOPER_DEBT_PLAN.md`**
(this reminder is a pointer, not a source of truth).
