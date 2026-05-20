# D20 — Day-30 Pre-Registration Protocol (LOCKED)

> **Status:** 🔒 LOCKED 2026-05-21.
> **Day-30 fires:** 2026-06-18 (≈ T+30 from market resume 2026-05-21).
> **Auditor mode:** kunci diatur sebelum data hari-30 ada untuk
> mencegah *garden-of-forking-paths*. Setiap perubahan setelah
> **2026-06-15** harus ditandai sebagai **protocol drift** dan dicatat
> di bagian *Amendments* di bawah.
>
> **Bukan performa.** Semua angka yang dihasilkan protokol ini adalah
> *diagnostic*, bukan klaim performa. Tidak menggantikan D6 (≥ ~80 hari
> market-coverage; target ≈ 2026-08-03). Mengikuti aturan **D10**.

Cross-refs:
- Konteks & motivasi: [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) §D20.
- Bukti yang menginformasikan thresholds di bawah:
  [`EDGE_INVESTIGATION.md`](EDGE_INVESTIGATION.md) §3.3 & §3.4.
- Pre-D6 standing rule: [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) §D10
  + §D6.

---

## 0. Anti-contamination rules (LOCKED)

1. **Tidak ada hyperparameter tuning di data hari-30.** Model & cost
   parameter yang digunakan adalah yang sudah *committed di main*
   sebelum 2026-06-15.
2. **Tidak ada metrik baru ditambahkan / dibuang setelah day-30 dibuka.**
   Daftar metrik final ada di §1–§4 dokumen ini.
3. **Setiap angka dilaporkan dengan CI 95 %** (bootstrap stratified per
   `(city, target_date)`, B = 1000), bukan point estimate.
4. **Setiap output day-30 wajib bertuliskan label** `DIAGNOSTIC ONLY —
   NOT PERFORMANCE (D10).`
5. **Holdout-tail isolation.** 25 % market terakhir (urut by
   `resolved_at`) di-set aside; tidak boleh disentuh sampai D6.
6. **Group-disjoint** by `(city, target_date)` di setiap split — sama
   dengan invariant arsitektur §5.

---

## 1. Sub-item (1) — Pipeline Integrity Diagnostic

**Pertanyaan jujur:** *"Mesin-nya benar?"* Bukan *"profitable?"*

### Metrik (semua Boolean — pass / fail)

| ID | Assertion | Source |
|---|---|---|
| **I1** | `feature_policy.assert_no_banned()` pass untuk seluruh 8 model | `dashbox_ml/training/feature_policy.py` (**D4**) |
| **I2** | `group_split` produces **OVERLAP == 0** di `(city, target_date)` lintas time-split + setiap walk-forward fold + holdout-tail | `dashbox_ml/training/group_split.py` |
| **I3** | `merge_asof` D11 orderbook ↔ D15 clean_markets ↔ aligned features = **1:1** (no duplicate rows, no orphan rows) | `dashbox_ml/aligner/*` |
| **I4** | GATE (D17 / D19) berperilaku correct pada market-gap riil hari-30 (no false-open during real outage, no false-closed during recovery) | `dashbox_ml/gate/*` |
| **I5** | `model_guard.check_registry_health()` pass; `models/_snapshots/` punya pre-run snapshot | `dashbox_ml/training/model_guard.py` (**D8**) |
| **I6** | `is_dead_quote` (D15) di-respect oleh setiap feature path yang konsumsi `mid_price` (zero `mid=0.50` artifacts in feature parquet) | grep-audit + assertion test (lihat §6) |

### Threshold (pre-registered)

**Pass:** I1–I6 semuanya `True`. Output: `INTEGRITY_OK`.

**Fail:** ada minimal satu `False`. Tindakan:
- **HALT D20 day-30** (sub-items 2-4 tidak dievaluasi).
- Buka issue investigation; root cause harus selesai sebelum D6.
- *Bukan* berarti D6 mundur — berarti pipeline harus dibetulkan dulu.

### Bukan day-30, tapi **calendar-decoupled**

I1–I6 dapat dijalankan **kapan saja** di synthetic / time-rescaled data
(`tests/test_d10_pipeline_smoke.py`). Output day-30 = pengulangan harness
yang sama di data nyata. **Tidak ada metric berbeda untuk hari-30 vs CI.**

---

## 2. Sub-item (2) — Edge as CI, not as point

**Pertanyaan jujur:** *"Apakah `model_prob` lebih akurat dari
`market_prob`, dengan confidence cukup, untuk *bisa* meng-cover
breakeven cost?"* — **bukan** *"profitable?"*

### Metrik (semua dilaporkan dengan CI 95 % bootstrap)

| ID | Metric | Definition |
|---|---|---|
| **E1** | Brier score `model_prob` | mean `(model_prob - outcome)²` lintas semua market di evaluation window |
| **E2** | Brier score `market_prob` (baseline) | sama, ganti `model_prob` dengan `market_prob` (mid pada saat decision) |
| **E3** | Brier skill score | `1 - E1/E2`. Positif = model > pasar |
| **E4** | Calibration ECE | Expected Calibration Error, 10 bins |
| **E5** | Hit rate above breakeven | % decision dengan `net_edge ≥ min_net_return` yang *secara realisasi* menang |
| **E6** | Breakeven line | `fee_rate · p · (1-p) + median_spread`; dari `dashbox_ml/utils/cost_model.py` (**D14**) |

### Pre-registered thresholds (3-tingkat)

| Kondisi pada **CI 95 %** dari E3 (Brier skill score) | Verdict | Tindakan |
|---|---|---|
| **lower bound > 0** dan E5 CI lower > E6 | 🟢 **GREEN** — diagnostic only, *not* go-live | Pre-registered: tetap tunggu D6; jangan deploy capital |
| CI straddles 0 | 🟡 **YELLOW** — expected at day-30 | Lanjut ke D6; tidak ada perubahan strategi |
| **upper bound < 0** | 🔴 **RED** — model worse than market | INVESTIGATE: kemungkinan firewall leak (D4) sudah hancur tanpa terdeteksi, atau feature/label drift; akar masalah harus dipecahkan sebelum D6 |

### Window evaluation (locked)

- **Window:** semua market terselesaikan antara `start_date + 14d` dan
  day-30, **dikurangi** holdout-tail 25 %. Mengasumsikan markets resume
  2026-05-21 → window evaluation = 2026-06-04 ke 2026-06-18.
- **Fold:** single walk-forward, **bukan** k-fold (tidak cukup data).
- **Bootstrap:** stratified by `(city, target_date)`, B=1000.

---

## 3. Sub-item (3) — Regime half-life probe

**Pertanyaan jujur:** *"Berapa lama feature importance / calibration
*ML kita* stabil sebelum drift? Apakah 80 hari D6 cukup, atau perlu
short rolling retrain?"*

### Metrik

| ID | Metric | Definition |
|---|---|---|
| **R1** | ECE_drift(w) | calibration ECE dihitung train-on-window-w, predict-on-next-w; lihat 5d/10d/15d/20d window |
| **R2** | feature_corr(w) | Spearman rank correlation top-10 feature importance antara window-i dan window-(i+1) |
| **R3** | t* (half-life) | smallest `w` dimana `ECE_drift(w) ≥ 2 × ECE_drift(w_min)` (ECE doubles from baseline) |

### Pre-registered decision rule

| Hasil R3 (t*) | Verdict | Implikasi untuk D13 architecture decision |
|---|---|---|
| **t\* ≥ 20 d** | Stabil — *static model* viable | D6 train satu model statis (default arsitektur saat ini) |
| **10 d ≤ t\* < 20 d** | Drift moderate — *short rolling retrain* recommended | D13 wajib pilih rolling retrain dengan period ≤ t\*/2 |
| **t\* < 10 d** | Drift cepat — *fundamental regime instability* | D13 + D6 strategi *full rethink*: bayar power dengan stationarity, mungkin segment per regime |

### Catatan honest

t* dari 30 hari data adalah **estimasi noisy** — *bukan* pengukuran
final. Output day-30 = "directional reading". Pengukuran final t* terjadi
post-D6 dengan ≥ 80 hari. Tapi directional reading hari-30 cukup untuk
**informs the design** dari D6 evaluation itself (apakah single-shot
atau rolling).

---

## 4. Sub-item (4) — NO-side boundary-bin probe

**Pertanyaan jujur:** *"Apakah `model_prob` lebih tajam dari pasar
pada problem bin-winner-vs-boundary, dengan margin cukup untuk menutup
fee?"* — *bukan* "is NO-side profitable?"

### Empirical priors dari §3.4 (locked, *bukan* assertion)

| Parameter cross-market (~3,5 hari, 156 market) | Nilai |
|---|---|
| Boundary bins per market | 1,46 |
| % boundary dengan NO book | 81 % |
| NO ASK median di boundary | 0,60 |
| NO depth median di boundary | $841 |
| Profit median kalau resolve di winner | +40 % |

**Ini disebut sebagai prior, bukan threshold.** Mereka digunakan untuk
**sizing** sample-size requirement, bukan untuk pass/fail.

### Metrik day-30

| ID | Metric | Definition |
|---|---|---|
| **B1** | Boundary count median per market | replicate angka 1,46 di window-evaluation |
| **B2** | NO depth distribution at cheapest ask | replicate $841 median |
| **B3** | model AUC on (bin = winner vs bin = boundary) | ROC-AUC: `model_prob` *vs* (1 if bin won, 0 if boundary lost), restrict to (winner, ±1) pairs |
| **B4** | market AUC on same problem | sama, ganti `model_prob` → `market_prob` |
| **B5** | AUC gap = B3 - B4 | model sharpness *over* market |

### Pre-registered threshold (THE strategic test)

| CI 95 % dari **B5** (AUC gap, model − market) | Verdict | Tindakan |
|---|---|---|
| **lower > 0.05** | 🟢 Model strictly sharper than market on boundary discrimination | NO-side boundary masuk D13 strategy design; *belum* deploy (tunggu D6) |
| CI straddles 0 | 🟡 Tidak terbedakan dari market | NO-side **tidak** masuk strategy design pre-D6; re-test post-D6 |
| **upper < 0** | 🔴 Model strictly worse than market on boundary | NO-side **dieliminasi** dari strategy design selamanya; market consensus is correct |

### Honest framing (catatan kunci)

- **Pasar saat ini pricing NO boundary di ~0,60 *terlepas* dari kualitas
  forecast** (lihat tabel forecast-error di §3.4). Kalau memang
  *sub-bin variability* adalah uncertainty asli, maka market 0,60 sudah
  benar dan B5 ≈ 0 — strategy ini *tidak* tradable.
- Kalau memang pasar *tidak mengagregat* forecast quality (mispricing),
  maka model yang tahu kapan forecast confident akan beat pasar
  → B5 > 0 — strategy tradable.
- Day-30 tidak bisa secara absolut memisahkan dua hipotesis (n terlalu
  kecil), **tapi** directional reading B5 cukup untuk decide apakah
  layak invest waktu engineering NO-side executor di D13.

---

## 5. Reporting format (locked)

Output day-30 = satu file `reports/D20_day30_<YYYY-MM-DD>.md` dengan
struktur **tetap**:

```
# D20 Day-30 Report — DIAGNOSTIC ONLY, NOT PERFORMANCE (D10)

## Sub-item 1 — Pipeline Integrity
- I1: PASS|FAIL ...
- I2: PASS|FAIL ...
...
- Verdict: INTEGRITY_OK | INTEGRITY_FAIL → details

## Sub-item 2 — Edge as CI
- E3 Brier skill score CI95: [low, high]
- E5 Hit-rate above breakeven CI95: [low, high]
- E6 Breakeven line: <value>
- Verdict: GREEN | YELLOW | RED

## Sub-item 3 — Regime half-life
- R1 ECE_drift(5d|10d|15d|20d): [...]
- R3 t*: <value> days
- Verdict: STABLE | MODERATE | RAPID → D13 implications

## Sub-item 4 — NO-side boundary
- B1 Boundary/market: <n>
- B2 Depth median: $<n>
- B3 model AUC: <n>
- B4 market AUC: <n>
- B5 AUC gap CI95: [low, high]
- Verdict: SHARPER | INDISTINGUISHABLE | DULLER

## D6 status
unchanged — D6 fires ≈ 2026-08-03 regardless of any verdict above.
```

**Tidak boleh:** ringkasan eksekutif, P&L number, "promising"
language, ekstrapolasi.

---

## 6. Calendar-decoupled work yang dapat dimulai SEKARANG

Following standing audit rule: any code that does not require day-30
*real* data can be built and unit-tested today, against synthetic / 
time-rescaled data. Berikut yang dapat dibangun pre-day-30:

| Komponen | File baru / yang dimodifikasi | Synthetic-testable? |
|---|---|---|
| Integrity harness (I1-I6) | `dashbox_ml/diagnostics/d20_integrity.py` + `tests/test_d20_integrity.py` | ✅ ya, reuses D10 smoke harness |
| Brier / ECE / breakeven reporter (E1-E6) | `dashbox_ml/diagnostics/d20_edge_ci.py` + tests | ✅ ya, synthetic labels |
| Rolling-window half-life probe (R1-R3) | `dashbox_ml/diagnostics/d20_regime.py` + tests | ✅ ya, synthetic concept drift |
| NO-side boundary AUC probe (B1-B5) | `dashbox_ml/diagnostics/d20_no_side.py` + tests | ✅ ya, prior dari §3.4 |
| Day-30 runner | `scripts/run_d20_day30.py` | ⚠️ synthetic dry-run only |
| Report renderer | `dashbox_ml/diagnostics/d20_report.py` | ✅ ya, template |
| I6 grep audit | re-use existing tests + add assertion that no `mid` computation bypasses `is_dead_quote` | ✅ ya |

**Standing audit constraint:** none of the harness components above may
emit any number to user-facing docs/READMEs other than under the
explicit `DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)` label, even when
running on real data.

---

## 7. Amendments

*Append-only log. Any change to §0–§5 after 2026-06-15 must be recorded
here with timestamp, author, and reason. If empty by day-30, the
protocol is fully clean.*

- *(none yet — protocol locked 2026-05-21)*

---

*Owned by: dev / auditor. Locked-by-policy 2026-05-21 → 2026-06-18.*
