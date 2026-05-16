# Audit Report — DashBox-ML Phase 1 & 1.5 (Menyeluruh)

**Auditor:** AI Auditor (Claude Opus 4.7) — peran sesuai `docs/ROLE_AUDITOR.md`
**Tanggal:** 2026-05-16
**Commit dasar:** `8b18f68` (branch `main`)
**Lingkup:** Seluruh codebase `dashbox_ml/`, `scripts/`, `run_pipeline.py`, `tests/`, `config/` — dibandingkan dengan `docs/Edge_Extraction_Engine_Technical_Documentation_v1.2.md`
**Pertanyaan khusus user:** Apakah, jika collector (DashBox) sudah mengumpulkan **1 tahun data untuk 51 kota**, pipeline ini bisa di-run / di-training di laptop **AMD Ryzen 5 6600U (12 thread, 16 GB RAM)**?

---

## 1. Executive Summary

| Item | Status |
|------|--------|
| Test suite | **17/17 PASS** (tetapi test tidak memvalidasi kebenaran numerik label) |
| Temuan | **2 CRITICAL, 5 MEDIUM, 6 MINOR** |
| Kelayakan training 1 tahun × 51 kota di 16 GB RAM | **TIDAK — bersyarat** (lihat §3) |
| **Verdict** | **🔴 FAIL — wajib fix 2 CRITICAL sebelum training apa pun dipercaya** |

**Inti masalah:** Ditemukan **bug CRITICAL baru yang lolos dari audit sebelumnya** (`docs/AUDIT_REPORT_PHASE1_WEEK1.md`): label `label_realized_return_*` — target ML utama (M3) dan turunannya (M4 `prob_positive`, M5 `regime`, M8 `return_sign`) serta input realized-return backtest — **dihitung dengan memasangkan baris yang salah** akibat misalignment index pandas. Saya reproduksi bug ini dengan data sintetis bernilai diketahui: nilai return kota B keluar **+5.50** padahal seharusnya **+0.10**. Semua model yang target-nya diturunkan dari realized return saat ini dilatih pada label sampah.

Audit Kimi sebelumnya menyatakan `dashbox_ml/labels/generator.py` "✅ Clean". **Itu keliru** — test yang ada hanya mengecek keberadaan kolom, bukan nilai.

---

## 2. Hasil Test

```
17 passed in 2.38s   (pytest, Python 3.14.4)
```

Semua test hijau, **tetapi tidak ada satupun test yang memverifikasi nilai numerik `label_realized_return_2h`**. `test_label_generator` hanya `assert "label_realized_return_2h" in labeled.columns`. Inilah sebabnya bug CRITICAL #1 tidak terdeteksi. Test suite memberi rasa aman palsu.

Environment terdeteksi: **Python 3.14.4, pandas 3.0.2, numpy 2.4.4, lightgbm 4.6.0, pyarrow 24.0.0**. `pyproject.toml` hanya mensyaratkan `pandas>=2.0.0` — proyek berjalan di pandas 3.0 yang punya perubahan perilaku besar (lihat MINOR-6).

---

## 3. Jawaban Pertanyaan Skala (1 tahun × 51 kota di 16 GB RAM)

### 3.1 Pengukuran nyata pada data yang ada

Data yang terkumpul saat audit hanya **~2 hari** (2026-05-13 → 2026-05-14), bukan 15 hari:

| Metrik | Nilai terukur |
|--------|---------------|
| Total ticks 51 kota (~2 hari) | 245.643 (YES saja: 126.304) |
| Ukuran `data/raw/` | ~370 MB (didominasi blob `bids_json`/`asks_json`) |
| Aligner `shanghai` (13.503 ticks) | **hanya 989 baris** ter-align (~7%) |
| RAM `featured` per baris | ~993 byte (102 kolom) |

### 3.2 Penyebab penyusutan: `observation_window_minutes: 2`

`config/config.yaml` → `data.observation_window_minutes: 2`, dipakai di `aligner/core.py:155-159`. Observasi datang tiap **~5,3 menit** (median terukur di shanghai), tetapi filter hanya menyimpan tick yang ≤ **2 menit** setelah observasi terakhir. Hasil terukur: dari 7.366 YES ticks shanghai hanya **28,7%** lolos filter observasi; setelah join `bin_tokens`/`market_info`/filter harga, total tinggal **989 (≈7%)**.

**Konsekuensi ganda:**
- **Korektnes/efisiensi data (MEDIUM-3):** ~90% data pasar yang susah payah dikumpulkan dibuang sebelum training, hanya karena window 2 menit tidak cocok dengan kadens observasi 5 menit.
- **Skala:** angka kelayakan memori sangat bergantung pada nilai window ini.

### 3.3 Proyeksi 1 tahun

Proyeksi linear: 126.304 YES ticks / 2 hari → **~23 juta YES ticks/tahun** (51 kota).

| Skenario | Baris `featured`/tahun | RAM 1 salinan DataFrame | Layak di 16 GB? |
|----------|------------------------|--------------------------|------------------|
| **Window 2 mnt tetap** (buang ~93%) | ~1,6 juta | ~1,6 GB | Borderline-ya (lihat catatan) |
| **Window dilebarkan** (simpan mayoritas tick, ini yang *seharusnya*) | ~23 juta | **~23 GB (1 salinan)** | **TIDAK** |

Catatan penting: arsitektur pipeline **memuat seluruh dataset ke memori per-stage** dan `.copy()` berkali-kali:
- `Aligner.process_all` → `pd.concat` semua kota jadi satu DataFrame.
- Tiap stage (`run_labels`, `run_features`, `run_training`, `run_inference`, `run_backtest`) `pd.read_parquet` seluruh file lalu `.copy()`.
- `FeatureFactory` melakukan ~12 kali `groupby(...).apply`-style + `pd.concat(results)`.
- `Trainer.train_cv:254` → `pd.concat([train_df for ... in splits]).drop_duplicates()` atas **seluruh matriks fitur** termasuk semua fold walk-forward yang saling tumpang-tindih → lonjakan memori transien besar.

Karena setiap stage menahan ≥2–3 salinan dataset, **puncak RAM ≈ 3–10× ukuran 1 salinan**. Bahkan pada skenario "window 2 mnt tetap" (~1,6 GB/salinan), training 8 model × walk-forward × refit final masih akan menekan 16 GB dan **sangat lambat** (lihat MEDIUM-4 hotspot O(n²)).

### 3.4 Kesimpulan skala

**Sebagaimana kode sekarang, training 1 tahun × 51 kota di laptop target TIDAK dapat diandalkan**, karena:

1. **Label rusak (CRITICAL-1)** → hasil training tidak valid, terlepas dari hardware. Ini *blocker* mutlak.
2. Pipeline whole-dataset-in-memory + hotspot superlinear → hanya "muat" secara kebetulan karena filter 2-menit membuang ~90% data; begitu filter diperbaiki (yang memang seharusnya), arsitektur ini pecah di 16 GB.
3. Tidak ada chunking/streaming, tidak ada downcast dtype (semua `float64`), tidak ada pemrosesan per-kota yang membebaskan memori.

Rekomendasi arsitektural ada di §6.

---

## 4. Temuan Detail

### 🔴 CRITICAL-1 — Label realized-return memasangkan baris yang salah (index misalignment)

**Lokasi:** `dashbox_ml/labels/generator.py` — `_lookup_future_price` (baris 34-63) dipakai di `generate` (baris 99-105).

**Mekanisme bug:**

```python
def _lookup_future_price(self, df, horizon, price_col="best_bid"):
    ...
    targets = df[["city", "bin", "timestamp", "best_ask"]].copy()
    targets["target_time"] = targets["timestamp"] + horizon
    targets = targets.sort_values("target_time")          # <-- urut ulang
    merged = pd.merge_asof(targets, lookup, left_on="target_time",
                           right_on="lookup_time", by=["city","bin"],
                           direction="backward")           # <-- merge mereset index ke RangeIndex
    return merged["future_price"]                          # index = urutan target_time
```

Lalu di `generate`:

```python
entry_price = df["best_ask"]                               # index = urutan df (city,bin,timestamp)
exit_price  = self._lookup_future_price(df, horizon, "best_bid")  # index = urutan target_time
ret = (exit_price - entry_price) / entry_price             # pandas align by index label
df[f"label_realized_return_{horizon_str}"] = ret
```

`merged` hasil `pd.merge_asof` memakai **RangeIndex baru 0..n-1 dalam urutan `target_time`**, sedangkan `df["best_ask"]` ber-index 0..n-1 dalam urutan `(city,bin,timestamp)`. Keduanya punya label index sama {0..n-1} sehingga aritmetika **tidak error**, tapi memasangkan baris yang **berbeda kota/bin/waktu**. `by=["city","bin"]` di `merge_asof` tidak menolong karena penugasan kembali ke `df` murni berdasar label index.

**Bukti reproduksi** (data sintetis bernilai diketahui, 2 kota):

| city | entry ask | seharusnya ret_2h | **hasil kode** |
|------|-----------|-------------------|----------------|
| A @ t0 | 0.50 | +0.20 | +0.20 (kebetulan benar) |
| A @ t+1h | 0.50 | +0.30 | **−0.78** ❌ |
| B @ t0 | 0.10 | +0.10 | **+5.50** ❌ |
| B @ t+1h | 0.10 | +0.15 | +0.15 (kebetulan) |

**Dampak (luas):**
- `label_realized_return_1h/2h/4h` — target M3 (primary trading target per dokumen §8.3) **rusak**.
- `label_prob_positive` (M4), `label_return_2h_sign` (M8), `label_regime` (M5) — diturunkan dari `ret_2h` yang rusak → **3 dari 8 model aktif dilatih pada label sampah**.
- `scripts/run_backtest.py` me-merge `label_realized_return_2h` sebagai realized return → **seluruh metrik backtest (PnL, Sharpe, winrate) tidak valid**.
- Artefak di `models/baseline_v1/` (m4/m5/m8) saat ini **harus dianggap invalid**.
- M1 (`label_actual_temp_c`), M2 (`winning_bin`), M6 (`is_winning`), M7 (`is_impossible`) **tidak terdampak** (target tidak lewat `_lookup_future_price`).

**Rekomendasi (contoh, tanpa mengubah file):**

```python
# di _lookup_future_price, kembalikan Series ber-index label df asli:
targets = df[["city", "bin", "timestamp", "best_ask"]].copy()
targets["target_time"] = targets["timestamp"] + horizon
targets = targets.sort_values("target_time")
merged = pd.merge_asof(targets, lookup, left_on="target_time",
                        right_on="lookup_time", by=["city", "bin"],
                        direction="backward")
merged.index = targets.index          # kembalikan label index asli
return merged["future_price"].sort_index()   # selaras dgn df (sudah reset_index di generate)
```
Plus tambahkan test numerik (lihat §5).

---

### 🔴 CRITICAL-2 — Test suite tidak memvalidasi kebenaran label/return (defek QA struktural)

**Lokasi:** `tests/test_pipeline.py::test_label_generator`, `tests/test_backtest.py`.

`test_label_generator` hanya memeriksa `assert "label_realized_return_2h" in labeled.columns` — tidak ada assert nilai. Akibatnya CRITICAL-1 (bug paling parah di sistem) lolos 17/17 test dan lolos audit sebelumnya yang menyatakan generator "Clean". Backtest test memakai data sintetis di mana semua baris satu kota/bin sehingga misalignment **tak pernah terpicu** di test.

**Mengapa CRITICAL:** ini bukan sekadar coverage rendah — ia secara aktif memberi **sinyal PASS palsu** untuk modul yang menjadi fondasi seluruh keputusan trading. Selama gap test ini ada, audit "17/17 PASS" tidak bermakna untuk korektnes finansial.

**Rekomendasi:** tambah test oracle bernilai diketahui (multi-kota, multi-bin) untuk `LabelGenerator.generate` yang meng-assert `label_realized_return_2h` persis, dan test backtest dengan ≥2 kota/bin berselang-seling.

---

### 🟡 MEDIUM-1 — Imputasi CV bocor (look-ahead) & refit final bocor ke validation

**Lokasi:** `dashbox_ml/training/trainer.py:253-255` dan `:282-291`.

- Baris 254-255: `all_train = pd.concat([train_df for train_df,_ in splits]).drop_duplicates(); self.fit_imputation(all_train)`. Imputasi median dihitung dari **gabungan semua fold train** lalu dipakai di tiap fold. Untuk fold awal (data 60 hari pertama), median diambil dari data yang **secara kronologis terjadi setelah** test fold tersebut → **look-ahead leakage**, membuat metrik walk-forward optimistis. Ironisnya proyek punya `test_imputation_uses_train_median_only`, jadi isu kebocoran ini disadari tetapi tetap terjadi di jalur CV.
- Baris 290: `self.fit_imputation(df)` pada **seluruh df termasuk `val_full`** sebelum `self.train(train_full, val_full)` → imputasi model final memuat statistik dari holdout validasi (kebocoran ringan tapi nyata).

**Rekomendasi:** fit imputasi **per-fold dari train fold itu saja**; untuk model final, fit hanya dari `train_full` (eksklusif `val_full`).

---

### 🟡 MEDIUM-2 — Inference legacy memakai median batch inference, bukan median training (train/serve skew)

**Lokasi:** `dashbox_ml/inference/engine.py:74-77`.

```python
for col in X.columns:
    if X[col].isna().any():
        X[col] = X[col].fillna(X[col].median())   # median dari data inference!
```

`Trainer` menyimpan `*_imputation.json`; `MultiModelInference._predict_single` memakainya dengan benar, tetapi jalur legacy `InferenceEngine` ini menghitung ulang median dari data inference → distribusi imputasi berbeda antara training dan serving. `run_inference.py --legacy` masih tersedia dan dipakai untuk M1-only.

**Rekomendasi:** muat `m1_temp_regression_imputation.json` dan pakai nilai itu, konsisten dengan `MultiModelInference`.

---

### 🟡 MEDIUM-3 — Window observasi 2 menit membuang mayoritas data pasar

**Lokasi:** `config/config.yaml` `data.observation_window_minutes: 2` + `aligner/core.py:155-159`.

Terukur: hanya ~28,7% YES tick shanghai lolos filter ini (observasi tiap ~5,3 mnt vs window 2 mnt). Net retensi pipeline ~7%. Untuk sistem yang dokumennya menekankan kebutuhan 60–120+ hari data, membuang ~90% tick sangat merugikan dan mendistorsi distribusi (hanya menyimpan tick "tepat setelah observasi").

**Rekomendasi:** naikkan ke ≥ kadens observasi (mis. 6–10 menit) atau hilangkan filter dan jadikan `obs_lag_minutes` sebagai fitur (model belajar sendiri staleness). Apa pun pilihannya, kuantifikasi dampaknya ke ukuran dataset (lihat §3.3 — melebarkan window memecah anggaran RAM 16 GB).

---

### 🟡 MEDIUM-4 — Hotspot performa O(n²)/loop-Python pada skala 1 tahun

**Lokasi:** `dashbox_ml/labels/generator.py:144-162` (`_calc_max_drawdown`).

Loop Python per-baris di dalam tiap grup `(city,bin)`; tiap baris membangun mask boolean atas array timestamp grup. Terukur untuk satu grup: n=1.000 → 0,05 s; n=6.000 → 0,36 s; n=12.000 → 0,83 s (superlinear). Sebuah grup `(city,bin)` mengakumulasi seluruh tahun (nilai `bin` berulang tiap hari) → puluhan ribu baris/grup × ratusan grup ⇒ **berjam-jam** hanya untuk stage label. `FeatureFactory._rolling_group_feature` dipanggil ~12× dan tiap panggilan `groupby` seluruh df lalu `pd.concat(results).sort_index()` — lapisan biaya lagi.

**Rekomendasi:** vektorkan drawdown (rolling time-based via `groupby().rolling("2h")` atau algoritma cummax bertingkat), dan gabungkan semua fitur rolling dalam **satu** pass groupby per `(city,bin)`.

---

### 🟡 MEDIUM-5 — Inference/fusion mengabaikan `market_type` (asumsi HIGH-only)

**Lokasi:** `inference/engine.py:100-104`, `inference/fusion.py:121-124`.

`model_prob = norm.cdf((pred_temp - bin)/sigma)` mengasumsikan setiap market adalah tipe "HIGH" (P(Tmax ≥ bin)). `aligner` menyediakan kolom `market_type` (di-lowercase di `core.py:114`) dan dokumen menyebut market LOW/midday. Untuk market non-HIGH arah probabilitas terbalik → edge & sinyal salah arah. Tidak ada cabang per `market_type` di seluruh inference/fusion.

**Rekomendasi:** percabangkan perhitungan probabilitas berdasarkan `market_type`, atau dokumentasikan & filter eksplisit hanya market HIGH di Phase 1.

---

### 🟢 MINOR

1. **`backtest/engine.py` — `default_hold_hours` tidak terpakai.** Param disimpan (`__init__`) & dilewatkan dari config, tapi `run()` selalu memakai `label_realized_return_2h` apa pun nilai hold. Mengubah `default_hold_hours: 4` di config tidak berefek → menyesatkan.
2. **`backtest/engine.py:117-123` — force-exit terlalu optimistis.** Saat M7 impossible, `realized_return` diset `0.0` (lalu −gas−slippage). Bin impossible realistiknya jatuh ke ~0 harga ⇒ rugi ≈ −100%, bukan ≈ −1,25%. Backtest meremehkan kerugian force-exit.
3. **`backtest/metrics.py:38-42` — Sharpe `*sqrt(252)` tidak valid untuk trade sub-harian.** Dengan 51 kota × banyak bin, ada ribuan trade/hari; anualisasi `sqrt(252)` membesar-besarkan Sharpe. Sesuai dokumen §14.1 (dokumennya pun keliru). Komentar kode mengakui "proxy" — tetap menyesatkan untuk keputusan alokasi.
4. **`fusion.py:70` — definisi kelas "positif" rapuh.** `m8_positive = (class == class.max())`. Jika tidak ada baris diprediksi +1, `.max()` bisa 0 sehingga kelas netral "0" dianggap positif. Sebaiknya bandingkan ke konstanta `1`.
5. **`training/model_registry.py:52` — `datetime.utcnow()` deprecated** di Python ≥3.12 (proyek jalan di 3.14). Tidak fatal kini, tapi akan jadi warning/berubah perilaku tz.
6. **Pin dependensi terlalu longgar vs lingkungan nyata.** `pyproject.toml` `pandas>=2.0.0`, tetapi env aktual pandas **3.0.2** / numpy **2.4.4** / Python **3.14**. pandas 3.0 mengubah default copy-on-write & perilaku `fillna`/`merge` — perlu pinning batas atas dan uji regresi numerik (terutama setelah fix CRITICAL-1 yang sangat bergantung perilaku index align).

---

## 5. Rekomendasi Aksi (urut prioritas)

| # | Aksi | Severity | Catatan |
|---|------|----------|---------|
| 1 | Fix index misalignment `_lookup_future_price` (return Series ber-index df asli) | 🔴 CRITICAL-1 | Blocker mutlak |
| 2 | Tambah test oracle nilai-diketahui untuk label & backtest multi-kota | 🔴 CRITICAL-2 | Cegah regresi diam-diam |
| 3 | Latih ulang & buang artefak m4/m5/m8 di `models/baseline_v1/` setelah #1 | 🔴 | Model lama invalid |
| 4 | Fit imputasi per-fold (train fold saja) + model final eksklusif val | 🟡 MEDIUM-1 | Hilangkan look-ahead |
| 5 | Selaraskan imputasi inference legacy dgn `imputation.json` | 🟡 MEDIUM-2 | Train/serve skew |
| 6 | Tinjau ulang `observation_window_minutes` + kuantifikasi dampak RAM | 🟡 MEDIUM-3 | Terkait skala §3 |
| 7 | Vektorkan `_calc_max_drawdown` & satukan pass rolling | 🟡 MEDIUM-4 | Syarat skala 1 tahun |
| 8 | Tangani `market_type` di inference/fusion atau filter HIGH-only eksplisit | 🟡 MEDIUM-5 | |
| 9 | Arsitektur skala (lihat §6) | 🟡 | Untuk target 16 GB |
| 10 | Bereskan MINOR 1–6 | 🟢 | |

### §6 Rekomendasi arsitektur untuk 16 GB / 1 tahun

- **Proses per-kota end-to-end** (align→label→feature→simpan parquet partisi per kota), jangan `concat` 51 kota di memori. Training baca parquet partisi via PyArrow dataset / iterator.
- **Downcast dtype**: `float64`→`float32`, kolom kategori (`city`, `market_type`, `regime`) → `category`. Hemat ~2× RAM.
- **Hindari `drop_duplicates()` atas seluruh matriks fitur** di `train_cv`; dedup pakai kunci `[timestamp,city,bin]` saja, atau jangan concat fold (LightGBM bisa baca dataset bertahap).
- Pertimbangkan **DuckDB** (disebut dokumen §12) untuk join/agregasi out-of-core alih-alih pandas in-memory.
- Set `num_threads` LightGBM = 12 secara eksplisit; latih model secara sekuensial (sudah), tetapi batasi `num_boost_round` adaptif untuk dataset besar.

---

## 6. Verdict

**🔴 FAIL.**

Codebase rapi secara struktur dan 17/17 test hijau, tetapi **target ML inti (realized return) dan seluruh metrik backtest saat ini dihitung dari pasangan baris yang salah** (CRITICAL-1), dan **test suite secara aktif menutupi cacat ini** (CRITICAL-2). Setiap model/metrik yang diturunkan dari realized return (M4/M5/M8 + backtest) harus dianggap **tidak valid** sampai #1 dan #2 diperbaiki dan model dilatih ulang.

Terhadap pertanyaan skala: **TIDAK** — pada kondisi sekarang training 1 tahun × 51 kota di laptop 16 GB tidak dapat diandalkan, baik karena label rusak (independen hardware) maupun karena arsitektur whole-dataset-in-memory + hotspot superlinear hanya muat secara kebetulan akibat filter 2-menit yang membuang ~90% data. Setelah CRITICAL diperbaiki, perlu refactor skala (§6) sebelum dataset 1 tahun layak diproses di hardware target.

---

*Laporan oleh AI Auditor (Claude Opus 4.7). Tidak ada file source yang diubah, sesuai `docs/ROLE_AUDITOR.md`. Reproduksi bug & pengukuran skala dilakukan read-only (tanpa menyimpan output ke repo).*
