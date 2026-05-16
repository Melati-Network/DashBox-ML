# Audit Report — DuckDB + Per-City Refactor (1-Year / 16 GB Laptop Feasibility)

**Auditor:** AI Auditor (Claude Opus 4.7) — read-only, no code changed
**Date:** 2026-05-16
**Repo / commit:** `D:\DashBox-ML` `main` @ `d62d715`
**Goal under test:** when collector DB reaches **1 year × 51 cities**, training runs **smoothly & accurately** on **Ryzen 5 6600U (6c/12t) / 16 GB RAM**.
**Reference:** `docs/Edge_Extraction_Engine_Technical_Documentation_v1.2.md`, `PLAN_REFACTOR_DUCKDB_PERCITY.md`
**Method:** line-by-line read of new per-city DuckDB pipeline + empirical checks (label oracle, schema order, scale projection).

---

## Verdict

**CONDITIONAL PASS — secara arsitektur jauh lebih layak, tetapi 3 isu HIGH membuat "lancar & akurat @ 1 tahun" belum terpenuhi tanpa perbaikan.**

| Aspek | Status |
|------|--------|
| Bug akurasi CRITICAL lama (label realized-return) | ✅ **FIXED** (diverifikasi oracle) |
| Kebocoran imputation CV (look-ahead) | ✅ **FIXED** (per-fold) |
| Memory bomb `concat+drop_duplicates` | ✅ **DIHAPUS** |
| Arsitektur per-city DuckDB (vs whole-dataset 23 GB) | ✅ Lompatan besar — RAM dibatasi per kota |
| **Cukup akurat @ 1 thn** | ❌ Terancam — `observation_window_minutes:6` vs collector kini 15-mnt → mayoritas tick dibuang |
| **Muat di 16 GB @ 1 thn** | ⚠️ Berisiko — `walk_forward_splits` materialisasi ~43 fold sekaligus × 4–6 worker |
| **Lancar (cepat) @ 1 thn** | ❌ ~43 fold × 7–8 model × 51 kota → jauh di atas target waktu PLAN |

Empiris: label oracle **PASS** (A@t0=+0.20, B@t0=+0.10, A@t+1h=+0.30 — kontaminasi lintas-kota hilang). 48 test terkumpul. duckdb 1.5.2 / psutil 7.2.2 terpasang.

---

## HIGH

### 🔴 H1 — `observation_window_minutes: 6` vs collector kini observasi tiap 15 menit → buang mayoritas data (akurasi & ukuran dataset)
`config/config.yaml:18` `observation_window_minutes: 6`; dipakai `CityFeatureEngine._prepare_for_factory` (`features/city_engine.py:249-252`) untuk membuang tick yang lag-nya > 6 menit dari observasi terakhir. **Collector baru saja diubah ke observasi tiap 15 menit** (commit `00496af` di `D:\dashbox`). Akibat: sebuah tick hanya lolos jika terjadi ≤6 menit setelah observasi, padahal observasi hanya tiap ~15 menit → **sebagian besar tick dibuang** sebelum training. Proyeksi: kota terbesar ~1,34 jt YES tick/thn, retensi realistis ~30–40% → dataset training mengecil drastis & bias ("hanya tepat setelah observasi"). Bertentangan dengan tujuan "akurat". **Rekomendasi:** set `observation_window_minutes` ≥ 15–18 (≥ kadens collector) atau hilangkan filter dan jadikan `obs_lag_minutes` sebagai fitur (model belajar staleness sendiri).

### 🔴 H2 — `walk_forward_splits()` memmaterialisasi SEMUA fold sekaligus → risiko OOM @ 1 tahun
`training/trainer.py:185-229` membangun dan **mengembalikan list seluruh fold**; tiap fold = `df[train_mask].copy()` (~60 hari) + `df[test_mask].copy()` (~7 hari). Pada 1 tahun dengan `adaptive_window=true, max_train_days=60, step=7` → **~43 fold**, semua `.copy()` ditahan serempak di list `splits` selama `train_cv`. Pengganda ≈ 60×43/365 ≈ **7,1× baris-setahun per model**. Untuk kota besar (~0,4–0,5 jt baris aligned/thn float32 ≈ 0,2–0,26 GB satu salinan) → **~1,4–1,8 GB hanya untuk list splits per model** (≈4,6 GB bila window diperlebar/retensi penuh). Orchestrator (`orchestrator.py:60-66`) `max_workers = min(avail_RAM//2GB, 6 core fisik)` → 4–6 worker; `RAM_PER_WORKER_GB=2.0` **terlalu optimis** untuk 1 tahun kota besar. 4–6 worker × 2–4 GB → bisa **melebihi 16 GB**. `_wait_for_ram()` hanya cek **sekali di awal**, tanpa backpressure saat berjalan. **Rekomendasi:** generate fold secara *lazy* (yield) / proses 1 fold pada satu waktu (jangan tahan semua salinan); turunkan `RAM_PER_WORKER_GB` ke ~3–4 (lebih konservatif) atau batasi `max_workers` ke 2–3 untuk 1 tahun; tambah pemantauan RAM in-flight.

### 🔴 H3 — Biaya training tumbuh dengan panjang riwayat → tidak "lancar" @ 1 tahun
Per kota: ~43 fold walk-forward + 1 refit final = ~44 `lgb.train` **per model**, × 7–8 model = **~308–352 pelatihan LightGBM/kota**, × 51 kota ≈ **~18.000 pelatihan**. `num_boost_round` config: m1=1000, m3=2000, lainnya 500 (early stopping membantu tapi fold besar). Ditambah purge O(fold²) (`trainer.py:199-200`: tiap fold meng-AND mask boolean atas seluruh df untuk semua test-period sebelumnya → ~43² operasi array). Target PLAN ("1 kota <3 mnt, 50 kota paralel <25 mnt") **tidak realistis** untuk kota volume tinggi @ 1 tahun — kemungkinan **berjam-jam**. **Rekomendasi:** batasi jumlah fold (mis. step lebih besar / cap N fold terakhir), atau gunakan expanding/anchored split tunggal + holdout, kurangi `num_boost_round` untuk model auxiliary, vektorkan purge.

---

## MEDIUM

### 🟡 M1 — DuckDB `INSERT ... SELECT *` posisional + skema kolom hard-coded (perangkap korupsi senyap untuk DB baru)
`ingestion/duckdb_adapter.py:276` `INSERT OR REPLACE INTO {table} SELECT * FROM df_temp` bersifat **posisional**. Skema DuckDB `observations` mengasumsikan urutan `...apparent_temp_c, source, cloudcover_pct, ...`. **Diverifikasi:** semua DB di `data/raw` saat ini ber-urutan `source@7` (DB lama yang di-migrasi) → **saat ini COCOK, tidak korup**. TAPI collector versi sekarang membuat tabel `observations` dengan `source` **paling akhir** (skema inline). Jika sebuah city DB dibuat **fresh** oleh collector (kota baru / DB dibuat ulang), `SELECT *` → urutan berbeda → kolom (source↔cloudcover/…/pressure) **tertukar senyap** atau gagal cast. **Rekomendasi:** gunakan `INSERT INTO {table} BY NAME SELECT * FROM df_temp` (didukung DuckDB) atau select kolom eksplisit by-name.

### 🟡 M2 — Drawdown & regime: residual loop Python (PLAN objektif #4 belum tuntas)
`labels/generator.py:155-196` `_calc_max_drawdown` kini O(n·w) (searchsorted membatasi window) — jauh lebih baik dari O(n²) lama, **tetapi tetap loop Python per-baris** (`for i in range(...)`), bukan SQL window seperti rencana PLAN; komentar "reuses work" menyesatkan (tiap i recompute `np.maximum.accumulate` atas slice-nya). `_calc_regime` & `label_return_2h_sign` pakai `.apply` baris-wise. Untuk per-kota 1 tahun (ratusan ribu–jutaan baris) menambah waktu signifikan. **Rekomendasi:** pindahkan drawdown ke SQL `MIN(...) OVER (... ROWS/RANGE ...)` di DuckDB (sesuai PLAN 2.4), vektorkan regime/sign dengan `np.select`.

### 🟡 M3 — Feature engine tidak benar-benar inkremental (O(full) tiap run)
`features/city_engine.py:110-115`: `combined = concat(frozen_full_history, df_new)` lalu `factory.transform(combined)` atas **seluruh riwayat**, lalu `to_parquet` menimpa **seluruh** cache. Jadi tiap run inkremental = recompute fitur full + tulis ulang parquet penuh — bertentangan PLAN objektif #3 ("O(delta)"). Untuk training sekali-jalan @ 1 tahun masih OK, tetapi bila dijalankan harian jadi mahal & menahan frame full-history di RAM. **Rekomendasi:** hitung rolling hanya pada jendela overlap+baru, append; jangan transform & tulis ulang seluruh riwayat.

### 🟡 M4 — Akurasi zona waktu (warisan, tetap ada di jalur SQL baru)
`features/city_engine.py:217-219` join `forecast_hourly` pada `EXTRACT(HOUR FROM t.timestamp)` (UTC) vs `fh.hour` (jam target lokal forecast); `target_date` DATE→tengah malam UTC dipakai `hours_to_resolve`. Untuk kota non-UTC → fitur `fc_hourly_*` & `hours_to_resolve` bias. Pra-ada, terbawa. **Rekomendasi:** konversi jam ke lokal kota sebelum join; resolve window berbasis tengah malam lokal→UTC.

### 🟡 M5 — Cache parquet ditimpa tanpa `.bak`
`city_engine.py:115` / `city_generator.py:125` `to_parquet(cache_path)` menimpa langsung; PLAN risk-mitigation (".parquet + .parquet.bak") tidak diimplementasi. Tulis terinterupsi → cache rusak → recompute penuh (mahal @ 1 tahun, bukan kehilangan data karena DuckDB sumbernya utuh). **Rekomendasi:** tulis ke temp lalu `os.replace`, simpan `.bak`.

---

## MINOR

- `ticks` PRIMARY KEY `(city,timestamp,token_id)` → dua tick token sama pada timestamp identik (mikrodetik) → `INSERT OR REPLACE` membuang salah satu (kehilangan tick minor).
- Deteksi inkremental membandingkan string ISO; aman karena idempotensi PK, tetapi bergantung paritas format timestamp.
- `training.model_scope: global` di config tidak relevan untuk jalur per-city (config menyesatkan). Pipeline lama global (`run_training.py`/`multi_trainer.py`/`aligner/core.py`) masih ada berdampingan — **dua pipeline paralel** = risiko pemeliharaan & kebingungan jalur mana yang dipakai.
- `_query_aligned` `fetchdf()` memuat seluruh hasil ASOF JOIN kota ke pandas sekaligus (full run = seluruh riwayat) — DuckDB join hemat memori, spike ada di materialisasi pandas + FeatureFactory.

---

## Hal yang sudah BENAR (konfirmasi)

- **Bug CRITICAL label realized-return: FIXED & terverifikasi** — `_lookup_future_price` kini restore urutan via `row_id` + `reset_index`; oracle multi-kota/bin acak → nilai benar.
- Imputation per-fold (tanpa look-ahead) + refit final pakai `train_full` saja.
- `concat(...).drop_duplicates()` memory bomb dihapus.
- float32 di `city_trainer` (RAM ~½), simpan model atomik (tmp+move), registry per-kota.
- Isolasi per-kota → kebocoran lintas-kota mustahil by design; ingestion DuckDB kolumnar+kompresi + inkremental (delta untuk ticks/observations).

---

## Rekomendasi prioritas (untuk Developer; auditor tidak mengubah kode)

| # | Aksi | Severity |
|---|------|----------|
| 1 | `observation_window_minutes` → ≥15 (samakan dgn kadens collector) atau hapus filter, jadikan fitur | 🔴 H1 (akurasi) |
| 2 | `walk_forward_splits` lazy/streaming (1 fold/saat), turunkan `RAM_PER_WORKER_GB`/cap workers, RAM backpressure | 🔴 H2 (memori) |
| 3 | Kurangi beban CV: cap jumlah fold / split lebih hemat, kurangi `num_boost_round` aux, vektorkan purge | 🔴 H3 (kecepatan) |
| 4 | `INSERT ... BY NAME` (cegah korupsi posisional untuk DB fresh) | 🟡 M1 |
| 5 | Drawdown → SQL window (DuckDB); vektorkan regime/sign | 🟡 M2 |
| 6 | Feature engine benar-benar inkremental (jangan re-transform full) | 🟡 M3 |
| 7 | Koreksi zona waktu fc_hourly/hours_to_resolve; cache `.bak`; bereskan MINOR/config ganda | 🟡/🟢 |

---

## Kesimpulan terhadap tujuan

Refactor per-city DuckDB **menyelesaikan blocker terbesar** dari audit sebelumnya (label rusak — kini benar; arsitektur whole-dataset 23 GB — kini per-kota). Untuk 1 tahun × 51 kota di Ryzen 5 6600U/16 GB:

- **Akurat?** Belum — `observation_window_minutes:6` vs collector 15-mnt membuang mayoritas tick (H1). Wajib diperbaiki.
- **Muat 16 GB?** Mungkin, tetapi rapuh — materialisasi semua fold walk-forward × 4–6 worker bisa tembus 16 GB untuk kota besar (H2). Perlu fold lazy + worker konservatif.
- **Lancar?** Belum — ~18k pelatihan LightGBM (43 fold × 7–8 model × 51 kota) → kemungkinan berjam-jam, jauh dari target PLAN (H3).

Perbaiki H1–H3 (dan M1) sebelum mengandalkan training 1 tahun di laptop. Setelah itu, arsitektur ini layak.

---

*Laporan auditor (Claude Opus 4.7). Tidak ada file source diubah, sesuai `docs/ROLE_AUDITOR.md`. Verifikasi: baca baris-per-baris + oracle label (PASS) + cek urutan kolom SQLite vs skema DuckDB + proyeksi skala empiris.*
