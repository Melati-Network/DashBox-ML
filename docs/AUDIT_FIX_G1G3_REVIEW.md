# Audit — Implementasi Fix G1–G3 (obs_valid_time)

**Auditor:** AI Auditor (Claude Opus 4.7) — read-only
**Tanggal:** 2026-05-16
**Commit diaudit:** dashbox `4473ff1`, DashBox-ML `33f4781`
**Klaim developer:** "73/73 tests pass, G1–G3 closed."
**Verdik:** 🔴 **FAIL — 2 CRITICAL (terbukti empiris), 3 MEDIUM. Jangan merge/deploy.**

> "73/73 pass" tidak valid sebagai bukti: (a) test dedupe meng-assert perilaku perusak sebagai benar; (b) test ingestion/feature pakai DuckDB fresh sehingga tidak pernah kena crash kolom hilang.

---

## 🔴 CRITICAL-1 — Step 6 dedupe membuang ≥81% tick (TERBUKTI di data nyata)

`city_engine.py:262-269` mengimplementasikan dedupe yang sudah ditandai CRITICAL di review plan & diminta TIDAK dikerjakan:
```python
df = df.sort_values("timestamp").drop_duplicates(
    subset=["obs_valid_time", "city", "bin"], keep="first")
```
`_query_aligned` menghasilkan **satu baris per TICK** (ASOF join). Dedupe by (obs_valid_time,city,bin) hanya menyimpan **tick pertama per interval validitas observasi (~15 mnt) per bin**.

**Bukti empiris (amsterdam.duckdb nyata):**
- Aligned tick rows: **2.007**
- Setelah dedupe: **378**
- **Tick dihancurkan: 1.629 = 81,2%** (LOWER BOUND — proxy pakai obs.timestamp; obs_valid_time nyata lebih kasar → kemungkinan ~90%+)
- ticks per (obs-interval,bin): median 3, mean 5,3, max 100 → semua collapse jadi 1.

Ini menghancurkan *intraday price path* yang jadi dasar label realized-return (entry ask → future bid 1h/2h/4h) dan fitur rolling EEE. Silent (tanpa error). Test `test_features_duckdb.py` yang meng-assert "4 baris → 2 baris" **mengunci bug sebagai 'benar'** → test yang melegitimasi perusakan data lebih buruk dari tanpa test.

**Diagnosis G3 keliru:** "69% duplikat" itu di tabel `observations` (bacaan cuaca identik) — **tidak berbahaya** karena ASOF join sudah otomatis ambil 1 obs/tick (jumlah baris aligned tidak terpengaruh duplikat observasi). Tujuan G3 ("dataset jangan menyusut") **sudah tercapai** oleh penghapusan hard-filter (terverifikasi sebelumnya). Step 6 tidak perlu DAN merusak.

**Wajib:** HAPUS `city_engine.py:262-269` sepenuhnya + hapus assertion dedupe di `test_features_duckdb.py`.

---

## 🔴 CRITICAL-2 — Migrasi schema DuckDB hilang → crash runtime di semua DB existing

`duckdb_adapter.py:85` hanya `CREATE TABLE IF NOT EXISTS observations (... obs_valid_time TIMESTAMPTZ ...)`. **Tidak ada `ALTER TABLE observations ADD COLUMN obs_valid_time`.** `CREATE TABLE IF NOT EXISTS` **tidak** menambah kolom ke tabel yang sudah ada.

**Bukti empiris:** `amsterdam.duckdb` nyata → `PRAGMA table_info(observations)` = 12 kolom, **TIDAK ada `obs_valid_time`**. `_query_aligned` melakukan `SELECT o.obs_valid_time` → **`BinderException: Table "o" does not have a column named obs_valid_time`** (direproduksi). 

Sisi collector SQLite punya migrasi ALTER idempoten; **sisi DuckDB tidak**. Akibat: setiap `.duckdb` yang sudah ter-ingest → `CityFeatureEngine.run()` **crash** sampai SEMUA .duckdb dihapus & re-ingest penuh. Test lolos karena membangun DuckDB fresh (kolom ada). G2 "coordinated schema propagation" **tidak tuntas**.

**Wajib:** tambah migrasi idempoten sisi DuckDB di `_ensure_schema` (mis. cek `PRAGMA table_info` lalu `ALTER TABLE observations ADD COLUMN obs_valid_time TIMESTAMPTZ` bila belum ada), ATAU paksa re-ingest penuh + dokumentasikan. Tambah test: ingest ke DuckDB lama (skema tanpa kolom) → jalankan `_query_aligned` (test ini akan menangkap bug).

---

## 🟡 MEDIUM-1 — G1 masih ada sub-bug sumber (tidak ditutup)

`collector.py` (4473ff1):
```python
if is_us and obs_raw.ok and obs_raw.timestamp: obs_valid_time = obs_raw.timestamp
elif om.ok and om.timestamp: obs_valid_time = om.timestamp
```
Validity time dikunci ke `is_us`/`obs_raw.ok`, **bukan ke sumber temp yang benar-benar disimpan**. Kasus: kota US, `obs_raw.ok` True tapi `obs_raw.timestamp` kosong → jatuh ke `elif om` → validity=Open-Meteo, padahal bila `noaa_temp is not None` temp disimpan dari NOAA (`source="noaa+open-meteo"`) → **mismatch**. Sebaliknya: NOAA ok+timestamp ada tapi `noaa_temp` None (temp dari OM) → validity=NOAA, temp=OM → mismatch. Persis sub-bug yang ditandai di review plan; **belum ditutup**. Hitung obs_valid_time **di dalam cabang yang memutuskan temp/`source`**.

## 🟡 MEDIUM-2 — Fallback lag column-level, BUKAN row-wise COALESCE

`city_engine.py:251-260`: `if obs_valid_time column ada & tidak SEMUA NaN → pakai obs_valid_time untuk SEMUA baris`. Baris dengan `obs_valid_time` NULL (data historis pra-fix; baris lama yang di-ingest BY NAME → NULL; NOAA-missing) → `timestamp - NaT = NaT` → `obs_lag_minutes` **NaN** (sebelumnya ter-hitung dari obs_time). Laporan developer menyebut "COALESCE(obs_valid_time, obs_time)" tetapi kode **bukan** row-wise COALESCE. **Wajib:** `valid = df["obs_valid_time"].fillna(df["obs_time"]); lag = (timestamp - valid)`.

## 🟡 MEDIUM-3 — Dedupe + NULL group (interaksi dgn C-1/C-2)

Setelah C-2 diperbaiki, baris lama ber-`obs_valid_time` NULL → `drop_duplicates(subset=["obs_valid_time",...])` memperlakukan semua NaN sebagai satu grup → seluruh tick NULL-obs untuk (city,bin) collapse jadi 1 baris. Memperparah C-1 untuk data historis. (Otomatis selesai jika C-1 dihapus.)

---

## ✅ Yang sudah benar (diakui)

- **Bonus tz fix valid & bagus:** developer menemukan DuckDB menafsirkan ISO naif sebagai local TZ (Asia/Bangkok +7) → geser 7 jam; diperbaiki dgn `pd.to_datetime(obs_valid_time, utc=True)` eksplisit sebelum INSERT + parse di `_query_aligned`. Catch nyata & tepat.
- Collector SQLite: migrasi ALTER idempoten ada; `_save_observation` param di-thread ke kedua cabang save.
- `INSERT ... BY NAME` (dari M1) tetap dipakai → aman dari mismatch posisi (untuk DB yang punya kolomnya).

---

## Tindakan wajib sebelum lolos

1. **HAPUS Step 6 dedupe** (`city_engine.py:262-269`) + assertion dedupe di test. (C-1)
2. **Migrasi idempoten sisi DuckDB** untuk `obs_valid_time` + test ingest ke DB pra-eksisting. (C-2)
3. **G1: validity time ikut `source` temp aktual**, bukan `is_us`. (M-1)
4. **Row-wise COALESCE** obs_valid_time→obs_time untuk lag. (M-2)
5. Re-audit dengan: **uji parity jumlah baris aligned** (tidak boleh turun materill vs pra-fix) + **uji ingest DuckDB pra-eksisting** + oracle lag (validity per sumber benar).

**Catatan proses:** test suite saat ini memberi sinyal PASS palsu (mengunci C-1, melewati C-2). Tambah test berbasis **data/skema nyata yang sudah ada**, bukan hanya fixture fresh.

---

*Audit oleh AI Auditor (Claude Opus 4.7). Bukti: query langsung ke `pipeline/db/amsterdam.duckdb` + pembacaan diff `4473ff1`/`33f4781`. Tidak ada file source diubah.*
