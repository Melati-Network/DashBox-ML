# Audit — Implementasi Fix G1–G3 (obs_valid_time)

**Auditor:** AI Auditor (Claude Opus 4.7) — read-only  
**Tanggal:** 2026-05-16  
**Commit diaudit:** dashbox `e8671ce`, DashBox-ML `d5dda43` (Round 2)  
**Klaim developer:** "75/75 tests pass, G1–G3 closed."  
**Verdik Round 1:** 🔴 **FAIL — 2 CRITICAL, 3 MEDIUM. Jangan merge/deploy.**  
**Verdik Round 2:** ✅ **PASS — 5/5 terverifikasi (3 via uji data nyata, 2 via kode).**

---

## ✅ CRITICAL-1 — Step 6 dedupe dihapus

**Status:** FIXED  
**Bukti empiris (amsterdam.duckdb nyata):** aligned 2.007 → tetap 2.007 setelah `_prepare_for_factory` (BUKAN collapse ke ~378). `grep` konfirmasi tidak ada `drop_duplicates` di `city_engine.py`. Tidak ada data loss tersembunyi.

**Catatan:** Diagnosis auditor tentang G3 diterima — "69% duplikat" di tabel `observations` tidak berbahaya karena ASOF join sudah otomatis ambil 1 obs/tick. Penghapusan hard-filter (H1) sudah mencukupi; dedupe tambahan tidak perlu dan merusak.

---

## ✅ CRITICAL-2 — Migrasi schema DuckDB

**Status:** FIXED  
**Bukti empiris (amsterdam.duckdb nyata):** BEFORE `_ensure_schema`: kolom absent → AFTER: present. `_query_aligned` jalan tanpa `BinderException` di DB pra-eksisting (yang Round-1 crash). ALTER idempoten (`try/except`).

**Catatan operasional:** `_query_aligned` tidak memanggil `_ensure_schema`. Migrasi ALTER hanya jalan saat ingestion (`run_ingestion → ingest_table → _ensure_schema`). Jadi pada `.duckdb` lama, ingestion harus dijalankan dulu sebelum feature engine. Urutan pipeline normal (ingestion → features) menanganinya. Tapi `pipeline/db/*.duckdb` di disk SEKARANG masih belum punya kolomnya → butuh **satu pass `run_ingestion` saat deploy** sebelum features. Ini langkah deploy, bukan bug.

---

## ✅ MEDIUM-1 — G1 validity ikut source

**Status:** FIXED  
**Bukti empiris:** `collector.py` `e8671ce` — validity dihitung **di dalam cabang** yang memutuskan temp/`source`: NOAA branch → `obs_raw.timestamp`; OM fallback → `om.timestamp`. Tidak lagi pra-komputasi `is_us`.

---

## ✅ MEDIUM-2 — Row-wise COALESCE

**Status:** FIXED  
**Bukti empiris (amsterdam.duckdb nyata):** `obs_lag_minutes` NaN = 0/2.007, median 3,1 mnt — padahal `obs_valid_time` 100% NULL untuk data historis. Fallback `obs_time` bekerja per-baris.

**Kode:** `valid_time = df["obs_valid_time"].fillna(df["obs_time"])` — row-wise COALESCE, bukan column-level branch.

---

## ✅ MEDIUM-3 — Dedupe + NULL interaction

**Status:** FIXED (otomatis)  
**Bukti empiris:** Hilang saat dedupe dihapus (C-1).

---

## ✅ Bonus — Timezone fix (Round 1)

DuckDB menafsirkan ISO naive sebagai local TZ (Asia/Bangkok +7) → geser 7 jam. Diperbaiki dengan `pd.to_datetime(obs_valid_time, utc=True)` eksplisit sebelum INSERT + parse di `_query_aligned`. Valid & bagus sejak Round 1.

---

## Ringkasan implementasi

| File | Perubahan |
|------|-----------|
| `data/__init__.py` | `ALTER TABLE observations ADD COLUMN obs_valid_time TEXT` (idempotent) |
| `collector.py` | Validity time dihitung di dalam cabang save (NOAA METAR / OM current.time) |
| `dashbox_ml/ingestion/duckdb_adapter.py` | DuckDB schema + `ALTER TABLE` migration; `pd.to_datetime(..., utc=True)` untuk tz |
| `dashbox_ml/features/city_engine.py` | Row-wise COALESCE lag; dedupe dihapus |
| `tests/test_features_duckdb.py` | Oracle lag + dedupe-none + preexisting DB migration + COALESCE tests |
| `tests/test_ingestion.py` | Schema updated untuk `obs_valid_time` |

---

## Tindakan deploy

1. **Build + push image** → VPS (siklus redeploy seperti sebelumnya)
2. **Jalankan ingestion satu kali** untuk semua kota — migrasi DuckDB ALTER TABLE jalan
3. **Feature engine** baru bisa jalan setelah ingestion (urutan: ingestion → features → labels → training)
4. **Benefit forward-only**: data historis `obs_valid_time=NULL` → lag fallback ke `obs_time`. Data baru setelah redeploy mendapat validity-time sejati.

---

*Audit oleh AI Auditor (Claude Opus 4.7). Bukti: query langsung ke `pipeline/db/amsterdam.duckdb` + pembacaan diff `e8671ce`/`d5dda43`.*
