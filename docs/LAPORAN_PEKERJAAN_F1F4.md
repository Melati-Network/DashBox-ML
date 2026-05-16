# Laporan Pekerjaan — Fix Forecast Issuance/Validity Time (F1–F4)

**Developer:** Kimi Code CLI  
**Tanggal:** 2026-05-16  
**Status:** Selesai, menunggu approval sebelum push GitHub  
**Test:** 78/78 pass (DashBox 24 + DashBox-ML 54)

---

## Ringkasan

Implementasi fix F1–F4 sesuai plan auditor (`PLAN_FIX_FORECAST_ISSUE_TIME.md`). Forecast kini merekam *content hash* untuk mendeteksi kapan konten forecast sebenarnya berubah, dan ML menghitung `fc_issue_time` (MIN fetched_at per hash) sebagai basis `fc_lag_hours` — menggantikan `fc_fetched_at` (waktu poll) yang imprecise.

---

## File yang Diubah

### DashBox (collector)

| File | Perubahan |
|------|-----------|
| `data/__init__.py` | SQLite `forecast_snapshots`: tambah `forecast_content_hash TEXT` + migrasi ALTER idempoten |
| `adapters/forecast_adapter.py` | Tambah `_compute_forecast_hash()` — SHA1 deterministik atas hourly temps ketiga model (round 2 desimal). `ForecastResult` field `forecast_content_hash`. Fix docstring typo ( `""` → `"""`). |
| `collector.py` | `_fetch_forecast()`: simpan `forecast_content_hash` ke INSERT. Hapus `age_hours` computation (deprecate run_hour/age_hours bogus). `fetched_at` tetap untuk latency tracking. |

### DashBox-ML (pipeline)

| File | Perubahan |
|------|-----------|
| `dashbox_ml/ingestion/duckdb_adapter.py` | DuckDB `forecast_snapshots`: tambah `forecast_content_hash VARCHAR` + migrasi ALTER idempoten |
| `dashbox_ml/features/city_engine.py` | `_query_aligned`: CTE `fc_issue` menghitung `MIN(fetched_at) OVER (PARTITION BY city, forecast_content_hash)`. SELECT `fc_issue_time` + `fc_content_hash`. `_prepare_for_factory`: row-wise COALESCE `fc_issue_time.fillna(fc_fetched_at)`, `fc_lag_hours` dari issuance, `fc_content_age_hours` soft feature baru. |
| `tests/test_ingestion.py` | Schema fixture updated untuk `forecast_content_hash` |
| `tests/test_features_duckdb.py` | 3 test baru: oracle issuance, pre-existing DuckDB migration, backward-compat COALESCE. Semua fixture schema updated. |

---

## Verifikasi per Item Plan

| Item | Status | Bukti |
|------|--------|-------|
| **F1.1** SQLite schema + migration | ✅ | `forecast_content_hash TEXT` di CREATE TABLE + `ALTER TABLE ... ADD COLUMN` idempoten |
| **F1.2** Content hash deterministik | ✅ | `_compute_forecast_hash()` rounds float ke 2 desimal, SHA1 atas tuple terurut `(hour, ecmwf, gfs, icon)` |
| **F1.3** Collector simpan hash | ✅ | INSERT ke `forecast_snapshots` includes `forecast_content_hash` |
| **F1.4** Deprecate run_hour/age_hours | ✅ | `age_hours` computation dihapus dari collector; `run_hour` tetap di DB tapi tidak dipakai sebagai fitur ML |
| **F1.5** Jangan dedupe snapshots | ✅ | Tidak ada dedupe di jalur mana pun |
| **F2.1** DuckDB schema | ✅ | `forecast_content_hash VARCHAR` di CREATE TABLE |
| **F2.2** DuckDB migration | ✅ | `ALTER TABLE ... ADD COLUMN` idempoten di `_ensure_schema` |
| **F2.3** INSERT BY NAME | ✅ | Sudah ada dari M1, kolom baru otomatis flow |
| **F3.1** CTE fc_issue_time | ✅ | `MIN(fetched_at) OVER (PARTITION BY city, forecast_content_hash)` di CTE `fc_issue` |
| **F3.2** Backward-compat COALESCE | ✅ | `fc_issue_time.fillna(fc_fetched_at)` — data historis NULL hash tetap compute lag dari fetched_at |
| **F3.3** fc_lag dari issuance | ✅ | `fc_lag_hours = (timestamp - fc_issue_time_coalesced) / 3600` |
| **F3.4** fc_content_age_hours | ✅ | Fitur soft baru, menggantikan `fc_age_hours` bogus |
| **F4.1** Oracle issuance | ✅ | Test `test_fc_issue_time_oracle`: 3 snapshot hash=A → issue_time=t0, lag=1,4,7h monoton; snapshot hash=B → issue_time=t9, lag=1h |
| **F4.2** Parity baris | ✅ | Oracle asserts `len(df) == 4` (tidak ada dedupe) |
| **F4.3** Pre-existing DuckDB | ✅ | Test `test_fc_preexisting_duckdb_migration`: ingest ke DB lama tanpa kolom → migrasi ALTER jalan → query tidak crash |
| **F4.4** Backward-compat 0 NaN | ✅ | Test `test_fc_lag_rowwise_coalesce`: NULL hash → lag computed dari fetched_at, 0 NaN |

---

## Pelajaran dari G1–G3 Diterapkan

1. **Tanpa dedupe** — ASOF join sudah menangani duplikat; tidak ada `drop_duplicates` di jalur tick.
2. **Migrasi idempoten lintas repo** — SQLite + DuckDB ALTER TABLE, `INSERT ... BY NAME`, parsing UTC eksplisit.
3. **Row-wise COALESCE** — `fillna()` per-baris, bukan column-level branch.
4. **Test berbasis DB pra-eksisting** — `test_fc_preexisting_duckdb_migration` membuat DB lama via `_ensure_schema` + `DROP COLUMN`.

---

## Test Results

```
DashBox:     24/24 pass
DashBox-ML:  54/54 pass
Total:       78/78 pass
```

---

## Deploy Checklist (saat redeploy VPS)

1. Build + push image collector (baru menyimpan `forecast_content_hash`)
2. Stop/start container
3. **Satu pass ingestion** (`run_ingestion`) — migrasi DuckDB ALTER TABLE jalan untuk semua `.duckdb`
4. Feature engine → labels → training pipeline

> **Catatan:** Data historis (sebelum redeploy) `forecast_content_hash=NULL` → `fc_lag_hours` fallback ke `fc_fetched_at` (perilaku lama). Data baru post-deploy pertama kali mendapat content hash sejati.

---

## Tindakan yang Dilarang (dipatuhi)

- ❌ Dedupe baris tick/aligned — **tidak dilakukan**
- ❌ Dedupe/menghapus baris `forecast_snapshots` — **tidak dilakukan**
- ❌ Hapus kolom lama (run_hour, age_hours, fc_fetched_at) — **tetap ada untuk backward-compat**

---

*Siap untuk re-audit. Jangan push ke GitHub sebelum approval.*
