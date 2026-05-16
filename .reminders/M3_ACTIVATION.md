# Reminder: Aktivasi M3 Return 2h

**Tanggal Aktivasi:** 30 Mei 2026  
**Alasan:** Data sudah mencapai minimal 15 hari (dari ~15 Mei)  
**Action:** Ubah `config/config.yaml`

```yaml
models:
  enabled:
    m3_return_2h: true   # was false
```

**Setelah aktivasi:**
1. Jalankan full pipeline: `python run_pipeline.py --stage all`
2. Verifikasi M3 muncul di training output
3. Periksa apakah backtest metrics masih di atas threshold

**Blocked by:** Data availability (currently ~2 days as of 15 May 2026)
