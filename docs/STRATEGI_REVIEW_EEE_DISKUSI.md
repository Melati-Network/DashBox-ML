# Review Strategis EEE — Kritik & Saran (Sintesis Diskusi)

**Penyusun:** AI Auditor (Claude Opus 4.7)
**Tanggal:** 2026-05-16
**Sifat dokumen:** Sintesis diskusi strategis/konseptual (BUKAN audit kode baris-per-baris — untuk itu lihat `docs/AUDIT_REPORT_DUCKDB_PERCITY.md`, `docs/AUDIT_REPORT_FULL_PHASE1_1.5.md`).
**Konteks:** Tanya-jawab seputar kelayakan konsep EEE, akurasi, monetisasi data, dan perbandingan dengan kompetitor (datapolymarket.com).

> Catatan kejujuran: sebagian isi adalah penilaian/opini berbasis penalaran microstructure + bukti dalam codebase/data, bukan fakta terverifikasi. Bagian yang berupa inferensi diberi label.

---

## 1. Apakah konsep EEE logis? Apakah overconfident?

**Verdict: konsepnya logis & bukan fantasi, tetapi dokumen EEE agak overconfident di 3 titik.**

Logis:
- Kategori edge-nya nyata (latency/behavioral arbitrage di pasar prediksi niche, tipis, didominasi bot, lambat menyerap observasi real-time). Ada di literatur microstructure.
- Metodologi matang: label = *realized return setelah spread* (bukan prediksi suhu), time-boxed exit, dokumen mengakui biaya 12–15% round-trip & memperingatkan "winrate 80% = overfit". Itu tanda kedewasaan.

Overconfident:
1. **Tembok biaya vs frekuensi edge diremehkan.** Harus konsisten memprediksi repricing >15%, sub-jam, melawan bot lain — konjungsi 3 syarat (besar **dan** sering **dan** lolos biaya). Lalu tetap proyeksikan "Net EV 3–6%/trade realistis" = lompatan iman.
2. **Non-stationarity diremehkan (risiko inti).** Tesis bergantung pada fungsi reaksi bot yang stabil & bisa dipelajari; padahal bot berubah, pendatang baru, dan men-trade inefisiensi itu sendiri mengikisnya.
3. **Tabel "Expected Performance" = aspirasi berbaju ramalan** (nol dukungan empiris, presisi palsu). Kontradiksi internal: khotbah anti-overfit vs angka net-EV presisi sebelum validasi.

Tambahan: 2000+ fitur auto × 9 label × target SNR-rendah = permukaan overfit raksasa. "Kombinatorik menemukan pola yang manusia tak bisa" itu sendiri kalimat overconfident.

**Sikap sehat:** perlakukan EEE sebagai **hipotesis riset ber-ekspektasi negatif/impas sampai dibuktikan** oleh paper-trade OOS bersih. Bukan delusi total, tapi narasi elegan ≠ profitabilitas.

---

## 2. Global (51 kota) vs per-kota: mana lebih akurat?

**Tidak ada pemenang mutlak — tergantung kecukupan data per kota & heterogenitas antar kota.**

- **Kota premier/volume tinggi** (NYC, London, Paris, HK, Shanghai, Seoul, Tokyo, Madrid, Singapore): **per-kota lebih akurat** (data cukup, dinamika lokal jelas, hindari scale-mixing; sejalan dokumen "Premier City Focus").
- **Kota tipis/likuiditas rendah** (denver, dallas, austin, seattle, SF, mexico-city, lucknow): **global/pooled lebih akurat** (per-kota kelaparan data → overfit).
- **Global murni** rawan scale-mixing kecuali fitur dinormalisasi (delta/z-score, bukan suhu/bin absolut).

**Rekomendasi: hybrid (partial pooling).** Model pooled dengan `city` kategorikal + fitur kontekstual ternormalisasi, **per-kota hanya untuk ~10–15 kota premier**, kalibrasi per-kota (isotonic), gating kecukupan data, dan **fallback pooled untuk kota tipis** (dispatcher saat ini tidak punya fallback → kota tipis tidak dilayani sama sekali).

**Apakah hybrid butuh refactor besar? Tidak.** Fondasi mahal (ingestion DuckDB + cache feature/label per-kota) reusable apa adanya. Hybrid = lapisan additive: pooled-trainer (baca parquet per-kota → concat → `city` kategorikal), fallback dispatcher, config routing premier-vs-pooled, opsional kalibrasi. Hitungan hari, risiko rendah. Catatan: konsolidasikan jalur pooled agar baca parquet per-kota (jangan hidupkan lagi jalur SQLite-aligner lama) — ada tech-debt dua pipeline paralel.

---

## 3. PnL realistis (90 hari, modal $1000, live)

**Jujur: belum bisa diprediksi; ekspektasi median lebih dekat ke rugi/impas.**

- Dokumen sendiri: 0–60 hari = 100% paper, 60–120 hari = 90% paper. 90 hari = **fase paper**, bukan live.
- Belum ada bukti edge (backtest OOS bersih skala penuh belum ada). Data 90 hari cacat (lubang 429 ~7 jam/hari historis, obs-window).
- Biaya round-trip ~12–15%; modal $1000 kecil → gas ~1%/trade fixed, susah diversifikasi → edge termakan.
- Angka kasar: **−20% s/d +10%/bulan, varians sangat besar** (tak beda dari noise). Skenario "kalau tervalidasi" (target dokumen, belum terbukti): beberapa % s/d ~10%/bulan di bulan bagus **dengan drawdown 15–25%**.
- Yang harus dikejar dulu **bukan** "$X/bulan" tapi **Net EV/trade, profit factor, Sharpe dari paper-trade OOS** yang stabil lintas fold & kota. Perlakukan $1000 sebagai biaya riset, bukan modal cuan.

---

## 4. Cara tuning kalau backtest/paper belum sesuai harapan

Jangan langsung utak-atik hyperparameter (cara tercepat menipu diri sendiri). Urutan lever dari **leverage tertinggi & risiko-overfit terendah**:

0. **Diagnosa dulu.** Pecah PnL (winrate, profit_factor, avg_return, max_dd) per kota & per regime. Bandingkan backtest vs paper. Tiga diagnosis beda obat: tidak ada edge / edge dimakan biaya / over-trading-salah-kalibrasi.
1. **Integritas data & label** (sering ini biangnya, bukan model).
2. **Realisme biaya/eksekusi** (perbaiki sampai backtest ≈ paper; backtest sekarang optimistis: force-exit dianggap flat, Sharpe ×√252 untuk trade sub-harian).
3. **Seleksi trade & threshold** (`net_edge`, `prob_positive` min, blok regime, filter likuiditas/spread, hold time) — knob PnL sesungguhnya.
4. **Position sizing & risk** (fractional Kelly, cap exposure, drawdown breaker).
5. **Seleksi kota** (disable kota winrate <50% / avg_return <0 selama 20+ trade — aturan dokumen).
6. **Fitur & kalibrasi** (prune fitur bocor, isotonic calibration).
7. **Hyperparameter LightGBM & cadence retrain** — paling akhir, dampak terkecil, paling rawan overfit.

**Pagar anti-tipu-diri:** kunci holdout OOS yang tidak pernah disentuh tuning; syaratkan stabilitas parameter lintas fold **dan** lintas kota; cek `std(Sharpe)/mean` tinggi → jangan deploy; sedikit parameter robust > banyak pas-pasan. Kalau setelah data+biaya beres masih tak ada expectancy positif konsisten → kesimpulan benar = **"belum ada edge"**, bukan tuning lagi.

---

## 5. Lanjut kumpul data atau jual software/data?

- **"EEE belum sempurna" = bar yang salah.** Targetnya biner: ada/tidak expectancy positif stabil lintas kota & fold. Tetapkan **kriteria go/no-go SEKARANG** (hindari sunk-cost).
- **Pisahkan 2 keputusan:** (a) jalankan collector terus = hampir selalu YA (murah ~recehan VPS, data time-series tidak bisa di-backfill, hanya appreciating); (b) investasi waktu dev ke strategi = digerbang bukti. Syarat: **beresin kualitas data dulu** supaya yang dikumpulkan usable.
- **Jual software (bot EEE):** nilai ≈ nilai edge terbukti; tanpa track record = "pipeline + LightGBM standar", nilai rendah. Kalau edge nyata, Anda tak akan mau menjualnya — naluri "jual aja" = sinyal Anda belum yakin (informasi berharga).
- **Jual data:** aset lebih menarik tapi niche & modest. Moat = **sejarah order-book yang irreproducible** + fusi bersih (cuaca↔forecast↔resolusi). Jangan jual narasi "ini bikin cuan" (sinyal negatif menekan harga); jual narasi "korpus historis unik & bersih untuk riset/backtest".

---

## 6. Jual dataset: target & harga

**Target pembeli (sempit):** quant individu/fund kecil prediction-market (pembeli paling natural; moat = sejarah yang tak bisa direkonstruksi); peneliti akademik (mau data, bayar ~nol/sitasi); pembangun bot/hobiis lain. **Bukan** hedge fund alt-data besar (kapasitas pasar kecil → uang besar tidak peduli).

**Harga 2 tahun (realistis):**
- Lisensi non-eksklusif sekali jual / pembeli: **~$500–$3.000** (condong bawah tanpa cerita PnL). Akademik: gratis–$500.
- Eksklusif: teoretis lebih tinggi, praktis hampir tak ada yang bayar untuk data niche tak-terbukti.
- **Feed langganan: ~$50–$300/bln/pelanggan** — satu-satunya jalur revenue kumulatif lumayan, tapi jadi produk kecil (uptime/support/marketing).
- Expected value total: **rendah (low-thousands kalau aktif jualan)**; near-zero kalau pasif. Best case = bisnis feed kecil, bukan windfall.

**Maksimalkan nilai:** simpan tick MENTAH (jaga opsionalitas); dokumentasikan gap transparan (trust=harga); terus kumpul (2 thn ≫ 1 thn untuk cakupan musiman); kanal = komunitas quant / Kaggle (reputasi) / outreach langsung; banyak lisensi non-eksklusif > satu eksklusif. **⚠️ Cek ToS Polymarket & lisensi sumber cuaca sebelum jual-ulang** (nuansa legal — bukan nasihat hukum).

---

## 7. Analisis kompetitor: datapolymarket.com

**Temuan:** ini pada dasarnya EEE yang sudah jadi produk komersial.
- API **sinyal mispricing live** (bukan dump historis): cuaca 44 kota, **5 ensemble** (ECMWF/GFS/ICON/JMA/UKMO — lebih dari 3 punya kita) update/menit; **crypto** BTC/ETH/XRP via Binance/Chainlink **oracle-lag** update/detik.
- Harga: gratis (3 kota) → $49,99 → $74,99 combo → **$319,99/bln Pro** (bias-corrected ensemble, resolution-probability endpoint, WebSocket, full archive). Positioning "20x lebih murah dari Bloomberg/Tardis", MCP server.

**Implikasi strategis:**
1. Konsep tervalidasi komersial — tapi sekaligus bukti **edge sedang dikomoditisasi & disebar luas** ($50–320/bln + MCP ke siapa saja) → residual edge DIY makin tipis. (Memperkuat: edge gampang sudah/sedang dikompetisi habis.)
2. Model mereka (langganan sinyal live, recurring, productized) **lebih kuat** dari plan-B "jual dump historis", dan jadi **anchor harga yang menekan** plan-B Anda.
3. Diferensiasi tersisa yang masuk akal = **arsip historis dalam (2 thn) untuk riset/backtest** — mereka gate full-archive di tier $320 & mungkin belum sedalam 2 tahun.
4. Mereka menambah **crypto/oracle-lag** (latency-arb deterministik, jauh lebih andal dari behavioral cuaca) → sinyal bahwa pemain matang pun tahu **edge cuaca-behavioral paling rapuh**; uang lebih pasti di latency-arb deterministik (kategori yang proyek ini tidak sentuh).

---

## 8. "Mereka jual sinyal ⟹ tidak untung / menggertak"?

**Setengah benar, tapi inferensinya tidak valid sepenuhnya.**

- Benar: edge besar/scalable/tahan-lama hampir tak pernah dijual murah ke publik → API $50–320/bln = bukti edge (sebagaimana dijual) **bukan** mesin uang besar; marketing "spot the gap in seconds" memang gloss.
- **Tapi "jual sinyal ⟹ fake/bluffing" salah:** ekonomi **picks-and-shovels**. Edge pasar cuaca kapasitasnya kecil (tak naik dengan modal); API langganan biaya marginal ~nol & scale tanpa batas kapasitas → **rasional menjual walau edge nyata**, justru karena tidak scalable. Vendor menang dari jumlah pelanggan, bukan persistensi alpha.
- **Bedakan:** "data/sinyal nyata" (kemungkinan iya — oracle-lag nyaris deterministik & terverifikasi) vs "Anda gampang cuan dengannya" (itu yang dioverssell). Jadi **bukan "menggertak", tapi "data riil, profitabilitas dioverssell".** Jangan over-conclude ke "tidak ada edge sama sekali".
- "Trade ATAU jual" = dikotomi palsu; pemain canggih sering dua-duanya (trading subset kapasitas-tinggi, jual sisanya).
- **Ironi yang berguna:** keberadaan vendor picks-and-shovels sukses-cukup **mendukung plan-B** (uang lebih andal di jual data/tools, bukan trading edge kecil-kapasitas) **dan** memberi anchor harga pasar nyata.

---

## 9. Mereka pakai ML atau algoritma tradisional?

**Inferensi (keyakinan: tinggi untuk crypto, sedang-tinggi untuk cuaca) — bukan fakta terverifikasi:**

- **Crypto (oracle-lag): hampir pasti TANPA ML** — aritmetika deterministik (Binance vs Chainlink + latensi oracle). Latency arbitrage murni.
- **Cuaca ("resolution probability", "bias-corrected ensemble"): statistik/forecasting probabilistik (MOS/ensemble post-processing + koreksi bias)**, paling banter ML ringan untuk koreksi bias — **bukan** ML-perilaku 2000-fitur ala EEE.

**Perbedaan konseptual kunci:** mereka memprediksi **probabilitas resolusi fisik** (apakah suhu menembus threshold) lalu bandingkan ke harga pasar; EEE mencoba memprediksi **jalur repricing perilaku bot** (jauh lebih sulit, SNR rendah). Mereka memilih jalur **lebih sederhana, robust, defensible**: kalibrasi probabilitas fundamental yang baik dari data bagus.

**Pelajaran:** jika pemain komersial yang jalan justru pakai ensemble + bias-correction (bukan ML-behavioral berat), itu menguatkan bahwa **bagian ML-behavioral EEE kemungkinan over-engineered**. Pendekatan ramping — *probabilitas fundamental akurat + kalibrasi dari data bersih* — biasanya lebih robust **dan** lebih laku.

---

## Ringkasan rekomendasi strategis

1. **Tetapkan kriteria go/no-go EEE eksplisit** (expectancy positif stabil lintas kota & fold pada OOS bersih) — hindari sunk-cost.
2. **Collector tetap jalan + beresin kualitas data** (opsi murah yang appreciating; simpan tick mentah).
3. **Jangan kejar PnL dari live di 90 hari**; ukur edge via paper-trade OOS dulu.
4. Kalau tuning: **data → biaya → seleksi trade → sizing → kota → fitur/kalibrasi → hyperparameter**, holdout OOS terkunci.
5. Pertimbangkan **arah ramping**: kalibrasi probabilitas fundamental yang baik (à la kompetitor) > ML-behavioral 2000-fitur; dan hybrid pooled+per-kota daripada per-kota murni.
6. **Monetisasi realistis = feed/dataset niche** (modest; anchor harga ~kompetitor); jangan jual narasi cuan; cek ToS/lisensi.
7. Akui jujur: edge cuaca-behavioral adalah bagian paling rapuh; latency-arb deterministik (yang tidak digarap proyek ini) jauh lebih andal — relevan untuk arah ke depan.

---

*Dokumen sintesis diskusi oleh AI Auditor (Claude Opus 4.7). Opini/penalaran strategis, bukan jaminan; angka finansial = estimasi ber-ketidakpastian tinggi. Tidak ada file source diubah.*
