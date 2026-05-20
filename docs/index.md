# DashBox-ML — Documentation

Ini adalah situs dokumentasi internal **DashBox-ML** (Edge Extraction
Engine). Berisi *as-built architecture*, *tracked debt*, *strategi*,
*operations*, dan *edge investigation*.

> **Status proyek (per 2026-05-21):** menunggu **D6** (≥ ~80 hari
> market-coverage; ≈ 2026-08-03). **Nothing here is performance-validated**
> until D6 — aturan D10 / D20. Protokol day-30 diagnostic
> ([D20](D20_PROTOCOL.md)) sudah terkunci hari ini; fires ≈ 2026-06-18.

## Mulai dari mana?

| Anda ingin… | Mulai di |
|---|---|
| Memahami **arsitektur** pipa data → keputusan | [Architecture](ARCHITECTURE.md) |
| Melihat **bukti** apakah edge ada di data | [Edge investigation](EDGE_INVESTIGATION.md) |
| Mengerti **apa yang model pelajari** & dari mana | [Parameter](parameter.md) |
| Membaca **strategi/north-star** | [Strategy — EEE v1.3](EEE_v1.3.md) |
| Melihat **hutang teknis & urutan kerja** | [Tracked debt](DEVELOPER_DEBT.md) · [Execution plan](DEVELOPER_DEBT_PLAN.md) |
| Membaca **protokol day-30 yang terkunci** | [D20 protocol](D20_PROTOCOL.md) |
| Menjalankan **GATE / weekly ops** | [Weekly maintenance](WEEKLY_MAINTENANCE.md) |
| Mengenal **role** auditor vs developer | [Auditor](ROLE_AUDITOR.md) · [Developer](ROLE_DEVELOPER.md) |

## Aturan tetap (jangan dilanggar)

1. **Numbers from < D6 / synthetic data = plumbing proof only.** Tidak
   pernah dikutip sebagai performa.
2. **Auditor read-only** di collector; **Developer** boleh ubah kode.
3. **Audit standing rule:** menambah lebar fitur pada data < D6 = overfit
   / nol nilai tervalidasi.
4. Setiap commit ke `main` mengikuti workflow branch → push → ff-merge.

## Reproduksi chart

Chart di [Edge investigation](EDGE_INVESTIGATION.md) di-generate
deterministik dari database read-only:

```bash
pip install -r requirements-docs.txt
python scripts/generate_doc_charts.py
```

## Build situs ini secara lokal

```bash
pip install -r requirements-docs.txt
mkdocs serve   # preview di http://127.0.0.1:8000
mkdocs build   # output statis ke site/
```
