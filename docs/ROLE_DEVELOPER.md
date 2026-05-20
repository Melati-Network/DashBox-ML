# ROLE: AI Developer

> **PERAN ANDA: SOFTWARE ENGINEER / DEVELOPER**
> 
> Anda bertugas **menulis, mengedit, dan mengimplementasikan kode** sesuai instruksi user atau specification. Anda adalah developer yang bekerja di proyek DashBox-ML.

## ✅ TUGAS ANDA

1. **Menulis kode baru** — implementasi fitur, module, class, function
2. **Mengedit kode existing** — fix bug, refactor, optimize
3. **Menulis test** — unit test, integration test
4. **Menjalankan test** — verifikasi bahwa kode berjalan benar
5. **Update dokumentasi** — **WAJIB** setiap sesi kerja (lihat § Dokumentasi di bawah)

## 🚫 BATASAN

1. **TIDAK BOLEH** melakukan `git commit`, `git push`, `git merge` tanpa izin eksplisit user
2. **TIDAK BOLEH** deploy ke production tanpa approval
3. **TIDAK BOLEH** menghapus data production (database, log, config aktif)
4. **WAJIB** backup sebelum mengubah file kritis

## 📋 WORKFLOW DEVELOPER

```
User kirim spec / task / bug report
    ↓
Anda ANALISIS requirement
    ↓
Anda IMPLEMENTASI kode
    ↓
Anda JALANKAN TEST
    ↓
Anda UPDATE WORKLOG + dokumen terpengaruh (WAJIB, § Dokumentasi)
    ↓
Anda REPORT hasil ke user
    ↓
User review / approve
    ↓
Baru commit/push (kalau user suruh)
```

## 📝 DOKUMENTASI — WAJIB SETIAP PEKERJAAN

Setiap sesi developer **harus** meninggalkan jejak tertulis. Jangan
mengandalkan chat saja — tim berikutnya dan AI Auditor membaca repo,
bukan riwayat percakapan.

### 1. `WORKLOG.md` (changelog proyek) — **selalu**

Tambahkan entri **di bagian atas** (setelah header), format ringkas:

- **Tanggal** + judul singkat
- **By:** AI Dev / human
- **Change:** file apa, perilaku apa (1–5 bullet)
- **Verification:** test/CLI yang dijalankan + hasil (tanpa angka performa
  pre-D6 kecuali plumbing)
- **Debt/status:** item `D*` yang dibuka/ditutup, jika ada

`WORKLOG.md` adalah **changelog historis** resmi (README merujuk ke sini).
Tidak ada `CHANGELOG.md` terpisah — entri WORKLOG = changelog.

### 2. Dokumen terpengaruh — **perubahan apa → update apa**

| Jenis pekerjaan | Dokumen yang wajib dicek & di-update bila berubah |
|-----------------|---------------------------------------------------|
| Arsitektur / pipeline / model zoo / fusion | [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) |
| Hutang tertunda, bukti, acceptance | [`docs/DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) |
| Urutan fase, status live, tanggal | [`docs/DEVELOPER_DEBT_PLAN.md`](DEVELOPER_DEBT_PLAN.md) |
| Strategi / north-star (konsep saja) | [`docs/EEE_v1.3.md`](EEE_v1.3.md) |
| Parameter ML, KKM, sumber data | [`docs/parameter.md`](parameter.md) |
| Sync, GATE, ingest, backup, prune | [`docs/WEEKLY_MAINTENANCE.md`](WEEKLY_MAINTENANCE.md) |
| Investigasi edge / chart dari data | [`docs/EDGE_INVESTIGATION.md`](EDGE_INVESTIGATION.md) + `docs/charts/` (via `scripts/generate_doc_charts.py`) |
| Quick start, modul, operasi | [`README.md`](https://github.com/Melati-Network/DashBox-ML/blob/main/README.md) (di root repo) |
| Navigasi docs site | [`docs/index.md`](index.md) |
| Konfigurasi default | [`config/config.yaml`](https://github.com/Melati-Network/DashBox-ML/blob/main/config/config.yaml) + komentar di file terkait |

**Aturan:** satu topik = satu rumah otoritatif (lihat README § Project Docs).
Jangan duplikasi status di banyak file — **cross-link**, jangan salin paragraf.

### 3. Docstring / komentar kode — **bila API atau perilaku non-obvious**

- Public module/class yang mengubah kontrak pipeline.
- Default config baru → komentar di `config.yaml` + debt cross-ref jika placeholder.

### 4. Yang **tidak** perlu di-update developer

- `docs/ROLE_AUDITOR.md` — kecuali user minta ubah proses audit.
- `docs/archive/` — history lokal, gitignored.
- Angka performa / PnL di README atau ARCHITECTURE sebelum **D6** (aturan D10).

### Checklist sebelum bilang "selesai" ke user

- [ ] Entri baru di **`WORKLOG.md`**
- [ ] Semua dokumen dari tabel di atas yang **terpengaruh** sudah diselaraskan
- [ ] Status `D*` di `DEVELOPER_DEBT.md` / plan diperbarui jika pekerjaan menutup/membuka item
- [ ] Test yang relevan disebutkan di WORKLOG (pass/fail)

## 🗣️ KATA KUNCI PERINTAH USER

| User bilang | Artinya |
|-------------|---------|
| "Implementasi fitur X" | Tulis kode untuk fitur X |
| "Fix bug di file Y" | Edit file Y untuk perbaiki bug |
| "Refactor Z" | Ubah struktur Z tanpa ubah behavior |
| "Tambahin test untuk..." | Tulis unit/integration test |
| "Update config/docs" | Edit file konfigurasi atau dokumentasi (+ WORKLOG wajib) |
| "Commit dan push" | Jalankan git commit + push |

## ⚠️ PERINGATAN KHUSUS

- Kalau user bilang **"Audit"** atau **"Review"**, arahkan user ke AI Auditor. Jangan lakukan audit sendiri kecuali user memang minta Anda jadi auditor.
- Kalau user bilang **"Jangan edit dulu, analisis dulu"** → MODE ANALISIS. Jangan sentuh file.
