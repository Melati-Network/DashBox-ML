# Edge Investigation — apakah ada hubungan `waktu × forecast × observasi → harga` yang bisa dipanen m1–m8?

> **Status:** Bukti awal (2026-05-19), data ~3,5 hari kalender.
> **Bukan klaim performa** — *plumbing/diagnostic only* (aturan D10/D20).
> Semua angka & chart di sini **reproducible** dari `data/raw/*.db` melalui
> `scripts/generate_doc_charts.py`.

## Pertanyaan inti

Apakah **rantai 4 variabel** ini benar-benar ada di data, dan apakah
m1–m8 bisa menyingkapnya?

```mermaid
flowchart LR
    F["forecast<br/>(ramalan)"] --> O["observasi<br/>(suhu asli)"]
    O --> W["winning bin<br/>(kotak pemenang)"]
    T["waktu"] --> P["harga pasar"]
    F --> P
    W --> P
    classDef sig fill:#E3F2FD,stroke:#1565C0,color:#000
    classDef out fill:#E8F5E9,stroke:#2E7D32,color:#000
    classDef pri fill:#FFF3E0,stroke:#FB8C00,color:#000
    class F,T sig
    class O,W out
    class P pri
```

> **Mimpinya:** forecast akurat → kita tahu pemenang lebih awal → pasar
> belum sadar → kita masuk murah → resolve → untung.
> **Edge = `P(outcome | forecast, time) − market_price`**, tradable
> sebelum resolusi dengan likuiditas riil.

## Denominator jujur

| | Nilai |
|---|---|
| Kota dipantau | **51** |
| Rentang observasi | **2026-05-15 → 2026-05-18** = ~3,5 hari kalender |
| Market terselesaikan (label) | **147 total** (~3/kota) — sangat berkorelasi |
| Total tick berkuotasi | **~1,01 juta** |

3,5 hari, **bukan 80**. Maka **angka apa pun di sini tidak boleh disebut
"performa"** — yang bisa kita tunjukkan = *apakah mekanisme rantainya
wujud*, bukan seberapa besar/stabil edge-nya.

---

## Kaki 1 · forecast → observasi (kebenaran cuaca)

![Skill ramalan cuaca](charts/forecast_skill.png)

**Verdikt: KUAT.** Median error **0,20 °C**; 83 % market meleset
≤ 1 °C dari suhu sebenarnya. Hanya ~7 % yang meleset > 2 °C. Forecast
multi-model (ECMWF + GFS + ICON) **menentukan winning bin** untuk
mayoritas market.

## Kaki 2 · observasi → outcome (struktur pasar)

![Roulette, bukan tangga](charts/one_hot_resolution.png)

**Verdikt: deterministik & "satu pemenang saja".** Suhu aktual jatuh di
satu bin → bin itu menang (≈ 0,999). **Semua bin lain — di atas atau di
bawah — jadi ≈ 0.** Ini *bukan* pasar tangga ("≥ X °C"). Implikasi:
"impossible bin" = bin **non-pemenang** = harga YES menuju 0, **NO
menuju 1**.

## Kaki 3 · waktu × forecast → harga (KAKI EDGE — di sinilah masalahnya)

### 3.1 · Papan taruhan hampir selalu kosong

![Dead-quote share per kota](charts/deadquote_share.png)

Dari ~1,01 juta tick berkuotasi di 51 kota:

- **~79 % adalah dead-quote** — `bid ≤ 0,02 ∧ ask ≥ 0,98`, papan kosong
  dengan spread maksimal. `mid = (bid+ask)/2 = 0,50` di sini adalah
  **artefak**, *bukan* harga.
- Hanya **~12,5 %** quote yang **LIVE/tradable** (spread ≤ 10¢, tidak
  terpaku di ekstrem). Kota terbaik pun ~16 %.
- `edge_events_detected` (penghitung edge milik collector) = **0**
  di seluruh 147 market.

### 3.2 · Dan saat harga sungguhan muncul, sudah terlambat

![Price trajectory London HIGH 2026-05-16](charts/price_trajectory_london_2026-05-16.png)

London HIGH 2026-05-16, pemenang bin 15 (suhu aktual 14,0 °C, forecast
meleset hanya 0 °C):

- **T-24j sampai ~T-2j:** papan kosong di `0,01/0,99`. *Tidak* tradable.
- **~T-2j (11:22 → 13:04, ~90 menit):** *price discovery* — mid melompat
  `0,38 → 0,65 → 0,69 → 0,84 → 0,96`. **Persis saat suhu maksimum
  sedang terjadi** (peak_hour ~13–15).
- **T-0:** settled `1,00`.

> **Inti masalah:** saat model **mau** yakin (forecast terkunci T-24j),
> **tidak ada book**. Saat book **hidup**, suhu **sudah hampir
> ketahuan**. Celah yang seharusnya dipanen oleh model outcome
> price-exogenous (m1) **nyaris tidak ada dalam bentuk tradable** di
> sampel ini.

---

## Apa artinya untuk m1–m8

| Pertanyaan | Jawaban jujur |
|---|---|
| Bisakah model **menebak winning bin**? | **Ya** — sinyal forecast → outcome nyata & low-noise. m1 (price-free, label suhu) **bisa** mempelajarinya. |
| Apakah menebak winning bin = profit? | **Tidak otomatis.** Pasar **juga** menebaknya benar saat liquid → selisih (edge) tipis. |
| Kalau ada uang, di mana? | Bukan di model "tebak suhu" (price-exogenous), **tapi di pola perilaku pasar di window 90 menit itu**: model return/microstructure m3/m4/m5/m8 + sinyal L2 D18. |

Konsisten dengan **EEE thesis**: ini bukan sistem ramal cuaca, ini mesin
cari salah-harga. Bukti awal **memperkuat** tesis tersebut — bagian
gampang (forecast) sudah dijawab; uang (kalau ada) **bukan di situ**.

## Kenapa tetap perlu D6 (~80 hari market-coverage)

Bukan untuk membuktikan skill forecast — itu **sudah jelas dalam 3,5
hari**. 80 hari dibutuhkan untuk menjawab **satu pertanyaan terbuka**
yang dimunculkan kaki 3:

> *Apakah ada celah forecast-vs-harga yang **tradable**, dengan
> **likuiditas cukup**, **cukup sering**, dan **cukup stabil**, untuk
> menutup biaya — di window 90 menit atau lainnya?*

Bukti 3,5 hari condong **pesimis untuk edge model-outcome** dan
mengarahkan perburuan ke **mikrostruktur**. Itu persis tugas D6 (volume)
+ [D20](DEVELOPER_DEBT.md) — *day-30 pre-registered diagnostic + regime
half-life probe* (cari §D20 di dokumen tersebut).

## Risiko higiene data (perlu disiplin di seluruh pipeline)

`mid = (bid+ask)/2` **naif** menghasilkan **0,500 palsu di ~79 % tick**
(papan kosong). Kalau itu masuk ke model, model belajar artefak.

- `is_dead_quote` di **D15** ada untuk alasan ini — datanya **memvalidasi**.
- **Setiap** path fitur/model **harus** memfilter dead-quote. Layak jadi
  assertion audit eksplisit (kandidat sub-temuan D20).

## Reproduksi

```bash
pip install -r requirements-docs.txt
python scripts/generate_doc_charts.py
```

Script membaca `data/raw/*.db` (read-only), menulis ulang
`docs/charts/*.png`. Re-run setiap kali data berubah.

## Cross-refs

Semua merujuk ke section di [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md)
(cari `## D<NN>`):

- **D4** — firewall harga (m1 outcome vs m3/4/5/8 return).
- **D10** — aturan tidak-quote-performa (`<D6`/synthetic = plumbing only).
- **D18** — sinyal turunan (L2 / NO / midday / obs-provenance).
- **D20** — day-30 pre-registered diagnostic + regime half-life probe.
- Strategi/thesis: [EEE v1.3](EEE_v1.3.md).
