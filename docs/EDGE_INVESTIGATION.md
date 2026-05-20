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

### 3.3 · NO-side: peluang sebenarnya di boundary bins (refinement 2026-05-20)

> **Refinement penting yang muncul dari pertanyaan auditor 2026-05-20.**
> Diskusi §3.1–3.2 fokus pada YES-side bin pemenang — di sana edge
> tipis. Probe NO-side pada market yang sama menunjukkan **gambar yang
> berbeda**: NO pada *boundary bins* (dekat-tapi-bukan-pemenang)
> **murah, dalam, dan menguntungkan kalau resolusi memang ke pemenang
> lain**.

![NO-side per bin](charts/no_side_opportunity.png)

Konteks: market 11 bin → 1 pemenang → **10 bin kalah** → setiap NO bin
kalah menuju 1,00 saat resolve. Tapi tidak semua 10 bin bisa
ditradingkan:

| Kategori bin | Contoh (winner=15) | NO ASK termurah | Verdikt |
|---|---|---|---|
| **Boundary** (dekat pemenang) | bin 13, 14, 16 | **0,42–0,71** · depth $1,4k–$2,3k | ✅ **edge nyata** (+40 % s/d +138 %) |
| **Impossible ringan** | bin 12, 17 | 0,96–0,98 | ⚠️ margin tipis (2–4 %), mungkin tertelan fee |
| **Impossible jauh** | bin 10, 11, 18, 19, 20 | ❌ tidak ada NO book | tidak tradable |
| **Pemenang** | bin 15 | NO menuju 0 — **JANGAN beli NO** | trap |

**Highlight bin 14:** NO @ 0,42, depth $1.480 → resolve 1,00 = **+138 %**
untuk 1 trade <24 jam. Bin 16 (+52 %, depth $2.292) dan bin 13 (+40 %,
depth $1.435) berikutnya. Total ~$5.200 depth lintas 3 bin di 1 market
ini.

#### Caveat (jangan ditarik jadi "pasti profit")

Kenapa NO bin 14 dihargai 0,42? Karena pasar **sendiri** tidak yakin
bin 14 atau 15 yang menang — suhu aktual 14,0 °C **persis di batas**
bin 14 / 15. Pasar memberi peluang 58 % bin 14 menang, dan itu **bukan
harga goblok** — itu **estimasi yang masuk akal** atas ketidakpastian
riil. ML hanya untung kalau **lebih tajam dari pasar** membedakan
bin 14 vs 15 (selisih 0,4 °C). Sumber ketajaman yang mungkin:

| Sumber edge | Realistik di DashBox? |
|---|---|
| Aggregasi forecast multi-model lebih halus | ❓ pasar mungkin juga aggregat ECMWF+GFS+ICON |
| Latency observasi suhu real-time | ⚠️ speed game, bukan ML game murni |
| Microstructure (kenali bot mispricing) | ⚠️ m3/m4/m5/m8 + L2 D18 — belum tervalidasi |
| Data lokal yang pasar tidak punya | ❓ kalau ada, ini moat asli |

Kalau model **tidak** lebih tajam, NO 0,42 berarti EV ≈ 0 — pasar
sudah benar.

#### Apa yang berubah dari kesimpulan §3.1–3.2

- ❌ **"10× lebih banyak peluang dari 10 bin kalah"** — kelebihan;
  hanya ~3 boundary bins yang punya NO book tradable. Bin impossible
  jauh **tidak punya book** (tidak ada yang quote kedua sisi kepastian).
- ✅ **"NO-side punya peluang lebih banyak daripada YES-side winner"**
  — **benar**, ~3× bukan 10×. Margin & depth jauh lebih sehat.
- 🎯 **Strategi yang konsisten dengan bukti**: fokus **NO-side boundary
  bins**; ML harus punya **resolusi forecast lebih halus dari pasar**
  atau sinyal yang pasar tidak punya. **FAR-impossible bins
  diabaikan** (no book = no edge).

> **Bukti 1 market — perlu validasi.** Pola boundary-bin opportunity
> ini terlihat jelas di London HIGH 2026-05-16, **tapi**: forecast di
> sini error 0 °C (kasus ideal). Di market dengan forecast error besar,
> boundary bisa salah-tebak. **Validasi lintas market + post-D6
> sharpness test = tugas D20** (lihat sub-finding di
> [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) §D20).

### 3.4 · Validasi cross-market: pola berlaku, tapi London adalah cherry-pick (2026-05-21)

> **Tindak lanjut langsung dari §3.3.** Pertanyaan: apakah "3 boundary
> bins × +40-138 % per market" di London berlaku universal, atau cuma
> kebetulan? Probe read-only ke seluruh 50 kota (156 market
> terselesaikan, ~3,5 hari kalender) — angka median diturunkan, tapi
> arah temuan tetap sama.

![NO-side cross-market](charts/no_side_cross_market.png)

| Kategori bin (jarak dari pemenang) | Jumlah total | % punya NO book | NO ASK median | Median profit kalau resolve |
|---|---:|---:|---:|---:|
| **Boundary** (\|dist\|=1) | 227 | **81 %** | **0,60** | **+40 %** |
| Impossible ringan (\|dist\|=2) | 267 | 63 % | 0,83 | +17 % |
| Impossible jauh (\|dist\|≥3) | 1 067 | **11 %** | 0,92 | +8 % |
| Pemenang (dist=0) — sanity check | 155 | 85 % | 0,03 | +97 % *(JANGAN — winner) * |

#### Apa yang dikonfirmasi vs apa yang dikoreksi

| Klaim §3.3 (London-only) | Verdict cross-market |
|---|---|
| Boundary bins murah & dalam | ✅ **Benar** — 81 % punya book, median NO 0,60 |
| FAR-impossible tidak punya book | ✅ **Benar** — hanya 11 % punya book |
| Impossible ringan margin tipis | ✅ **Benar** — median +17 %, fee-sensitive |
| "~3 boundary bins per market" | ❌ **Cherry-pick** — rata-rata **1,46 bin/market** (London punya inner-winner yang langka) |
| "+138 % bin 14, +52 % bin 16" | ❌ **Cherry-pick** — median **+40 %** (bukan +138 %). London punya forecast error 0 °C, kasus ideal |
| "Total ~$5,2k depth/market" | ❌ **Cherry-pick** — median depth $841/bin, dengan ~1,2 bin tradable/market ⇒ realistis ~$1k/market |

#### Perilaku pasar tidak ikut forecast quality

Sub-breakdown boundary NO ASK terhadap forecast error magnitude
(median, n=183 boundary dengan book):

| Forecast error | n | NO ASK median | Profit median |
|---|---:|---:|---:|
| ≤ 0,5 °C | 138 | 0,60 | +40 % |
| 0,5–1,0 °C | 24 | 0,65 | +35 % |
| 1,0–2,0 °C | 17 | 0,56 | +44 % |
| > 2,0 °C | 4 | 0,54 | +47 % |

**Pasar pricing-nya FLAT ~0,60 terlepas dari kualitas forecast.** Ini
menarik. Dua interpretasi mungkin:

1. **Pasar tidak agregat forecast quality** → kalau model kita tahu
   *kapan* dia confident, edge ada (pasar mispricing).
2. **Pasar tahu suhu bisa hop bin walau forecast tajam** → sub-bin
   variability adalah uncertainty asli, market price 0,60 itu sudah
   benar.

Pre-D6 kita **tidak bisa** memisahkan dua hipotesis ini — itu sebabnya
sharpness test (model_prob vs market_prob pada bin-winner-vs-boundary)
masuk ke D20 sub-item (4) pre-registered. *Catatan: n=4 untuk bucket >2 °C
terlalu kecil untuk kesimpulan; baca tabel ini sebagai sinyal arah,
bukan bukti.*

#### Ringkasan honest

| Story | Apa yang sebenarnya kita miliki |
|---|---|
| **Pola** | ✅ Universal — boundary murah, impossible-far kosong di 156 market |
| **Magnitudo** | ⚠️ London ~3,5× lebih kaya dari median; expectation realistic = +40 %, depth ~$1k/market, ~1-2 boundary bins/market |
| **EV positivity** | ❓ Tidak terbukti — median NO 0,60 = market memberi peluang menang 40 % ke bin itu. Model kita harus **lebih tajam dari pasar** untuk EV+. Tes ini tidak ditampilkan di sini (perlu D6 data + sharpness probe pre-registered) |
| **Operational reality** | Kalau pola ini bertahan di D6, ~150 boundary tradable per ~3,5 hari = ~40/hari di seluruh portfolio kota. Bukan goldmine, bukan nol |

**Yang berubah dari §3.3:** ekspektasi diturunkan. London bukan
representative sample — itu inner-winner + forecast error 0 °C, dua
faktor yang bersamaan. Strategi yang konsisten dengan bukti cross-market:
**boundary-NO masih satu-satunya kategori bin yang punya kombinasi book
liquid + margin > fee, tapi sharpness model vs market belum terbukti**,
dan **harus terbukti** sebelum strategi ini dibangun di kode produksi.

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
- **D20** — day-30 pre-registered diagnostic + regime half-life probe;
  protokol terkunci di [`D20_PROTOCOL.md`](D20_PROTOCOL.md).
- Strategi/thesis: [EEE v1.3](EEE_v1.3.md).
