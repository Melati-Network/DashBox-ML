"""Generate the data-driven charts embedded in docs/.

Run from repo root:
    python scripts/generate_doc_charts.py

Reads:  data/raw/*.db (per-city SQLite, READ-ONLY)
Writes: docs/charts/*.png

Idempotent — re-running with newer data refreshes the charts.
No model code is touched; this is a docs-build helper only.

Charts produced
---------------
* forecast_skill.png            — |forecast peak − actual| distribution
* deadquote_share.png           — % dead vs % tradable quotes per city
* price_trajectory_london_2026-05-16.png — the "90-minute discovery" story
* one_hot_resolution.png        — final mid per bin (1 winner, rest ≈0)
* no_side_opportunity.png       — cheapest NO ask per bin (boundary vs
                                  impossible-far vs winner)
"""
from __future__ import annotations

import glob
import sqlite3
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
OUT = REPO / "docs" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


# ── Chart 1: forecast skill ────────────────────────────────────────────
def chart_forecast_skill() -> None:
    errs = []
    for db in sorted(glob.glob(str(RAW / "*.db"))):
        c = sqlite3.connect(db)
        try:
            for (e,) in c.execute("SELECT best_forecast_error FROM resolutions"):
                if e is not None and e < 30:  # drop 1 lone 26.4 °C outlier from view
                    errs.append(float(e))
        except sqlite3.OperationalError:
            pass
        c.close()

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(errs, bins=np.arange(0, 5.1, 0.25), color="#2E7D32", edgecolor="white")
    med = float(np.median(errs))
    mean = float(np.mean(errs))
    p_le_1 = 100 * sum(e <= 1 for e in errs) / len(errs)
    ymax = ax.get_ylim()[1]
    for x, lbl in [(0.5, "±0.5 °C"), (1.0, "±1.0 °C"), (2.0, "±2.0 °C")]:
        ax.axvline(x, color="gray", linestyle="--", alpha=0.6)
        ax.text(x, ymax * 0.93, lbl, rotation=90, va="top",
                fontsize=8, color="gray")
    ax.set_xlabel("|forecast peak − actual temp|  (°C)")
    ax.set_ylabel("jumlah market")
    ax.set_title(
        f"Skill ramalan cuaca — n={len(errs)} market terselesaikan, 51 kota\n"
        f"median={med:.2f} °C · rata-rata={mean:.2f} °C · "
        f"{p_le_1:.0f}% dalam ±1 °C",
        loc="left", fontsize=11)
    fig.savefig(OUT / "forecast_skill.png")
    plt.close(fig)
    print(f"  forecast_skill.png            n={len(errs)}  median={med:.2f}")


# ── Chart 2: dead-quote share per city ─────────────────────────────────
def chart_deadquote_share() -> None:
    rows = []
    for db in sorted(glob.glob(str(RAW / "*.db"))):
        city = Path(db).stem
        c = sqlite3.connect(db)
        try:
            n = c.execute(
                "SELECT COUNT(*) FROM ticks "
                "WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL"
            ).fetchone()[0]
            if not n:
                c.close()
                continue
            dead = c.execute(
                "SELECT COUNT(*) FROM ticks WHERE best_bid<=0.02 AND best_ask>=0.98"
            ).fetchone()[0]
            live = c.execute(
                "SELECT COUNT(*) FROM ticks WHERE (best_ask-best_bid)<=0.10 "
                "AND best_bid>0.02 AND best_ask<0.98"
            ).fetchone()[0]
            mid_or_pinned = n - dead - live
            rows.append((city, 100*dead/n, 100*mid_or_pinned/n, 100*live/n))
        except sqlite3.OperationalError:
            pass
        c.close()

    rows.sort(key=lambda r: r[3])  # worst (lowest %live) first
    cities = [r[0] for r in rows]
    dead = np.array([r[1] for r in rows])
    mid = np.array([r[2] for r in rows])
    live = np.array([r[3] for r in rows])

    fig, ax = plt.subplots(figsize=(9, max(8, len(cities) * 0.20)))
    y = np.arange(len(cities))
    ax.barh(y, dead, color="#C62828",
            label="dead-quote (0.01/0.99) — papan kosong")
    ax.barh(y, mid, left=dead, color="#9E9E9E",
            label="lain-lain (pinned / spread besar)")
    ax.barh(y, live, left=dead + mid, color="#2E7D32",
            label="LIVE — spread ≤10¢, tradable")
    ax.set_yticks(y)
    ax.set_yticklabels(cities, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of quoted ticks (%)")
    ax.invert_yaxis()
    avg_dead = float(np.mean(dead))
    avg_live = float(np.mean(live))
    ax.set_title(
        f"Papan taruhan: berapa % yang benar-benar bisa ditradingkan?\n"
        f"rata-rata 51 kota: {avg_dead:.0f}% papan kosong · hanya "
        f"{avg_live:.0f}% LIVE/tradable",
        loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.savefig(OUT / "deadquote_share.png")
    plt.close(fig)
    print(f"  deadquote_share.png           n_cities={len(cities)}  "
          f"avg_dead={avg_dead:.1f}%  avg_live={avg_live:.1f}%")


# ── Chart 3: price trajectory of the london HIGH 2026-05-16 winner ────
def chart_price_trajectory() -> None:
    import datetime as dt

    db = RAW / "london.db"
    c = sqlite3.connect(db)
    cid = "0x1598fa257e8492a107fb120925ced53c093753c2dfb114e671e2fad9e3bc9d00"
    win = 15
    wtok = str(dict(
        c.execute("SELECT bin, token_id_yes FROM bin_tokens WHERE condition_id=?",
                  (cid,)).fetchall()
    )[win])
    rows = c.execute(
        "SELECT timestamp, best_bid, best_ask FROM ticks "
        "WHERE token_id=? AND best_bid IS NOT NULL AND best_ask IS NOT NULL "
        "ORDER BY timestamp",
        (wtok,)).fetchall()
    fc = c.execute(
        "SELECT fetched_at FROM forecast_snapshots "
        "WHERE target_date='2026-05-16' ORDER BY fetched_at"
    ).fetchall()
    c.close()

    def _p(s: str) -> "dt.datetime":
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))

    ts = [_p(r[0]) for r in rows]
    mid = [(r[1] + r[2]) / 2 for r in rows]
    spread = [r[2] - r[1] for r in rows]
    fc_ts = [_p(r[0]) for r in fc]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    dead_idx = [i for i, sp in enumerate(spread) if sp >= 0.95]
    live_idx = [i for i, sp in enumerate(spread) if sp < 0.95]
    if dead_idx:
        ax.scatter([ts[i] for i in dead_idx], [mid[i] for i in dead_idx],
                   s=8, color="#C62828", alpha=0.35,
                   label="dead-quote (mid palsu 0.5)")
    if live_idx:
        ax.scatter([ts[i] for i in live_idx], [mid[i] for i in live_idx],
                   s=14, color="#1565C0", alpha=0.9,
                   label="harga sungguhan (spread <95¢)")
    for f in fc_ts:
        ax.axvline(f, color="#FB8C00", linestyle=":", alpha=0.55, linewidth=1)
    if fc_ts:
        ax.axvline(fc_ts[0], color="#FB8C00", linestyle=":", alpha=0.55,
                   linewidth=1, label="forecast di-fetch")
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("YES price (bin pemenang)")
    ax.set_title(
        "London HIGH 2026-05-16 — harga bin pemenang (bin 15, suhu aktual 14,0 °C)\n"
        "Papan kosong dari T-24j sampai ~T-2j, lalu DISCOVER pemenang dalam ~90 menit",
        loc="left", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    fig.autofmt_xdate()
    ax.legend(loc="center left", fontsize=8, framealpha=0.9)
    fig.savefig(OUT / "price_trajectory_london_2026-05-16.png")
    plt.close(fig)
    print(f"  price_trajectory_london_2026-05-16.png  "
          f"{len(rows)} ticks ({len(live_idx)} live), {len(fc_ts)} forecasts")


# ── Chart 4: one-hot resolution (winner ≈1, all others ≈0) ────────────
def chart_one_hot() -> None:
    db = RAW / "london.db"
    c = sqlite3.connect(db)
    cid = "0x1598fa257e8492a107fb120925ced53c093753c2dfb114e671e2fad9e3bc9d00"
    win = 15
    tok = dict(c.execute(
        "SELECT bin, token_id_yes FROM bin_tokens WHERE condition_id=?", (cid,)
    ).fetchall())
    bins, mids = [], []
    for bn in sorted(tok):
        r = c.execute(
            "SELECT best_bid, best_ask FROM ticks WHERE token_id=? "
            "AND best_bid IS NOT NULL AND best_ask IS NOT NULL "
            "ORDER BY timestamp DESC LIMIT 1",
            (str(tok[bn]),)).fetchone()
        if r:
            bins.append(bn)
            mids.append((r[0] + r[1]) / 2)
    c.close()

    colors = ["#2E7D32" if bn == win else "#C62828" for bn in bins]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars = ax.bar([str(b) for b in bins], mids, color=colors, edgecolor="white")
    for b, m in zip(bars, mids):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.3f}",
                ha="center", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("harga YES akhir")
    ax.set_xlabel("bin (kotak suhu)")
    ax.set_title(
        "Roulette, bukan tangga: hanya 1 pemenang, sisanya ≈0\n"
        "London HIGH 2026-05-16 — pemenang bin 15; bin 14/16/17/18/19/20 semua ≈0",
        loc="left", fontsize=11)
    fig.savefig(OUT / "one_hot_resolution.png")
    plt.close(fig)
    print(f"  one_hot_resolution.png        winner bin {win} ({mids[bins.index(win)]:.3f})")


# ── Chart 5: NO-side opportunity — cheapest NO ask per bin ────────────
def chart_no_side_opportunity() -> None:
    from matplotlib.patches import Patch

    db = RAW / "london.db"
    c = sqlite3.connect(db)
    cid = "0x1598fa257e8492a107fb120925ced53c093753c2dfb114e671e2fad9e3bc9d00"
    win = 15
    toks = c.execute(
        "SELECT bin, token_id_yes, token_id_no FROM bin_tokens "
        "WHERE condition_id=? ORDER BY bin", (cid,)
    ).fetchall()
    bins, asks, depths, roles = [], [], [], []
    for bn, _, tn in toks:
        r = c.execute(
            "SELECT MIN(best_ask) FROM ticks WHERE token_id=? "
            "AND best_ask>0.02 AND best_ask<0.98",
            (str(tn),)).fetchone()
        mn = r[0] if r else None
        dep = None
        if mn is not None:
            d = c.execute(
                "SELECT ask_depth FROM ticks WHERE token_id=? AND best_ask=? "
                "ORDER BY timestamp LIMIT 1", (str(tn), mn)).fetchone()
            dep = d[0] if d else None
        bins.append(bn)
        asks.append(mn)
        depths.append(dep)
        if bn == win:
            roles.append("winner")
        elif bn in (10, 11, 18, 19, 20):
            roles.append("impossible_far")
        elif bn in (12, 17):
            roles.append("impossible_mild")
        else:
            roles.append("boundary")
    c.close()

    color_map = {
        "winner": "#1565C0",
        "impossible_far": "#BDBDBD",
        "impossible_mild": "#FB8C00",
        "boundary": "#2E7D32",
    }

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, (bn, ask, dep, role) in enumerate(zip(bins, asks, depths, roles)):
        if ask is None:
            ax.barh(i, 1.0, color="#EEEEEE", edgecolor="#9E9E9E", hatch="///")
            ax.text(0.5, i, "tidak ada NO book — papan kosong",
                    va="center", ha="center", fontsize=9, color="#616161")
        else:
            profit = 1.0 - ask
            ax.barh(i, ask, color=color_map[role], edgecolor="white")
            ax.barh(i, profit, left=ask, color=color_map[role],
                    alpha=0.25, edgecolor="white")
            if role == "winner":
                label = f"NO @ {ask:.2f}  ← winner, NO menuju 0, JANGAN beli"
                color = "#212121"
            else:
                label = f"NO @ {ask:.2f}  →  +{profit*100:.0f}%"
                if dep:
                    label += f"   (depth ${dep:,.0f})"
                color = "white" if ask > 0.45 else "#212121"
            ax.text(0.02, i, label, va="center", fontsize=9, color=color)
    ax.set_yticks(np.arange(len(bins)))
    ax.set_yticklabels(
        [f"bin {b}" + ("  (WIN)" if b == win else "") for b in bins])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("harga NO ASK termurah selama hidup market")
    ax.set_title(
        "NO-side per bin — London HIGH 2026-05-16 (pemenang bin 15, aktual 14,0 °C)\n"
        "boundary bins (13/14/16) punya NO book murah & dalam; impossible jauh KOSONG",
        loc="left", fontsize=11)
    legend_elems = [
        Patch(color=color_map["boundary"],
              label="boundary (dekat pemenang) — edge nyata"),
        Patch(color=color_map["impossible_mild"],
              label="impossible ringan — margin tipis"),
        Patch(color=color_map["winner"],
              label="WINNER — NO ke 0, JANGAN beli NO"),
        Patch(facecolor="#EEEEEE", edgecolor="#9E9E9E", hatch="///",
              label="impossible jauh — TIDAK ADA book"),
    ]
    ax.legend(handles=legend_elems, loc="lower right",
              fontsize=8, framealpha=0.95)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    fig.savefig(OUT / "no_side_opportunity.png")
    plt.close(fig)
    real_n = sum(1 for a in asks if a is not None)
    boundary_n = sum(1 for r in roles if r == "boundary")
    print(f"  no_side_opportunity.png       n_bins={len(bins)}  "
          f"with_NO_book={real_n}  boundary={boundary_n}")


def main() -> None:
    print(f"Generating documentation charts -> {OUT.relative_to(REPO)}/")
    chart_forecast_skill()
    chart_deadquote_share()
    chart_price_trajectory()
    chart_one_hot()
    chart_no_side_opportunity()
    print("done.")


if __name__ == "__main__":
    main()
