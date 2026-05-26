"""
Arb-lifetime analysis.

For each (city, condition_id, bin), walk ticks chronologically. Maintain latest
YES quote and latest NO quote. Enter arb state when sum crosses entry threshold;
exit when sum returns to neutral. Measure observed duration.

NOTE: duration is "arb lifetime as observed in tick stream". The book may have
corrected between samples, so this is an UPPER BOUND on real lifetime.
"""
import sys, io, sqlite3, glob, os
from datetime import datetime
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

DATA_DIR = "D:/DashBox-ML/data/raw"
dbs = sorted(glob.glob(os.path.join(DATA_DIR, "*.db")))

BID_ENTRY = 1.005
BID_EXIT  = 1.000
ASK_ENTRY = 0.995
ASK_EXIT  = 1.000
MAX_PAIR_GAP = 60.0

def parse(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))

def real_bid(b): return b is not None and 0.005 < b < 0.999
def real_ask(a): return a is not None and 0.001 < a < 0.995

bid_durations, ask_durations = [], []
bid_max_edges, ask_max_edges = [], []

for db in dbs:
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except Exception:
        continue
    cur = conn.cursor()

    tmap = {}
    for cid, b, yt, nt in cur.execute(
        "SELECT condition_id, bin, token_id_yes, token_id_no FROM bin_tokens"
    ):
        if yt: tmap[yt] = (cid, b)
        if nt: tmap[nt] = (cid, b)

    rows = cur.execute("""
        SELECT timestamp, token_id, bin, side, best_bid, best_ask
        FROM ticks WHERE timestamp >= datetime('now','-14 days')
        ORDER BY timestamp ASC
    """).fetchall()
    conn.close()

    state = {}
    for ts, tok, b, side, bb, ba in rows:
        if tok not in tmap:
            continue
        cid, _ = tmap[tok]
        key = (cid, b)
        st = state.setdefault(key, {
            "YES": None, "NO": None,
            "bid_arb_start": None, "bid_last_ts": None, "bid_peak": 0.0,
            "ask_arb_start": None, "ask_last_ts": None, "ask_peak": 0.0,
        })
        st[side] = (ts, bb, ba)

        if st["YES"] is None or st["NO"] is None:
            continue

        ty, yb, ya = st["YES"]
        tn, nb, na = st["NO"]
        try:
            pty, ptn = parse(ty), parse(tn)
            gap = abs((pty - ptn).total_seconds())
        except Exception:
            continue
        if gap > MAX_PAIR_GAP:
            for sideKey, durs, edges in [
                ("bid", bid_durations, bid_max_edges),
                ("ask", ask_durations, ask_max_edges),
            ]:
                if st[f"{sideKey}_arb_start"] is not None:
                    dur = (parse(st[f"{sideKey}_last_ts"]) - parse(st[f"{sideKey}_arb_start"])).total_seconds()
                    durs.append(dur)
                    edges.append(st[f"{sideKey}_peak"])
                    st[f"{sideKey}_arb_start"] = None
                    st[f"{sideKey}_peak"] = 0.0
            continue

        pair_ts = max(ty, tn)

        if real_bid(yb) and real_bid(nb):
            s = yb + nb
            if st["bid_arb_start"] is None:
                if s >= BID_ENTRY:
                    st["bid_arb_start"] = pair_ts
                    st["bid_last_ts"] = pair_ts
                    st["bid_peak"] = s - 1.0
            else:
                if s < BID_EXIT:
                    dur = (parse(st["bid_last_ts"]) - parse(st["bid_arb_start"])).total_seconds()
                    bid_durations.append(dur)
                    bid_max_edges.append(st["bid_peak"])
                    st["bid_arb_start"] = None
                    st["bid_peak"] = 0.0
                else:
                    st["bid_last_ts"] = pair_ts
                    if (s - 1.0) > st["bid_peak"]:
                        st["bid_peak"] = s - 1.0

        if real_ask(ya) and real_ask(na):
            s = ya + na
            if st["ask_arb_start"] is None:
                if s <= ASK_ENTRY:
                    st["ask_arb_start"] = pair_ts
                    st["ask_last_ts"] = pair_ts
                    st["ask_peak"] = 1.0 - s
            else:
                if s >= ASK_EXIT:
                    dur = (parse(st["ask_last_ts"]) - parse(st["ask_arb_start"])).total_seconds()
                    ask_durations.append(dur)
                    ask_max_edges.append(st["ask_peak"])
                    st["ask_arb_start"] = None
                    st["ask_peak"] = 0.0
                else:
                    st["ask_last_ts"] = pair_ts
                    if (1.0 - s) > st["ask_peak"]:
                        st["ask_peak"] = 1.0 - s

    for st in state.values():
        for sideKey, durs, edges in [
            ("bid", bid_durations, bid_max_edges),
            ("ask", ask_durations, ask_max_edges),
        ]:
            if st[f"{sideKey}_arb_start"] is not None:
                dur = (parse(st[f"{sideKey}_last_ts"]) - parse(st[f"{sideKey}_arb_start"])).total_seconds()
                durs.append(dur)
                edges.append(st[f"{sideKey}_peak"])


def pct(arr, p):
    if not arr: return 0.0
    arr = sorted(arr)
    k = int(round((p / 100) * (len(arr) - 1)))
    return arr[k]


def fmt_sec(s):
    if s < 1: return f"{s*1000:.0f}ms"
    if s < 60: return f"{s:.1f}s"
    if s < 3600: return f"{s/60:.1f}m"
    return f"{s/3600:.1f}h"


def histogram(durs, label):
    print()
    print(f"=== {label} duration ===")
    print(f"events                : {len(durs)}")
    if not durs:
        return
    inst = sum(1 for d in durs if d == 0)
    print(f"instantaneous (=0s)   : {inst}  ({inst/len(durs)*100:.1f}%)")
    print(f"min                   : {fmt_sec(min(durs))}")
    print(f"mean                  : {fmt_sec(sum(durs)/len(durs))}")
    print(f"median (p50)          : {fmt_sec(pct(durs, 50))}")
    print(f"p75                   : {fmt_sec(pct(durs, 75))}")
    print(f"p90                   : {fmt_sec(pct(durs, 90))}")
    print(f"p95                   : {fmt_sec(pct(durs, 95))}")
    print(f"p99                   : {fmt_sec(pct(durs, 99))}")
    print(f"max                   : {fmt_sec(max(durs))}")

    buckets = [
        ("0s (single tick)", lambda d: d == 0),
        ("under 1s",         lambda d: 0 < d < 1),
        ("1-5s",             lambda d: 1 <= d < 5),
        ("5-30s",            lambda d: 5 <= d < 30),
        ("30s-5m",           lambda d: 30 <= d < 300),
        ("5m-1h",            lambda d: 300 <= d < 3600),
        ("over 1h",          lambda d: d >= 3600),
    ]
    print("  duration histogram:")
    counts = [(name, sum(1 for d in durs if test(d))) for name, test in buckets]
    cmax = max(c for _, c in counts) or 1
    for name, c in counts:
        bar = "#" * int(c / cmax * 30)
        print(f"    {name:18s} {c:5d}  {c/len(durs)*100:5.1f}%  {bar}")


histogram(bid_durations, "BID-side arb (mint+sell)")
histogram(ask_durations, "ASK-side arb (buy+merge)")

print()
print("=== EDGE x DURATION cross-tab (BID side) ===")
edges_buckets = [("over 10%", 0.10, 1.0),
                 ("5-10%",   0.05, 0.10),
                 ("2-5%",    0.02, 0.05),
                 ("1-2%",    0.01, 0.02),
                 ("0.5-1%",  0.005, 0.01)]
dur_buckets = [("<1s", 0, 1), ("1-30s", 1, 30), ("30s-5m", 30, 300), (">=5m", 300, 10**9)]
hdr = f"{'edge':>10s} | " + " | ".join(f"{n:>8s}" for n, *_ in dur_buckets) + " | total"
print(hdr)
print("-" * len(hdr))
for ename, elo, ehi in edges_buckets:
    cells = []
    tot = 0
    for dname, dlo, dhi in dur_buckets:
        c = sum(1 for e, d in zip(bid_max_edges, bid_durations) if elo <= e < ehi and dlo <= d < dhi)
        cells.append(c)
        tot += c
    print(f"{ename:>10s} | " + " | ".join(f"{c:>8d}" for c in cells) + f" | {tot}")

print()
print("=== EDGE x DURATION cross-tab (ASK side) ===")
print(hdr)
print("-" * len(hdr))
for ename, elo, ehi in edges_buckets:
    cells = []
    tot = 0
    for dname, dlo, dhi in dur_buckets:
        c = sum(1 for e, d in zip(ask_max_edges, ask_durations) if elo <= e < ehi and dlo <= d < dhi)
        cells.append(c)
        tot += c
    print(f"{ename:>10s} | " + " | ".join(f"{c:>8d}" for c in cells) + f" | {tot}")
