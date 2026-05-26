"""
Arb scan using the FULL book (bids_json/asks_json), not the scalar best_bid/best_ask
columns. Those scalars turned out to be a noisy mix of last_trade_price + level
changes, not true top-of-book.
"""
import sys, io, sqlite3, glob, os, json
from datetime import datetime
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

DATA_DIR = "D:/DashBox-ML/data/raw"

def parse(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))

def book_top(j, side):
    """Return (price, size) of best level: highest bid or lowest ask. None if empty."""
    if not j:
        return None
    try:
        rows = json.loads(j)
        if not rows:
            return None
        # bids: max price ; asks: min price
        if side == "bid":
            top = max(rows, key=lambda r: float(r["price"]))
        else:
            top = min(rows, key=lambda r: float(r["price"]))
        return float(top["price"]), float(top.get("size", 0))
    except Exception:
        return None

bid_hits = 0
ask_hits = 0
pairs_total = 0
ex_bid, ex_ask = [], []

for db in sorted(glob.glob(os.path.join(DATA_DIR, "*.db"))):
    city = os.path.basename(db).replace(".db", "")
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except Exception:
        continue
    cur = conn.cursor()

    tmap = {}
    for cid, b, yt, nt in cur.execute(
        "SELECT condition_id, bin, token_id_yes, token_id_no FROM bin_tokens"
    ):
        if yt: tmap[yt] = (cid, b, "YES")
        if nt: tmap[nt] = (cid, b, "NO")

    rows = cur.execute("""
        SELECT timestamp, token_id, bin, side, bids_json, asks_json
        FROM ticks WHERE timestamp >= datetime('now','-14 days')
          AND (bids_json IS NOT NULL OR asks_json IS NOT NULL)
        ORDER BY timestamp ASC
    """).fetchall()
    conn.close()

    latest = {}
    for ts, tok, b, side, bj, aj in rows:
        if tok not in tmap:
            continue
        cid, _, _ = tmap[tok]
        key = (cid, b)
        st = latest.setdefault(key, {})
        st[side] = (ts, bj, aj)

        if "YES" not in st or "NO" not in st:
            continue
        ty, ybj, yaj = st["YES"]
        tn, nbj, naj = st["NO"]
        try:
            gap = abs((parse(ty) - parse(tn)).total_seconds())
        except Exception:
            continue
        if gap > 5:  # tight 5s pairing
            continue

        y_bid = book_top(ybj, "bid")
        n_bid = book_top(nbj, "bid")
        y_ask = book_top(yaj, "ask")
        n_ask = book_top(naj, "ask")

        if y_bid and n_bid:
            s = y_bid[0] + n_bid[0]
            pairs_total += 1
            if s >= 1.005:
                bid_hits += 1
                ex_bid.append((city, b, max(ty, tn), y_bid, n_bid, s))
        if y_ask and n_ask:
            s = y_ask[0] + n_ask[0]
            if s <= 0.995:
                ask_hits += 1
                ex_ask.append((city, b, max(ty, tn), y_ask, n_ask, s))

print(f"Total pairs (5s window):  {pairs_total:,}")
print(f"BOOK-derived BID arb hits: {bid_hits}")
print(f"BOOK-derived ASK arb hits: {ask_hits}")

print()
print("Top 10 BID arbs (real top-of-book):")
for r in sorted(ex_bid, key=lambda x: -x[5])[:10]:
    city, b, ts, (yp, ys), (np_, ns), s = r
    print(f"  {city:15s} bin={b:3d} {ts[:19]}  YES_bid={yp:.4f}/{ys:.0f}  NO_bid={np_:.4f}/{ns:.0f}  sum={s:.4f}")

print()
print("Top 10 ASK arbs (real top-of-book):")
for r in sorted(ex_ask, key=lambda x: x[5])[:10]:
    city, b, ts, (yp, ys), (np_, ns), s = r
    print(f"  {city:15s} bin={b:3d} {ts[:19]}  YES_ask={yp:.4f}/{ys:.0f}  NO_ask={np_:.4f}/{ns:.0f}  sum={s:.4f}")

# Also: distribution of bid_sum and ask_sum to understand what the BOOK actually looks like
print()
print("=== Book-derived sum distributions ===")
import statistics
all_bid_sums = []
all_ask_sums = []
for db in sorted(glob.glob(os.path.join(DATA_DIR, "*.db")))[:10]:  # sample 10 cities for speed
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tmap = {}
    for cid, b, yt, nt in conn.execute(
        "SELECT condition_id, bin, token_id_yes, token_id_no FROM bin_tokens"
    ):
        if yt: tmap[yt] = (cid, b, "YES")
        if nt: tmap[nt] = (cid, b, "NO")
    rows = conn.execute("""
        SELECT timestamp, token_id, bin, side, bids_json, asks_json
        FROM ticks WHERE timestamp >= datetime('now','-7 days')
          AND (bids_json IS NOT NULL OR asks_json IS NOT NULL)
        ORDER BY timestamp ASC LIMIT 10000
    """).fetchall()
    conn.close()
    latest = {}
    for ts, tok, b, side, bj, aj in rows:
        if tok not in tmap: continue
        cid,_,_ = tmap[tok]
        key = (cid, b)
        st = latest.setdefault(key, {})
        st[side] = (ts, bj, aj)
        if "YES" not in st or "NO" not in st: continue
        ty, ybj, yaj = st["YES"]
        tn, nbj, naj = st["NO"]
        try:
            if abs((parse(ty)-parse(tn)).total_seconds()) > 5: continue
        except: continue
        y_bid = book_top(ybj, "bid"); n_bid = book_top(nbj, "bid")
        y_ask = book_top(yaj, "ask"); n_ask = book_top(naj, "ask")
        if y_bid and n_bid: all_bid_sums.append(y_bid[0] + n_bid[0])
        if y_ask and n_ask: all_ask_sums.append(y_ask[0] + n_ask[0])

if all_bid_sums:
    print(f"BID sum: n={len(all_bid_sums)}  median={statistics.median(all_bid_sums):.4f}  "
          f"p90={sorted(all_bid_sums)[int(len(all_bid_sums)*0.9)]:.4f}  "
          f"p99={sorted(all_bid_sums)[int(len(all_bid_sums)*0.99)]:.4f}  "
          f"max={max(all_bid_sums):.4f}")
if all_ask_sums:
    print(f"ASK sum: n={len(all_ask_sums)}  median={statistics.median(all_ask_sums):.4f}  "
          f"p10={sorted(all_ask_sums)[int(len(all_ask_sums)*0.1)]:.4f}  "
          f"p01={sorted(all_ask_sums)[int(len(all_ask_sums)*0.01)]:.4f}  "
          f"min={min(all_ask_sums):.4f}")
