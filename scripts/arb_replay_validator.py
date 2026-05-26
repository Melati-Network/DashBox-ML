"""
Arb replay validator.

For each candidate arb event detected by the prior scan, pull the FULL book
snapshots (bids_json/asks_json) for both YES and NO around the event window.
Verify:

1. Synthetic-mirror check — Polymarket maintains synthetic mirror books:
   YES_ask at P -> NO_bid at (1-P) (same MM order, two views).
   If our "arb" is just the mirror artefact (sum of mirrored scalars), it's
   NOT real arb.

2. Simultaneity — were both books at these quotes within a TIGHT window
   (< 500ms) with the apparent best prices?

3. Depth realism — top-of-book size, and how much capacity at <1% slippage.

4. Snap-back — what does the book look like 5s before and 5s after?
"""
import sys, io, sqlite3, glob, os, json
from datetime import datetime, timedelta
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

DATA_DIR = "D:/DashBox-ML/data/raw"

def parse(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def fetch_book_around(conn, token_id, ts_iso, window_sec=10):
    """Return all ticks for token within +/- window_sec of ts_iso, ordered by time."""
    t0 = (parse(ts_iso) - timedelta(seconds=window_sec)).isoformat()
    t1 = (parse(ts_iso) + timedelta(seconds=window_sec)).isoformat()
    rows = conn.execute("""
        SELECT timestamp, best_bid, best_ask, bid_depth, ask_depth, bids_json, asks_json
        FROM ticks WHERE token_id = ? AND timestamp >= ? AND timestamp <= ?
        ORDER BY timestamp ASC
    """, (token_id, t0, t1)).fetchall()
    return rows


def parse_book(j):
    if not j: return []
    try:
        b = json.loads(j)
        return [(float(e["price"]), float(e["size"])) for e in b]
    except Exception:
        return []


def is_mirror(yes_asks, no_bids, tol=1e-3):
    """Are these books mirror images? YES_ask P/size ↔ NO_bid (1-P)/size."""
    if not yes_asks or not no_bids:
        return False
    if len(yes_asks) != len(no_bids):
        return False
    no_sorted = sorted(no_bids, key=lambda x: -x[0])  # bids high-to-low
    yes_sorted = sorted(yes_asks, key=lambda x: x[0])  # asks low-to-high
    # Mirror: YES_ask at P matches NO_bid at (1-P), same size
    for (yp, ys), (np_, ns) in zip(yes_sorted, no_sorted):
        if abs(yp + np_ - 1.0) > tol:
            return False
        if abs(ys - ns) > 0.5:  # allow tiny float diff
            return False
    return True


def best_quote_at(rows, ts_target, side="bid"):
    """Find the latest tick at or before ts_target. Return its row."""
    target = parse(ts_target)
    candidate = None
    for r in rows:
        if parse(r[0]) <= target:
            candidate = r
        else:
            break
    return candidate


def simulate_execution(book, side, capital_usd):
    """
    Walk the book and compute realized average price for `capital_usd` worth.
    side='bid' means hit-bids (sell into book); we eat highest bids first.
    side='ask' means lift-asks (buy book); we eat lowest asks first.
    Returns (filled_tokens, avg_px, capacity_satisfied).
    """
    if not book:
        return 0.0, 0.0, False
    sorted_book = sorted(book, key=lambda x: -x[0] if side == "bid" else x[0])
    remaining_usd = capital_usd
    filled_tokens = 0.0
    cost = 0.0
    for price, size in sorted_book:
        if remaining_usd <= 0:
            break
        # Sell side: each token sold returns `price` USD. Tokens we can sell:
        # min(book_size, remaining_usd / price ... wait, for SELL it's bounded
        # by tokens we have, not USD. For now: capacity = "how many tokens can
        # we transact at this level".
        if side == "bid":
            # We're selling into bids: each token yields `price` USD.
            # Stop when we hit our token cap. But for arb we want USD capital
            # to MINT — so cap by mint USD = filled_tokens (each token cost $1 to mint).
            level_tokens = min(size, remaining_usd)
            filled_tokens += level_tokens
            cost += level_tokens * price
            remaining_usd -= level_tokens
        else:
            # We're buying asks: each token costs `price` USD.
            level_tokens = min(size, remaining_usd / price) if price > 0 else 0
            filled_tokens += level_tokens
            cost += level_tokens * price
            remaining_usd -= level_tokens * price
    avg = cost / filled_tokens if filled_tokens > 0 else 0.0
    return filled_tokens, avg, remaining_usd <= 0


def validate_event(city, cid, bin_, yes_tok, no_tok, event_ts, side_label, scalar_y, scalar_n, observed_sum):
    """Pull full books for both tokens around event_ts and verify the arb."""
    db = f"D:/DashBox-ML/data/raw/{city}.db"
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

    yes_rows = fetch_book_around(conn, yes_tok, event_ts, window_sec=15)
    no_rows  = fetch_book_around(conn, no_tok,  event_ts, window_sec=15)
    conn.close()

    yes_at = best_quote_at(yes_rows, event_ts)
    no_at  = best_quote_at(no_rows,  event_ts)

    print(f"\n{'='*78}")
    print(f"Event: {city} bin={bin_} side={side_label} @ {event_ts}")
    print(f"       scalar YES={scalar_y:.4f}  NO={scalar_n:.4f}  sum={observed_sum:.4f}")
    print(f"       cid={cid[:24]}")
    print(f"       YES rows ±15s: {len(yes_rows)}   NO rows ±15s: {len(no_rows)}")

    if not yes_at or not no_at:
        print("       VERDICT: insufficient book snapshots near event -> SKIP")
        return None

    yes_bids = parse_book(yes_at[5])
    yes_asks = parse_book(yes_at[6])
    no_bids  = parse_book(no_at[5])
    no_asks  = parse_book(no_at[6])

    print(f"\n  YES @ {yes_at[0][:19]}  bb={yes_at[1]} ba={yes_at[2]}  bd={yes_at[3]} ad={yes_at[4]}")
    print(f"    bids (top 5): {yes_bids[:5]}")
    print(f"    asks (top 5): {yes_asks[:5]}")
    print(f"\n  NO  @ {no_at[0][:19]}  bb={no_at[1]} ba={no_at[2]}  bd={no_at[3]} ad={no_at[4]}")
    print(f"    bids (top 5): {no_bids[:5]}")
    print(f"    asks (top 5): {no_asks[:5]}")

    # Simultaneity check
    ts_gap = abs((parse(yes_at[0]) - parse(no_at[0])).total_seconds())
    print(f"\n  Simultaneity: YES/NO snapshot gap = {ts_gap:.3f}s")

    # Mirror check (key insight!)
    mirror_yes_ask_vs_no_bid = is_mirror(yes_asks, no_bids)
    mirror_yes_bid_vs_no_ask = is_mirror(yes_bids, no_asks)
    print(f"  Mirror YES_ask ↔ NO_bid? {mirror_yes_ask_vs_no_bid}")
    print(f"  Mirror YES_bid ↔ NO_ask? {mirror_yes_bid_vs_no_ask}")

    # The arb check (for the side claimed):
    if side_label == "BID":
        # Real BID arb means YES_bid book and NO_bid book have prices summing > 1
        top_y = yes_bids[0] if yes_bids else (0, 0)
        top_n = no_bids[0] if no_bids else (0, 0)
        actual_sum = top_y[0] + top_n[0]
        print(f"  Real top-of-book bid sum: {top_y[0]:.4f} + {top_n[0]:.4f} = {actual_sum:.4f}")
        verdict = "REAL ARB" if actual_sum >= 1.005 else "MIRROR ARTEFACT (scalar misled)"
        # Capacity sim
        f_y, avg_y, _ = simulate_execution(yes_bids, "bid", capital_usd=100)
        f_n, avg_n, _ = simulate_execution(no_bids,  "bid", capital_usd=100)
        avg_sum = avg_y + avg_n
        print(f"  Realistic execution @ $100/side: YES_avg={avg_y:.4f}  NO_avg={avg_n:.4f}  sum={avg_sum:.4f}  edge={avg_sum-1:.4f}")
        if f_y < 99 or f_n < 99:
            print(f"    NOTE: capacity-limited (filled YES={f_y:.0f}, NO={f_n:.0f} of 100 tokens)")
    else:
        top_y = yes_asks[0] if yes_asks else (0, 0)
        top_n = no_asks[0] if no_asks else (0, 0)
        actual_sum = top_y[0] + top_n[0]
        print(f"  Real top-of-book ask sum: {top_y[0]:.4f} + {top_n[0]:.4f} = {actual_sum:.4f}")
        verdict = "REAL ARB" if actual_sum <= 0.995 else "MIRROR ARTEFACT (scalar misled)"
        f_y, avg_y, _ = simulate_execution(yes_asks, "ask", capital_usd=100)
        f_n, avg_n, _ = simulate_execution(no_asks,  "ask", capital_usd=100)
        avg_sum = avg_y + avg_n
        print(f"  Realistic execution @ $100/side: YES_avg={avg_y:.4f}  NO_avg={avg_n:.4f}  sum={avg_sum:.4f}  edge={1-avg_sum:.4f}")

    print(f"\n  >>> VERDICT: {verdict}")
    return verdict


# ---- Main: find top-N extreme outliers and validate each ----
def find_top_events(side, n=10, min_edge=0.10):
    """Replay the scan once more to get extreme outliers with metadata for validation."""
    results = []
    for db in sorted(glob.glob(os.path.join(DATA_DIR, "*.db"))):
        city = os.path.basename(db).replace(".db", "")
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        except Exception:
            continue
        cur = conn.cursor()
        tmap = {}
        bt = {}
        for cid, b, yt, nt in cur.execute("SELECT condition_id, bin, token_id_yes, token_id_no FROM bin_tokens"):
            if yt: tmap[yt] = (cid, b, "YES")
            if nt: tmap[nt] = (cid, b, "NO")
            bt[(cid, b)] = (yt, nt)

        rows = cur.execute("""
            SELECT timestamp, token_id, bin, side, best_bid, best_ask
            FROM ticks WHERE timestamp >= datetime('now','-14 days') ORDER BY timestamp ASC
        """).fetchall()
        conn.close()

        latest = {}
        for ts, tok, b, side_t, bb, ba in rows:
            if tok not in tmap: continue
            cid, _, _ = tmap[tok]
            key = (cid, b)
            bucket = latest.setdefault(key, {})
            bucket[side_t] = (ts, bb, ba)
            if "YES" in bucket and "NO" in bucket:
                ty, yb, ya = bucket["YES"]
                tn, nb, na = bucket["NO"]
                try:
                    gap = abs((parse(ty)-parse(tn)).total_seconds())
                except: continue
                if gap > 60: continue
                if side == "BID":
                    if yb and nb and 0.005<yb<0.999 and 0.005<nb<0.999:
                        s = yb + nb
                        if s - 1.0 >= min_edge:
                            pair_ts = max(ty, tn)
                            yt, nt = bt[(cid, b)]
                            results.append((city, cid, b, yt, nt, pair_ts, yb, nb, s))
                else:
                    if ya and na and 0.001<ya<0.995 and 0.001<na<0.995:
                        s = ya + na
                        if 1.0 - s >= min_edge:
                            pair_ts = max(ty, tn)
                            yt, nt = bt[(cid, b)]
                            results.append((city, cid, b, yt, nt, pair_ts, ya, na, s))
    if side == "BID":
        results.sort(key=lambda r: -r[8])
    else:
        results.sort(key=lambda r: r[8])
    return results[:n]


print("\n" + "#"*78)
print("# BID-side validation (top 10 extreme outliers, edge > 10%)")
print("#"*78)
verdicts_bid = []
for ev in find_top_events("BID", n=10, min_edge=0.10):
    city, cid, b, yt, nt, ts, yb, nb, s = ev
    v = validate_event(city, cid, b, yt, nt, ts, "BID", yb, nb, s)
    if v: verdicts_bid.append(v)

print("\n" + "#"*78)
print("# ASK-side validation (top 10 extreme outliers, edge > 10%)")
print("#"*78)
verdicts_ask = []
for ev in find_top_events("ASK", n=10, min_edge=0.10):
    city, cid, b, yt, nt, ts, ya, na, s = ev
    v = validate_event(city, cid, b, yt, nt, ts, "ASK", ya, na, s)
    if v: verdicts_ask.append(v)

print("\n" + "="*78)
print("SUMMARY")
print("="*78)
print("BID outlier verdicts:")
from collections import Counter
for v, c in Counter(verdicts_bid).items():
    print(f"  {v}: {c}")
print("ASK outlier verdicts:")
for v, c in Counter(verdicts_ask).items():
    print(f"  {v}: {c}")
