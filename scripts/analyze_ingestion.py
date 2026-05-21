#!/usr/bin/env python3
"""
analyze_ingestion.py — READ-ONLY data-quality / debug dashboard.

Inspects the LOCAL collector databases (and, if present, the per-city DuckDB
store) so you can judge data quality *before* syncing/overwriting from the VPS.

It never writes, never deletes, needs no secrets, and (for the default
sqlite source) uses only the standard library.

Usage:
    python scripts/analyze_ingestion.py                 # raw data/raw/*.db
    python scripts/analyze_ingestion.py --source duckdb # pipeline/db/*.duckdb
    python scripts/analyze_ingestion.py --data-dir D:/DashBox-ML/data/raw
    python scripts/analyze_ingestion.py --city amsterdam --json

What it reports per city:
    span (days), ticks, YES ticks, price-valid, rows that SURVIVE the
    bin_tokens+market_info join (≈ what reaches features), observations,
    forecast snapshots, resolutions, obs/forecast stale-duplicate %,
    obs_valid_time / forecast_content_hash coverage (fix landed?),
    bogus run_hour, max tick gap, and a per-city STATUS verdict.

STATUS note: STALE_COLLECTOR (a real dead/never-redeployed weather
collector — the GATE FAILS) is distinguished from the benign MARKET_GAP
(stale weather but no market ⇒ the collector correctly didn't collect;
auto-recovers) by the D19 conjunction guard (recent ticks ⇒ a market
was active ⇒ stale weather is a genuine fault). Corrects the D17
over-flag (`f73d228`). See DEVELOPER_DEBT.md D17/D19.
"""

import argparse
import json
import os
import sqlite3
import sys
from glob import glob
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _cols(conn, table):
    try:
        return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    except Exception:
        return []


def _tables(conn):
    try:
        return [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
    except Exception:
        return []


def _one(conn, sql, params=()):
    try:
        r = conn.execute(sql, params).fetchone()
        return r[0] if r else None
    except Exception:
        return None


def _frac_num(s):
    """Numerator of an 'n/total' coverage string; None for ABSENT/bad."""
    try:
        return int(str(s).split("/")[0])
    except (ValueError, AttributeError, IndexError):
        return None


def _integrity_problem(conn):
    """Return a problem string if the DB is corrupt, else None.

    D7: a malformed image often opens fine and only bites on READ — the
    rest of analyze_city swallows those errors (`_one` → None → `or 0`),
    so a corrupt city would masquerade as NO_TICKS ("no data yet")
    instead of CORRUPT. quick_check is far cheaper than integrity_check;
    we then probe the critical `ticks` table directly.
    """
    try:
        qc = conn.execute("PRAGMA quick_check(1)").fetchone()
    except Exception as e:  # noqa: BLE001
        return f"quick_check raised: {e}"
    if qc and str(qc[0]).strip().lower() != "ok":
        return f"quick_check: {str(qc[0])[:160]}"
    try:
        conn.execute("SELECT COUNT(*) FROM ticks").fetchone()
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "malformed" in msg or "disk image" in msg or "corrupt" in msg:
            return f"ticks unreadable: {msg}"
        # a plain missing-table is handled by the normal path
    return None


def analyze_city(db_path: Path) -> dict:
    city = db_path.stem
    d = {"city": city, "issues": [], "status": "OK"}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except Exception as e:
        return {"city": city, "status": "OPEN_ERROR", "issues": [str(e)]}

    try:
        prob = _integrity_problem(conn)
        if prob:
            # CORRUPT is distinct from NO_TICKS/OPEN_ERROR so the GATE
            # surfaces it loudly instead of silently dropping the city.
            d["status"] = "CORRUPT"
            d["issues"].append(prob)
            return d  # `finally` still closes conn
        tabs = _tables(conn)
        for req in ("ticks", "observations", "forecast_snapshots"):
            if req not in tabs:
                d["issues"].append(f"missing table {req}")

        # ---- ticks ----
        d["ticks"] = _one(conn, "SELECT COUNT(*) FROM ticks") or 0
        d["yes"] = _one(conn, "SELECT COUNT(*) FROM ticks WHERE side='YES'") or 0
        tmin = _one(conn, "SELECT MIN(timestamp) FROM ticks")
        tmax = _one(conn, "SELECT MAX(timestamp) FROM ticks")
        d["t_min"], d["t_max"] = (tmin or "")[:16], (tmax or "")[:16]
        # D19: full (untruncated) newest tick + newest market target_date.
        # The cohort-relative recency of these is the "is a market
        # active?" signal the D19 conjunction guard uses to tell a real
        # dead collector from a benign no-market city (collector C1).
        d["tick_max"] = tmax
        d["mkt_target_max"] = (
            _one(conn, "SELECT MAX(target_date) FROM market_info")
            if "market_info" in tabs else None)
        span = None
        if tmin and tmax:
            import datetime as _dt
            try:
                a = _dt.datetime.fromisoformat(tmin)
                b = _dt.datetime.fromisoformat(tmax)
                span = round((b - a).total_seconds() / 86400.0, 2)
            except Exception:
                pass
        d["span_days"] = span
        d["price_valid"] = _one(
            conn, "SELECT COUNT(*) FROM ticks WHERE side='YES' "
            "AND best_bid>0.001 AND best_ask>0.001 AND best_ask>=best_bid") or 0
        d["bad_price"] = _one(
            conn, "SELECT COUNT(*) FROM ticks WHERE best_bid<=0 OR best_ask<=0 "
            "OR best_ask<best_bid") or 0

        # rows that survive the feature joins (≈ what training actually sees)
        if {"bin_tokens", "market_info"} <= set(tabs):
            d["survives_join"] = _one(conn, """
                SELECT COUNT(*) FROM ticks t
                JOIN bin_tokens b ON t.token_id=b.token_id_yes AND t.bin=b.bin
                JOIN market_info m ON b.condition_id=m.condition_id
                WHERE t.side='YES' AND t.best_bid>0.001 AND t.best_ask>0.001
                  AND t.best_ask>=t.best_bid""") or 0
        else:
            d["survives_join"] = 0
        d["join_pct"] = (round(100.0 * d["survives_join"] / d["yes"], 1)
                         if d["yes"] else 0.0)

        # max tick gap (hours)
        try:
            rows = conn.execute(
                "SELECT timestamp FROM ticks ORDER BY timestamp").fetchall()
            import datetime as _dt
            mg = 0.0
            prev = None
            for (ts,) in rows:
                try:
                    cur = _dt.datetime.fromisoformat(ts)
                except Exception:
                    continue
                if prev is not None:
                    mg = max(mg, (cur - prev).total_seconds() / 3600.0)
                prev = cur
            d["max_gap_h"] = round(mg, 1)
        except Exception:
            d["max_gap_h"] = None

        # ---- observations ----
        ocols = _cols(conn, "observations")
        d["obs"] = _one(conn, "SELECT COUNT(*) FROM observations") or 0
        d["obs_max"] = _one(conn, "SELECT MAX(timestamp) FROM observations")
        if "obs_valid_time" in ocols:
            nn = _one(conn, "SELECT COUNT(*) FROM observations "
                      "WHERE obs_valid_time IS NOT NULL") or 0
            d["obs_valid_time"] = f"{nn}/{d['obs']}"
        else:
            d["obs_valid_time"] = "ABSENT"
        # stale-duplicate %: consecutive identical (temp_c, humidity)
        try:
            rs = conn.execute("SELECT temp_c,humidity FROM observations "
                              "ORDER BY timestamp").fetchall()
            dup = sum(1 for i in range(1, len(rs)) if rs[i] == rs[i - 1])
            d["obs_dup_pct"] = round(100.0 * dup / max(len(rs) - 1, 1))
        except Exception:
            d["obs_dup_pct"] = None

        # ---- forecast_snapshots ----
        fcols = _cols(conn, "forecast_snapshots")
        d["fc"] = _one(conn, "SELECT COUNT(*) FROM forecast_snapshots") or 0
        d["fc_max"] = _one(conn, "SELECT MAX(fetched_at) FROM forecast_snapshots")
        if "forecast_content_hash" in fcols:
            nn = _one(conn, "SELECT COUNT(*) FROM forecast_snapshots "
                      "WHERE forecast_content_hash IS NOT NULL") or 0
            d["fc_hash"] = f"{nn}/{d['fc']}"
        else:
            d["fc_hash"] = "ABSENT"
        if "run_hour" in fcols:
            rh = conn.execute("SELECT DISTINCT run_hour FROM forecast_snapshots "
                              "WHERE run_hour IS NOT NULL").fetchall()
            d["run_hour_vals"] = sorted({r[0] for r in rh})[:6]
        try:
            rs = conn.execute("SELECT ecmwf_peak,gfs_peak,icon_peak "
                              "FROM forecast_snapshots ORDER BY id").fetchall()
            dup = sum(1 for i in range(1, len(rs)) if rs[i] == rs[i - 1])
            d["fc_dup_pct"] = round(100.0 * dup / max(len(rs) - 1, 1))
        except Exception:
            d["fc_dup_pct"] = None

        # ---- resolutions (can we label m1/m2/is_winning?) ----
        d["res"] = _one(conn, "SELECT COUNT(*) FROM resolutions") or 0 \
            if "resolutions" in tabs else 0
        d["midday"] = _one(conn, "SELECT COUNT(*) FROM midday_resolutions") or 0 \
            if "midday_resolutions" in tabs else 0

        # ---- per-city verdict ----
        # D17 STALE_COLLECTOR: a collector that produced data but NEVER
        # emitted the post-redeploy schema (obs_valid_time AND
        # forecast_content_hash both all-NULL/ABSENT while obs>0) is a
        # DEAD / never-redeployed collector. Calibration-free: isolates
        # lagos (0/178 & 0/6) without false-flagging healthy cities
        # (e.g. 178/448 & 15/25). Keyed on obs/forecast freshness, NOT
        # ticks — a daily ~02:00-16:00 UTC no-tick window is a NORMAL
        # MARKET_GAP, never a fail (DEVELOPER_DEBT.md D17). A
        # recency/lag-threshold refinement (max(obs.ts) lag) is deferred
        # to post-D6 calibration. Takes precedence over NO_TICKS/
        # NO_RESOLUTION (those are symptoms; this is the root cause).
        # NOTE: this only sets a CANDIDATE STALE_COLLECTOR — whether it
        # is a real dead collector or a benign no-market city is the
        # FINAL call of apply_market_gap_guard (D19, runs in main()).
        _ov = _frac_num(d.get("obs_valid_time"))
        _fh = _frac_num(d.get("fc_hash"))
        _stale = (d["obs"] > 0
                  and (_ov == 0 or d.get("obs_valid_time") == "ABSENT")
                  and (_fh == 0 or d.get("fc_hash") == "ABSENT"))
        if _stale:
            d["status"] = "STALE_COLLECTOR"
            d["issues"].append(
                f"dead/never-redeployed collector: obs_valid_time="
                f"{d.get('obs_valid_time')} fc_hash={d.get('fc_hash')} "
                f"(obs={d['obs']}, fc={d['fc']})")
        elif d["yes"] == 0:
            d["status"] = "NO_TICKS"
        elif d["survives_join"] == 0:
            d["status"] = "JOIN_FAIL"        # data won't reach features
        elif d["res"] == 0:
            d["status"] = "NO_RESOLUTION"    # can't train m1/m2/is_winning yet
        elif d["span_days"] is not None and d["span_days"] < 1:
            d["status"] = "THIN"
        elif d["bad_price"] and d["bad_price"] > 0:
            d["status"] = "PRICE_WARN"
        else:
            d["status"] = "OK"
    finally:
        conn.close()
    return d


def _parse_ts(s):
    """Parse an ISO-ish timestamp string → datetime, or None."""
    import datetime as _dt
    try:
        return _dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (ValueError, TypeError, AttributeError):
        return None


def apply_recency_stale(results: list, lag_h: float = 6.0) -> list:
    """D17 recency `STALE_COLLECTOR` *candidate* (cross-city).

    A city whose newest observation **and** newest forecast both lag the
    COHORT max by > `lag_h` hours has stalled WEATHER. This sets a
    CANDIDATE `STALE_COLLECTOR`; whether it is a genuine dead collector
    or a benign no-market gap is decided afterwards by
    `apply_market_gap_guard` (**D19**) — because the collector
    deliberately stops weather when a city has no Polymarket market
    (collector C1: no market ⇒ no ticks ⇒ no weather ⇒ nothing lost;
    auto-recovers). Catches the recency outage the calibration-free
    oVT/fcHash rule misses (the 2026-05-18 Americas batch: obs/fc stale
    8–14 h). Threshold deliberately wide; fine calibration deferred
    post-D6 (DEVELOPER_DEBT.md D17/D19). Mutates + returns `results`.
    """
    oms = [t for t in (_parse_ts(r.get("obs_max")) for r in results) if t]
    fms = [t for t in (_parse_ts(r.get("fc_max")) for r in results) if t]
    if not oms or not fms:
        return results
    cohort_obs, cohort_fc = max(oms), max(fms)
    for r in results:
        if r.get("status") in ("OPEN_ERROR", "CORRUPT", "STALE_COLLECTOR"):
            continue
        om, fm = _parse_ts(r.get("obs_max")), _parse_ts(r.get("fc_max"))
        if om is None or fm is None:
            continue
        obs_lag = (cohort_obs - om).total_seconds() / 3600.0
        fc_lag = (cohort_fc - fm).total_seconds() / 3600.0
        if obs_lag > lag_h and fc_lag > lag_h:
            r["status"] = "STALE_COLLECTOR"
            r.setdefault("issues", []).append(
                f"recency: obs {obs_lag:.1f}h / fc {fc_lag:.1f}h behind "
                f"cohort (> {lag_h:.0f}h) — stalled weather (candidate; "
                f"D19 market-activity guard decides fault vs MARKET_GAP)")
    return results


def _has_recent_market_activity(r, cohort_tick_max, lag_h):
    """D19 shared predicate: did this city have an ACTIVE market in the
    window? (recent ticks ⇒ a market is/was discovered ⇒ the collector
    SHOULD have been collecting weather).

    True  → recent ticks (tick_max within `lag_h` of the cohort newest).
    False → no/old ticks ⇒ benign no-market city (collector C1 design),
            NOT a dead collector.
    The SAME definition the collector monitor (C5) must use so the ML
    GATE and the collector never disagree. Calendar-decoupled; only
    `lag_h` is post-D6 calibration.
    """
    tm = _parse_ts(r.get("tick_max"))
    if tm is None or cohort_tick_max is None:
        return False                       # no ticks ⇒ no active market
    tick_lag = (cohort_tick_max - tm).total_seconds() / 3600.0
    return tick_lag <= lag_h


def apply_market_gap_detection(results: list, lag_h: float = 6.0) -> list:
    """**D17.V.1** — explicit `MARKET_GAP` as a first-class verdict.

    Extends the D19 conjunction guard (which only emerges `MARKET_GAP`
    as a DOWNGRADE from `STALE_COLLECTOR`) by also labelling cities
    whose **weather is FRESH** but whose **market has gone quiet** (no
    recent ticks relative to the cohort). Without this, such cities
    silently keep status `OK` and the operator cannot see at a glance
    that the city is currently in a no-market window.

    Rule (symmetric with D19's shared `_has_recent_market_activity`):
      * Only relabels `status == "OK"` (does NOT touch
        `STALE_COLLECTOR` / `CORRUPT` / `OPEN_ERROR` / `NO_TICKS` /
        `JOIN_FAIL` / `PRICE_WARN` / `THIN` — they carry their own
        meanings).
      * Requires the city to have HISTORICAL ticks (`tick_max` not
        `None`) — a city that never traded stays `NO_TICKS`, not
        `MARKET_GAP`.
      * Requires `_has_recent_market_activity(...) == False`.

    Emits `[INFO]`, never `[FAIL]` (same semantics as D19). Cross-ref
    `DEVELOPER_DEBT.md` D17.V.1; `DEVELOPER_DEBT_PLAN.md` Phase 1.5.
    """
    ticks = [t for t in (_parse_ts(r.get("tick_max")) for r in results) if t]
    cohort_tick_max = max(ticks) if ticks else None
    if cohort_tick_max is None:
        return results
    for r in results:
        if r.get("status") != "OK":
            continue
        if r.get("tick_max") is None:
            continue                          # never traded ⇒ stays NO_TICKS
        if not _has_recent_market_activity(r, cohort_tick_max, lag_h):
            r["status"] = "MARKET_GAP"
            r.setdefault("issues", []).append(
                f"D17.V.1: no recent market activity (tick_max="
                f"{r.get('tick_max')} lags cohort by > {lag_h:.0f}h) "
                f"with fresh weather ⇒ benign MARKET_GAP (collector C1; "
                f"auto-recovers when a market returns)")
    return results


def apply_market_gap_guard(results: list, lag_h: float = 6.0) -> list:
    """D19 conjunction guard — corrects the D17 over-flag (`f73d228`).

    Run AFTER both D17 rules (per-city oVT/fcHash in `analyze_city`,
    cross-city recency in `apply_recency_stale`). A `STALE_COLLECTOR`
    is a GATE-failing fault **only if** weather is stale **AND** the
    city had an active market / recent ticks (the gate *should* have
    run weather but didn't ⇒ genuine fault, e.g. a live Open-Meteo 429
    or a fetch crash). Otherwise the staleness is the **expected**
    consequence of having no Polymarket market (collector C1 —
    WITHDRAWN as a defect: no market ⇒ no ticks ⇒ no weather ⇒ nothing
    lost; auto-recovers, e.g. Atlanta) → downgrade to the benign
    `MARKET_GAP` so the GATE does not fail for a non-problem.

    Never touches `CORRUPT`/`OPEN_ERROR`. Mutates + returns `results`.
    """
    ticks = [t for t in (_parse_ts(r.get("tick_max")) for r in results) if t]
    cohort_tick_max = max(ticks) if ticks else None
    for r in results:
        if r.get("status") != "STALE_COLLECTOR":
            continue
        if _has_recent_market_activity(r, cohort_tick_max, lag_h):
            r.setdefault("issues", []).append(
                "D19: recent ticks + stale weather ⇒ GENUINE dead "
                "collector (market was active but weather stalled)")
            continue                       # keep STALE_COLLECTOR (real fault)
        r["status"] = "MARKET_GAP"
        r.setdefault("issues", []).append(
            f"D19: stale weather but NO recent market/ticks "
            f"(tick_max={r.get('tick_max')}, mkt_target="
            f"{r.get('mkt_target_max')}) ⇒ benign MARKET_GAP, not a dead "
            f"collector — collector intentionally stops weather with no "
            f"market (collector C1); auto-recovers when a market returns")
    return results


def duckdb_coverage(duckdb_dir: Path) -> list:
    dbs = sorted(glob(str(duckdb_dir / "*.duckdb")))
    if not dbs:
        return []
    try:
        import duckdb
    except ImportError:
        return [{"_warn": "duckdb not installed; skipping DuckDB coverage"}]
    out = []
    for f in dbs:
        city = os.path.basename(f).replace(".duckdb", "")
        try:
            c = duckdb.connect(f, read_only=True)
            tk = c.execute("SELECT COUNT(*),MIN(timestamp),MAX(timestamp) "
                           "FROM ticks").fetchone()
            ocols = [r[1] for r in c.execute(
                "PRAGMA table_info('observations')").fetchall()]
            ov = (c.execute("SELECT COUNT(*) FROM observations "
                            "WHERE obs_valid_time IS NOT NULL").fetchone()[0]
                  if "obs_valid_time" in ocols else "ABSENT")
            c.close()
            out.append({"city": city, "duck_ticks": tk[0],
                        "duck_min": str(tk[1])[:16], "duck_max": str(tk[2])[:16],
                        "duck_obs_valid": ov})
        except Exception as e:
            out.append({"city": city, "error": str(e)})
    return out


def main():
    ap = argparse.ArgumentParser(description="Read-only data-quality dashboard")
    ap.add_argument("--source", choices=["sqlite", "duckdb"], default="sqlite")
    ap.add_argument("--data-dir", default=str(REPO / "data" / "raw"))
    ap.add_argument("--duckdb-dir", default=str(REPO / "pipeline" / "db"))
    ap.add_argument("--city", help="analyze a single city slug")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.source == "duckdb":
        rows = duckdb_coverage(Path(args.duckdb_dir))
        print(json.dumps(rows, indent=2, default=str) if args.json
              else "\n".join(str(r) for r in rows) or "(no DuckDB files)")
        return

    data_dir = Path(args.data_dir)
    dbs = sorted(glob(str(data_dir / "*.db")))
    if args.city:
        dbs = [p for p in dbs if Path(p).stem == args.city]
    if not dbs:
        print(f"No *.db in {data_dir}", file=sys.stderr)
        sys.exit(1)

    results = [analyze_city(Path(p)) for p in dbs]
    apply_recency_stale(results)            # D17 rule 2 (candidate)
    apply_market_gap_guard(results)         # D19 conjunction guard
    apply_market_gap_detection(results)     # D17.V.1 first-class verdict

    if args.json:
        print(json.dumps(results, indent=2, default=str))
        return

    hdr = (f"{'city':14}{'span_d':>7}{'YES':>8}{'pvalid':>8}{'join%':>7}"
           f"{'obs':>6}{'oDup%':>6}{'fc':>5}{'fcDup%':>7}{'res':>5}"
           f"  oVT / fcHash / status")
    print(hdr)
    print("-" * len(hdr))
    agg = {"yes": 0, "surv": 0, "res": 0, "ok": 0}
    flags = {}
    for r in results:
        if r.get("status") in ("OPEN_ERROR", "CORRUPT"):
            flags[r["status"]] = flags.get(r["status"], 0) + 1
            print(f"{r['city']:14}  {r['status']} {r['issues']}")
            continue
        agg["yes"] += r["yes"]; agg["surv"] += r["survives_join"]
        agg["res"] += r["res"]
        flags[r["status"]] = flags.get(r["status"], 0) + 1
        if r["status"] == "OK":
            agg["ok"] += 1
        print(f"{r['city']:14}{str(r['span_days']):>7}{r['yes']:>8}"
              f"{r['price_valid']:>8}{r['join_pct']:>7}{r['obs']:>6}"
              f"{str(r['obs_dup_pct']):>6}{r['fc']:>5}"
              f"{str(r['fc_dup_pct']):>7}{r['res']:>5}"
              f"  {r['obs_valid_time']} / {r['fc_hash']} / {r['status']}")

    print("-" * len(hdr))
    n = len(results)
    print(f"cities={n}  YES_ticks={agg['yes']:,}  survive_join={agg['surv']:,} "
          f"({100*agg['surv']/max(agg['yes'],1):.1f}%)  with_resolution="
          f"{sum(1 for r in results if r.get('res',0)>0)}/{n}  "
          f"OK={agg['ok']}/{n}")
    print("status breakdown:", flags)

    if flags.get("CORRUPT"):
        bad = [r["city"] for r in results if r.get("status") == "CORRUPT"]
        print(f"\n[FAIL] CORRUPT database(s): {bad} -- the GATE MUST FAIL. "
              f"A malformed primary table is NOT pure-Python recoverable; "
              f"quarantine + re-pull from the VPS. Runbook: "
              f"docs/WEEKLY_MAINTENANCE.md -> 'Corrupt city DB "
              f"(detect / repair)'.")

    if flags.get("STALE_COLLECTOR"):
        dead = [r["city"] for r in results
                if r.get("status") == "STALE_COLLECTOR"]
        print(f"\n[FAIL] STALE_COLLECTOR (dead/never-redeployed): {dead} "
              f"-- the GATE MUST FAIL for these. obs_valid_time AND "
              f"forecast_content_hash all-NULL while obs>0 => the collector "
              f"never produced the post-redeploy schema. NOT a market gap "
              f"(weather is collected independently of Polymarket markets "
              f"-- a daily ~02:00-16:00 UTC no-tick window is NORMAL). "
              f"Action: restart the collector on the VPS; exclude these "
              f"cities from training until fixed. See DEVELOPER_DEBT.md D17.")

    if flags.get("MARKET_GAP"):
        gap = [r["city"] for r in results
               if r.get("status") == "MARKET_GAP"]
        print(f"\n[INFO] MARKET_GAP (benign, GATE does NOT fail): {gap} "
              f"-- stale weather but NO recent market/ticks. The collector "
              f"intentionally stops weather when a city has no Polymarket "
              f"market (collector C1); this is EXPECTED and auto-recovers "
              f"when a market returns (e.g. Atlanta). NOT a dead collector "
              f"-- D19 conjunction guard (corrects the D17 over-flag). See "
              f"DEVELOPER_DEBT.md D19.")

    # DuckDB coverage (ingested vs collected) — pre-sync awareness
    dd = duckdb_coverage(Path(args.duckdb_dir))
    if dd:
        ingested = [x for x in dd if "city" in x]
        print(f"\nDuckDB store: {len(ingested)} city/ies ingested "
              f"(of {n} local). Cities NOT yet in DuckDB are at risk if you "
              f"overwrite their .db via sync BEFORE ingesting.")
        for x in ingested[:8]:
            print(f"  {x.get('city','?'):14} duck_ticks={x.get('duck_ticks','?')} "
                  f"{x.get('duck_min','?')}->{x.get('duck_max','?')} "
                  f"obs_valid={x.get('duck_obs_valid','?')}")
    else:
        print("\nDuckDB store: EMPTY (no pipeline/db/*.duckdb). Run "
              "`python scripts/run_ingestion.py` BEFORE syncing/overwriting "
              "data/raw, or the local-only dates exist only in data/raw.")

    print("\nLegend: join% = YES ticks that reach features (bin_tokens+"
          "market_info join). oDup%/fcDup% = stale consecutive duplicates. "
          "oVT/fcHash = obs_valid_time / forecast_content_hash coverage "
          "(ABSENT = pre-fix collector schema). STALE_COLLECTOR = real "
          "dead weather collector (GATE FAILS); MARKET_GAP = stale "
          "weather but no market ⇒ benign, expected, auto-recovers (D19).")


if __name__ == "__main__":
    main()
