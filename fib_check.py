import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# BloFin symbols (the part before USDT)
SYMBOLS = [
    "XAU", "XAG",
    "NVDA", "AMD", "LLY", "AVGO", "GOOGL", "TSLA", "PLTR",
    "SNDK", "MU", "ANT", "MSTR", "SPY", "SOXL", "META", "SPCX",
    "SKHY", "LITE", "DRAM", "MSFT", "COIN", "AAPL", "NBIS", "COHR",
    "DELL", "BE", "MRVL", "ASML", "CRCL", "IONQ", "TSM", "AMZN",
    "WDC", "EWY", "INTC", "SOXS", "COST", "CBRS", "AMAT", "NFLX",
    "ARM", "STX", "HOOD", "TTWO", "EWJ", "CRWD", "ALAB", "QCOM",
    "SMH", "SNOW", "TMF", "IREN", "SNPS", "NKE", "JPM", "MCD",
    "UNH", "ADBE", "ABBV", "NOW", "ORCL", "BRKB", "BMNR", "RKLB",
    "LRCX", "QNTX", "BSP", "CYPH", "AMGN", "APP", "CRWV", "KO",
    "AAOI", "GS", "IBM", "CVNA", "IWM", "GLW", "MRNA", "DKNG",
    "XOM", "ASTS", "SNXX", "MRK", "UVXY", "BX",
    "CL", "STRK", "ALGO", "ONDO", "ICP", "ZEREBRO",
]

# ---- SETTINGS (change these to loosen or tighten the alerts) ----------------
WINDOWS = [15, 20, 25, 30, 40, 50, 60, 75, 90, 105, 120]   # lookbacks, in candles
ZONE = (0.75, 0.786)               # retracement zone
MIN_LEG_ATR = 4.0        # ignore swings smaller than this many ATRs (kills tiny noise)
KILL_LEVEL = 0.786       # swing is dead once a candle CLOSES beyond this level
ONLY_CONFLUENCE = False  # True = only alert when zones from 2+ swings overlap
MAX_LINES = 5            # most zones listed in one notification
PRIO_TOUCH, PRIO_CONFLUENCE = "3", "4"   # ntfy priority (1-5)
HTF_EMA = 20             # EMA used to judge the bigger-timeframe trend (info only)
HORIZON = {"4H": 18, "1D": 10}     # backtest: candles allowed to reach target
# -----------------------------------------------------------------------------

BASE = "https://openapi.blofin.com/api/v1/market/candles"
HTF_OF = {"4H": "1D", "1D": "1W"}
PERIOD_MS = {"4H": 4 * 3600 * 1000, "1D": 86400000, "1W": 7 * 86400000}
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
STATE = Path("state.json")


# ---------------------------- data ------------------------------------------
def fetch(sym, bar, want=300):
    rows, after = [], None
    while len(rows) < want:
        url = f"{BASE}?instId={sym}-USDT&bar={bar}&limit=300"
        if after:
            url += f"&after={after}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            body = json.loads(r.read())
        time.sleep(0.25)  # stay under rate limits
        data = body.get("data") or []
        if str(body.get("code")) != "0" or not data:
            if not rows:
                raise ValueError(f"no data ({body.get('msg')})")
            break
        rows += data
        after = data[-1][0]  # oldest timestamp so far (API is newest first)
        if len(data) < 300:
            break
    df = pd.DataFrame([[float(x) for x in r[:5]] for r in rows],
                      columns=["ts", "o", "h", "l", "c"])
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df.tail(want).reset_index(drop=True)


def add_ind(df):
    pc = df["c"].shift(1)
    tr = pd.concat([df["h"] - df["l"], (df["h"] - pc).abs(),
                    (df["l"] - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    return df


def htf_dirs(htf, tf):
    """Bigger-timeframe trend per candle: +1 if close above its EMA, else -1."""
    ema = htf["c"].ewm(span=HTF_EMA, adjust=False).mean()
    dirs = np.where(htf["c"] > ema, 1, -1)
    closes_at = htf["ts"].values + PERIOD_MS[HTF_OF[tf]]
    return closes_at, dirs


def htf_dir_at(ts, closes_at, dirs):
    idx = np.searchsorted(closes_at, ts, side="right") - 1
    return int(dirs[idx]) if idx >= 0 else 0


# ---------------------------- signal logic ----------------------------------
def window_signals(df, i, hdir):
    """For every lookback in WINDOWS, take that window's high and low (measured from
    the candles BEFORE candle i), build the fib zone, and report every zone that
    candle i touches. Identical swings found by several windows are reported once."""
    h, l, c = df["h"].values, df["l"].values, df["c"].values
    atr = df["atr"].values
    if i < 1 or not (atr[i - 1] > 0):
        return []
    out, seen = [], set()
    for W in WINDOWS:
        if i - W < 0:
            continue
        hv, lv = h[i - W:i], l[i - W:i]
        hp, lp = int(hv.argmax()), int(lv.argmin())
        if hp == lp:
            continue
        hi_i, lo_i = i - W + hp, i - W + lp
        hi_p, lo_p = float(hv[hp]), float(lv[lp])
        if hp < lp:       # high first, then low: down leg -> bounce zone -> short
            ai, ap, bi, bp, d = hi_i, hi_p, lo_i, lo_p, -1
        else:             # low first, then high: up leg -> pullback zone -> long
            ai, ap, bi, bp, d = lo_i, lo_p, hi_i, hi_p, 1
        leg = ap - bp
        if abs(leg) < MIN_LEG_ATR * atr[i - 1]:
            continue
        z1, z2 = bp + ZONE[0] * leg, bp + ZONE[1] * leg
        z_lo, z_hi = min(z1, z2), max(z1, z2)
        if not (l[i] <= z_hi and h[i] >= z_lo):
            continue                      # candle did not touch the zone
        key = (round(ap, 6), round(bp, 6), d)
        if key in seen:
            continue
        kill = bp + KILL_LEVEL * leg
        sh, sl, sc = h[bi + 1:i], l[bi + 1:i], c[bi + 1:i]
        if d == -1:       # short: price bounced up toward the old high
            dead = (h[i] > ap or c[i] > kill or
                    (len(sc) > 0 and (sh.max() > ap or (sc > kill).any())))
        else:             # long: price pulled back toward the old low
            dead = (l[i] < ap or c[i] < kill or
                    (len(sc) > 0 and (sl.min() < ap or (sc < kill).any())))
        if dead:
            continue                      # swing broken or price ran through the zone
        entry = float(c[i])
        t1, t2 = bp + 0.5 * leg, bp + 0.382 * leg
        if not (d * (t1 - entry) > 0 and d * (entry - ap) > 0):
            continue
        seen.add(key)
        out.append({"d": d, "a": ap, "b": bp, "z_lo": z_lo, "z_hi": z_hi,
                    "stop": ap, "t1": t1, "t2": t2, "entry": entry, "W": W,
                    "bars": bi - ai, "htf_ok": hdir == d, "hdir": hdir})
    return out


def has_confluence(sigs):
    """True if two different swings (same direction) have overlapping zones."""
    for x in range(len(sigs)):
        for y in range(x + 1, len(sigs)):
            p, q = sigs[x], sigs[y]
            if p["d"] == q["d"] and max(p["z_lo"], q["z_lo"]) <= min(p["z_hi"], q["z_hi"]):
                return True
    return False


# ---------------------------- live alerts -----------------------------------
def notify(title, msg, prio="3"):
    print(f"[{title}] {msg}", flush=True)
    if not NTFY_TOPIC:
        print("[warn] NTFY_TOPIC not set")
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode("utf-8"),
            method="POST", headers={"Title": title, "Priority": prio})
        urllib.request.urlopen(req, timeout=10)
    except Exception as ex:
        print(f"[notify error] {ex}")


def load_state():
    if STATE.exists():
        raw = json.loads(STATE.read_text())
        return raw.get("alerted", []) if isinstance(raw, dict) else raw
    return []


def scan():
    alerted = set(load_state())
    problems = []
    for sym in SYMBOLS:
        try:
            d1 = fetch(sym, "1D", 300)
            h4 = fetch(sym, "4H", 300)
            w1 = fetch(sym, "1W", 60)
        except Exception as ex:
            problems.append(f"{sym}: {ex}")
            continue
        for tf, df, htf in (("4H", h4, d1), ("1D", d1, w1)):
            try:
                cur = add_ind(df.copy()).reset_index(drop=True)  # incl. live candle
                hclosed = htf.iloc[:-1]
                if len(cur) < 40 or len(hclosed) < HTF_EMA + 2:
                    continue
                ca, dirs = htf_dirs(hclosed, tf)
                i = len(cur) - 1  # the latest candle (may still be open)
                hdir = htf_dir_at(cur["ts"].iloc[i], ca, dirs)
                sigs = window_signals(cur, i, hdir)
                keyed = [(f"v7|{sym}|{tf}|{s['d']}|{s['a']:.6g}|{s['b']:.6g}", s)
                         for s in sigs]
                new = [(k, s) for k, s in keyed if k not in alerted]
                if not new:
                    continue
                conf = has_confluence(sigs)
                if ONLY_CONFLUENCE and not conf:
                    continue
                for k, _ in new:
                    alerted.add(k)
                new_sigs = sorted((s for _, s in new), key=lambda s: s["W"])
                lines = []
                for s in new_sigs[:MAX_LINES]:
                    side = "LONG" if s["d"] == 1 else "SHORT"
                    rr = abs(s["t1"] - s["entry"]) / abs(s["entry"] - s["stop"])
                    trend = "up" if s["hdir"] > 0 else "down"
                    agree = "agrees" if s["htf_ok"] else "against"
                    lines.append(
                        f"{side} zone {s['z_lo']:.6g}-{s['z_hi']:.6g} | leg "
                        f"{s['a']:.6g} to {s['b']:.6g} ({s['bars']} candles, "
                        f"window {s['W']}) | stop {s['stop']:.6g} | T1 {s['t1']:.6g} "
                        f"| R:R {rr:.1f} | {HTF_OF[tf]} trend {trend} ({agree})")
                if len(new_sigs) > MAX_LINES:
                    lines.append(f"+{len(new_sigs) - MAX_LINES} more zones")
                sides = {s["d"] for s in new_sigs}
                side_txt = (" LONG" if sides == {1} else
                            " SHORT" if sides == {-1} else "")
                title = f"{'CONFLUENCE ' if conf else ''}TOUCH{side_txt} {sym} {tf}"
                body = (f"{sym} {tf}: price {new_sigs[0]['entry']:.6g} touched "
                        f"{len(new_sigs)} fib zone(s). Candle may still be open: "
                        f"check the close.\n" + "\n".join(lines)
                        + ("\nZones from different swings overlap here." if conf else ""))
                notify(title, body, PRIO_CONFLUENCE if conf else PRIO_TOUCH)
            except Exception as ex:
                problems.append(f"{sym} {tf}: {ex}")
    STATE.write_text(json.dumps(sorted(alerted)[-3000:], indent=1))
    if problems:
        print(f"\n{len(problems)} problems:")
        for p in problems:
            print("  ", p)
    print("done")


# ---------------------------- backtest --------------------------------------
def simulate(df, i, s, horizon):
    """Walk forward from candle i. Stop = swing extreme, target = 0.5 level."""
    d, entry, stop, t1 = s["d"], s["entry"], s["stop"], s["t1"]
    risk = abs(entry - stop)
    r_win = abs(t1 - entry) / risk
    last = min(i + horizon, len(df) - 1)
    if last <= i:
        return None
    for j in range(i + 1, last + 1):
        hit_stop = df["l"].iloc[j] <= stop if d == 1 else df["h"].iloc[j] >= stop
        hit_tgt = df["h"].iloc[j] >= t1 if d == 1 else df["l"].iloc[j] <= t1
        if hit_stop:
            return -1.0, "loss"       # if both hit in one candle, count the loss
        if hit_tgt:
            return r_win, "win"
    r = d * (df["c"].iloc[last] - entry) / risk
    return max(min(r, r_win), -1.0), "timeout"


def summarize(res):
    if not res:
        return "n=0"
    n = len(res)
    w = sum(1 for r in res if r[1] == "win")
    l = sum(1 for r in res if r[1] == "loss")
    avg = sum(r[0] for r in res) / n
    return f"n={n} win={w/n:.0%} loss={l/n:.0%} timeout={(n-w-l)/n:.0%} avgR={avg:+.2f}"


def run_backtest():
    modes = {
        "all windows": lambda s: True,
        "windows 15-30": lambda s: s["W"] <= 30,
        "windows 40-60": lambda s: 40 <= s["W"] <= 60,
        "windows 75-120": lambda s: s["W"] >= 75,
        "trend agrees": lambda s: s["htf_ok"],
    }
    stats = {tf: {m: [] for m in modes} for tf in ("4H", "1D")}
    per_sym = {}
    for sym in SYMBOLS:
        try:
            d1 = fetch(sym, "1D", 1000)
            h4 = fetch(sym, "4H", 1800)
            w1 = fetch(sym, "1W", 300)
        except Exception as ex:
            print(f"[skip] {sym}: {ex}")
            continue
        for tf, df, htf in (("4H", h4, d1), ("1D", d1, w1)):
            df = add_ind(df.copy())
            ca, dirs = htf_dirs(htf, tf)
            seen = {m: set() for m in modes}
            for i in range(30, len(df) - 1):
                hdir = htf_dir_at(df["ts"].iloc[i], ca, dirs)
                for s in window_signals(df, i, hdir):
                    key = (round(s["a"], 6), round(s["b"], 6), s["d"])
                    for m, f in modes.items():
                        if key in seen[m] or not f(s):
                            continue
                        seen[m].add(key)
                        r = simulate(df, i, s, HORIZON[tf])
                        if r is None:
                            continue
                        stats[tf][m].append(r)
                        if m == "all windows":
                            per_sym.setdefault(sym, []).append(r)
        print(f"[ok] {sym}", flush=True)

    lines = []
    for tf in ("4H", "1D"):
        for m in modes:
            lines.append(f"{tf} {m}: {summarize(stats[tf][m])}")
    ranked = sorted(((sum(r[0] for r in v) / len(v), sym, len(v))
                     for sym, v in per_sym.items() if len(v) >= 3), reverse=True)
    lines.append("Best (all windows, n>=3): " + ", ".join(
        f"{s} {a:+.2f}R({n})" for a, s, n in ranked[:6]))
    lines.append("Worst: " + ", ".join(
        f"{s} {a:+.2f}R({n})" for a, s, n in ranked[-4:]))
    lines.append("Win = 0.5 level before swing extreme. No fees.")
    report = "\n".join(lines)
    print("\n" + report)
    notify("Fib backtest results", report, "3")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "backtest":
        run_backtest()
    else:
        scan()
                


                


