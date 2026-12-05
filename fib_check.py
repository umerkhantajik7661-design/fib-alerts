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
LOOKBACK = {"1D": 90, "4H": 120}   # candles used to find the swing
ZONE = (0.75, 0.786)               # retracement zone
SEND_TOUCH = True        # notification 1: every zone touch (plain, like before)
COMBO_ONLY_STRONG = False  # True = notification 2 only when EMA sits in the zone
PRIO_TOUCH, PRIO_SETUP, PRIO_STRONG = "3", "4", "5"   # ntfy priority (1-5)
MIN_SWING_ATR = 4.0      # setups: skip swings smaller than this many ATRs (0 = off)
REQUIRE_HTF = False      # setups: True = only when the bigger-timeframe trend agrees
EMA_LEN = 50             # EMA used for the "STRONG" confluence check
HTF_EMA = 20             # EMA used to judge the bigger-timeframe trend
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
    df["ema"] = df["c"].ewm(span=EMA_LEN, adjust=False).mean()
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
def signal_at(df, i, tf, hdir):
    """Look at candle i. Swing is measured from the candles BEFORE it."""
    lb = LOOKBACK[tf]
    if i < lb + 15:
        return None
    w = df.iloc[i - lb:i]
    hi, lo = float(w["h"].max()), float(w["l"].min())
    diff = hi - lo
    if diff <= 0:
        return None
    up = w["h"].idxmax() > w["l"].idxmin()  # low first, then high
    if up:   # pullback down toward the low -> long setup
        a, b = hi - diff * ZONE[0], hi - diff * ZONE[1]
        d, stop = 1, lo
        t1, t2 = hi - diff * 0.5, hi - diff * 0.382
    else:    # bounce up toward the high -> short setup
        a, b = lo + diff * ZONE[0], lo + diff * ZONE[1]
        d, stop = -1, hi
        t1, t2 = lo + diff * 0.5, lo + diff * 0.382
    z_lo, z_hi = min(a, b), max(a, b)

    row = df.iloc[i]
    if not (row["l"] <= z_hi and row["h"] >= z_lo):
        return None                      # did not touch the zone
    broken = (d == 1 and row["l"] < lo) or (d == -1 and row["h"] > hi)
    atr, ema = df["atr"].iloc[i - 1], df["ema"].iloc[i - 1]
    has_atr = bool(atr > 0)              # False when atr is NaN or zero

    entry = float(row["c"])
    return {
        "d": d, "hi": hi, "lo": lo, "z_lo": z_lo, "z_hi": z_hi,
        "stop": stop, "t1": t1, "t2": t2, "entry": entry, "hdir": hdir,
        "big": has_atr and diff >= MIN_SWING_ATR * atr,
        "confirmed": (d == 1 and row["c"] > z_hi and row["c"] > row["o"]) or
                     (d == -1 and row["c"] < z_lo and row["c"] < row["o"]),
        "htf_ok": hdir == d,
        "conf": has_atr and (z_lo - 0.5 * atr) <= ema <= (z_hi + 0.5 * atr),
        "valid": (not broken) and d * (t1 - entry) > 0 and d * (entry - stop) > 0,
    }


def passes(s):
    return s["big"] and (s["htf_ok"] or not REQUIRE_HTF)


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
                if len(cur) < LOOKBACK[tf] + 20 or len(hclosed) < HTF_EMA + 2:
                    continue
                ca, dirs = htf_dirs(hclosed, tf)
                i = len(cur) - 1  # the latest candle (may still be open)
                hdir = htf_dir_at(cur["ts"].iloc[i], ca, dirs)
                s = signal_at(cur, i, tf, hdir)
                if not s:
                    continue
                side = "LONG" if s["d"] == 1 else "SHORT"

                # ---- notification 1: plain zone touch (same as the first script)
                tkey = f"v5t|{sym}|{tf}|{s['hi']:.6g}|{s['lo']:.6g}"
                if SEND_TOUCH and tkey not in alerted:
                    alerted.add(tkey)
                    notify(f"TOUCH {sym} {tf}",
                           f"{sym} {tf}: price {s['entry']:.6g} hit the "
                           f"{ZONE[0]}-{ZONE[1]} fib zone "
                           f"({s['z_lo']:.6g} - {s['z_hi']:.6g}) | swing "
                           f"{s['lo']:.6g}-{s['hi']:.6g} "
                           f"({'UP' if s['d'] == 1 else 'DOWN'}trend)", PRIO_TOUCH)

                # ---- notification 2: filtered setup with the trade plan
                if not (s["valid"] and passes(s)):
                    continue
                if COMBO_ONLY_STRONG and not s["conf"]:
                    continue
                skey = f"v5s|{sym}|{tf}|{s['d']}|{s['hi']:.6g}|{s['lo']:.6g}"
                if skey in alerted:
                    continue
                alerted.add(skey)
                rr = abs(s["t1"] - s["entry"]) / abs(s["entry"] - s["stop"])
                trend = "up" if hdir > 0 else "down"
                agree = "agrees" if s["htf_ok"] else "against it"
                title = (f"{'STRONG ' if s['conf'] else ''}SETUP {side} {sym} {tf}")
                msg = (f"Price {s['entry']:.6g} is in the {ZONE[0]}-{ZONE[1]} zone "
                       f"({s['z_lo']:.6g}-{s['z_hi']:.6g}). Swing "
                       f"{s['lo']:.6g}-{s['hi']:.6g}. Candle may still be open: "
                       f"check the close.\n"
                       f"If it holds ({side}): stop {s['stop']:.6g} | "
                       f"T1 {s['t1']:.6g} (0.5) | T2 {s['t2']:.6g} (0.382) | "
                       f"R:R to T1 {rr:.1f}\n"
                       f"{HTF_OF[tf]} trend {trend} ({agree})"
                       + ("\nEMA%d sits in the zone" % EMA_LEN if s["conf"] else ""))
                notify(title, msg, PRIO_STRONG if s["conf"] else PRIO_SETUP)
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
        "touch only": lambda s: True,
        "+swing size": lambda s: s["big"],
        "+Daily trend": lambda s: s["big"] and s["htf_ok"],
        "+close-out": lambda s: s["big"] and s["htf_ok"] and s["confirmed"],
        "+EMA zone": lambda s: s["big"] and s["conf"],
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
            for i in range(LOOKBACK[tf] + 15, len(df) - 1):
                hdir = htf_dir_at(df["ts"].iloc[i], ca, dirs)
                s = signal_at(df, i, tf, hdir)
                if not s or not s["valid"]:
                    continue
                key = (round(s["hi"], 6), round(s["lo"], 6), s["d"])
                for m, f in modes.items():
                    if key in seen[m] or not f(s):
                        continue
                    seen[m].add(key)
                    r = simulate(df, i, s, HORIZON[tf])
                    if r is None:
                        continue
                    stats[tf][m].append(r)
                    if m == "+swing size":
                        per_sym.setdefault(sym, []).append(r)
        print(f"[ok] {sym}", flush=True)

    lines = []
    for tf in ("4H", "1D"):
        for m in modes:
            lines.append(f"{tf} {m}: {summarize(stats[tf][m])}")
    ranked = sorted(((sum(r[0] for r in v) / len(v), sym, len(v))
                     for sym, v in per_sym.items() if len(v) >= 3), reverse=True)
    lines.append("Best (+swing size, n>=3): " + ", ".join(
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






