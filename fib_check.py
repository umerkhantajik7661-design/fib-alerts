import json
import os
import time
import urllib.request
from pathlib import Path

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
]

BASE = "https://openapi.blofin.com/api/v1/market/candles"
LOOKBACK = {"1D": 90, "4H": 120}
ZONE = (0.75, 0.786)

NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
STATE = Path("state.json")


def fetch(sym, tf):
    url = f"{BASE}?instId={sym}-USDT&bar={tf}&limit=300"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        body = json.loads(r.read())
    if str(body.get("code")) != "0" or not body.get("data"):
        raise ValueError(f"no data ({body.get('msg')})")
    rows = body["data"][::-1]  # API gives newest first, flip to oldest first
    return pd.DataFrame(
        [[float(x) for x in r[:5]] for r in rows],
        columns=["ts", "Open", "High", "Low", "Close"],
    )


def zone_for(df, lookback):
    w = df.iloc[:-1].tail(lookback)  # skip the still-forming candle
    hi, lo = float(w["High"].max()), float(w["Low"].min())
    diff = hi - lo
    uptrend = w["High"].idxmax() > w["Low"].idxmin()
    if uptrend:
        a, b = hi - diff * ZONE[0], hi - diff * ZONE[1]
    else:
        a, b = lo + diff * ZONE[0], lo + diff * ZONE[1]
    return ("UP" if uptrend else "DOWN"), hi, lo, min(a, b), max(a, b)


def notify(msg):
    print(f"ALERT: {msg}", flush=True)
    if not NTFY_TOPIC:
        print("[warn] NTFY_TOPIC not set")
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode(), method="POST")
        urllib.request.urlopen(req, timeout=10)
    except Exception as ex:
        print(f"[notify error] {ex}")


def main():
    alerted = set(json.loads(STATE.read_text())) if STATE.exists() else set()
    failed = []

    for sym in SYMBOLS:
        for tf in ("4H", "1D"):
            try:
                df = fetch(sym, tf)
                time.sleep(0.25)  # stay under rate limits
                if len(df) < 15:
                    failed.append(f"{sym} {tf}: too little data")
                    continue
                trend, hi, lo, z_lo, z_hi = zone_for(df, LOOKBACK[tf])
                last = df.iloc[-1]
                price = float(last["Close"])
                touched = float(last["Low"]) <= z_hi and float(last["High"]) >= z_lo
                key = f"{sym}|{tf}|{hi:.6g}|{lo:.6g}"
                if touched and key not in alerted:
                    alerted.add(key)
                    notify(f"{sym} {tf}: price {price:.6g} hit the "
                           f"{ZONE[0]}-{ZONE[1]} fib zone "
                           f"({z_lo:.6g} - {z_hi:.6g}) "
                           f"| swing {lo:.6g}-{hi:.6g} ({trend}trend)")
            except Exception as ex:
                failed.append(f"{sym} {tf}: {ex}")
                time.sleep(0.25)

    STATE.write_text(json.dumps(sorted(alerted)[-500:], indent=1))
    if failed:
        print(f"\n{len(failed)} problems:")
        for f in failed:
            print("  ", f)
    print("done")


if __name__ == "__main__":
    main()
