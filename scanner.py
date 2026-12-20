"""
Intraday scanner (Chartink replica), free data via yfinance.

Conditions:
  1. Daily close (live price) > daily EMA(27)
  2. Latest 15m close > high of today's FIRST 15m candle (9:15-9:30)
  3. Latest 15m RSI(14) > 60
  4. Latest 15m close > daily EMA(8)
  5. Latest 15m close > 30

Setup:   pip install yfinance pandas
Usage:   put NSE symbols (one per line, no .NS) in symbols.txt, then
         python scanner.py
Run it during market hours (after ~9:30 AM IST), e.g. every 15 minutes.
"""
import json
from datetime import datetime

import pandas as pd
import yfinance as yf

BATCH = 80


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def check(daily: pd.DataFrame, m15: pd.DataFrame):
    daily, m15 = daily.dropna(), m15.dropna()
    if len(daily) < 30 or len(m15) < 30:
        return None

    last_day = m15.index[-1].date()
    today = m15[m15.index.date == last_day]
    first_high = today["High"].iloc[0]          # [=1] 15 minute high
    close15 = m15["Close"].iloc[-1]             # [0] 15 minute close

    # daily close series: past days + today's live price
    past = daily["Close"][[d.date() < last_day for d in daily.index]]
    live = pd.concat([past, pd.Series([close15])], ignore_index=True)

    ema27 = ema(live, 27).iloc[-1]
    ema8 = ema(live, 8).iloc[-1]
    rsi15 = rsi(m15["Close"], 14).iloc[-1]

    ok = (
        close15 > ema27
        and close15 > first_high
        and rsi15 > 60
        and close15 > ema8
        and close15 > 30
    )
    if not ok:
        return None
    return {
        "close": round(float(close15), 2),
        "first_candle_high": round(float(first_high), 2),
        "rsi15": round(float(rsi15), 1),
        "ema8": round(float(ema8), 2),
        "ema27": round(float(ema27), 2),
    }


def main():
    with open("symbols.txt") as f:
        symbols = [s.strip().upper() for s in f if s.strip()]
    tickers = [s + ".NS" for s in symbols]

    results = []
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i : i + BATCH]
        d = yf.download(batch, period="1y", interval="1d",
                        group_by="ticker", progress=False, threads=True)
        m = yf.download(batch, period="30d", interval="15m",
                        group_by="ticker", progress=False, threads=True)
        for t in batch:
            try:
                r = check(d[t], m[t])
            except Exception:
                continue
            if r:
                r["symbol"] = t.replace(".NS", "")
                results.append(r)

    results.sort(key=lambda x: x["rsi15"], reverse=True)
    out = {"updated": datetime.now().isoformat(timespec="seconds"),
           "matches": results}
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"{len(results)} matches")
    if results:
        print(pd.DataFrame(results).set_index("symbol").to_string())


if __name__ == "__main__":
    main()
