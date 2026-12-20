"""
Narrow CPR + volume spike + first 5-min candle breakout (AFL replica).
Free data via yfinance.

Rules (same as your AFL):
  - First 5-min candle of the day (09:15 bar)
  - Narrow CPR: |2*pivot - (PDH+PDL)| < prevClose * CPR_PCT / 100
  - Volume of that candle > 21-bar average volume * VOL_MULT
  - BUY if close > previous day high, SELL if close < previous day low

Setup:  pip install yfinance pandas
Needs:  symbols.txt (one NSE symbol per line, no .NS)
Output: results_cpr.json
"""
import json
from datetime import datetime

import pandas as pd

CPR_PCT = 0.05      # your "CPR Range %" parameter
VOL_MULT = 6        # your "Volume Multiplier" parameter
BATCH = 80


def check(daily: pd.DataFrame, m5: pd.DataFrame):
    daily, m5 = daily.dropna(), m5.dropna()
    if len(daily) < 5 or len(m5) < 30:
        return None, None

    last_day = m5.index[-1].date()
    prev = daily[[d.date() < last_day for d in daily.index]]
    if prev.empty:
        return None, None
    pdh, pdl, pdc = [float(x) for x in prev[["High", "Low", "Close"]].iloc[-1]]

    day = m5[m5.index.date == last_day]
    first = day[(day.index.hour == 9) & (day.index.minute == 15)]
    if first.empty:
        return last_day, None
    bar = first.iloc[0]
    ts = first.index[0]

    pivot = (pdh + pdl + pdc) / 3
    cpr_width = abs(2 * pivot - (pdh + pdl))
    narrow = cpr_width < pdc * CPR_PCT / 100

    vol = float(bar["Volume"])
    avg21 = float(m5["Volume"].rolling(21).mean().loc[ts])   # includes this bar, like AFL MA()
    avg20 = float(m5["Volume"].rolling(20).mean().loc[ts])
    vol_ok = avg21 > 0 and vol > avg21 * VOL_MULT

    close = float(bar["Close"])
    buy = narrow and vol_ok and close > pdh
    sell = narrow and vol_ok and close < pdl
    if not (buy or sell):
        return last_day, None

    return last_day, {
        "side": "BUY" if buy else "SELL",
        "close": round(close, 2),
        "pdh": round(pdh, 2),
        "pdl": round(pdl, 2),
        "volume": int(vol),
        "avg_vol": int(avg20),
        "vol_ratio": round(vol / avg21, 1),
        "cpr_width": round(cpr_width, 3),
        "cpr_pct": round(cpr_width / pdc * 100, 3),
    }


def main():
    import yfinance as yf

    with open("symbols.txt") as f:
        symbols = [s.strip().upper() for s in f if s.strip()]
    tickers = [s + ".NS" for s in symbols]

    results, session = [], None
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i : i + BATCH]
        try:
            d = yf.download(batch, period="1y", interval="1d",
                            group_by="ticker", progress=False, threads=True)
            m = yf.download(batch, period="30d", interval="5m",
                            group_by="ticker", progress=False, threads=True)
        except Exception:
            continue
        for t in batch:
            try:
                day, r = check(d[t], m[t])
            except Exception:
                continue
            if day and (session is None or day > session):
                session = day
            if r:
                r["symbol"] = t.replace(".NS", "")
                results.append(r)

    results.sort(key=lambda x: x["vol_ratio"], reverse=True)
    out = {"updated": datetime.now().isoformat(timespec="seconds"),
           "session": str(session) if session else None,
           "matches": results}
    with open("results_cpr.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(results)} matches for session {session}")


if __name__ == "__main__":
    main()
