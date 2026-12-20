"""
Multi-timeframe momentum scan (Chartink replica), free data via yfinance.

Rules (price = latest live price, like Chartink's "daily close"):
  1. Price > close 23 trading days ago (and >= 97% of it)
  2. Price > average of daily (O+H+L+C)/4 over the previous 22 days
  3. 15-min RSI(14) > 60 and 10-min RSI(14) > 65
  4. Daily RSI(14) between 60 and 80, weekly RSI(14) < 80
  5. Price > ATR(14) (daily)
  6. Price > yesterday's close, and 30-min close > high 7 days ago
  7. Price > yesterday's high * 1.01
  8. Latest 15-min close > yesterday's close

NOT included: your saved Chartink group {33489}. Use symbols.txt as the universe,
or send me that scan's conditions and I will add them.

Setup:  pip install yfinance pandas
Output: results_mom.json
"""
import json
from datetime import datetime

import pandas as pd

BATCH = 80


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(h, l, c, n: int = 14) -> pd.Series:
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def bars(m5: pd.DataFrame, rule: str, offset: str) -> pd.DataFrame:
    """Build 10/15/30-min candles from 5-min data, aligned to the 9:15 open."""
    o = m5.resample(rule, origin="start_day", offset=offset).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    return o.dropna()


def check(daily: pd.DataFrame, m5: pd.DataFrame):
    daily, m5 = daily.dropna(), m5.dropna()
    if len(m5) < 300:
        return None
    last_day = m5.index[-1].date()
    prev = daily[[d.date() < last_day for d in daily.index]][["Open", "High", "Low", "Close"]].copy()
    if len(prev) < 100:
        return None
    prev.index = pd.to_datetime([d.date() for d in prev.index])

    today = m5[m5.index.date == last_day]
    price = float(m5["Close"].iloc[-1])
    row = pd.DataFrame(
        [[float(today["Open"].iloc[0]), float(today["High"].max()),
          float(today["Low"].min()), price]],
        columns=prev.columns, index=[pd.Timestamp(last_day)])
    full = pd.concat([prev, row])
    c = full["Close"]

    prev_close = float(c.iloc[-2])
    prev_high = float(full["High"].iloc[-2])
    c23 = float(c.iloc[-24])
    h7 = float(full["High"].iloc[-8])
    ohlc4 = ((full["Open"] + full["High"] + full["Low"] + full["Close"]) / 4).iloc[-23:-1]
    avg22 = float(ohlc4.mean())

    rsi_d = float(rsi(c).iloc[-1])
    rsi_w = float(rsi(c.resample("W-FRI").last().dropna()).iloc[-1])
    atr14 = float(atr(full["High"], full["Low"], c).iloc[-1])

    b15 = bars(m5, "15min", "0min")
    b10 = bars(m5, "10min", "5min")
    b30 = bars(m5, "30min", "15min")
    rsi15 = float(rsi(b15["Close"]).iloc[-1])
    rsi10 = float(rsi(b10["Close"]).iloc[-1])
    close30 = float(b30["Close"].iloc[-1])

    conds = {
        "trend23": price >= c23 * 0.97 and price > c23,
        "above_avg22": price > avg22,
        "rsi15": rsi15 > 60,
        "rsi10": rsi10 > 65,
        "rsi_d": 60 < rsi_d < 80,
        "rsi_w": rsi_w < 80,
        "atr": price > atr14,
        "up_today": price > prev_close,
        "close30_gt_h7": close30 > h7,
        "gap_1pct": price > prev_high * 1.01,
        "close15_gt_prev": float(b15["Close"].iloc[-1]) > prev_close,
    }
    ok = all(conds.values())
    check.last_conds = conds
    if not ok:
        return None
    return {
        "close": round(price, 2),
        "chg_pct": round((price / prev_close - 1) * 100, 2),
        "above_pdh_pct": round((price / prev_high - 1) * 100, 2),
        "gain23_pct": round((price / c23 - 1) * 100, 1),
        "rsi15": round(rsi15, 1), "rsi10": round(rsi10, 1),
        "rsi_d": round(rsi_d, 1), "rsi_w": round(rsi_w, 1),
    }


def main():
    import yfinance as yf

    with open("symbols.txt") as f:
        symbols = [s.strip().upper() for s in f if s.strip()]
    tickers = [s + ".NS" for s in symbols]

    results = []
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i : i + BATCH]
        try:
            d = yf.download(batch, period="2y", interval="1d",
                            group_by="ticker", progress=False, threads=True)
            m = yf.download(batch, period="30d", interval="5m",
                            group_by="ticker", progress=False, threads=True)
        except Exception:
            continue
        for t in batch:
            try:
                r = check(d[t], m[t])
            except Exception:
                continue
            if r:
                r["symbol"] = t.replace(".NS", "")
                results.append(r)

    results.sort(key=lambda x: x["above_pdh_pct"], reverse=True)
    out = {"updated": datetime.now().isoformat(timespec="seconds"), "matches": results}
    with open("results_mom.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(results)} matches")


if __name__ == "__main__":
    main()
