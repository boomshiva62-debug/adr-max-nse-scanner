from __future__ import annotations
import io, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUT = Path("site/data")
OUT.mkdir(parents=True, exist_ok=True)
BENCH = os.getenv("BENCHMARK_SYMBOL") or "^CRSLDX"
NSE_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"

def universe():
    headers = {"User-Agent":"Mozilla/5.0","Accept":"text/csv,*/*"}
    r = requests.get(NSE_URL, headers=headers, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    df.columns = [str(c).strip() for c in df.columns]
    symbol_col = next((c for c in df.columns if c.upper() == "SYMBOL"), None)
    series_col = next((c for c in df.columns if c.upper() == "SERIES"), None)
    if not symbol_col or not series_col:
        raise RuntimeError("NSE security master format changed")
    df[series_col] = df[series_col].astype(str).str.upper().str.strip()
    symbols = sorted(set(df.loc[df[series_col].isin(["EQ","BE"]), symbol_col].astype(str).str.strip()))
    if len(symbols) < 500:
        raise RuntimeError(f"Unexpectedly small NSE EQ/BE universe: {len(symbols)}")
    return symbols

def download(symbols):
    tickers = [s + ".NS" for s in symbols] + [BENCH]
    frames = {}
    for i in range(0, len(tickers), 40):
        batch = tickers[i:i+40]
        raw = yf.download(batch, period="2y", interval="1d", auto_adjust=True,
                          group_by="ticker", threads=True, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            for ticker in batch:
                try:
                    d = raw[ticker].dropna(how="all")
                    if not d.empty: frames[ticker] = d
                except Exception: pass
        elif len(batch) == 1:
            frames[batch[0]] = raw.dropna(how="all")
        time.sleep(0.3)
    return frames

def main():
    symbols = universe()
    print(f"Universe: {len(symbols)} NSE EQ/BE symbols")
    data = download(symbols)
    bench = data.get(BENCH)
    if bench is None or len(bench) < 70:
        raise RuntimeError(f"Benchmark {BENCH} unavailable/insufficient. Set BENCHMARK_SYMBOL repository variable to a supported Nifty 500 benchmark ticker.")
    br = bench["Close"].dropna()
    bret = br.iloc[-1] / br.iloc[-64] - 1
    rows = []
    skipped = []
    for sym in symbols:
        d = data.get(sym + ".NS")
        if d is None or len(d) < 70:
            skipped.append(sym); continue
        d = d.dropna(subset=["High","Low","Close","Volume"]).copy()
        if len(d) < 70: skipped.append(sym); continue
        rng = (d["High"] / d["Low"] - 1) * 100
        adr = rng.rolling(20).mean()
        adrmax = adr.rolling(20).max()
        ratio = adr / adrmax * 100
        close = d["Close"]
        ema20 = close.ewm(span=20, adjust=False).mean()
        sma50 = close.rolling(50).mean()
        avgvol = d["Volume"].shift(1).rolling(20).mean()
        avgvalue = (close * d["Volume"]).shift(1).rolling(20).mean()
        prevhigh = d["High"].shift(1).rolling(20).max()
        if len(close) < 65 or pd.isna(adr.iloc[-1]) or pd.isna(sma50.iloc[-1]): skipped.append(sym); continue
        rs63 = close.iloc[-1] / close.iloc[-64] - 1 - bret
        vratio = d["Volume"].iloc[-1] / avgvol.iloc[-1] if avgvol.iloc[-1] and avgvol.iloc[-1] > 0 else np.nan
        trend = bool(close.iloc[-1] > ema20.iloc[-1] > sma50.iloc[-1])
        breakout = bool(close.iloc[-1] > prevhigh.iloc[-1]) if pd.notna(prevhigh.iloc[-1]) else False
        avgval = float(avgvalue.iloc[-1]) if pd.notna(avgvalue.iloc[-1]) else 0
        contraction = float(100-ratio.iloc[-1])
        rs_percentile = np.nan
        rows.append(dict(symbol=sym, as_of=d.index[-1].strftime("%Y-%m-%d"),
          adr20_pct=float(adr.iloc[-1]), adr_max20_pct=float(adrmax.iloc[-1]),
          adr_max_ratio_pct=float(ratio.iloc[-1]), contraction_pct=contraction,
          rs63=float(rs63), volume_ratio20=float(vratio) if pd.notna(vratio) else 0,
          trend_ok=trend, breakout20=breakout, avg_traded_value_inr=avgval))
    if not rows: raise RuntimeError("No stocks had sufficient valid history")
    out = pd.DataFrame(rows)
    out["rs_percentile"] = out["rs63"].rank(pct=True) * 100
    out["contraction_watchlist"] = (
      (out.adr20_pct >= 4.5) & out.adr_max_ratio_pct.between(40,70) &
      (out.rs63 > 0) & (out.rs_percentile >= 70) & out.trend_ok &
      (out.avg_traded_value_inr >= 50_000_000))
    out["breakout_watchlist"] = out.contraction_watchlist & out.breakout20 & (out.volume_ratio20 >= 1.0)
    out["setup_score"] = (
      out.rs_percentile * .35 +
      out.adr20_pct.clip(0,12) / 12 * 20 +
      (100-out.adr_max_ratio_pct).clip(0,60) / 60 * 15 +
      out.trend_ok.astype(int) * 15 +
      out.breakout20.astype(int) * 15)
    out = out.sort_values("setup_score", ascending=False)
    out.to_csv(OUT / "scanner_all.csv", index=False)
    out[out.contraction_watchlist].to_csv(OUT / "contraction_watchlist.csv", index=False)
    out[out.breakout_watchlist].to_csv(OUT / "breakout_watchlist.csv", index=False)
    (OUT / "scan_meta.txt").write_text(
      f"as_of={out.as_of.max()}\nscanned={len(out)}\nskipped={len(skipped)}\nbenchmark={BENCH}\n",
      encoding="utf-8")
    if skipped: (OUT / "skipped_symbols.txt").write_text("\n".join(skipped), encoding="utf-8")
    print(f"Done: scanned {len(out)}, skipped {len(skipped)}, session {out.as_of.max()}")

if __name__ == "__main__":
    main()
