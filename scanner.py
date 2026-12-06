from __future__ import annotations

"""NSE cash-market EOD scanner powered by official NSE UDiFF bhavcopy archives.

RS is measured cross-sectionally: 63-session stock return percentile across the
available NSE EQ/BE universe. NSE bhavcopy does not contain Nifty 500 index
history, so this avoids silently mixing a third-party benchmark feed.
"""

import io
import os
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

CACHE = Path(".cache/bhavcopy")
OUT = Path("site/data")
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://nsearchives.nseindia.com/content/cm"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Accept": "text/csv,application/zip,*/*",
    "Referer": "https://www.nseindia.com/",
}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def bhavcopy_url(day: date) -> str:
    return f"{BASE}/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"


def read_archive(payload: bytes, day: date) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"No CSV found in NSE archive for {day}")
        with archive.open(names[0]) as fh:
            return pd.read_csv(fh, low_memory=False)


def fetch_day(day: date) -> pd.DataFrame | None:
    cached = CACHE / f"{day:%Y%m%d}.csv"
    if cached.exists() and cached.stat().st_size > 100:
        return pd.read_csv(cached, low_memory=False)

    url = bhavcopy_url(day)
    for attempt in range(4):
        try:
            response = SESSION.get(url, timeout=35)
            if response.status_code == 404:
                return None  # weekends, exchange holidays, or unpublished file
            if response.status_code in (403, 429, 500, 502, 503, 504):
                if attempt == 3:
                    response.raise_for_status()
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            frame = read_archive(response.content, day)
            frame.to_csv(cached, index=False)
            time.sleep(0.15)
            return frame
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return None


def colmap(frame: pd.DataFrame) -> dict[str, str]:
    normalized = {str(c).strip().lower(): c for c in frame.columns}
    aliases = {
        "symbol": ("tckrsymb", "symbol"),
        "series": ("sctysrs", "series"),
        "date": ("trad_dt", "traddt", "date"),
        "high": ("hghpric", "high"),
        "low": ("lwpric", "low"),
        "close": ("clspric", "close"),
        "volume": ("ttltradgvol", "tottrdqty", "volume"),
        "value": ("ttltrfval", "tottrdval", "turnover"),
    }
    found = {}
    for key, candidates in aliases.items():
        for candidate in candidates:
            if candidate in normalized:
                found[key] = normalized[candidate]
                break
    missing = sorted(set(aliases) - set(found))
    if missing:
        raise ValueError(
            f"Unrecognized NSE UDiFF bhavcopy columns: missing {missing}; "
            f"received {list(frame.columns)}"
        )
    return found


def load_history() -> pd.DataFrame:
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    end = today - timedelta(days=1)
    start = end - timedelta(days=550)  # ~18 months, enough for rolling indicators
    frames = []
    sessions = 0
    for day_ts in pd.bdate_range(start=start, end=end):
        day = day_ts.date()
        cached = CACHE / f"{day:%Y%m%d}.csv"
        if cached.exists() and cached.stat().st_size > 100:
            raw = pd.read_csv(cached, low_memory=False)
        else:
            raw = fetch_day(day)
        if raw is None or raw.empty:
            continue
        cm = colmap(raw)
        data = pd.DataFrame({
            "symbol": raw[cm["symbol"]].astype(str).str.strip().str.upper(),
            "series": raw[cm["series"]].astype(str).str.strip().str.upper(),
            "date": pd.to_datetime(raw[cm["date"]], errors="coerce", dayfirst=True),
            "high": pd.to_numeric(raw[cm["high"]], errors="coerce"),
            "low": pd.to_numeric(raw[cm["low"]], errors="coerce"),
            "close": pd.to_numeric(raw[cm["close"]], errors="coerce"),
            "volume": pd.to_numeric(raw[cm["volume"]], errors="coerce"),
            "turnover": pd.to_numeric(raw[cm["value"]], errors="coerce"),
        })
        data = data[data["series"].isin(["EQ", "BE"])]
        data = data[data["symbol"].str.fullmatch(r"[A-Z0-9&.-]+", na=False)]
        data = data.dropna(subset=["date", "high", "low", "close", "volume"])
        data = data[(data.high > 0) & (data.low > 0) & (data.close > 0)]
        data = data.drop_duplicates(["symbol", "date"], keep="last")
        if not data.empty:
            frames.append(data)
            sessions += 1
    if sessions < 100 or not frames:
        raise RuntimeError(
            f"Only {sessions} NSE bhavcopy sessions found in cache/download; "
            "need at least 100. Check NSE archive access and workflow logs."
        )
    history = pd.concat(frames, ignore_index=True)
    history = history.sort_values(["symbol", "date"])
    print(f"Loaded {sessions} bhavcopy sessions, {history.symbol.nunique()} unique symbols")
    return history


def main() -> None:
    history = load_history()
    # Practical sector buckets for the more widely traded NSE names. Unmapped
    # stocks remain visible but cannot pass the leading-sector gate.
    sector_map = {
        "RELIANCE":"Energy","ONGC":"Energy","IOC":"Energy","BPCL":"Energy","HPCL":"Energy","GAIL":"Energy","ADANIGREEN":"Energy","NTPC":"Power","POWERGRID":"Power","TATAPOWER":"Power",
        "HDFCBANK":"Banks","ICICIBANK":"Banks","SBIN":"Banks","AXISBANK":"Banks","KOTAKBANK":"Banks","INDUSINDBK":"Banks","BANKBARODA":"Banks","PNB":"Banks","IDFCFIRSTB":"Banks","FEDERALBNK":"Banks",
        "BAJFINANCE":"Financials","BAJAJFINSV":"Financials","SHRIRAMFIN":"Financials","CHOLAFIN":"Financials","MUTHOOTFIN":"Financials","SBILIFE":"Insurance","HDFCLIFE":"Insurance","ICICIPRULI":"Insurance",
        "INFY":"IT","TCS":"IT","HCLTECH":"IT","WIPRO":"IT","TECHM":"IT","LTIM":"IT","PERSISTENT":"IT","COFORGE":"IT","MPHASIS":"IT",
        "TATASTEEL":"Metals","JSWSTEEL":"Metals","HINDALCO":"Metals","VEDL":"Metals","JINDALSTEL":"Metals","NMDC":"Metals",
        "MARUTI":"Auto","TATAMOTORS":"Auto","M&M":"Auto","EICHERMOT":"Auto","HEROMOTOCO":"Auto","BAJAJ-AUTO":"Auto","TVSMOTOR":"Auto","ASHOKLEY":"Auto","BOSCHLTD":"Auto",
        "SUNPHARMA":"Pharma","DRREDDY":"Pharma","CIPLA":"Pharma","DIVISLAB":"Pharma","LUPIN":"Pharma","AUROPHARMA":"Pharma","TORNTPHARM":"Pharma","ZYDUSLIFE":"Pharma",
        "ITC":"Consumer","HINDUNILVR":"Consumer","NESTLEIND":"Consumer","BRITANNIA":"Consumer","TATACONSUM":"Consumer","DABUR":"Consumer","GODREJCP":"Consumer","VBL":"Consumer","TRENT":"Retail","DMART":"Retail",
        "LT":"Capital Goods","SIEMENS":"Capital Goods","ABB":"Capital Goods","BEL":"Defence","HAL":"Defence","BHEL":"Capital Goods","CUMMINSIND":"Capital Goods","POLYCAB":"Capital Goods","DIXON":"Electronics",
        "ULTRACEMCO":"Cement","GRASIM":"Cement","SHREECEM":"Cement","AMBUJACEM":"Cement","ACC":"Cement",
        "BHARTIARTL":"Telecom","INDUSTOWER":"Telecom",
        "DLF":"Real Estate","GODREJPROP":"Real Estate","OBEROIRLTY":"Real Estate","PRESTIGE":"Real Estate",
        "ASIANPAINT":"Chemicals","PIDILITIND":"Chemicals","SRF":"Chemicals","DEEPAKNTR":"Chemicals","UPL":"Agri Inputs","PIIND":"Agri Inputs"
    }
    rows = []
    for symbol, d in history.groupby("symbol", sort=False):
        d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        if len(d) < 65:
            continue
        daily_range = (d["high"] / d["low"] - 1.0) * 100.0
        adr20 = daily_range.rolling(20, min_periods=20).mean()
        adr_max20 = adr20.rolling(20, min_periods=20).max()
        ratio = adr20 / adr_max20 * 100.0
        close = d["close"]
        ema10 = close.ewm(span=10, adjust=False).mean()
        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema150 = close.ewm(span=150, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()
        avg_volume = d["volume"].shift(1).rolling(20, min_periods=20).mean()
        avg_turnover = d["turnover"].shift(1).rolling(20, min_periods=20).mean()
        prior_high = d["high"].shift(1).rolling(20, min_periods=20).max()
        i = len(d) - 1
        if pd.isna(adr20.iloc[i]) or pd.isna(adr_max20.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue
        ret63 = close.iloc[i] / close.iloc[i - 63] - 1.0
        ret20 = close.iloc[i] / close.iloc[i - 20] - 1.0
        vol_ratio = d["volume"].iloc[i] / avg_volume.iloc[i] if pd.notna(avg_volume.iloc[i]) and avg_volume.iloc[i] > 0 else np.nan
        trend = bool(close.iloc[i] > ema10.iloc[i] > ema20.iloc[i] > ema50.iloc[i])
        # Established Stage-2 trend template. Require a full 252-session
        # lookback, long-term EMA alignment, rising long-term averages, and
        # constructive positioning in the 52-week range.
        if len(d) >= 252:
            low_52w = float(d["low"].iloc[-252:].min())
            high_52w = float(d["high"].iloc[-252:].max())
            ema200_rising = bool(ema200.iloc[i] > ema200.iloc[i-20])
            ema50_rising = bool(ema50.iloc[i] > ema50.iloc[i-20])
            above_52w_low = bool(close.iloc[i] >= low_52w * 1.30)
            near_52w_high = bool(close.iloc[i] >= high_52w * 0.75)
            established_trend = bool(
                close.iloc[i] > ema50.iloc[i] > ema150.iloc[i] > ema200.iloc[i]
                and ema200_rising and ema50_rising
                and above_52w_low and near_52w_high
            )
        else:
            low_52w, high_52w = np.nan, np.nan
            ema200_rising = ema50_rising = above_52w_low = near_52w_high = False
            established_trend = False
        # Momentum leg -> meaningful pullback -> recovery/tightening setup.
        # Find a prior impulse peak 5-60 sessions ago, measure the advance
        # from the preceding 60-session low, then require a 12-30% pullback
        # and at least a 50% recovery of that pullback while staying near highs.
        impulse_pct = pullback_depth_pct = pullback_recovery_pct = np.nan
        impulse_pullback_setup = False
        if len(d) >= 252:
            highs_window = d["high"].iloc[-60:-5]
            peak_pos = int(np.argmax(highs_window.to_numpy()))
            peak_idx = len(d) - 60 + peak_pos
            peak_price = float(d["high"].iloc[peak_idx])
            prior_start = max(0, peak_idx - 60)
            impulse_low = float(d["low"].iloc[prior_start:peak_idx + 1].min())
            pullback_low = float(d["low"].iloc[peak_idx + 1:i + 1].min())
            impulse_pct = (peak_price / impulse_low - 1.0) * 100.0 if impulse_low > 0 else np.nan
            pullback_depth_pct = (peak_price - pullback_low) / peak_price * 100.0 if peak_price > 0 else np.nan
            pullback_recovery_pct = ((float(close.iloc[i]) - pullback_low) / (peak_price - pullback_low) * 100.0
                                     if peak_price > pullback_low else np.nan)
            pullback_low_idx = peak_idx + 1 + int(np.argmin(d["low"].iloc[peak_idx + 1:i + 1].to_numpy()))
            pullback_has_stabilized = bool(i - pullback_low_idx >= 3 and
                                           float(d["low"].iloc[-5:].min()) > pullback_low * 1.01)
            impulse_pullback_setup = bool(
                impulse_pct >= 50.0
                and 12.0 <= pullback_depth_pct <= 30.0
                and pullback_recovery_pct >= 50.0
                and float(close.iloc[i]) >= peak_price * 0.85
                and float(close.iloc[i]) < peak_price * 1.02
                and pullback_has_stabilized
            )
        breakout = bool(close.iloc[i] > prior_high.iloc[i]) if pd.notna(prior_high.iloc[i]) else False
        turnover = float(avg_turnover.iloc[i]) if pd.notna(avg_turnover.iloc[i]) else 0.0
        # Tight base: compact 10-session range, lower recent true range,
        # and volume dry-up versus its 20-session baseline.
        base_range = (d["high"].iloc[-10:].max() / d["low"].iloc[-10:].min() - 1.0) * 100.0
        adr5 = daily_range.iloc[-5:].mean()
        adr_prev10 = daily_range.iloc[-15:-5].mean()
        vol5 = d["volume"].iloc[-5:].mean()
        vol20 = d["volume"].iloc[-20:].mean()
        tight = bool(base_range <= 12.0 and adr5 < adr_prev10 and vol5 < vol20)
        rows.append({
            "symbol": symbol, "sector": sector_map.get(symbol, "Unclassified"),
            "as_of": d["date"].iloc[i].strftime("%Y-%m-%d"),
            "close": float(close.iloc[i]), "adr20_pct": float(adr20.iloc[i]),
            "adr_max20_pct": float(adr_max20.iloc[i]), "adr_max_ratio_pct": float(ratio.iloc[i]),
            "contraction_pct": float(100.0 - ratio.iloc[i]), "rs63": float(ret63),
            "ret20_pct": float(ret20 * 100), "ret63_pct": float(ret63 * 100), "volume_ratio20": float(vol_ratio) if pd.notna(vol_ratio) else 0.0,
            "ema10": float(ema10.iloc[i]), "ema20": float(ema20.iloc[i]), "ema50": float(ema50.iloc[i]),
            "ema150": float(ema150.iloc[i]), "ema200": float(ema200.iloc[i]),
            "low_52w": low_52w, "high_52w": high_52w,
            "ema50_rising": ema50_rising, "ema200_rising": ema200_rising,
            "above_52w_low_30pct": above_52w_low, "within_25pct_52w_high": near_52w_high,
            "trend_ok": trend, "established_trend": established_trend,
            "impulse_pct": float(impulse_pct) if pd.notna(impulse_pct) else np.nan,
            "pullback_depth_pct": float(pullback_depth_pct) if pd.notna(pullback_depth_pct) else np.nan,
            "pullback_recovery_pct": float(pullback_recovery_pct) if pd.notna(pullback_recovery_pct) else np.nan,
            "impulse_pullback_setup": impulse_pullback_setup,
            "breakout20": breakout, "base_range10_pct": float(base_range),
            "adr5_pct": float(adr5), "adr_prev10_pct": float(adr_prev10),
            "volume_dryup": bool(vol5 < vol20), "tight_base": tight,
            "avg_traded_value_inr": turnover,
        })
    if not rows:
        raise RuntimeError("No symbols had sufficient bhavcopy history for indicators")
    out = pd.DataFrame(rows)
    out["rs_percentile"] = out["rs63"].rank(pct=True) * 100.0
    sector_stats = out[out.sector != "Unclassified"].groupby("sector").agg(
        sector_return63=("ret63_pct", "mean"), sector_rs63=("rs63", "mean"),
        sector_breadth=("trend_ok", "mean"), sector_members=("symbol", "count")
    )
    sector_stats["sector_rs_rating"] = sector_stats["sector_rs63"].rank(pct=True) * 100.0
    sector_stats["sector_leading"] = (
        (sector_stats["sector_rs_rating"] >= 70) &
        (sector_stats["sector_breadth"] >= 0.50) &
        (sector_stats["sector_members"] >= 3)
    )
    out = out.join(sector_stats[["sector_rs_rating", "sector_breadth", "sector_members", "sector_leading"]], on="sector")
    out["sector_leading"] = out["sector_leading"].fillna(False).astype(bool)
    out["price_ok"] = out["close"] >= 50.0
    out["liquidity_ok"] = out["avg_traded_value_inr"] >= 50_000_000
    out["adr_max_ok"] = (out["adr20_pct"] >= 4.0) & out["adr_max_ratio_pct"].between(40, 70)
    out["rs_ok"] = out["rs_percentile"] >= 80.0
    out["contraction_watchlist"] = (
        out.price_ok & out.liquidity_ok & out.adr_max_ok & out.rs_ok &
        out.sector_leading & out.trend_ok & out.established_trend & out.impulse_pullback_setup & out.tight_base
    )
    out["breakout_watchlist"] = out.contraction_watchlist & out.breakout20 & (out.volume_ratio20 >= 1.0)
    out["setup_score"] = (
        out.rs_percentile * 0.30 + out["sector_rs_rating"].fillna(0) * 0.20 +
        out.adr20_pct.clip(0, 12) / 12 * 15 +
        (100 - out.adr_max_ratio_pct).clip(0, 60) / 60 * 10 +
        out.trend_ok.astype(int) * 5 + out.established_trend.astype(int) * 10 +
        out.impulse_pullback_setup.astype(int) * 20 + out.tight_base.astype(int) * 15
    )
    out = out.sort_values("setup_score", ascending=False)
    out.to_csv(OUT / "scanner_all.csv", index=False)
    out[out.contraction_watchlist].to_csv(OUT / "contraction_watchlist.csv", index=False)
    out[out.breakout_watchlist].to_csv(OUT / "breakout_watchlist.csv", index=False)
    sector_stats.reset_index().sort_values("sector_rs_rating", ascending=False).to_csv(OUT / "sector_leadership.csv", index=False)
    (OUT / "scan_meta.txt").write_text(
        f"as_of={out.as_of.max()}\nscanned={len(out)}\nsource=NSE UDiFF CM Bhavcopy\n"
        f"filters=price>=50;avg_turnover20>=5cr;ADR20>=4%;RS>=80;sector_leading;close>EMA10>EMA20>EMA50;EMA50>EMA150>EMA200;rising_EMA50_and_EMA200;close>=30pct_above_52w_low;within_25pct_of_52w_high;prior_impulse>=50pct;pullback=12-30pct;recovery>=50pct;pullback_stabilized;tight_base\n"
        f"trend_method=established Stage-2 template; requires 252 sessions, EMA50>EMA150>EMA200, rising EMA50/EMA200, price >=30% above 52-week low and within 25% of 52-week high\n"
        f"sector_method=classified-stock basket proxy; sector_map in scanner.py\n",
        encoding="utf-8",
    )
    print(f"Scan complete: {len(out)} symbols; {int(out.contraction_watchlist.sum())} tight-base candidates; {int(out.breakout_watchlist.sum())} breakout candidates; session {out.as_of.max()}")


if __name__ == "__main__":
    main()
