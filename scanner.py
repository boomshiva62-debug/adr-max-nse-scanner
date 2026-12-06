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
        ema20 = close.ewm(span=20, adjust=False).mean()
        sma50 = close.rolling(50, min_periods=50).mean()
        avg_volume = d["volume"].shift(1).rolling(20, min_periods=20).mean()
        avg_turnover = d["turnover"].shift(1).rolling(20, min_periods=20).mean()
        prior_high = d["high"].shift(1).rolling(20, min_periods=20).max()
        i = len(d) - 1
        if pd.isna(adr20.iloc[i]) or pd.isna(adr_max20.iloc[i]) or pd.isna(sma50.iloc[i]):
            continue
        ret63 = close.iloc[i] / close.iloc[i - 63] - 1.0
        vol_ratio = d["volume"].iloc[i] / avg_volume.iloc[i] if pd.notna(avg_volume.iloc[i]) and avg_volume.iloc[i] > 0 else np.nan
        trend = bool(close.iloc[i] > ema20.iloc[i] > sma50.iloc[i])
        breakout = bool(close.iloc[i] > prior_high.iloc[i]) if pd.notna(prior_high.iloc[i]) else False
        turnover = float(avg_turnover.iloc[i]) if pd.notna(avg_turnover.iloc[i]) else 0.0
        rows.append({
            "symbol": symbol,
            "as_of": d["date"].iloc[i].strftime("%Y-%m-%d"),
            "adr20_pct": float(adr20.iloc[i]),
            "adr_max20_pct": float(adr_max20.iloc[i]),
            "adr_max_ratio_pct": float(ratio.iloc[i]),
            "contraction_pct": float(100.0 - ratio.iloc[i]),
            "rs63": float(ret63),
            "volume_ratio20": float(vol_ratio) if pd.notna(vol_ratio) else 0.0,
            "trend_ok": trend,
            "breakout20": breakout,
            "avg_traded_value_inr": turnover,
        })

    if not rows:
        raise RuntimeError("No symbols had sufficient bhavcopy history for indicators")
    out = pd.DataFrame(rows)
    out["rs_percentile"] = out["rs63"].rank(pct=True) * 100.0
    out["contraction_watchlist"] = (
        (out.adr20_pct >= 4.5)
        & out.adr_max_ratio_pct.between(40, 70)
        & (out.rs63 > 0)
        & (out.rs_percentile >= 70)
        & out.trend_ok
        & (out.avg_traded_value_inr >= 50_000_000)
    )
    out["breakout_watchlist"] = (
        out.contraction_watchlist & out.breakout20 & (out.volume_ratio20 >= 1.0)
    )
    out["setup_score"] = (
        out.rs_percentile * 0.35
        + out.adr20_pct.clip(0, 12) / 12 * 20
        + (100 - out.adr_max_ratio_pct).clip(0, 60) / 60 * 15
        + out.trend_ok.astype(int) * 15
        + out.breakout20.astype(int) * 15
    )
    out = out.sort_values("setup_score", ascending=False)
    out.to_csv(OUT / "scanner_all.csv", index=False)
    out[out.contraction_watchlist].to_csv(OUT / "contraction_watchlist.csv", index=False)
    out[out.breakout_watchlist].to_csv(OUT / "breakout_watchlist.csv", index=False)
    (OUT / "scan_meta.txt").write_text(
        f"as_of={out.as_of.max()}\n"
        f"scanned={len(out)}\n"
        f"source=NSE UDiFF CM Bhavcopy\n"
        f"rs_method=63-session cross-sectional percentile\n",
        encoding="utf-8",
    )
    print(
        f"Scan complete: {len(out)} symbols; "
        f"{int(out.contraction_watchlist.sum())} contraction; "
        f"{int(out.breakout_watchlist.sum())} breakout; "
        f"session {out.as_of.max()}"
    )


if __name__ == "__main__":
    main()
