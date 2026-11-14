"""Replay için veri dondurma: 1d/4h önbellek kopyası (<= SON gün), borsapy 1h (1y), BTCUSDT 1h (Binance), XU100 1d.
Replay sırasında ağa ÇIKILMAZ. uv run python -m market.replay_data"""
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import data

SON = "2026-11-18"  # 11-19 barları gün içi (açık) kaydedildi; dahil etme
PERIOD = "5y" if "--5y" in __import__("sys").argv else "2y"  # v3: 2 yıl test + 1 yıl geriye bakış
OUT = data.ROOT / "data" / "replay"


def _cut(df):
    return df[df.index < pd.Timestamp(SON) + pd.Timedelta(days=1)]


def freeze_cache():
    (OUT / "ohlcv").mkdir(parents=True, exist_ok=True)
    for f in (data.ROOT / "data" / "ohlcv").glob("*.csv"):
        df = pd.read_csv(f, index_col="date", parse_dates=True)
        _cut(df).to_csv(OUT / "ohlcv" / f.name)


def _h1(sym):
    import borsapy as bp
    p = OUT / "1h" / f"{sym}.csv"
    if p.exists():
        return sym, "var"
    for a in range(3):
        try:
            df = bp.Ticker(sym).history(period="1y", interval="1h", adjust=False).rename(columns=str.lower)[data.COLS]
            i = pd.to_datetime(df.index)
            df.index = (i.tz_convert("Europe/Istanbul").tz_localize(None) if i.tz is not None else i).rename("date")
            _cut(df).to_csv(p)
            return sym, len(df)
        except Exception as e:
            err = str(e)[:60]
            time.sleep(2 * (a + 1))
    return sym, "HATA " + err


def btc(since="2025-03-01"):
    rows, start = [], int(pd.Timestamp(since, tz="UTC").value // 10**6)
    end = int(pd.Timestamp(SON, tz="UTC").value // 10**6) + 86400000
    while start < end:
        u = f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1h&startTime={start}&limit=1000"
        d = json.load(urllib.request.urlopen(u, timeout=20))
        if not d:
            break
        rows += d
        start = d[-1][0] + 3600000
    df = pd.DataFrame([r[:6] for r in rows], columns=["t", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.t, unit="ms").rename("date")  # UTC, bar AÇILIŞ zamanı
    df.drop(columns="t").astype(float).to_csv(OUT / "btc_1h_utc.csv")


def _adj(sym):
    import borsapy as bp
    p = OUT / "adj" / f"{sym}.csv"
    if p.exists():
        return sym, "var"
    for a in range(3):
        try:
            df = bp.Ticker(sym).history(period=PERIOD, interval="1d", adjust=True).rename(columns=str.lower)[data.COLS]
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize().rename("date")
            _cut(df).to_csv(p)
            return sym, len(df)
        except Exception as e:
            err = str(e)[:60]
            time.sleep(2 * (a + 1))
    return sym, "HATA " + err


def main_adj():
    """v2: düzeltilmiş 1d (2y) + XU100 + BTC."""
    import sys
    (OUT / "adj").mkdir(parents=True, exist_ok=True)
    btc("2023-06-01" if PERIOD == "5y" else "2025-03-01")
    import borsapy as bp
    x = bp.Ticker("XU100").history(period=PERIOD, interval="1d", adjust=False).rename(columns=str.lower)[data.COLS]
    x.index = pd.to_datetime(x.index).tz_localize(None).normalize().rename("date")
    _cut(x).to_csv(OUT / "xu100_1d.csv")
    syms = (data.ROOT / "tarama" / "liste.txt").read_text().split()
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(_adj, syms))
    bad = [r for r in res if isinstance(r[1], str) and r[1].startswith("HATA")]
    print(f"adj 1d: {len(res) - len(bad)}/{len(res)} tamam, hata {len(bad)}: {bad[:10]}")


if __name__ == "__main__" and "--adj" in __import__("sys").argv:
    main_adj()
elif __name__ == "__main__":
    freeze_cache()
    (OUT / "1h").mkdir(parents=True, exist_ok=True)
    btc("2023-06-01" if PERIOD == "5y" else "2025-03-01")
    import borsapy as bp
    x = bp.Ticker("XU100").history(period=PERIOD, interval="1d", adjust=False).rename(columns=str.lower)[data.COLS]
    x.index = pd.to_datetime(x.index).tz_localize(None).normalize().rename("date")
    _cut(x).to_csv(OUT / "xu100_1d.csv")
    syms = (data.ROOT / "tarama" / "liste.txt").read_text().split()
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(_h1, syms))
    bad = [r for r in res if isinstance(r[1], str) and r[1].startswith("HATA")]
    print(f"1h: {len(res) - len(bad)}/{len(res)} tamam, hata {len(bad)}: {bad[:10]}")
