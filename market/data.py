import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ohlcv"
COLS = ["open", "high", "low", "close", "volume"]
CLOSE = {"bist": ("Europe/Istanbul", (18, 15)), "nasdaq": ("America/New_York", (16, 5))}
STEP = {"1d": pd.Timedelta(days=1), "4h": pd.Timedelta(hours=4), "1h": pd.Timedelta(hours=1)}


def fmt(ts):
    """Tek tarih formatı (grafik ekseni, işlem kayıtları): günlükte saat yok."""
    return ts.strftime("%Y-%m-%d" if ts.hour == ts.minute == 0 else "%Y-%m-%d %H:%M")


def _download(symbol, market, period, interval):
    if market == "bist":
        import borsapy as bp
        df = bp.Ticker(symbol).history(period=period, interval=interval, adjust=False)  # ham fiyat: TradingView ile aynı
    else:
        import yfinance as yf
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=False,
                         progress=False, multi_level_index=False)
    if df is None or df.empty:
        raise ValueError(f"VERİ_YOK: {symbol} {interval}")
    df = df.rename(columns=str.lower)[COLS]
    idx = pd.to_datetime(df.index)
    idx = idx.tz_convert(CLOSE[market][0]).tz_localize(None) if idx.tz is not None else idx  # piyasa saati
    df.index = (idx.normalize() if interval == "1d" else idx).rename("date")
    return df


def drop_open_bar(df, market, interval="1d", now=None):
    """Son mum bitmediyse (bar başı + periyot veya seans kapanışı, hangisi önceyse) at; sinyalde kullanılmaz."""
    tz, (h, m) = CLOSE[market]
    now = (now or pd.Timestamp.now(tz)).tz_localize(None)
    if not len(df):
        return df
    last = df.index[-1]
    end = min(last + STEP[interval], last.normalize() + pd.Timedelta(hours=h, minutes=m))
    return df.iloc[:-1] if now < end else df


def fetch(symbol, market, period="2y", interval="1d", keep_open=False):
    """İndir, data/ohlcv/<SYM>[_<interval>].csv ile birleştir (tekrar eden zaman: yeni kazanır), kapanmış mumları döndür."""
    symbol = symbol.upper()
    if market not in CLOSE or interval not in STEP or not re.fullmatch(r"[A-Z0-9.\-]{1,15}", symbol):  # dosya adına giriyor
        raise ValueError(f"GEÇERSİZ: {market}/{symbol}/{interval}")
    out = DATA / (f"{symbol}.csv" if interval == "1d" else f"{symbol}_{interval}.csv")
    new = _download(symbol, market, period, interval)
    if out.exists():
        old = pd.read_csv(out, index_col="date", parse_dates=True)
        new = pd.concat([old, new])
        new = new[~new.index.duplicated(keep="last")].sort_index()
    out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out)
    return new if keep_open else drop_open_bar(new, market, interval)
