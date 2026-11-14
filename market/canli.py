"""Canlı (gün içi) tarama: Yahoo'dan toplu 1h veri (628 hisse ~15 sn), 4h = seans yarıları (10-14, 14-18).
Sinyal: C_donchian (sadece günlük/4h borsapy verisiyle backtest edildi; 1h DOĞRULANMADI) + fib konumu (bilgi).
uv run python -m market canli  ->  reports/canli/<tarih_saat>/{adaylar.csv, ozet.txt}"""
from datetime import datetime

import pandas as pd

from . import analysis, backtest, data, strategies

MIN_TURNOVER = 10e6   # TL, günlük medyan
MAX_STOP_PCT = 15     # stop fiyattan bu kadar uzaksa pozisyon anlamsızlaşır


def download(syms):
    import yfinance as yf
    raw = yf.download([s + ".IS" for s in syms], period="60d", interval="1h", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s in syms:
        if s + ".IS" not in raw.columns.get_level_values(0):
            continue
        df = raw[s + ".IS"].rename(columns=str.lower)[data.COLS].dropna()
        if len(df):
            df.index = df.index.tz_convert("Europe/Istanbul").tz_localize(None).rename("date")
            out[s] = df
    return out


def to_4h(h):
    """Seans yarıları: 10:00-14:00 ve 14:00-18:00 (TradingView'ın 09/13/17 bölmesinden farklı)."""
    key = h.index.normalize() + pd.to_timedelta((h.index.hour >= 14) * 4 + 10, unit="h")
    g = h.groupby(key)
    return pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                         "close": g.close.last(), "volume": g.volume.sum()}).rename_axis("date")


def one(sym, iv, df, now, cfg):
    df = data.drop_open_bar(df, "bist", iv, now)
    if len(df) < 60:
        return None
    sig = strategies.donchian()
    s = sig(df)
    fb = analysis.fib(df.iloc[-cfg["chart"]["bars"]:], [])
    c = float(df.close.iloc[-1])
    row = {"key": sym if iv == "1d" else f"{sym}_{iv}", "bar": data.fmt(df.index[-1]), "close": c,
           "fib": None if not fb else round((fb["top"] - c) / (fb["top"] - fb["dip"]), 3), "sinyal": bool(s)}
    if not s or s["stop"] <= 0:
        return row
    tr, _ = backtest.run(df, 0, 0, cfg["costs_bps"]["bist"], 1e5, 0.01, sig=sig)
    last = df.iloc[-1]
    row.update(stop=round(s["stop"], 2), hedef=round(s["target"], 2), kirilim=round(s["level"], 2),
               stop_pct=round((c - s["stop"]) / c * 100, 1), kilitli=bool(last.high == last.low),
               zarar_bolgesi=any(lo <= c <= hi for lo, hi in (sorted((t["entry"], t["stop"])) for t in tr if t["pnl"] < 0)))
    return row


def run(cfg, watch=()):
    now = pd.Timestamp.now("Europe/Istanbul")
    syms = [s.strip().upper() for s in (data.ROOT / cfg["scan"]["list"]).read_text().split() if s.strip()]
    hours = download(syms)
    rows = []
    today = now.normalize().tz_localize(None)
    for s, h in hours.items():
        daily = (h.close * h.volume).groupby(h.index.normalize()).sum()
        turnover = float(daily.iloc[-21:-1].median()) if len(daily) > 5 else 0.0
        prev = h.close[h.index.normalize() < today]  # önceki günün son kapanışı
        chg = round((h.close.iloc[-1] / prev.iloc[-1] - 1) * 100, 2) if len(prev) else 0.0
        for iv, df in (("1h", h), ("4h", to_4h(h))):
            r = one(s, iv, df, now, cfg)
            if r:
                rows.append({**r, "turnover_M": round(turnover / 1e6, 1), "gun_degisim_pct": chg})
    df = pd.DataFrame(rows)
    out = data.ROOT / "reports" / "canli" / now.strftime("%Y-%m-%d_%H%M")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tum.csv", index=False)
    sig = df[df.sinyal].copy()
    ok = sig[(sig.turnover_M >= MIN_TURNOVER / 1e6) & (~sig.kilitli.astype(bool)) & (~sig.zarar_bolgesi.astype(bool))
             & (sig.stop_pct <= MAX_STOP_PCT)] if len(sig) else sig
    ok.to_csv(out / "adaylar.csv", index=False)
    w = df[df.key.str.split("_").str[0].isin([x.upper() for x in watch]) & df.key.str.endswith("_4h")]
    fmt = lambda x: f"{x:.2f}"
    lines = [f"{now:%Y-%m-%d %H:%M} | veri: {len(hours)}/{len(syms)} hisse | sinyal: {len(sig)} | filtre sonrası aday: {len(ok)}",
             *[f"ADAY {r.key}: {fmt(r.close)} kırılım {r.kirilim} stop {r.stop} ({r.stop_pct}%) hedef {r.hedef} fib {r.fib} hacim {r.turnover_M}M"
               for r in ok.itertuples()],
             *[f"İZLEME {r.key}: {fmt(r.close)} gün {r.gun_degisim_pct:+}% fib {r.fib}" for r in w.itertuples()]]
    (out / "ozet.txt").write_text("\n".join(lines) + "\n")
    return out, lines
