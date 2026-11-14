"""Kısa vade (1h, 15m) incelemesi: fib konumu, SMC durumu, sinyal, backtest.
Test edilmemiş zaman dilimi: yalnız izleme notu, gerçek işlem kararı değil.
Çıktı: tarama/<tarih>/kisa_vade/{kisa_vade.csv, kisa_vade.md}"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from . import analysis, backtest, data

IV = [("1h", "3mo", "60min"), ("15m", "1mo", "15min")]  # borsapy: 1h 3 ay ≈ 760 bar, 15m 1 ay ≈ 1000 bar


def closed_bars(df, step, now):
    """Sadece kapanmış mumlar (sinyal/fib kapanmış bardan)."""
    return df[df.index + pd.Timedelta(step) <= now]


def _one(sym, iv, period, step, now, cfg):
    import borsapy as bp
    L, rr, lv = cfg["smc"]["swing_length"], cfg["smc"]["rr"], cfg["chart"]["fib"]
    try:
        df = bp.Ticker(sym).history(period=period, interval=iv, adjust=False).rename(columns=str.lower)[data.COLS]
        i = pd.to_datetime(df.index)
        df.index = (i.tz_convert("Europe/Istanbul").tz_localize(None) if i.tz is not None else i).rename("date")
        last = float(df.close.iloc[-1])
        c = closed_bars(df, step, now)
        f = analysis.fib(c.iloc[-cfg["chart"]["bars"]:], lv)
        st, sg = analysis.state(c, L), analysis.signal(c, L, rr)
        _, bt = backtest.run(c, L, rr, cfg["costs_bps"]["bist"], cfg["risk"]["equity"], cfg["risk"]["per_trade"])
        return {"sym": sym, "iv": iv, "fiyat": last, "son_bar": data.fmt(c.index[-1]),
                "fib": None if not f else round((f["top"] - last) / (f["top"] - f["dip"]), 3),
                "dip": f and round(f["dip"], 2), "tepe": f and round(f["top"], 2),
                "trend": st["trend"], "kirilim": st["last_break"], "zone": st["zone"],
                "swing_high": st["swing_high"], "swing_low": st["swing_low"],
                "ob": st["ob"], "fvg": st["fvg"],
                "sinyal": "BEKLE" if not sg else f"{'ALIŞ' if sg['dir'] == 1 else 'SATIŞ'} {sg['kind']} stop {sg['stop']:.2f}",
                "n": bt["trades"], "expR": bt["expectancy_R"], "PF": bt["profit_factor"], "DD": bt["max_dd_pct"]}
    except Exception as e:  # bir sembol hatası diğerlerini durdurmasın
        return {"sym": sym, "iv": iv, "hata": f"{type(e).__name__}: {e}"}


def run(cfg, syms, day=None):
    now = pd.Timestamp.now("Europe/Istanbul").tz_localize(None)
    out = data.ROOT / "tarama" / (day or date.today().isoformat()) / "kisa_vade"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, *iv) for s in dict.fromkeys(syms) for iv in IV]
    with ThreadPoolExecutor(cfg["scan"]["workers"]) as ex:
        rows = list(ex.map(lambda j: _one(*j, now, cfg), jobs))
    df = pd.DataFrame(rows)
    df.to_csv(out / "kisa_vade.csv", index=False)
    cols = [c for c in ["sym", "iv", "fiyat", "fib", "trend", "kirilim", "swing_high", "swing_low", "sinyal", "n", "expR", "PF", "hata"] if c in df]
    md = ["# Kısa vade (1h/15m) — test edilmemiş zaman dilimi, yalnız izleme", f"{now:%Y-%m-%d %H:%M} | {len(set(syms))} hisse", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df[cols].itertuples(index=False)]
    (out / "kisa_vade.md").write_text("\n".join(md) + "\n")
    return out, rows
