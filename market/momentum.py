"""BIST taraması (aktif strateji, 2026-11-20): 12-1 momentum ilk 10 + M1 + XU100 > SMA200 rejimi. PAPER.
Kaynak testler: tarama/replay_v3, replay_v4 (M1 tek başına test EDİLMEDİ; kullanıcı kararı).
uv run python -m market momentum [--risk 0.01] [--cache]  ->  tarama/<tarih>/momentum.{csv,md}
Rebalans ay sonu kapanışında karar, ertesi gün açılışta uygulanır. Stop = giriş − 3×ATR20 (strateji içi)."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from . import data, risk
from .replay2 import MAX_POS, MAX_STOP, feats

TOP, KEEP, MIN_CIRO, M1 = 10, 20, 10e6, 2.0


def _one(sym, cache):
    try:
        df = pd.read_csv(data.ROOT / "data" / "ohlcv" / f"{sym}.csv", index_col="date", parse_dates=True) if cache \
            else data.fetch(sym, "bist", "2y", "1d")
        df = data.drop_open_bar(df, "bist", "1d")
        r = feats(sym, df)
        return None if r is None else (sym, r[1].iloc[-1], df.index[-1])
    except Exception:
        return None


def run(cfg, risk_pct=0.01, cache=False, equity=None):
    equity = equity or cfg["risk"]["equity"]
    syms = (data.ROOT / cfg["scan"]["list"]).read_text().split()
    with ThreadPoolExecutor(cfg["scan"]["workers"]) as ex:
        rows = [r for r in ex.map(lambda s: _one(s, cache), syms) if r]
    import borsapy as bp
    xu = bp.Ticker("XU100").history(period="1y", interval="1d", adjust=False)["Close"]
    xu = xu.iloc[:-1] if pd.Timestamp.now(tz="Europe/Istanbul").hour < 18 else xu  # açık gün barını alma
    rejim = bool(xu.iloc[-1] > xu.rolling(200).mean().iloc[-1])
    f = pd.DataFrame({s: r for s, r, _ in rows}).T
    asof = max(d for *_, d in rows)
    ok = f[(f.ciro >= MIN_CIRO) & (f.gap252 == 0) & (f.ret252 <= M1) & f.mom.notna()].sort_values("mom", ascending=False)
    out = []
    for i, (s, r) in enumerate(ok.head(KEEP).iterrows(), 1):
        stop = r.c - 3 * r.atr
        dist = 3 * r.atr / r.c
        lot = 0 if not 0 < dist <= MAX_STOP else min(risk.position_size(equity, r.c, stop, risk_pct), int(equity * MAX_POS / r.c))
        out.append({"sira": i, "sym": s, "kapanis": round(r.c, 2), "mom_12_1_%": round(r.mom * 100, 1), "ret12_%": round(r.ret252 * 100, 1),
                    "stop": round(stop, 2), "stop_%": round(dist * 100, 1), "lot": lot, "tutar_TL": round(lot * r.c),
                    "durum": "AL listesi" if i <= TOP and lot else ("tut (ilk 20)" if i > TOP else "stop > %15, alınmaz")})
    out = pd.DataFrame(out)
    d = data.ROOT / "tarama" / date.today().isoformat()
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "momentum.csv", index=False)
    head = (f"# BIST taraması — momentum 12-1 + M1 (paper) — veri {asof:%Y-%m-%d}\n\n"
            f"XU100 rejimi: {'AÇIK (SMA200 üstü) → alım serbest' if rejim else 'KAPALI (SMA200 altı) → yeni alım YOK, stoplar çalışır'}. "
            f"Taranan {len(rows)}, filtreden geçen {len(ok)} (M1 elenen {int(((f.ret252 > M1) & (f.ciro >= MIN_CIRO)).sum())}). "
            f"Risk %{risk_pct * 100:g}, sermaye {equity:,.0f} TL. Rebalans: ay sonu kapanışı → ertesi açılış; ilk 20'den düşen satılır.\n\n")
    (d / "momentum.md").write_text(head + out.to_markdown(index=False) + "\n")
    return d / "momentum.md", rejim, out, asof
