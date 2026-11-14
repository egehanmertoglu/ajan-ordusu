"""Strateji testi: tüm evren x zaman dilimi x strateji, walk-forward, ham fiyat, LLM yok.
uv run python -m market strat  ->  reports/strateji_testi/{ozet.csv, trades.csv, ozet.md}"""
import math
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd

from . import backtest, data, strategies

OUT = data.ROOT / "reports" / "strateji_testi"
LIQ_TL = 10e6  # shortcut: likit = son 20 bar medyan işlem hacmi >= 10M (TL/USD), piyasa başına ayarlanmadı


def universe(cfg):
    bist = [s.strip().upper() for s in (data.ROOT / cfg["scan"]["list"]).read_text().split() if s.strip()]
    return [(s, "bist") for s in bist] + [(s, m) for m, syms in cfg["symbols"].items() if m != "bist" for s in syms]


def _fetch(job):
    sym, mkt, iv, period = job
    for attempt in range(3):
        try:
            data.fetch(sym, mkt, period, iv)
            return None
        except Exception as e:
            err = f"{sym} {iv}: {type(e).__name__}: {str(e)[:60]}"
            if "invalid symbol" in err or "VERİ_YOK" in err:
                break
            time.sleep(2 * (attempt + 1))
    return err


def _run_one(job):
    sym, mkt, iv, cfg = job
    key = sym if iv == "1d" else f"{sym}_{iv}"
    path = data.DATA / f"{key}.csv"
    if not path.exists():
        return [], []
    df = data.drop_open_bar(pd.read_csv(path, index_col="date", parse_dates=True), mkt, iv)
    turnover = (df.close * df.volume).rolling(20).median()
    rk, rows, meta = cfg["risk"], [], []
    for name, sig in strategies.build(sym, cfg).items():
        tr, s = backtest.run(df, 0, 0, cfg["costs_bps"][mkt], rk["equity"], rk["per_trade"], sig=sig)
        meta.append({"strategy": name, "interval": iv, "key": key, "skipped": s["skipped_loser_zone"]})
        for t in tr:
            liq = turnover.get(pd.Timestamp(t["sig_date"]))
            rows.append({"strategy": name, "interval": iv, "market": mkt, "key": key, "date": t["date"],
                         "exit_date": t["exit_date"], "why": t["why"], "R": t["R"],
                         "liquid": bool(liq and liq >= LIQ_TL)})
    return rows, meta


def _stats(g):
    R = g.R
    n = len(R)
    win, loss = R[R > 0].sum(), -R[R <= 0].sum()
    sd = R.std(ddof=1) if n > 1 else float("nan")
    return pd.Series({"n": n, "sembol": g.key.nunique(), "win": round((R > 0).mean(), 3), "expR": round(R.mean(), 3),
                      "medianR": round(R.median(), 3), "PF": round(win / loss, 2) if loss else None,
                      "t": round(R.mean() / (sd / math.sqrt(n)), 2) if n > 1 and sd else None})


def summarize(tr, meta):
    cut = tr.date.sort_values().iloc[len(tr) // 2]  # 1./2. yarı: tüm işlemlerin medyan tarihi (string, sıralanabilir)
    rows = []
    for (s, iv), g in tr.groupby(["strategy", "interval"]):
        for scope, sub in (("tümü", g), ("likit", g[g.liquid])):
            if sub.empty:
                continue
            r = _stats(sub)
            r["expR_1yarı"] = round(sub[sub.date < cut].R.mean(), 3)
            r["expR_2yarı"] = round(sub[sub.date >= cut].R.mean(), 3)
            rows.append({"strategy": s, "interval": iv, "kapsam": scope, **r.to_dict()})
    oz = pd.DataFrame(rows)
    sk = pd.DataFrame(meta).groupby(["strategy", "interval"]).skipped.sum().rename("ders_atlanan").reset_index()
    return oz.merge(sk, on=["strategy", "interval"], how="left"), cut


def diff(tr, a="A_fib", b="A_kontrol"):
    """A - kontrol farkı ve Welch t (fib bandının rastgele banda üstünlüğü)."""
    out = {}
    for iv, g in tr.groupby("interval"):
        x, y = g[g.strategy == a].R, g[g.strategy == b].R
        if len(x) > 1 and len(y) > 1:
            se = math.sqrt(x.var() / len(x) + y.var() / len(y))
            out[iv] = {"fark_expR": round(x.mean() - y.mean(), 3), "t": round((x.mean() - y.mean()) / se, 2)}
    return out


def run(cfg, refetch=True):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, m, iv, p) for s, m in universe(cfg) for iv, p in cfg["intervals"].items()]
    errs = []
    if refetch:
        with ThreadPoolExecutor(cfg["scan"]["workers"]) as ex:
            errs = [e for e in ex.map(_fetch, jobs) if e]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_run_one, [(s, m, iv, cfg) for s, m, iv, _ in jobs], chunksize=8))
    tr = pd.DataFrame([r for rows, _ in res for r in rows])
    meta = [m for _, ms in res for m in ms]
    tr.to_csv(OUT / "trades.csv", index=False)
    oz, cut = summarize(tr, meta)
    oz.to_csv(OUT / "ozet.csv", index=False)
    d = diff(tr)
    (OUT / "ozet.md").write_text(
        f"# Strateji testi\nevren: {len(jobs)} sembol x zaman dilimi, veri hatası {len(errs)}, yarı kesimi {cut}\n"
        "ham fiyat, walk-forward, sadece alış, maliyet dahil, kilitli barda giriş yok, zarar bölgesine tekrar giriş yok\n\n"
        + oz.to_markdown(index=False) + f"\n\nA_fib - A_kontrol: {d}\n\nveri hataları:\n" + "\n".join(errs) + "\n")
    return oz, d, len(jobs), errs

