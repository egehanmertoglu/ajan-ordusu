"""Fib taraması. 1. aşama sadece fiyat: anlık fiyatın fib konumu (0 tepe, 1 dip).
2. aşama sadece fib_min..fib_max aralığındakiler: SMC analiz + walk-forward backtest. Grafik yok.
Çıktı: tarama/<tarih>/{fib_tarama.csv, secilenler.csv, analiz.json, backtest/trades_<SYM>.csv, grafikler/<SYM>.html}"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from . import analysis, backtest, chart, data


def fib_pos(full, closed, bars, levels):
    """Fib kapanmış barlardan, fiyat anlık (açık bar dahil) son kapanıştan."""
    f = analysis.fib(closed.iloc[-bars:], levels)
    if not f:
        return None
    price = float(full.close.iloc[-1])
    return {"price": round(price, 4), "ratio": round((f["top"] - price) / (f["top"] - f["dip"]), 4),
            "dip": f["dip"], "dip_date": data.fmt(f["dip_date"]), "top": f["top"], "top_date": data.fmt(f["top_date"])}


def _pos(p):
    return "" if not p else f"{'ALIŞ' if p['dir'] == 1 else 'SATIŞ'} {p['date']} giriş {p['entry']:.2f} stop {p['stop']:.2f} hedef {p['target']:.2f}"


def _one(sym, mkt, iv, period, bars, levels):
    for attempt in range(3):
        try:
            full = data.fetch(sym, mkt, period, iv, keep_open=True)
            closed = data.drop_open_bar(full, mkt, iv)
            return {"sym": sym, "interval": iv, **(fib_pos(full, closed, bars, levels) or {"error": "fib yok (dip son barda)"})}, closed
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
            if "invalid symbol" in err or "VERİ_YOK" in err:
                break
            time.sleep(2 * (attempt + 1))  # rate-limit
    return {"sym": sym, "interval": iv, "error": err}, None


def run(cfg):
    sc = cfg["scan"]
    out = data.ROOT / "tarama" / date.today().isoformat()
    (out / "backtest").mkdir(parents=True, exist_ok=True)
    syms = [s.strip().upper() for s in (data.ROOT / sc["list"]).read_text().split() if s.strip()]
    jobs = [(s, iv, p) for s in syms for iv, p in cfg["intervals"].items()]
    L, rr, rk = cfg["smc"]["swing_length"], cfg["smc"]["rr"], cfg["risk"]
    with ThreadPoolExecutor(sc["workers"]) as ex:
        res = list(ex.map(lambda j: _one(j[0], sc["market"], j[1], j[2], cfg["chart"]["bars"], cfg["chart"]["fib"]), jobs))
    rows = pd.DataFrame([r for r, _ in res])
    rows["in_range"] = rows.get("ratio", pd.Series(dtype=float)).between(sc["fib_min"], sc["fib_max"])
    rows.to_csv(out / "fib_tarama.csv", index=False)

    picked, detail = [], {}
    for (r, closed) in res:
        if closed is None or "ratio" not in r or not sc["fib_min"] <= r["ratio"] <= sc["fib_max"]:
            continue
        key = r["sym"] if r["interval"] == "1d" else f"{r['sym']}_{r['interval']}"
        try:
            st, sig = analysis.state(closed, L), analysis.signal(closed, L, rr)
            trades, s = backtest.run(closed, L, rr, cfg["costs_bps"][sc["market"]], rk["equity"], rk["per_trade"])
        except Exception as e:  # tek sembol tüm taramayı durdurmasın
            detail[key] = {"error": f"{type(e).__name__}: {e}"}
            continue
        pd.DataFrame(trades).to_csv(out / "backtest" / f"trades_{key}.csv", index=False)
        detail[key] = {"fib": r, "state": st, "signal": sig, "backtest": s}
        picked.append({"key": key, "price": r["price"], "fib": r["ratio"], "trend": st["trend"], "zone": st["zone"],
                       "sinyal": "BEKLE" if not sig else f"{'LONG' if sig['dir'] == 1 else 'SHORT'} {sig['kind']}",
                       "acik_pozisyon": _pos(s["open_trade"]),
                       **{k: s[k] for k in ("trades", "win_rate", "expectancy_R", "profit_factor", "max_dd_pct", "return_pct")}})
    pd.DataFrame(picked).to_csv(out / "secilenler.csv", index=False)
    (out / "analiz.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False, default=str))
    charts(out, cfg)
    err = int(rows.get("error", pd.Series(dtype=object)).notna().sum())
    return out, len(syms), len(jobs), err, picked


def charts(out, cfg):
    """Sadece secilenler.csv'deki hisseler; veri önbellekten (data/ohlcv), ağ yok."""
    sel = out / "secilenler.csv"
    if not sel.read_text().strip():  # aralıkta hisse yok
        return []
    keys = pd.read_csv(sel).key.tolist()
    (out / "grafikler").mkdir(exist_ok=True)
    L, rr, rk, mkt = cfg["smc"]["swing_length"], cfg["smc"]["rr"], cfg["risk"], cfg["scan"]["market"]
    for key in keys:
        sym, _, iv = key.partition("_")
        iv = iv or "1d"
        df = pd.read_csv(data.DATA / f"{key}.csv", index_col="date", parse_dates=True)
        df = data.drop_open_bar(df, mkt, iv)
        trades, s = backtest.run(df, L, rr, cfg["costs_bps"][mkt], rk["equity"], rk["per_trade"])
        chart.build(df, key, L, rr, cfg["chart"]["fib"], cfg["chart"]["bars"], trades, iv, s["open_trade"]).write_html(
            out / "grafikler" / f"{key}.html", include_plotlyjs="cdn")
    return keys
