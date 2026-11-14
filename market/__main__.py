"""Kullanım: uv run python -m market [fetch|analyze|backtest|chart] [SYM ...]  |  scan  |  kisa [SYM ...]  |  momentum [--risk R] [--cache] (= BIST taraması)  |  strat [--cache]  |  canli [İZLEME_SYM ...]  |  bekci [gun|aksam]
Çıktı dosyaya (reports/), stdout'a sembol başına 1 satır özet."""
import json
import sys
from datetime import datetime

import pandas as pd
import yaml

from . import analysis, backtest, canli, chart, data, kisa, scan, strat_test

CFG = yaml.safe_load((data.ROOT / "market" / "config.yaml").read_text())
REPORTS = data.ROOT / "reports"


def symbols(only):
    pairs = [(s, m) for m, syms in CFG["symbols"].items() for s in syms]
    return [p for p in pairs if not only or p[0] in only]


def main(cmd="analyze", *only):
    if cmd == "scan":
        out, n, jobs, err, picked = scan.run(CFG)
        print(f"tarandı: {n} hisse x {len(CFG['intervals'])} zaman dilimi = {jobs}, hata {err} | fib {CFG['scan']['fib_min']}-{CFG['scan']['fib_max']} aralığında: {len(picked)}")
        for p in picked:
            print(f"{p['key']}: {p['price']} fib={p['fib']:.3f} {p['trend']} {p['sinyal']} | n={p['trades']} expR={p['expectancy_R']} PF={p['profit_factor']} DD={p['max_dd_pct']}%")
        print(f"rapor: {out}")
        k, _ = kisa.run(CFG, [p["key"].split("_")[0] for p in picked], out.name)
        print(f"kısa vade (1h/15m): {k}")
        sys.exit(0)
    if cmd == "kisa":  # verilen semboller, yoksa bugünkü taramanın seçilenleri
        sel = data.ROOT / "tarama" / datetime.now().strftime("%Y-%m-%d") / "secilenler.csv"
        syms = [s.upper() for s in only] or [k.split("_")[0] for k in pd.read_csv(sel).key]
        k, rows = kisa.run(CFG, syms)
        for r in rows:
            print(r.get("hata") and f"{r['sym']} {r['iv']}: HATA {r['hata']}" or
                  f"{r['sym']} {r['iv']}: {r['fiyat']} fib={r['fib']} {r['trend']}/{r['kirilim']} {r['sinyal']} | n={r['n']} expR={r['expR']} PF={r['PF']}")
        print(f"rapor: {k}")
        sys.exit(0)
    if cmd == "momentum":  # "BIST taraması" = bu (aktif strateji, paper)
        from . import momentum
        rp = float(only[only.index("--risk") + 1]) if "--risk" in only else 0.01
        p, rejim, df, asof = momentum.run(CFG, rp, cache="--cache" in only)
        print(p.read_text())
        sys.exit(0)
    if cmd == "bekci":  # hermes cron --no-agent -> Telegram; boş çıktı = bildirim yok
        from . import bekci
        msg = bekci.aksam(CFG) if only[:1] == ("aksam",) else bekci.gun()
        print("\n".join(msg), end="\n" if msg else "")
        sys.exit(0)
    if cmd == "canli":
        out, lines = canli.run(CFG, only)
        print("\n".join(lines) + f"\nrapor: {out}")
        sys.exit(0)
    if cmd == "strat":
        oz, d, n, errs = strat_test.run(CFG, refetch="--cache" not in only)
        for r in oz[oz.kapsam == "tümü"].itertuples():
            print(f"{r.strategy:12s} {r.interval}: n={r.n:.0f} expR={r.expR} PF={r.PF} t={r.t} 1y={r.expR_1yarı} 2y={r.expR_2yarı}")
        print(f"A_fib-kontrol: {d} | {n} iş, veri hatası {len(errs)} | rapor: {strat_test.OUT}")
        sys.exit(0)
    if cmd not in ("fetch", "analyze", "backtest", "chart"):
        sys.exit(__doc__)
    L, rr = CFG["smc"]["swing_length"], CFG["smc"]["rr"]
    rk = CFG["risk"]
    out, errors = {}, 0
    REPORTS.mkdir(exist_ok=True)
    for (s, mkt), (iv, period) in [(p, i) for p in symbols({s.upper() for s in only}) for i in CFG["intervals"].items()]:
        sym = s if iv == "1d" else f"{s}_{iv}"  # rapor/grafik anahtarı: THYAO, THYAO_4h
        try:
            df = data.fetch(s, mkt, period, iv)
            if cmd == "fetch":
                out[sym] = {"rows": len(df), "last": data.fmt(df.index[-1])}
                line = f"{sym}: {len(df)} bar, son {data.fmt(df.index[-1])}"
            elif cmd == "analyze":
                st, sig = analysis.state(df, L), analysis.signal(df, L, rr)
                out[sym] = {"date": data.fmt(df.index[-1]), "state": st, "signal": sig}
                act = "BEKLE" if not sig else f"{'LONG' if sig['dir'] == 1 else 'SHORT'} {sig['kind']} stop={sig['stop']:.2f} hedef={sig['target']:.2f}"
                line = f"{sym}: {st['close']} trend={st['trend']} {st['zone']} -> {act}"
            elif cmd == "chart":
                trades, s = backtest.run(df, L, rr, CFG["costs_bps"][mkt], rk["equity"], rk["per_trade"])
                path = REPORTS / "charts" / f"{sym}.html"
                path.parent.mkdir(exist_ok=True)
                chart.build(df, sym, L, rr, CFG["chart"]["fib"], CFG["chart"]["bars"], trades, iv, s["open_trade"]).write_html(path, include_plotlyjs="cdn")
                out[sym] = str(path)
                line = f"{sym}: {path}"
            else:
                trades, s = backtest.run(df, L, rr, CFG["costs_bps"][mkt], rk["equity"], rk["per_trade"])
                pd.DataFrame(trades).to_csv(REPORTS / f"trades_{sym}.csv", index=False)
                out[sym] = s
                line = (f"{sym}: n={s['trades']} win={s['win_rate']} expR={s['expectancy_R']} "
                        f"PF={s['profit_factor']} DD={s['max_dd_pct']}% ret={s['return_pct']}%")
        except Exception as e:  # bir sembol hatası diğerlerini durdurmasın
            errors += 1
            out[sym] = {"error": f"{type(e).__name__}: {e}"}
            line = f"{sym}: HATA {out[sym]['error']}"
        print(line)
    out["_meta"] = {"cmd": cmd, "at": datetime.now().isoformat(timespec="seconds"), "smc": CFG["smc"]}
    path = REPORTS / f"{cmd}.json"
    prev = json.loads(path.read_text()) if only and path.exists() else {}  # tek sembol çalıştırınca diğerleri silinmesin
    path.write_text(json.dumps({**prev, **out}, indent=1, ensure_ascii=False))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
