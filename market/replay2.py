"""Replay v2: yalnız araştırma kanıtlı stratejiler (tarama/replay_v2/kurallar.md, ön kayıt).
Veri: data/replay/{adj/*.csv (düzeltilmiş 1d), xu100_1d.csv, btc_1h_utc.csv}. Ağa çıkmaz.
uv run python -m market.replay2  ->  tarama/replay_v2/{islemler_*.csv, gunluk_*.csv, kontrol_*.csv, rapor.md}"""
import json
import math
import random

import numpy as np
import pandas as pd

from . import data
from .replay import BAS, D, SON, btc_gate

OUT = data.ROOT / "tarama" / "replay_v2"
COST, RISK, RISK_KAPALI, MAX_POS, MAX_STOP, MIN_CIRO, GUNLUK = 0.0025, 0.01, 0.005, 0.25, 0.15, 10e6, 0.03
TOP, KEEP = 10, 20


def prep(sym):
    p = D / "adj" / f"{sym}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="date", parse_dates=True)
    return feats(sym, df)


def feats(sym, df):
    """Nedensel özellikler (yalnız rolling/shift). Canlı tarama da bunu kullanır (market.momentum)."""
    df = df[~df.index.duplicated(keep="last")].sort_index().dropna()
    if len(df) < 260:
        return None
    o, h, l, c, v = (df[k] for k in data.COLS)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f = pd.DataFrame({"o": o, "h": h, "l": l, "c": c,
                      "ciro": (c * v).rolling(20).median(),          # düzeltilmiş c×v ≈ ham ciro (hacim de düzeltiliyor)
                      "hh55": h.shift(1).rolling(55).max(),           # ÖNCEKİ 55 gün
                      "ll20": l.rolling(20).min(),                    # bugün dahil son 20 gün
                      "atr": tr.rolling(20).mean(),
                      "mom": c.shift(21) / c.shift(252) - 1,          # 12-1
                      "kilit": h == l,
                      "gap": (o / c.shift() - 1).abs() > 0.105,       # tavan/taban %10 -> sermaye işlemi (düzeltilmemiş)
                      "ret252": c / c.shift(252) - 1,                 # M1
                      "tavan60": ((h == l) & (c / c.shift() - 1 >= 0.095)).astype(float).rolling(60, min_periods=1).sum(),  # M2
                      "hl60": (h == l).astype(float).rolling(60, min_periods=1).sum(),                                      # M3
                      "gap252": ((o / c.shift() - 1).abs() > 0.105).astype(float).rolling(252, min_periods=1).max(),
                      "taban": (h == l) & (c <= c.shift() * 0.905)})
    return sym, f


def simulate(days, F, decide, gate=None, trail=False, eq0=100_000.0):
    cash, pos, trades, journal = eq0, {}, [], []
    buys, sells, eq_prev = [], [], eq0
    last = {}

    def bar(s, d):
        f = F[s]
        return f.loc[d] if d in f.index else None

    def close(s, d, px, why):
        nonlocal cash
        p = pos.pop(s)
        cash += p["lot"] * px * (1 - COST)
        net = p["lot"] * (px * (1 - COST) - p["giris"] * (1 + COST))
        trades.append({**p, "cikis_gunu": d, "cikis": round(px, 4), "neden": why, "net_TL": round(net, 2),
                       "R": round((px - p["giris"]) / p["risk_birim"], 3),
                       "netR": round(net / (p["lot"] * p["risk_birim"]), 3)})

    for k, d in enumerate(days):
        notes = []
        for s in sells:                                   # rebalans satışları: açılış
            b = bar(s, d)
            if s in pos and b is not None and not b.taban:
                close(s, d, b.o, "rebalans")
                notes.append(f"SAT {s} rebalans")
        sells = [s for s in sells if s in pos]  # taban/bar yok: ertesi güne kalır
        for od in buys:                                   # alımlar: açılış
            s, b = od["sym"], bar(od["sym"], d)
            if b is None or b.kilit or b.gap:
                notes.append(f"{s} iptal: {'bar yok' if b is None else 'kilitli/sermaye işlemi'}")
                continue
            stop = od["stop"] if od.get("stop") else b.o - od["atr_stop"]
            if b.o <= stop:
                notes.append(f"{s} iptal: açılış stop altında")
                continue
            per = b.o - stop
            lot = int(min(od["risk_TL"] / per, od["eq"] * MAX_POS / b.o, cash / (b.o * (1 + COST))))
            if lot < 1:
                notes.append(f"{s} iptal: nakit yok")
                continue
            cash -= lot * b.o * (1 + COST)
            pos[s] = {**{x: od[x] for x in od if x not in ("eq", "stop", "atr_stop")}, "giris_gunu": d, "giris": round(b.o, 4),
                      "lot": lot, "yatirilan_TL": round(lot * b.o, 2), "stop_ilk": round(stop, 4), "stop": stop,
                      "risk_birim": per, "risk_gercek_TL": round(lot * per, 2), "ozsermaye_karar": round(od["eq"], 2)}
            notes.append(f"AL {s} {lot} lot @ {b.o:.2f}")
        buys = []
        for s in list(pos):                               # stoplar
            p, b = pos[s], bar(s, d)
            if b is None or b.taban:
                continue
            if b.gap and p["giris_gunu"] < d:
                close(s, d, last.get(s, p["giris"]), "sermaye_islemi")
            elif b.o <= p["stop"] and p["giris_gunu"] < d:
                close(s, d, b.o, "stop_gap")
            elif b.l <= p["stop"]:
                close(s, d, p["stop"], "stop_takip" if p["stop"] > p["stop_ilk"] else "stop")
            if s not in pos:
                t = trades[-1]
                notes.append(f"SAT {s} {t['neden']} {t['net_TL']:+.0f} TL ({t['R']:+.2f}R)")
        for s in pos:
            b = bar(s, d)
            if b is not None:
                last[s] = b.c
                if trail and not math.isnan(b.ll20):
                    pos[s]["stop"] = max(pos[s]["stop"], b.ll20)
        eq = cash + sum(p["lot"] * last.get(s, p["giris"]) for s, p in pos.items())
        blocked = eq < eq_prev * (1 - GUNLUK)
        g = gate[d] if gate else None
        n_c = 0
        if k < len(days) - 1:
            cands, sl = decide(d, pos)
            sells += [s for s in sl if s in pos and s not in sells]
            n_c = len(cands)
            if blocked and cands:
                notes.append("günlük zarar limiti: yeni giriş yok")
            elif cands:
                rp = RISK_KAPALI if g and g["kapali"] else RISK
                for c_ in cands:
                    if c_["sym"] in pos:
                        continue
                    buys.append({**c_, "karar_gunu": d, "risk_TL": round(eq * rp, 2), "risk_pct": rp, "eq": eq,
                                 **({"btc_kapi": "KAPALI" if g["kapali"] else "açık"} if g else {})})
        journal.append({"gun": d, "aday": n_c, "acik_poz": len(pos), "nakit": round(cash, 2), "ozsermaye": round(eq, 2),
                        **({"btc_kapi": "KAPALI" if g["kapali"] else "açık"} if g else {}), "notlar": "; ".join(notes)})
        eq_prev = eq
    for s in list(pos):
        close(s, days[-1], last.get(s, pos[s]["giris"]), "acik")
    return pd.DataFrame(trades), pd.DataFrame(journal)


def stats(tr, jr, eq0=100_000.0):
    if tr.empty:
        return {"n": 0, "getiri_%": round((jr.ozsermaye.iloc[-1] / eq0 - 1) * 100, 2)}
    eq = jr.ozsermaye
    w, ls = tr[tr.net_TL > 0].net_TL.sum(), -tr[tr.net_TL < 0].net_TL.sum()
    mid = BAS + (SON - BAS) / 2
    g = pd.to_datetime(tr.giris_gunu)
    h1, h2 = tr[g < mid], tr[g >= mid]
    return {"n": len(tr), "kazanma_%": round((tr.net_TL > 0).mean() * 100, 1), "expR": round(tr.R.mean(), 3),
            "netR": round(tr.netR.mean(), 3),
            "t": round(tr.R.mean() / (tr.R.std(ddof=1) / math.sqrt(len(tr))), 2) if len(tr) > 1 else None,
            "PF": round(w / ls, 2) if ls else None, "net_TL": round(tr.net_TL.sum()), "son_ozsermaye": round(eq.iloc[-1]),
            "getiri_%": round((eq.iloc[-1] / eq0 - 1) * 100, 2), "maxDD_%": round((eq / eq.cummax() - 1).min() * 100, 2),
            "expR_1yari": round(h1.R.mean(), 3) if len(h1) else None, "expR_2yari": round(h2.R.mean(), 3) if len(h2) else None,
            "n_1yari": len(h1), "n_2yari": len(h2), "ort_yatirilan_TL": round(tr.yatirilan_TL.mean()),
            "max_acik_poz": int(jr.acik_poz.max())}


def main(v3=False, v4=False):
    """v3=True: 2 yıl + manipülasyon filtresi M (tarama/replay_v3/kurallar.md) ve filtresiz referans.
    v4=True: 2020-08 → 2024-11 bağımsız sınama, M / M−M1 / REF (tarama/replay_v4/kurallar.md)."""
    from concurrent.futures import ProcessPoolExecutor
    global OUT, BAS, SON, MIN_CIRO
    if v3 or v4:
        MIN_CIRO = 50e6
    if v3:
        OUT, BAS = data.ROOT / "tarama" / "replay_v3", pd.Timestamp("2024-11-18")
    if v4:
        OUT, BAS, SON = data.ROOT / "tarama" / "replay_v4", pd.Timestamp("2020-08-17"), pd.Timestamp("2024-11-15")
        v3 = True  # M filtresi açık başlar
    OUT.mkdir(parents=True, exist_ok=True)
    xu = pd.read_csv(D / "xu100_1d.csv", index_col="date", parse_dates=True).close
    rej = (xu > xu.rolling(200).mean())
    days = [d for d in xu.index if BAS <= d <= SON]
    syms = (data.ROOT / "tarama" / "liste.txt").read_text().split()
    with ProcessPoolExecutor() as ex:
        F = dict(r for r in ex.map(prep, syms, chunksize=16) if r)
    # gün x sembol panelleri (karar hızı)
    P = {k: pd.DataFrame({s: f[k] for s, f in F.items()}).reindex(days) for k in ("c", "ciro", "hh55", "ll20", "atr", "mom", "gap252", "ret252", "tavan60", "hl60")}
    filt = {"on": v3, "m1": True}
    olcek = (xu / xu[SON]) if v4 else (xu * 0 + 1)  # v4: ciro eşiği XU100 seviyesiyle ölçeklenir (enflasyon)
    month_end = {d for d, n in zip(days, days[1:]) if n.month != d.month}

    def liquid(d):
        ci, g = P["ciro"].loc[d], P["gap252"].loc[d]
        k = olcek[d]
        if not filt["on"]:
            return ci[(ci >= (MIN_CIRO if not v3 else 10e6) * k) & (g == 0)].index
        m1 = (P["ret252"].loc[d] <= 2.0) if filt["m1"] else True
        m = ((ci >= MIN_CIRO * k) & (g == 0) & m1 & (P["tavan60"].loc[d] <= 2) &
             (P["hl60"].loc[d] <= 5) & (P["atr"].loc[d] / P["c"].loc[d] <= 0.06))   # M1-M5
        return ci[m].index

    def s1(d, pos, rnd=None, n_like=None):
        if not rej.get(d, False):
            return [], []
        c, hh, ll, ci = P["c"].loc[d], P["hh55"].loc[d], P["ll20"].loc[d], P["ciro"].loc[d]
        ok = [s for s in liquid(d) if 0 < (c[s] - ll[s]) / c[s] <= MAX_STOP]
        sig = [s for s in ok if c[s] > hh[s]]
        pick = sig if rnd is None else rnd.sample(ok, min(len(n_like(d)), len(ok)))
        pick = sorted(pick, key=lambda s: -ci[s])
        return [{"sym": s, "stop": float(ll[s]), "kapanis": float(c[s]), "ciro": float(ci[s]),
                 "sinyal": f"55g kırılım {hh[s]:.2f}" if rnd is None else "rastgele",
                 "xu100_rejim": "SMA200 üstü"} for s in pick], []

    def s2(d, pos, rnd=None):
        if d not in month_end:
            return [], []
        m = P["mom"].loc[d].reindex(liquid(d)).dropna().sort_values(ascending=False)
        if rnd is None:
            top, keep = list(m.index[:TOP]), set(m.index[:KEEP])
        else:
            top = rnd.sample(list(m.index), min(TOP, len(m)))
            keep = set(top)
        sells = [s for s in pos if s not in keep]
        if not rej.get(d, False):
            return [], sells
        c, a, ci = P["c"].loc[d], P["atr"].loc[d], P["ciro"].loc[d]
        cands = [{"sym": s, "atr_stop": 3 * float(a[s]), "kapanis": float(c[s]), "ciro": float(ci[s]),
                  "sinyal": f"12-1 mom {m[s] * 100:+.0f}% (sıra {list(m.index).index(s) + 1})" if rnd is None else "rastgele"}
                 for s in top if s not in pos and 0 < 3 * a[s] / c[s] <= MAX_STOP]
        return cands, sells

    gate = None if v4 else btc_gate(days)
    res, ctrl = {}, {}
    s1_counts = {}

    def s1_real(d, pos):
        r = s1(d, pos)
        s1_counts[d] = r[0]
        return r

    for name, dec, trail in (("S1", s1_real, True), ("S2", s2, False)):
        for v, g in ((("M", None),) if v4 else (("A", None), ("B", gate))):
            tr, jr = simulate(days, F, dec, gate=g, trail=trail)
            tr.to_csv(OUT / f"islemler_{name}{v}.csv", index=False)
            jr.to_csv(OUT / f"gunluk_{name}{v}.csv", index=False)
            res[name + v] = stats(tr, jr)
        rows = []
        for seed in range(20):
            rnd = random.Random(seed)
            dec_k = (lambda d, pos, rnd=rnd: s1(d, pos, rnd, lambda x: s1_counts.get(x, []))) if name == "S1" else \
                    (lambda d, pos, rnd=rnd: s2(d, pos, rnd))
            tr, jr = simulate(days, F, dec_k, trail=trail)
            rows.append({"tohum": seed, **stats(tr, jr)})
        ctrl[name] = pd.DataFrame(rows)
        ctrl[name].to_csv(OUT / f"kontrol_{name}.csv", index=False)
    if v4:  # M−M1 ve REF
        for tag, on, m1 in (("M-M1", True, False), ("REF", False, True)):
            filt.update(on=on, m1=m1)
            for name, dec, trail in (("S1", s1_real, True), ("S2", s2, False)):
                tr, jr = simulate(days, F, dec, trail=trail)
                tr.to_csv(OUT / f"islemler_{name}{tag}.csv", index=False)
                jr.to_csv(OUT / f"gunluk_{name}{tag}.csv", index=False)
                res[name + tag] = stats(tr, jr)
        filt.update(on=True, m1=True)
    elif v3:  # referans: aynı dönem filtresiz (v2 kuralları), kabul kararına girmez
        filt["on"] = False
        for name, dec, trail in (("S1", s1_real, True), ("S2", s2, False)):
            tr, jr = simulate(days, F, dec, trail=trail)
            tr.to_csv(OUT / f"islemler_ref_{name}A.csv", index=False)
            jr.to_csv(OUT / f"gunluk_ref_{name}A.csv", index=False)
            res[f"ref_{name}A"] = stats(tr, jr)
        filt["on"] = True
    meta = {"gun": len(days), "sembol": len(F), "rejim_acik_gun": int(sum(rej.get(d, False) for d in days)),
            "xu100_al_tut_%": round((xu[days[-1]] / xu[days[0]] - 1) * 100, 2),
            "btc_kapali_gun": 0 if v4 else int(sum(gate[d]["kapali"] for d in days))}
    (OUT / "meta.json").write_text(json.dumps({"meta": meta, "sonuc": res}, default=str, indent=1))
    for k, s in res.items():
        kc = ctrl[k.replace("ref_", "")[:2]]
        better = int((kc.expR.fillna(-9) < (s.get("expR") if s.get("expR") is not None else -9)).sum())
        print(k, s, "| kontrolden iyi (expR):", f"{better}/20")
    for n, kc in ctrl.items():
        print(n, "kontrol medyan getiri", kc["getiri_%"].median(), "expR", kc.expR.median(), "n", kc.n.median())
    print(meta)


if __name__ == "__main__":
    import sys
    main(v3="--v3" in sys.argv, v4="--v4" in sys.argv)


def rapor(audit="", v3=False):
    """tarama/replay_v2|v3/rapor.md (CSV'lerden)."""
    global OUT, BAS
    if v3:
        OUT, BAS = data.ROOT / "tarama" / "replay_v3", pd.Timestamp("2024-11-18")
    m = json.loads((OUT / "meta.json").read_text())
    meta, R = m["meta"], m["sonuc"]
    K = {n: pd.read_csv(OUT / f"kontrol_{n}.csv") for n in ("S1", "S2")}
    ref = {k: R.pop(k) for k in list(R) if k.startswith("ref_")}
    better = {k: int((K[k[:2]].expR.fillna(-9) < v.get("expR", -9)).sum()) for k, v in R.items()}
    ok = {k: v["n"] >= 30 and v["expR"] > 0 and (v["expR_1yari"] or -1) > 0 and (v["expR_2yari"] or -1) > 0 and better[k] >= 18
          for k, v in R.items()}
    L = [f"# Replay {'v3 — araştırma stratejileri + manipülasyon filtresi' if v3 else 'v2 — yalnız araştırma kanıtlı stratejiler'} ({BAS:%d.%m.%Y} → {SON:%d.%m.%Y})", "",
         f"100.000 TL, {meta['gun']} işlem günü, {meta['sembol']} hisse (düzeltilmiş 1d). Ön kayıt: kurallar.md. "
         f"XU100 rejimi (SMA200 üstü) açık gün: {meta['rejim_acik_gun']}/{meta['gun']}. BTC kapısı kapalı gün: {meta['btc_kapali_gun']}.", "",
         "S1 = Donchian 55 kırılımı + takip eden 20g dip stop. S2 = 12-1 momentum ilk 10, aylık. A = BTC kapısı yok, B = var.", "",
         "| | S1A | S1B | S2A | S2B | S1 kontrol (medyan) | S2 kontrol (medyan) | XU100 al-tut | " +
         ("S1A filtresiz | S2A filtresiz |" if v3 else "v1 (fib, A) |"), "|---|---|---|---|---|---|---|---|" + ("---|---|" if v3 else "---|")]
    for key in ("son_ozsermaye", "getiri_%", "n", "kazanma_%", "expR", "netR", "t", "PF", "maxDD_%", "expR_1yari", "expR_2yari", "ort_yatirilan_TL"):
        kc = [round(K[n][key].median(), 2) if key in K[n] else "" for n in ("S1", "S2")]
        v1 = {"getiri_%": -10.14, "son_ozsermaye": 89859, "n": 44, "expR": -0.297, "maxDD_%": -13.21}.get(key, "")
        L.append(f"| {key} | " + " | ".join(str(R[k].get(key, "")) for k in ("S1A", "S1B", "S2A", "S2B")) +
                 f" | {kc[0]} | {kc[1]} | {meta['xu100_al_tut_%'] if key == 'getiri_%' else ''} | " +
                 (f"{ref['ref_S1A'].get(key, '')} | {ref['ref_S2A'].get(key, '')} |" if v3 else f"{v1} |"))
    L += ["", "Kontrolden iyi (expR, 20 tohum): " + ", ".join(f"{k} {b}/20" for k, b in better.items()),
          "Kabul: " + ", ".join(f"{k} **{'KABUL' if o else 'RED'}**" for k, o in ok.items()) + " → gerçek işlem yok, paper.", ""]
    if audit:
        L += ["## Bağımsız denetim (Opus)", "", audit, ""]
    for v in ("S1A", "S2A"):
        t = pd.read_csv(OUT / f"islemler_{v}.csv")
        L += [f"## İşlem defteri {v} — neden aldım, ne koydum, ne oldu", "",
              "| # | karar | hisse | sinyal | kapanış | ilk stop (%) | giriş gün @ fiyat | lot | yatırılan TL | risk TL | çıkış gün @ fiyat | neden | net TL | R | özsermaye |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(t.sort_values("giris_gunu").itertuples(), 1):
            L.append(f"| {i} | {r.karar_gunu[:10]} | {r.sym} | {r.sinyal} | {r.kapanis:g} | {r.stop_ilk:g} ({(r.giris - r.stop_ilk) / r.giris * 100:.1f}) | "
                     f"{r.giris_gunu[:10]} @ {r.giris:g} | {r.lot} | {r.yatirilan_TL:,.0f} | {r.risk_gercek_TL:,.0f} | {r.cikis_gunu[:10]} @ {r.cikis:g} | "
                     f"{r.neden} | {r.net_TL:+,.0f} | {r.R:+.2f} | {r.ozsermaye_karar:,.0f} |")
        L.append("")
    j = pd.read_csv(OUT / "gunluk_S1A.csv")
    L += ["## Günlük defter (S1A, hareketli günler; tamamı gunluk_*.csv)", "", "| gün | aday | açık poz | özsermaye | notlar |", "|---|---|---|---|---|"]
    L += [f"| {r.gun[:10]} | {r.aday} | {r.acik_poz} | {r.ozsermaye:,.0f} | {r.notlar} |" for r in j[j.notlar.notna()].itertuples()]
    (OUT / "rapor.md").write_text("\n".join(L) + "\n")
    return OUT / "rapor.md", better, ok
