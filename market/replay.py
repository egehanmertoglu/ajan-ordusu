"""6 aylık point-in-time replay (kurallar: tarama/replay_6ay/kurallar.md — ön kayıt, sonuçtan önce).
Veri: data/replay/ (market.replay_data ile donduruldu). Ağa çıkmaz.
uv run python -m market.replay  ->  tarama/replay_6ay/{islemler_*.csv, gunluk_*.csv, kontrol.csv, rapor.md}"""
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

D = data.ROOT / "data" / "replay"
OUT = data.ROOT / "tarama" / "replay_6ay"
L, RR, BAR = 5, 2.0, 250
BAS, SON = pd.Timestamp("2026-05-18"), pd.Timestamp("2026-11-18")
FIB = (0.786, 1.0)
COST = 0.0025          # yön başına (komisyon+BSMV+kayma)
RISK, RISK_KAPALI = 0.01, 0.005
MAX_POS = 0.25         # pozisyon değeri / özsermaye
MAX_STOP = 0.15
MIN_CIRO = 10e6
GAP = 0.105            # tavan/taban %10 -> daha büyük açılış boşluğu = sermaye işlemi
GUNLUK_ZARAR = 0.03


def tick(p):
    for lim, t in ((20, .01), (50, .02), (100, .05), (250, .1), (500, .25), (1000, .5), (2500, 1.0)):
        if p < lim:
            return t
    return 2.5


def tdown(p):
    t = tick(p)
    return round(math.floor(p / t + 1e-9) * t, 4)


def structure(h, l, c, n_=L):
    """Nedensel yapı: pivot i, t=i+L'de kesinleşir. Dönüş: trend (bar sonu), brk (1/-1/0), kind, stop (yukarı kırılımda
    altta kalan son swing low), slb (her barda kapanışın altındaki son kesinleşmiş swing low)."""
    n = len(c)
    w = 2 * n_ + 1
    hmax = pd.Series(h).rolling(w).max().to_numpy()
    lmin = pd.Series(l).rolling(w).min().to_numpy()
    trend, brk = np.zeros(n, int), np.zeros(n, int)
    kind = np.array([""] * n, dtype=object)
    stop, slb = np.full(n, np.nan), np.full(n, np.nan)
    sh = sl = None
    sh_ok = sl_ok = False
    lows, tr = [], 0
    for t in range(n):
        i = t - n_
        if i >= n_:
            if h[i] == hmax[t]:
                sh, sh_ok = h[i], True
            if l[i] == lmin[t]:
                sl, sl_ok = l[i], True
                lows.append(l[i])
        if sh_ok and c[t] > sh:
            brk[t], kind[t], sh_ok = 1, "BOS" if tr == 1 else "CHOCH", False
            tr = 1
        elif sl_ok and c[t] < sl:
            brk[t], kind[t], sl_ok = -1, "BOS" if tr == -1 else "CHOCH", False
            tr = -1
        for lv in reversed(lows[-50:]):
            if lv < c[t]:
                slb[t] = lv
                break
        if brk[t] == 1:
            stop[t] = slb[t]
        trend[t] = tr
    return trend, brk, kind, stop, slb


def fibpos(h, l, end, price):
    a = max(0, end - BAR + 1)
    hh, ll = h[a:end + 1], l[a:end + 1]
    i = int(ll.argmin())
    j = i + int(hh[i:].argmax())
    if j == i or hh[j] == ll[i]:
        return None
    return (hh[j] - price) / (hh[j] - ll[i])


def load(sym):
    def rd(p):
        if not p.exists():
            return None
        df = pd.read_csv(p, index_col="date", parse_dates=True)
        df = df[~df.index.duplicated(keep="last")].sort_index().dropna()
        return df if len(df) > 3 * L else None
    return rd(D / "ohlcv" / f"{sym}.csv"), rd(D / "ohlcv" / f"{sym}_4h.csv"), rd(D / "1h" / f"{sym}.csv")


def prep(sym, days):
    """Sembol başına: her karar günü için aday (sinyalli) ve uygun (kontrol) kayıtları + çıkış için bar verisi."""
    d1, h4, h1 = load(sym)
    if d1 is None:
        return None
    o, h, l, c, v = (d1[k].to_numpy(float) for k in data.COLS)
    gap = np.r_[False, np.abs(o[1:] / c[:-1] - 1) > GAP]
    ciro = pd.Series(c * v).rolling(20).median().to_numpy()
    dn = d1.index.normalize().to_numpy()
    p1 = np.searchsorted(dn, days, "right") - 1
    S = {"1d": (d1, structure(h, l, c), dn)}
    if h4 is not None:
        S["4h"] = (h4, structure(*(h4[k].to_numpy(float) for k in ("high", "low", "close"))), h4.index.normalize().to_numpy())
    t1 = None
    if h1 is not None:
        s1 = structure(*(h1[k].to_numpy(float) for k in ("high", "low", "close")))
        t1 = (s1[0], h1.index.normalize().to_numpy())
    cands, elig = [], []
    for k, d in enumerate(days):
        e = p1[k]
        if e < BAR or dn[e] != d or gap[max(0, e - BAR + 1):e + 1].any() or not ciro[e] >= MIN_CIRO:
            continue
        price = c[e]
        rec = {"gun": d, "sym": sym, "kapanis": price, "ciro": ciro[e]}
        trend1h = None
        if t1 is not None:
            q = np.searchsorted(t1[1], d, "right") - 1
            trend1h = int(t1[0][q]) if q >= 0 and t1[1][q] == d else None
        fibs = {}
        for iv, (df, (tr, brk, kind, stop, slb), nd) in S.items():
            q = np.searchsorted(nd, d, "right") - 1
            if q < 3 * L or nd[q] != d:
                continue
            f = fibpos(df.high.to_numpy(float), df.low.to_numpy(float), q, price)
            fibs[iv] = f
            if f is None or not FIB[0] <= f <= FIB[1]:
                continue
            day0 = np.searchsorted(nd, d, "left")
            bb = [x for x in range(day0, q + 1) if brk[x] == 1]
            if not math.isnan(slb[q]) and 0 < (price - slb[q]) / price <= MAX_STOP:
                elig.append({**rec, "dilim": iv, "fib": f, "stop": slb[q]})
            if bb and tr[q] == 1 and trend1h == 1:
                b = bb[-1]
                st = stop[b] if not math.isnan(stop[b]) and stop[b] < price else slb[q]
                if not math.isnan(st) and 0 < (price - st) / price <= MAX_STOP:
                    cands.append({**rec, "dilim": iv, "fib": f, "stop": st, "sinyal": f"{kind[b]} {df.index[b]:%m-%d %H:%M}",
                                  "seviye_kirilim": round(float(df.close.iloc[b]), 2)})
        for r in cands[-2:] + elig[-2:]:
            if r["gun"] == d:
                r["fib_1d"] = fibs.get("1d")
                r["fib_4h"] = fibs.get("4h")
                r["trend_1h"] = trend1h
    taban = np.r_[False, (h[1:] == l[1:]) & (c[1:] <= c[:-1] * 0.905)]  # tüm gün tabanda kilitli: satış yok
    return {"d1": d1, "gap": pd.Series(gap, index=d1.index.normalize()),
            "taban": pd.Series(taban, index=d1.index.normalize()), "h1": h1}, cands, elig


def btc_gate(days):
    b = pd.read_csv(D / "btc_1h_utc.csv", index_col="date", parse_dates=True)
    r4 = b.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    r1 = b.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    st = {k: structure(x.high.to_numpy(), x.low.to_numpy(), x.close.to_numpy())[0] for k, x in (("4h", r4), ("1d", r1))}
    out = {}
    for d in days:
        t = pd.Timestamp(d) + pd.Timedelta(hours=15, minutes=15)  # 18:15 TSİ = 15:15 UTC
        h = b[b.index + pd.Timedelta(hours=1) <= t]
        q4 = int(np.searchsorted(r4.index + pd.Timedelta(hours=4), t, "right")) - 1
        q1 = int(np.searchsorted(r1.index + pd.Timedelta(days=1), t, "right")) - 1
        ret = h.close.iloc[-1] / h.close.iloc[-25] - 1
        tr4, tr1 = st["4h"][q4], st["1d"][q1]
        out[d] = {"kapali": bool((tr4 == -1 and tr1 == -1) or ret <= -0.05), "btc": round(h.close.iloc[-1]),
                  "btc_24s": round(ret * 100, 2), "btc_4h": int(tr4), "btc_1d": int(tr1)}
    return out


def simulate(days, bars, cands_by_day, gate=None, picker=None, eq0=100_000.0):
    cash, pos, trades, journal, losers = eq0, {}, [], [], {}
    pending, eq_prev, blocked = [], eq0, False
    last_close = {}

    def close_px(sym, d):
        d1 = bars[sym]["d1"]
        x = d1[d1.index.normalize() == d]
        if len(x):
            last_close[sym] = float(x.close.iloc[-1])
        return last_close.get(sym)

    def exit_(sym, when, px, why):
        nonlocal cash
        p = pos.pop(sym)
        cash += p["lot"] * px * (1 - COST)
        net = p["lot"] * px * (1 - COST) - p["lot"] * p["giris"] * (1 + COST)
        R = (px - p["giris"]) / (p["giris"] - p["stop"])
        trades.append({**p, "cikis_zaman": when, "cikis": round(px, 4), "neden": why, "net_TL": round(net, 2), "R": round(R, 3)})
        if net < 0:
            losers.setdefault(sym, []).append((p["stop"], p["giris"]))

    for k, d in enumerate(days):
        notes = []
        # 1) bekleyen emirler: d açılışı
        for od in pending:
            sym = od["sym"]
            d1 = bars[sym]["d1"]
            x = d1[d1.index.normalize() == d]
            if not len(x):
                notes.append(f"{sym} iptal: bar yok")
                continue
            bo, bh, bl = float(x.open.iloc[0]), float(x.high.iloc[0]), float(x.low.iloc[0])
            if bars[sym]["gap"].get(d, False):
                notes.append(f"{sym} iptal: sermaye işlemi günü")
                continue
            if bh == bl:
                notes.append(f"{sym} iptal: kilitli bar")
                continue
            if bo <= od["stop"]:
                notes.append(f"{sym} iptal: açılış stop altında")
                continue
            per = bo - od["stop"]
            lot = int(min(od["risk_TL"] / per, od["eq"] * MAX_POS / bo, cash / (bo * (1 + COST))))
            if lot < 1:
                notes.append(f"{sym} iptal: nakit yok")
                continue
            cash -= lot * bo * (1 + COST)
            pos[sym] = {**{k2: od[k2] for k2 in od if k2 not in ("eq",)}, "giris_gunu": d, "giris": bo, "lot": lot,
                        "yatirilan_TL": round(lot * bo, 2), "risk_gercek_TL": round(lot * per, 2),
                        "hedef": tdown(bo + RR * per), "ozsermaye_karar": round(od["eq"], 2)}
            notes.append(f"AL {sym} {lot} lot @ {bo}")
        pending = []
        # 2) çıkışlar (1h, yoksa 1d)
        for sym in list(pos):
            p = pos[sym]
            if bars[sym]["gap"].get(d, False) and p["giris_gunu"] < d:
                exit_(sym, f"{d:%Y-%m-%d} açılış", last_close.get(sym, p["giris"]), "sermaye_islemi")
                notes.append(f"SAT {sym} sermaye işlemi")
                continue
            h1 = bars[sym]["h1"]
            xs = h1[h1.index.normalize() == d] if h1 is not None else None
            if xs is None or not len(xs):
                d1 = bars[sym]["d1"]
                xs = d1[d1.index.normalize() == d]
            for ts, r in xs.iterrows():
                o_, h_, l_ = r.open, r.high, r.low
                if bars[sym]["taban"].get(d, False):
                    break  # gün boyu taban kilidi: satılamaz (tek fiyat/seans barları H=L olsa da satılabilir)
                if o_ <= p["stop"]:
                    exit_(sym, f"{ts:%Y-%m-%d %H:%M}", o_, "stop_gap")
                    break
                if l_ <= p["stop"]:
                    exit_(sym, f"{ts:%Y-%m-%d %H:%M}", p["stop"], "stop")
                    break
                if o_ >= p["hedef"]:
                    exit_(sym, f"{ts:%Y-%m-%d %H:%M}", o_, "hedef_gap")
                    break
                if h_ >= p["hedef"]:
                    exit_(sym, f"{ts:%Y-%m-%d %H:%M}", p["hedef"], "hedef")
                    break
            if sym not in pos:
                t = trades[-1]
                notes.append(f"SAT {sym} {t['neden']} {t['net_TL']:+.0f} TL ({t['R']:+.2f}R)")
        # 3) değerleme
        mtm = sum(p["lot"] * (close_px(s, d) or p["giris"]) for s, p in pos.items())
        eq = cash + mtm
        blocked = eq < eq_prev * (1 - GUNLUK_ZARAR)
        g = gate[d] if gate else None
        # 4) karar (son gün yeni karar yok)
        n_c, n_o = 0, 0
        if k < len(days) - 1:
            day_c = cands_by_day.get(d, [])
            if picker:
                day_c = picker(d)
            n_c = len(day_c)
            if blocked:
                notes.append("günlük zarar limiti: yeni giriş yok")
            else:
                for c_ in sorted(day_c, key=lambda r: -r["ciro"]):
                    s = c_["sym"]
                    if s in pos or any(od["sym"] == s for od in pending):
                        continue
                    if any(lo <= c_["kapanis"] <= hi for lo, hi in losers.get(s, [])):
                        continue
                    rp = RISK_KAPALI if g and g["kapali"] else RISK
                    pending.append({**{k2: c_[k2] for k2 in c_ if k2 not in ("gun",)}, "karar_gunu": d,
                                    "stop": tdown(c_["stop"]), "risk_TL": round(eq * rp, 2), "risk_pct": rp, "eq": eq,
                                    **({"btc_kapi": "KAPALI" if g["kapali"] else "açık", "btc": g["btc"], "btc_24s": g["btc_24s"]} if g else {})})
                    n_o += 1
        journal.append({"gun": d, "aday": n_c, "emir": n_o, "acik_poz": len(pos), "nakit": round(cash, 2),
                        "ozsermaye": round(eq, 2), "gunluk_limit": blocked,
                        **({"btc_kapi": "KAPALI" if g["kapali"] else "açık", "btc_24s": g["btc_24s"]} if g else {}),
                        "notlar": "; ".join(notes)})
        eq_prev = eq
    for s in list(pos):
        exit_(s, f"{days[-1]:%Y-%m-%d} kapanış (açık)", close_px(s, days[-1]) or pos[s]["giris"], "acik")
    return pd.DataFrame(trades), pd.DataFrame(journal)


def stats(tr, jr, eq0=100_000.0):
    if tr.empty:
        return {"n": 0}
    eq = jr.ozsermaye
    dd = float((eq / eq.cummax() - 1).min())
    w, ls = tr[tr.net_TL > 0].net_TL.sum(), -tr[tr.net_TL < 0].net_TL.sum()
    mid = BAS + (SON - BAS) / 2
    h1 = tr[pd.to_datetime(tr.giris_gunu) < mid]
    h2 = tr[pd.to_datetime(tr.giris_gunu) >= mid]
    return {"n": len(tr), "kazanma_%": round((tr.net_TL > 0).mean() * 100, 1), "expR": round(tr.R.mean(), 3),
            "t": round(tr.R.mean() / (tr.R.std(ddof=1) / math.sqrt(len(tr))), 2) if len(tr) > 1 else None,
            "PF": round(w / ls, 2) if ls else None, "net_TL": round(tr.net_TL.sum(), 0),
            "son_ozsermaye": round(eq.iloc[-1], 0), "getiri_%": round((eq.iloc[-1] / eq0 - 1) * 100, 2),
            "maxDD_%": round(dd * 100, 2), "expR_1yari": round(h1.R.mean(), 3) if len(h1) else None,
            "expR_2yari": round(h2.R.mean(), 3) if len(h2) else None, "n_1yari": len(h1), "n_2yari": len(h2),
            "ort_yatirilan_TL": round(tr.yatirilan_TL.mean(), 0), "max_acik_poz": int(jr.acik_poz.max())}


def main():
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    xu = pd.read_csv(D / "xu100_1d.csv", index_col="date", parse_dates=True)
    days = xu.index[(xu.index >= BAS) & (xu.index <= SON)].normalize().to_numpy()
    syms = (data.ROOT / "tarama" / "liste.txt").read_text().split()
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(prep, syms, [days] * len(syms), chunksize=8))
    bars, cands, elig = {}, [], []
    for s, r in zip(syms, res):
        if r:
            bars[s], c_, e_ = r
            cands += c_
            elig += e_
    by_day = {}
    for c_ in cands:  # aynı gün aynı sembol: 1d önce
        lst = by_day.setdefault(c_["gun"], [])
        if not any(x["sym"] == c_["sym"] for x in lst):
            lst.append(c_)
    for lst in by_day.values():
        lst.sort(key=lambda r: r["dilim"] != "1d")
    days_ts = [pd.Timestamp(d) for d in days]
    by_day = {pd.Timestamp(k): v for k, v in by_day.items()}
    gate = btc_gate(days_ts)
    out = {}
    for name, g in (("A", None), ("B", gate)):
        tr, jr = simulate(days_ts, bars, by_day, gate=g)
        tr.to_csv(OUT / f"islemler_{name}.csv", index=False)
        jr.to_csv(OUT / f"gunluk_{name}.csv", index=False)
        out[name] = (tr, jr, stats(tr, jr))
    el_day = {}
    for e in elig:
        lst = el_day.setdefault(pd.Timestamp(e["gun"]), [])
        if not any(x["sym"] == e["sym"] for x in lst):
            lst.append(e)
    kont = []
    for seed in range(20):
        rnd = random.Random(seed)
        pick = lambda d, rnd=rnd: rnd.sample(el_day.get(d, []), min(len(by_day.get(d, [])), len(el_day.get(d, []))))
        tr, jr = simulate(days_ts, bars, by_day, picker=pick)
        kont.append({"tohum": seed, **stats(tr, jr)})
    kont = pd.DataFrame(kont)
    kont.to_csv(OUT / "kontrol.csv", index=False)
    xr = xu[(xu.index >= BAS) & (xu.index <= SON)].close
    pd.Series({"aday_kaydi": len(cands), "uygun_kaydi": len(elig), "sembol": len(bars), "gun": len(days),
               "xu100_al_tut_%": round((xr.iloc[-1] / xr.iloc[0] - 1) * 100, 2)}).to_json(OUT / "meta.json")
    pd.DataFrame(gate).T.to_csv(OUT / "btc_kapi.csv")
    for n, (_, _, s) in out.items():
        print(n, s)
    print("kontrol expR:", kont.expR.describe().round(3).to_dict(), "getiri:", kont["getiri_%"].describe().round(2).to_dict())
    print("xu100 al-tut %:", round((xr.iloc[-1] / xr.iloc[0] - 1) * 100, 2), "| aday kaydı", len(cands), "uygun", len(elig))


if __name__ == "__main__":
    main()
