"""replay_6ay/rapor.md üretir (CSV'lerden). uv run python -m market.replay_rapor"""
import json

import pandas as pd

from .replay import BAS, OUT, SON

ACCEPT = "n ≥ 30, expR > 0, iki yarıda expR > 0, kontrolün ≥18/20 tohumundan iyi"


def _s(t, j):
    eq = j.ozsermaye
    w, ls = t[t.net_TL > 0].net_TL.sum(), -t[t.net_TL < 0].net_TL.sum()
    mid = BAS + (SON - BAS) / 2
    g = pd.to_datetime(t.giris_gunu)
    return {"n": len(t), "kazanma %": round((t.net_TL > 0).mean() * 100, 1), "expR": round(t.R.mean(), 3),
            "t": round(t.R.mean() / t.R.std(ddof=1) * len(t) ** .5, 2), "PF": round(w / ls, 2),
            "net TL": round(t.net_TL.sum()), "son özsermaye": round(eq.iloc[-1]), "getiri %": round((eq.iloc[-1] / 1e5 - 1) * 100, 2),
            "maxDD %": round(((eq / eq.cummax()) - 1).min() * 100, 2),
            "expR 1. yarı": round(t[g < mid].R.mean(), 3), "expR 2. yarı": round(t[g >= mid].R.mean(), 3)}


def main(audit=""):
    meta = json.loads((OUT / "meta.json").read_text())
    k = pd.read_csv(OUT / "kontrol.csv")
    V = {v: (pd.read_csv(OUT / f"islemler_{v}.csv"), pd.read_csv(OUT / f"gunluk_{v}.csv")) for v in "AB"}
    S = {v: _s(*V[v]) for v in V}
    better = {v: int((k["getiri_%"] < S[v]["getiri %"]).sum()) for v in V}
    ok = {v: S[v]["n"] >= 30 and S[v]["expR"] > 0 and S[v]["expR 1. yarı"] > 0 and S[v]["expR 2. yarı"] > 0 and better[v] >= 18 for v in V}
    L = [f"# 6 aylık point-in-time replay — {BAS:%d.%m.%Y} → {SON:%d.%m.%Y}", "",
         f"100.000 TL ile başlandı. {int(meta['gun'])} işlem günü, {int(meta['sembol'])} hisse. Kurallar sonuçtan önce yazıldı: kurallar.md (v1.1 düzeltmesi dahil).",
         "Her gün yalnız o güne kadarki veri; giriş ertesi gün açılış. Haber/KAP filtresi uygulanamadı (geçmiş haber güvenilir taranamıyor).", "",
         "## Sonuç", "", "| | A (BTC kapısı yok) | B (BTC kapısı) | Kontrol (rastgele, 20 tohum, medyan) | XU100 al-tut |", "|---|---|---|---|---|"]
    for key, kc in [("son özsermaye", None), ("getiri %", "getiri_%"), ("n", "n"), ("kazanma %", "kazanma_%"), ("expR", "expR"),
                    ("t", "t"), ("PF", "PF"), ("maxDD %", "maxDD_%"), ("expR 1. yarı", "expR_1yari"), ("expR 2. yarı", "expR_2yari")]:
        kv = "" if kc is None else round(k[kc].median(), 2)
        xv = meta["xu100_al_tut_%"] if key == "getiri %" else ""
        L.append(f"| {key} | {S['A'][key]} | {S['B'][key]} | {kv} | {xv} |")
    L += ["", f"Kontrolden iyi olduğu tohum: A {better['A']}/20, B {better['B']}/20.",
          f"Kabul ({ACCEPT}): A **{'KABUL' if ok['A'] else 'RED'}**, B **{'KABUL' if ok['B'] else 'RED'}** → gerçek işlem yok, paper.", ""]
    if audit:
        L += ["## Bağımsız denetim (Opus)", "", audit, ""]
    t, j = V["A"]
    t["ay"] = pd.to_datetime(t.giris_gunu).dt.strftime("%Y-%m")
    L += ["## Aylık (A)", "", "| ay | işlem | ort R | net TL | ay sonu özsermaye |", "|---|---|---|---|---|"]
    me = j.assign(ay=pd.to_datetime(j.gun).dt.strftime("%Y-%m")).groupby("ay").ozsermaye.last()
    for ay, g in t.groupby("ay"):
        L.append(f"| {ay} | {len(g)} | {g.R.mean():+.2f} | {g.net_TL.sum():+,.0f} | {me.get(ay, 0):,.0f} |")
    L += ["", f"İşlemsiz gün: {(j.emir == 0).sum()}/{len(j)}. Aynı anda en çok {j.acik_poz.max()} pozisyon. Ortalama elde tutma "
          f"{(pd.to_datetime(t.cikis_zaman.str[:10]) - pd.to_datetime(t.giris_gunu)).dt.days.mean():.1f} gün.", "",
          "## İşlem defteri (A) — neden aldım, ne koydum, ne oldu", "",
          "| # | karar | hisse | dilim | fib (1d/4h) | sinyal | 1h | kapanış | stop (%) | giriş gün @ fiyat | lot | yatırılan TL | risk TL | hedef | çıkış | neden | net TL | R | özsermaye |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if pd.isna(x) else f"{x:.3f}"
    for i, r in enumerate(t.sort_values("giris_gunu").itertuples(), 1):
        L.append(f"| {i} | {r.karar_gunu[:10]} | {r.sym} | {r.dilim} | {f(r.fib_1d)}/{f(r.fib_4h)} | {r.sinyal} | {'↑' if r.trend_1h == 1 else '?'} | "
                 f"{r.kapanis:g} | {r.stop:g} ({(r.kapanis - r.stop) / r.kapanis * 100:.1f}) | {r.giris_gunu[:10]} @ {r.giris:g} | {r.lot} | "
                 f"{r.yatirilan_TL:,.0f} | {r.risk_gercek_TL:,.0f} | {r.hedef:g} | {r.cikis_zaman} @ {r.cikis:g} | {r.neden} | {r.net_TL:+,.0f} | {r.R:+.2f} | {r.ozsermaye_karar:,.0f} |")
    tb = V["B"][0]
    L += ["", "## BTC kapısı (B − A)", "",
          f"Kapı kapalı gün: {int(pd.read_csv(OUT / 'btc_kapi.csv').kapali.sum())}/{meta['gun']}. B'de kapı kapalıyken açılan {int((tb.btc_kapi == 'KAPALI').sum())} işlem "
          f"(risk %0,5) ort R {tb[tb.btc_kapi == 'KAPALI'].R.mean():+.2f}; açık kapıda {tb[tb.btc_kapi != 'KAPALI'].R.mean():+.2f}. "
          f"Fark: getiri {S['B']['getiri %'] - S['A']['getiri %']:+.2f} puan, maxDD {S['B']['maxDD %'] - S['A']['maxDD %']:+.2f} puan. "
          "4 işlemlik fark istatistiksel olarak anlamsız: BTC kapısı ne yardım ne zarar.", "",
          "## Günlük defter", "", "Her günün kararı: gunluk_A.csv / gunluk_B.csv (aday, emir, açık pozisyon, nakit, özsermaye, BTC kapısı, notlar). "
          "Sadece hareketli günler:", "", "| gün | aday | açık poz | özsermaye | notlar |", "|---|---|---|---|---|"]
    for r in j[j.notlar.notna()].itertuples():
        L.append(f"| {r.gun[:10]} | {r.aday} | {r.acik_poz} | {r.ozsermaye:,.0f} | {r.notlar} |")
    (OUT / "rapor.md").write_text("\n".join(L) + "\n")
    return OUT / "rapor.md", S, better, ok


if __name__ == "__main__":
    p, S, b, ok = main()
    print(p, S, b, ok)
