"""Telegram bekçisi (hermes cron --no-agent, LLM YOK): sadece DEĞİŞİKLİK varsa stdout'a yazar, boş = bildirim yok.
uv run python -m market bekci gun    # seans içi: paper listesinde stop'a değen + yeni KAP bildirimi
uv run python -m market bekci aksam  # kapanış sonrası: momentum taraması, rejim/AL listesi değişimi, rebalans hatırlatma
Durum: izleme/bekci_durum.json. Paper liste = en son tarama/<tarih>/momentum.csv 'AL listesi'."""
import json
from datetime import date

import pandas as pd

from . import data

DURUM = data.ROOT / "izleme" / "bekci_durum.json"


def oku():
    return json.loads(DURUM.read_text()) if DURUM.exists() else {}


def yaz(d):
    DURUM.parent.mkdir(exist_ok=True)
    DURUM.write_text(json.dumps(d, ensure_ascii=False, indent=1))


def listeler():
    return [pd.read_csv(p) for p in sorted((data.ROOT / "tarama").glob("*/momentum.csv"))]


def al(df):
    return df[df.durum == "AL listesi"]


def stop_kontrol(liste, fiyat, uyarilan):
    """Saf: stop'a değen ve bugün uyarılmamış semboller -> (mesajlar, yeni uyarılan kümesi)."""
    msg, u = [], set(uyarilan)
    for r in al(liste).itertuples():
        f = fiyat.get(r.sym)
        if f is not None and f <= r.stop and r.sym not in u:
            msg.append(f"🔴 STOP {r.sym}: {f:.2f} ≤ {r.stop} → paper SAT")
            u.add(r.sym)
    return msg, u


def kap_kontrol(haberler, gorulen):
    """Saf: haberler [(sym, tarih, başlık, url)]; ilk çalışmada (gorulen None) sadece tohumlar, mesaj yok."""
    if gorulen is None:
        return [], {h[3] for h in haberler}
    yeni = [h for h in haberler if h[3] not in gorulen]
    return [f"📰 KAP {s} {t}: {b}\n{u}" for s, t, b, u in yeni], set(gorulen) | {h[3] for h in yeni}


def liste_farki(eski, yeni):
    e, y = set(al(eski).sym), set(al(yeni).sym)
    out = [f"🟢 AL listesine girdi: {s}" for s in sorted(y - e)] + [f"⚪ AL listesinden çıktı: {s}" for s in sorted(e - y)]
    return out


def ay_sonu(gun):
    # shortcut: resmi tatiller hesaba katılmıyor; tatil ay sonuna denk gelirse hatırlatma bir gün kayar/kaçar
    g = pd.Timestamp(gun)
    return g.weekday() < 5 and g == g + pd.offsets.BMonthEnd(0)


def gun():
    import borsapy as bp
    L = listeler()
    if not L:
        return []
    liste, d, bugun = L[-1], oku(), date.today().isoformat()
    fiyat, haber = {}, []
    for s in al(liste).sym:
        try:
            t = bp.Ticker(s)
            fiyat[s] = float(t.fast_info["last_price"])
            haber += [(s, r.Date, r.Title, r.URL) for r in t.news.head(5).itertuples()]
        except Exception:
            pass  # tek sembol hatası bekçiyi durdurmaz; bir sonraki turda tekrar denenir
    m1, u = stop_kontrol(liste, fiyat, d.get("stop", {}).get(bugun, []))
    m2, g = kap_kontrol(haber, set(d["kap"]) if "kap" in d else None)
    d["stop"], d["kap"] = {bugun: sorted(u)}, sorted(g)[-2000:]
    yaz(d)
    return m1 + m2


def aksam(cfg):
    from . import momentum
    L = listeler()
    eski = L[-1] if L else None
    p, rejim, yeni, asof = momentum.run(cfg)
    d, msg = oku(), []
    if "rejim" in d and d["rejim"] != rejim:
        msg.append("⚠️ XU100 rejimi " + ("AÇILDI (SMA200 üstü) → alım serbest" if rejim else "KAPANDI (SMA200 altı) → yeni alım YOK"))
    if eski is not None and str(asof.date()) != d.get("asof"):
        msg += liste_farki(eski, yeni)
    if ay_sonu(date.today()):
        msg.append("📅 Ay sonu: yarın açılışta rebalans. AL listesi:\n" +
                   "\n".join(f"{r.sym} lot={r.lot} stop={r.stop}" for r in al(yeni).itertuples()))
    d["rejim"], d["asof"] = rejim, str(asof.date())
    yaz(d)
    return msg
