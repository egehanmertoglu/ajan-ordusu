"""ABD A/B paper portföy takibi (LLM yok). Tracker: ~/ai_data/paper_trading_tracker.json
A: hedef/stop gün içi değince o fiyattan, review_date gelince kapanıştan otomatik kapanır.
B: sadece -%15 stop otomatik; hedef_6m uyarı (kapanış kararı kullanıcıda).
Çıktı kısa özet -> hermes cron --no-agent ile Telegram."""
import json, sys, datetime as dt
from pathlib import Path

T = Path.home() / "ai_data/paper_trading_tracker.json"
BASLA = "2026-11-21"  # A girişleri 20.11 kapanışı; kontrol ertesi günden


def kontrol(p, bars, hedef_key, oto_hedef):
    """bars: [(tarih, high, low, close)] artan. Kapanırsa (fiyat, tarih, sebep) döner."""
    hedef = p.get(hedef_key)
    for d, h, l, c in bars:
        if l <= p["stop"]:  # aynı gün ikisi de -> muhafazakâr: stop
            return p["stop"], d, "stop"
        if oto_hedef and hedef and h >= hedef:
            return hedef, d, "hedef"
    return None


def main():
    import yfinance as yf
    db = json.loads(T.read_text())
    son = db["meta"].get("last_checked", BASLA)
    acik = [(k, p) for k in ("PORTFOLIO_A_SWING", "PORTFOLIO_B_VALUE")
            for p in db[k]["positions"] if p["status"] == "OPEN"]
    tick = sorted({p["ticker"] for _, p in acik} | {"SPY"})
    df = yf.download(tick, start=BASLA, progress=False, auto_adjust=False, group_by="ticker")
    bugun = df.index[-1].strftime("%Y-%m-%d")

    def bars(t, den):
        x = df[t].dropna()
        return [(i.strftime("%Y-%m-%d"), r.High, r.Low, r.Close) for i, r in x.iterrows()
                if i.strftime("%Y-%m-%d") >= den]

    olay = []
    for k, p in acik:
        A = k == "PORTFOLIO_A_SWING"
        b = [x for x in bars(p["ticker"], son) if x[0] > p.get("entry_date", "")]  # giriş günü (kapanıştan girildi) sayılmaz
        if not b:  # veri gelmediyse kaydetme; yoksa last_checked ilerler ve aradaki stop/hedef kaçar
            sys.exit(f"ABD A/B: {p['ticker']} verisi gelmedi, tracker değişmedi")
        p["current_price"] = round(b[-1][3], 2)
        r = kontrol(p, b, "target" if A else "target_6m", oto_hedef=A)
        if not r and A and bugun >= db[k]["review_date"]:
            r = (b[-1][3], bugun, "4 hafta doldu")
        if r:
            px, d, neden = r
            p.update(status="CLOSED", exit_price=round(px, 2), exit_date=d, exit_reason=neden + " (otomatik)")
            db[k]["cash_remaining"] = round(db[k]["cash_remaining"] + px * p["shares"], 2)
            olay.append(f"{'A' if A else 'B'} {p['ticker']} KAPANDI {neden} {px:.2f}")
        elif not A and p.get("target_6m") and p["current_price"] >= p["target_6m"]:
            olay.append(f"B {p['ticker']} hedef_6m geçti ({p['current_price']}) -> karar ver")
        fiyat = p.get("exit_price", p["current_price"])
        p["pnl_usd"] = round((fiyat - p["entry_price"]) * p["shares"], 2)
        p["pnl_pct"] = round((fiyat / p["entry_price"] - 1) * 100, 1)

    spy = df["SPY"]["Close"].dropna()
    spy_r = (spy.iloc[-1] / spy.iloc[0] - 1) * 100  # 21.11 kapanışından beri (yaklaşık)
    satir = [f"ABD A/B {bugun} | SPY %{spy_r:+.1f}"]
    for k, ad in (("PORTFOLIO_A_SWING", "A"), ("PORTFOLIO_B_VALUE", "B")):
        P = db[k]
        deger = P["cash_remaining"] + sum(p["current_price"] * p["shares"]
                                          for p in P["positions"] if p["status"] == "OPEN")
        satir.append(f"{ad}: {deger:.0f}$ (%{(deger / P['start_capital'] - 1) * 100:+.1f}) açık: " +
                     (", ".join(f"{p['ticker']} %{p['pnl_pct']:+.1f}" for p in P["positions"]
                                if p["status"] == "OPEN") or "yok"))
    db["meta"].update(last_updated=bugun, last_checked=bugun)
    T.write_text(json.dumps(db, ensure_ascii=False, indent=2))
    print("\n".join(olay + satir))


def _test():
    p = {"stop": 10, "target": 20}
    assert kontrol(p, [("d1", 15, 11, 14), ("d2", 21, 12, 19)], "target", True) == (20, "d2", "hedef")
    assert kontrol(p, [("d1", 21, 9, 14)], "target", True) == (10, "d1", "stop")
    assert kontrol(p, [("d1", 21, 11, 14)], "target", False) is None


if __name__ == "__main__":
    _test()
    if "--test" not in sys.argv:
        main()
