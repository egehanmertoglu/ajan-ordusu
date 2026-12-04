"""A2 seçimi: A-Swing mekanik ekranı (kurallar.md A, LLM yok) -> ilk 4, tracker'a yaz (--yaz).
Ekran: RSI14 40-60; kapanış > SMA20; hacim10/hacim30 > 1; 52h bant 0,2-0,5; sıra hacim oranı. VIX > 35 -> giriş yok.
Giriş son kapanış, hedef +%15, stop -%8, 4 hafta."""
import io, json, sys, shutil, datetime as dt
from pathlib import Path
import pandas as pd, requests, yfinance as yf

T = Path.home() / "ai_data/paper_trading_tracker.json"

def rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1/n).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/n).mean()
    return 100 - 100 / (1 + up / dn)

def ekran(c, v):
    """c, v: tek hisse kapanış/hacim serisi (>=252 gün). Geçerse hacim oranı, değilse None."""
    w = c.iloc[-252:]; lo, hi = w.min(), w.max(); son = c.iloc[-1]
    r, s20 = rsi(c).iloc[-1], c.rolling(20).mean().iloc[-1]
    vr = v.iloc[-10:].mean() / v.iloc[-30:].mean()
    bant = (son - lo) / (hi - lo) if hi > lo else 0
    return vr if (40 <= r <= 60 and son > s20 and vr > 1 and 0.2 <= bant <= 0.5) else None

def _test():
    import numpy as np
    c = pd.Series(np.r_[np.linspace(100, 60, 200), np.linspace(60, 80, 52)] + np.tile([0, 1.5], 126))
    assert ekran(c, pd.Series([1.0] * 252)) is None  # hacim artışı yok -> elenir

def main():
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0 (screener/1.0)"}, timeout=15).text
    sp = pd.read_html(io.StringIO(html))[0]
    tick = sp["Symbol"].str.replace(".", "-", regex=False).tolist()
    sek = dict(zip(tick, sp["GICS Sector"]))
    vix = yf.Ticker("^VIX").history(period="5d")["Close"].iloc[-1]
    df = yf.download(tick, period="14mo", progress=False, auto_adjust=False, group_by="ticker", threads=True)
    gun = df.index[-1].strftime("%Y-%m-%d")
    aday = []
    for t in tick:
        try: x = df[t][["Close", "Volume"]].dropna()
        except KeyError: continue
        if len(x) < 260 or x.index[-1].strftime("%Y-%m-%d") != gun: continue
        vr = ekran(x["Close"], x["Volume"])
        if vr: aday.append((vr, t, round(x["Close"].iloc[-1], 2)))
    aday.sort(reverse=True)
    print(f"{gun} VIX {vix:.1f} | taranan {len(tick)}, veri gelen {sum(1 for t in tick if t in df.columns.get_level_values(0))}, geçen {len(aday)}")
    for vr, t, c in aday[:10]: print(f"  {t:6} {sek.get(t,''):24} {c:>9} hacim oranı {vr:.2f}")
    if vix > 35: sys.exit("VIX > 35 -> yeni giriş yok")
    if "--yaz" not in sys.argv: return
    db = json.loads(T.read_text()); A = db["PORTFOLIO_A_SWING"]
    assert not [p for p in A["positions"] if p["status"] == "OPEN"], "A'da açık pozisyon var"
    shutil.copy(T, T.with_name(f"paper_trading_tracker.yedek-A2-{gun}.json"))
    pay = A["cash_remaining"] / 4
    for vr, t, c in aday[:4]:
        n = int(pay // c)
        if not n: continue
        A["positions"].append(dict(ticker=t, sector=sek.get(t, ""), tur="A2", entry_date=gun, entry_price=c,
            allocation_usd=round(pay, 2), shares=n, actual_cost=round(n * c, 2), stop=round(c * 0.92, 2),
            target=round(c * 1.15, 2), status="OPEN", current_price=c, pnl_usd=0.0, pnl_pct=0.0,
            secim="mekanik ekran (LLM komitesiz), hacim oranı %.2f" % vr))
        A["cash_remaining"] = round(A["cash_remaining"] - n * c, 2)
    A["review_date"] = (dt.date.fromisoformat(gun) + dt.timedelta(days=28)).isoformat()
    T.write_text(json.dumps(db, ensure_ascii=False, indent=2))
    print("yazıldı, A nakit", A["cash_remaining"], "review", A["review_date"])

if __name__ == "__main__":
    _test(); main()
