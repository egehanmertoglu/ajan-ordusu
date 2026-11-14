"""Test edilen sinyal kuralları. Her biri f(df) döndürür; df = o ana kadarki KAPANMIŞ barlar.
f(df) -> None | {dir, stop, target, kind, level}. Sadece alış (BIST'te açığa satış pratik değil)."""
import numpy as np

from . import analysis


def _atr(df):
    return analysis.atr(df.iloc[-15:])  # son 14 TR yeter; tüm geçmişte rolling yavaş


def fib_zone(bars, lo=0.786, hi=1.0, trend=False, atr_stop=0.5, seed=None):
    """A: fiyat penceredeki dip->sonraki tepe fib'inin lo..hi bandında kapanırsa al.
    stop = dip - atr_stop*ATR, hedef = fib 0 (tepe).
    seed verilirse KONTROL: aynı genişlikte, sembol başına sabit rastgele bant (fib seviyesinin değeri var mı?).
    trend=True -> B: ek olarak kapanış > SMA200."""
    if seed is not None:
        u = np.random.default_rng(seed).uniform(0, 1 - (hi - lo))
        lo, hi = u, u + (hi - lo)

    def f(df):
        if len(df) < bars:
            return None
        low, high, c = df.low.values[-bars:], df.high.values[-bars:], float(df.close.values[-1])
        i = int(low.argmin())
        j = i + int(high[i:].argmax())
        if j == i:
            return None
        dip, top = float(low[i]), float(high[j])
        if not lo <= (top - c) / (top - dip) <= hi:
            return None
        if trend and (len(df) < 200 or c <= df.close.values[-200:].mean()):
            return None
        return {"dir": 1, "kind": "FIB", "level": dip, "stop": dip - atr_stop * _atr(df), "target": top}
    return f


def donchian(n=55, exit_n=20, rr=3.0):
    """C: trend takibi. Kapanış önceki n barın en yükseğini geçerse al; stop son exit_n barın dibi; hedef rr*R."""
    def f(df):
        if len(df) < n + 1:
            return None
        c, brk = float(df.close.values[-1]), float(df.high.values[-n - 1:-1].max())
        if c <= brk:
            return None
        stop = float(df.low.values[-exit_n:].min())
        return {"dir": 1, "kind": "DONCH", "level": brk, "stop": stop, "target": c + rr * (c - stop)}
    return f


def build(sym, cfg):
    """Test seti: isim -> sinyal fonksiyonu. Kontrol bandı sembole göre sabit (tekrar üretilebilir)."""
    bars, z = cfg["chart"]["bars"], cfg["scan"]
    seed = int.from_bytes(sym.encode(), "little") % 2**32
    return {
        "A_fib": fib_zone(bars, z["fib_min"], z["fib_max"]),
        "A_kontrol": fib_zone(bars, z["fib_min"], z["fib_max"], seed=seed),
        "B_fib_trend": fib_zone(bars, z["fib_min"], z["fib_max"], trend=True),
        "C_donchian": donchian(),
    }
