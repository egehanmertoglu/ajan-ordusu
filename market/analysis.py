"""SMC + price action. Tüm fonksiyonlar sadece verilen df'i görür; backtest bunları
her bar için o ana kadarki veriyle çağırır (walk-forward) -> look-ahead yok."""
import contextlib
import io

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):  # kütüphane import'ta banner basıyor
    from smartmoneyconcepts import smc


def _ohlc(df):
    return df[["open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _last(frame, col, mask=None):
    rows = frame[frame[col].notna() if mask is None else mask]
    return rows.iloc[-1] if len(rows) else None


def atr(df, n=14):
    h, l, c = df.high, df.low, df.close.shift()
    tr = np.maximum(h - l, np.maximum((h - c).abs(), (l - c).abs()))
    return float(tr.rolling(n).mean().iloc[-1])


def signal(df, L, rr):
    """Son kapanmış barda BOS/CHOCH kırılımı varsa sinyal, yoksa None.
    Kural (hipotez, test edilecek): kırılım yönünde gir, stop = son karşı swing, hedef = rr*R."""
    o = _ohlc(df)
    t = len(o) - 1
    if t < 3 * L:
        return None
    sw = smc.swing_highs_lows(o, L)
    bc = smc.bos_choch(o, sw)
    hit = bc[(bc.BrokenIndex == t) & (bc.BOS.notna() | bc.CHOCH.notna())]  # kütüphane bazen BrokenIndex'i olaysız bırakıyor
    if hit.empty:
        return None
    row = hit.iloc[-1]
    kind = "BOS" if not np.isnan(row.BOS) else "CHOCH"
    d = int(row[kind])
    close = o.close.iloc[t]
    opp = sw[(sw.HighLow == -d) & ((sw.Level < close) if d == 1 else (sw.Level > close))]
    if opp.empty:
        return None
    stop = float(opp.Level.iloc[-1])
    return {"dir": d, "kind": kind, "ref": float(close), "stop": stop,
            "target": float(close + d * rr * abs(close - stop)), "level": float(row.Level)}


def fib(df, levels):
    """Penceredeki en dip -> ondan SONRAKİ en yüksek tepe (sol alt -> sağ üst).
    TradingView gibi: 0 tepede, 1 dipte. Dip son bardaysa (tepe yok) None."""
    i = int(df.low.values.argmin())
    j = i + int(df.high.values[i:].argmax())
    if j == i:
        return None
    lo, hi = float(df.low.iloc[i]), float(df.high.iloc[j])
    return {"dip_date": df.index[i], "dip": lo, "top_date": df.index[j], "top": hi,
            "levels": {lv: hi - lv * (hi - lo) for lv in levels}}


def state(df, L):
    """Mevcut barda bilinen SMC/PA bağlamı (rapor için)."""
    o = _ohlc(df)
    sw = smc.swing_highs_lows(o, L)
    bc = smc.bos_choch(o, sw)
    fvg, ob, liq = smc.fvg(o), smc.ob(o, sw), smc.liquidity(o, sw)
    close = float(o.close.iloc[-1])
    hi, lo = _last(sw, "HighLow", sw.HighLow == 1), _last(sw, "HighLow", sw.HighLow == -1)
    struct = _last(bc, "BrokenIndex", bc.BOS.notna() | bc.CHOCH.notna())
    f = _last(fvg, "FVG", fvg.FVG.notna() & fvg.MitigatedIndex.fillna(0).eq(0))
    b = _last(ob, "OB", ob.OB.notna() & ob.MitigatedIndex.fillna(0).eq(0))
    lq = _last(liq, "Liquidity", liq.Liquidity.notna() & liq.Swept.fillna(0).eq(0))
    rng = (hi.Level - lo.Level) if hi is not None and lo is not None else 0
    r = lambda x: None if x is None else round(float(x), 2)
    return {
        "close": r(close), "atr14": r(atr(o)),
        "trend": None if struct is None else ("up" if (struct.BOS if not np.isnan(struct.BOS) else struct.CHOCH) == 1 else "down"),
        "last_break": None if struct is None else ("BOS" if not np.isnan(struct.BOS) else "CHOCH"),
        "swing_high": r(hi.Level if hi is not None else None), "swing_low": r(lo.Level if lo is not None else None),
        "zone": None if not rng else ("premium" if close > lo.Level + rng / 2 else "discount"),
        "fvg": None if f is None else {"dir": int(f.FVG), "top": r(f.Top), "bottom": r(f.Bottom)},
        "ob": None if b is None else {"dir": int(b.OB), "top": r(b.Top), "bottom": r(b.Bottom)},
        "liquidity": None if lq is None else {"dir": int(lq.Liquidity), "level": r(lq.Level)},
    }
