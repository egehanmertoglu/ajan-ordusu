"""Mum grafiği: SMC bölgeleri + fib + backtest işlemleri (neden alındı/satıldı hover'da).
Her katman legend'dan aç/kapa. Bölgeler tüm geçmişle çizilir (görsel); işlemler walk-forward backtest'ten (look-ahead yok)."""
import numpy as np
import plotly.graph_objects as go

from . import analysis, data

UP, DN = "rgba(38,166,154,{a})", "rgba(239,83,80,{a})"


def _col(d, a=1.0):
    return (UP if d == 1 else DN).format(a=a)


def build(df, sym, L, rr, fib_levels, bars, trades, interval="1d", open_pos=None):
    o = analysis._ohlc(df)
    dates, last = [data.fmt(t) for t in df.index], len(df) - 1  # kategori ekseni: seans/tatil boşluğu yok
    start = max(0, len(df) - bars)
    w = df.iloc[start:]  # ilk görünüm + fib penceresi; tüm geçmiş zoom-out ile görülür
    fig = go.Figure(go.Candlestick(x=dates, open=df.open, high=df.high, low=df.low, close=df.close, name=sym,
                                   increasing_line_color=_col(1), decreasing_line_color=_col(-1)))
    seen = set()

    def add(group, x, y, hover, visible=True, **kw):
        fig.add_trace(go.Scatter(x=x, y=y, name=group, legendgroup=group, showlegend=group not in seen,
                                 hovertext=hover, hoverinfo="text", visible=True if visible else "legendonly", **kw))
        seen.add(group)

    def span(i, j):
        return dates[i], dates[j]

    sw = analysis.smc.swing_highs_lows(o, L)
    for name, res, alpha in (("FVG", analysis.smc.fvg(o), 0.15), ("OB", analysis.smc.ob(o, sw), 0.3)):
        for i in np.flatnonzero(res[name].notna()):
            m = res.MitigatedIndex.iloc[i]
            mit = bool(m) and not np.isnan(m)
            s = span(i, int(m) if mit else last)
            if not s:
                continue
            d, top, bot = int(res[name].iloc[i]), res.Top.iloc[i], res.Bottom.iloc[i]
            hover = (f"{'Bullish' if d == 1 else 'Bearish'} {name} {bot:.2f}-{top:.2f}<br>oluşum {dates[i]}"
                     f"<br>{'mitigated ' + dates[int(m)] if mit else 'AKTİF (mitigate olmadı)'}")
            add(f"{name} {'aktif' if not mit else 'mitigated'}", [s[0], s[1], s[1], s[0], s[0]], [bot, bot, top, top, bot],
                hover, visible=not mit or name == "OB", mode="lines", fill="toself", fillcolor=_col(d, alpha),
                line=dict(width=0), hoveron="fills")

    bc = analysis.smc.bos_choch(o, sw)
    for i in np.flatnonzero(bc.BOS.notna() | bc.CHOCH.notna()):
        s = span(i, int(bc.BrokenIndex.iloc[i]))
        if not s:
            continue
        kind = "BOS" if not np.isnan(bc.BOS.iloc[i]) else "CHOCH"
        d, lv = int(bc[kind].iloc[i]), bc.Level.iloc[i]
        add(kind, [s[0], s[1]], [lv, lv], f"{kind} {'yukarı' if d == 1 else 'aşağı'} {lv:.2f}<br>swing {dates[i]} -> kırılım {s[1]}",
            mode="lines+text", text=["", kind], textposition="top left" if d == 1 else "bottom left",
            textfont=dict(size=9, color=_col(d)), line=dict(color=_col(d), width=1, dash="dot" if kind == "BOS" else "dash"))

    liq = analysis.smc.liquidity(o, sw)
    for i in np.flatnonzero(liq.Liquidity.notna()):
        swept = int(liq.Swept.iloc[i]) if liq.Swept.iloc[i] else 0
        s = span(i, swept or int(liq.End.iloc[i]))
        if not s:
            continue
        lv = liq.Level.iloc[i]
        add("Likidite", [s[0], s[1]], [lv, lv], f"Likidite {lv:.2f} ({'eşit tepeler' if liq.Liquidity.iloc[i] == 1 else 'eşit dipler'})"
            + (f"<br>süpürüldü {dates[swept]}" if swept else "<br>süpürülmedi"), mode="lines",
            line=dict(color="orange", width=1, dash="dash" if swept else "solid"))

    f = analysis.fib(w, fib_levels)
    if f:
        f["dip_date"], f["top_date"] = data.fmt(f["dip_date"]), data.fmt(f["top_date"])
        add("Fibonacci", [f["dip_date"], f["top_date"]], [f["dip"], f["top"]],
            f"Fib: dip {f['dip']:.2f} ({f['dip_date']}) -> tepe {f['top']:.2f} ({f['top_date']})",
            mode="lines", line=dict(color="gray", dash="dash", width=1))
        for lv, px in f["levels"].items():
            add("Fibonacci", [f["dip_date"], dates[last]], [px, px], f"fib {lv} = {px:.2f}", mode="lines+text",
                text=["", f"{lv} ({px:.2f})"], textposition="middle right", textfont=dict(size=9, color="gray"),
                line=dict(color="rgba(170,170,170,0.6)", width=1))

    for t in trades:
        d = t["dir"]
        why = (f"<b>{'ALIŞ (LONG)' if d == 1 else 'SATIŞ (SHORT)'}</b><br>neden: {t['sig_date']} kapanışı {t['kind']} seviyesi "
               f"{t['level']:.2f}'yi {'yukarı' if d == 1 else 'aşağı'} kırdı<br>giriş {t['entry']:.2f} ({t['date']} açılış)"
               f"<br>stop {t['stop']:.2f} = son karşı swing | hedef {t['target']:.2f} = {rr}R"
               f"<br>sonuç: {t['exit_date']} {t['why']} @ {t['exit']:.2f} -> {t['R']:+.2f}R")
        add("İşlemler", [t["date"]], [t["entry"]], why, mode="markers", marker=dict(
            symbol="triangle-up" if d == 1 else "triangle-down", size=14, color=_col(d), line=dict(width=1, color="white")))
        add("İşlemler", [t["exit_date"]], [t["exit"]], why, mode="markers",
            marker=dict(symbol="x", size=10, color="lime" if t["R"] > 0 else "red"))
        for lvl, c, name in ((t["stop"], "red", "STOP"), (t["target"], "lime", "HEDEF")):
            hit = t["why"].startswith(name == "STOP" and "stop" or "target")
            add("İşlemler", [t["date"], t["exit_date"]], [lvl, lvl],
                f"{name} {lvl:.2f} — {'ulaşıldı' if hit else 'ULAŞILMADI'}<br>({t['date']} {'alış' if d == 1 else 'satış'} işleminin seviyesi, bekleyen emir değil)",
                mode="lines", line=dict(color=c, width=1, dash="dot"))

    if open_pos:
        d, p = open_pos["dir"], open_pos
        why = (f"<b>AÇIK {'ALIŞ (LONG)' if d == 1 else 'SATIŞ (SHORT)'} — henüz kapanmadı</b><br>neden: {p['sig_date']} kapanışı "
               f"{p['kind']} seviyesi {p['level']:.2f}'yi {'yukarı' if d == 1 else 'aşağı'} kırdı<br>giriş {p['entry']:.2f} ({p['date']} açılış)"
               f"<br>stop {p['stop']:.2f} | hedef {p['target']:.2f} | son fiyat {df.close.iloc[-1]:.2f}")
        add("Açık pozisyon", [p["date"]], [p["entry"]], why, mode="markers", marker=dict(
            symbol="triangle-up" if d == 1 else "triangle-down", size=18, color="yellow", line=dict(width=2, color=_col(d))))
        for lvl, c, name in ((p["stop"], "red", "STOP"), (p["target"], "lime", "HEDEF")):
            add("Açık pozisyon", [p["date"], dates[last]], [lvl, lvl], f"açık pozisyon {name} {lvl:.2f} (bekliyor)",
                mode="lines", line=dict(color=c, width=2, dash="dash"))

    sig = analysis.signal(df, L, rr)
    pos_txt = "" if not open_pos else f" | AÇIK {'ALIŞ' if open_pos['dir'] == 1 else 'SATIŞ'} {open_pos['entry']:.2f} ({open_pos['date']})"
    fig.update_layout(
        title=f"{sym} {interval} | swing={L} rr={rr} | son bar {dates[last]} | "
              + ("yeni sinyal yok" if not sig else f"YENİ SİNYAL {'LONG' if sig['dir'] == 1 else 'SHORT'} {sig['kind']} stop {sig['stop']:.2f}") + pos_txt,
        template="plotly_dark", xaxis_rangeslider_visible=False, height=900, hovermode="closest",
        xaxis=dict(type="category", nticks=12, range=[start - 0.5, last + 0.08 * (last - start)]),
        yaxis=dict(range=[w.low.min() * 0.95, w.high.max() * 1.05]), margin=dict(r=120))
    return fig
