"""Walk-forward backtest: her bar t'de sinyal sadece df[:t+1] ile üretilir, giriş t+1 açılışı.
Ders kuralı: zararla kapanan işlemin giriş-stop bölgesinde aynı sembolde bir daha işlem açılmaz."""
from . import analysis, data, risk


def _exit(pos, bar):
    d, s, tg = pos["dir"], pos["stop"], pos["target"]
    if d * (bar.open - s) <= 0:   # açılış stop'un ötesinde (gap)
        return bar.open, "stop_gap"
    if d * (bar.low if d == 1 else bar.high) <= d * s:
        return s, "stop"          # aynı barda stop+hedef: muhafazakâr olarak stop
    if d * (bar.open - tg) >= 0:
        return bar.open, "target_gap"
    if d * (bar.high if d == 1 else bar.low) >= d * tg:
        return tg, "target"
    return None, None


def run(df, L, rr, cost_bps, equity, risk_pct, sig=None, avoid_losers=True):
    """sig: f(df_prefix) -> {dir, stop, target, kind, level} | None. Verilmezse SMC (hedef = rr * R)."""
    o = df.reset_index()
    cost = cost_bps / 1e4
    eq, peak, max_dd, trades, pos = equity, equity, 0.0, [], None
    lost, skipped = [], 0  # zarar bölgeleri (alt, üst)
    for t in range(1, len(o)):
        bar = o.iloc[t]
        if pos:
            px, why = _exit(pos, bar)
            if px is not None:
                gross = pos["dir"] * (px - pos["entry"]) * pos["qty"]
                pnl = gross - cost * (px + pos["entry"]) * pos["qty"]
                eq += pnl
                peak, max_dd = max(peak, eq), max(max_dd, (peak - eq) / peak)
                trades.append({**pos, "exit": float(px), "exit_date": data.fmt(bar.date), "why": why,
                               "pnl": round(pnl, 2), "R": round(pnl / pos["risk_cash"], 3)})
                if pnl < 0:
                    lost.append(sorted((pos["entry"], pos["stop"])))
                pos = None
        if pos is None and t < len(o) - 1:
            s = (sig or (lambda x: analysis.signal(x, L, rr)))(df.iloc[: t + 1])
            if s:
                nxt = o.iloc[t + 1]
                entry = float(nxt.open)
                target = s["target"] if sig else entry + s["dir"] * rr * abs(entry - s["stop"])
                if s["stop"] <= 0 or s["dir"] * (entry - s["stop"]) <= 0 or s["dir"] * (target - entry) <= 0:
                    continue  # geçersiz stop (kuruş hisselerde dip-ATR<0) ya da gap stop'u/hedefi geçti
                if nxt.high == nxt.low:
                    continue  # tavan/taban kilitli bar: o fiyattan işlem fiilen yapılamaz
                if avoid_losers and any(lo <= entry <= hi for lo, hi in lost):
                    skipped += 1
                    continue
                qty = risk.position_size(eq, entry, s["stop"], risk_pct)
                if qty < 1:
                    continue
                pos = {"sig_date": data.fmt(o.date.iloc[t]), "level": s["level"],
                       "date": data.fmt(o.date.iloc[t + 1]), "dir": s["dir"], "kind": s["kind"], "entry": entry,
                       "stop": s["stop"], "target": target,
                       "qty": qty, "risk_cash": qty * abs(entry - s["stop"])}
    st = stats(trades, equity, eq, max_dd, open_trade=pos)
    st["skipped_loser_zone"] = skipped
    return trades, st


def stats(trades, equity, eq, max_dd, open_trade=False):
    R = [t["R"] for t in trades]
    win, loss = [r for r in R if r > 0], [r for r in R if r <= 0]
    half = len(R) // 2
    mean = lambda x: round(sum(x) / len(x), 3) if x else None
    return {
        "trades": len(R), "open_trade": open_trade,  # None veya hâlâ açık pozisyon (giriş/stop/hedef)
        "win_rate": round(len(win) / len(R), 3) if R else None,
        "avg_win_R": mean(win), "avg_loss_R": mean(loss), "expectancy_R": mean(R),
        "profit_factor": round(sum(win) / -sum(loss), 2) if loss and sum(loss) else None,
        "max_dd_pct": round(max_dd * 100, 2), "return_pct": round((eq / equity - 1) * 100, 2),
        "expectancy_R_1st_half": mean(R[:half]), "expectancy_R_2nd_half": mean(R[half:]),
    }
