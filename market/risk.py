"""Sert risk limitleri. Emir gönderen her kod buradan geçmek ZORUNDA."""
import math

MAX_RISK_PER_TRADE = 0.01  # config bunu aşamaz


def position_size(equity, entry, stop, risk_pct):
    if stop is None or stop <= 0:
        raise ValueError("STOP_ZORUNLU")
    if not 0 < risk_pct <= MAX_RISK_PER_TRADE:
        raise ValueError(f"RİSK_LİMİTİ: {risk_pct} > {MAX_RISK_PER_TRADE}")
    per_share = abs(entry - stop)
    if per_share == 0:
        raise ValueError("STOP_GİRİŞE_EŞİT")
    return math.floor(equity * risk_pct / per_share)


def daily_loss_ok(equity_start, equity_now, max_loss_pct):
    """False ise o gün yeni işlem açılmaz."""
    return (equity_start - equity_now) / equity_start < max_loss_pct
