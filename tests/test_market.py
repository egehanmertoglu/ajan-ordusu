import numpy as np
import pandas as pd
import pytest

from market import analysis, backtest, data, risk


def synth(n=300, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = np.r_[c[0], c[:-1]]
    h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    idx = pd.bdate_range("2024-01-01", periods=n, name="date")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1e6}, index=idx)


def test_risk_limits():
    with pytest.raises(ValueError, match="STOP"):
        risk.position_size(1e5, 100, None, 0.01)
    with pytest.raises(ValueError, match="RİSK"):
        risk.position_size(1e5, 100, 95, 0.02)
    assert risk.position_size(1e5, 100, 95, 0.01) == 200  # 1000 TL risk / 5
    assert risk.daily_loss_ok(1e5, 98_000, 0.03) and not risk.daily_loss_ok(1e5, 97_000, 0.03)


def test_drop_open_bar():
    df = synth(5)
    today = df.index[-1]
    ist = today.tz_localize("Europe/Istanbul")
    assert len(data.drop_open_bar(df, "bist", "1d", ist + pd.Timedelta(hours=12))) == 4
    assert len(data.drop_open_bar(df, "bist", "1d", ist + pd.Timedelta(hours=19))) == 5
    h4 = df.set_axis(df.index + pd.Timedelta(hours=13))                     # son bar 13:00-17:00
    assert len(data.drop_open_bar(h4, "bist", "4h", ist + pd.Timedelta(hours=16, minutes=59))) == 4
    assert len(data.drop_open_bar(h4, "bist", "4h", ist + pd.Timedelta(hours=17))) == 5
    h4 = df.set_axis(df.index + pd.Timedelta(hours=17))                     # kapanış seansı barı: 18:15'te biter
    assert len(data.drop_open_bar(h4, "bist", "4h", ist + pd.Timedelta(hours=18, minutes=20))) == 5


def test_exit_conservative():
    long = {"dir": 1, "stop": 95, "target": 110}
    bar = lambda o, h, l: pd.Series({"open": o, "high": h, "low": l})
    assert backtest._exit(long, bar(100, 111, 94)) == (95, "stop")       # ikisi de: stop
    assert backtest._exit(long, bar(90, 92, 89)) == (90, "stop_gap")
    assert backtest._exit(long, bar(100, 111, 99)) == (110, "target")


def test_no_lookahead():
    """Gelecek barlar değişince geçmişte kapanan işlemler değişmemeli."""
    df = synth(600)
    cut = 460
    alt = df.copy()
    alt.iloc[cut:, :4] = alt.iloc[cut:, :4].values[::-1]  # geleceği karıştır
    a, _ = backtest.run(df, 5, 2.0, 10, 1e5, 0.01)
    b, _ = backtest.run(alt, 5, 2.0, 10, 1e5, 0.01)
    past = lambda tr: [t for t in tr if t["exit_date"] < data.fmt(df.index[cut])]
    assert past(a) and past(a) == past(b)


def test_fib_dip_to_later_top():
    df = synth(10)
    df.loc[:, ["low", "high"]] = [[5, 9], [3, 8], [1, 4], [2, 6], [3, 12], [4, 7], [2, 5], [3, 4], [2, 3], [3, 3.5]]
    f = analysis.fib(df, [0, 0.5, 1])
    assert (f["dip"], f["top"]) == (1, 12) and f["dip_date"] < f["top_date"]   # önceki 9'luk tepe değil
    assert f["levels"] == {0: 12, 0.5: 6.5, 1: 1}                                # 0 tepede, 1 dipte
    df.iloc[-1, df.columns.get_loc("low")] = 0.5
    assert analysis.fib(df, [0]) is None                                          # dip son barda: tepe yok


def test_scan_fib_pos_uses_live_price():
    from market import scan
    df = synth(10)
    df.loc[:, ["low", "high"]] = [[5, 9], [3, 8], [1, 4], [2, 6], [3, 12], [4, 7], [2, 5], [3, 4], [2, 3], [3, 3.5]]
    df["close"] = 3.0
    full = df.copy()
    full.iloc[-1, full.columns.get_loc("close")] = 2.1          # açık bar: anlık fiyat
    p = scan.fib_pos(full, df.iloc[:-1], 250, [0, 1])
    assert p["price"] == 2.1 and p["ratio"] == round((12 - 2.1) / 11, 4)   # 0.9 -> 0.786-1 aralığında


def test_loser_zone_and_locked_bar():
    from market import strategies
    df = synth(300)
    always = lambda x: {"dir": 1, "kind": "T", "level": 0, "stop": x.close.iloc[-1] * 0.97, "target": x.close.iloc[-1] * 1.06}
    a, sa = backtest.run(df, 0, 0, 0, 1e5, 0.01, sig=always, avoid_losers=False)
    b, sb = backtest.run(df, 0, 0, 0, 1e5, 0.01, sig=always)
    assert sb["skipped_loser_zone"] > 0 and len(b) < len(a)
    zones = []
    for t in b:  # hiçbir giriş, kendinden önce kapanmış bir zararın giriş-stop bölgesinde değil
        assert not any(lo <= t["entry"] <= hi for lo, hi in zones)
        if t["pnl"] < 0:
            zones.append(sorted((t["entry"], t["stop"])))
    locked = df.copy()
    locked.iloc[1:, :4] = 100.0                                   # tüm barlar kilitli
    assert backtest.run(locked, 0, 0, 0, 1e5, 0.01, sig=always)[0] == []
    neg = lambda x: {"dir": 1, "kind": "T", "level": 0, "stop": -1.0, "target": x.close.iloc[-1] * 2}
    assert backtest.run(df, 0, 0, 0, 1e5, 0.01, sig=neg)[0] == []   # negatif stop: atla, çökme


def test_strategies_no_lookahead():
    from market import strategies
    cfg = {"chart": {"bars": 100}, "scan": {"fib_min": 0.786, "fib_max": 1.0}}
    df, cut = synth(600), 460
    alt = df.copy()
    alt.iloc[cut:, :4] = alt.iloc[cut:, :4].values[::-1]
    for name in strategies.build("X", cfg):
        a, _ = backtest.run(df, 0, 0, 10, 1e5, 0.01, sig=strategies.build("X", cfg)[name])
        b, _ = backtest.run(alt, 0, 0, 10, 1e5, 0.01, sig=strategies.build("X", cfg)[name])
        past = lambda tr: [t for t in tr if t["exit_date"] < data.fmt(df.index[cut])]
        assert past(a) == past(b), name


def test_canli_4h_session_halves():
    from market import canli
    idx = pd.date_range("2026-11-13 10:00", periods=8, freq="h")           # 10..17
    h = pd.DataFrame({"open": range(8), "high": range(1, 9), "low": range(8), "close": range(8), "volume": 1.0}, index=idx)
    b = canli.to_4h(h)
    assert [t.hour for t in b.index] == [10, 14]
    assert b.iloc[0].tolist() == [0, 4, 0, 3, 4.0] and b.iloc[1].tolist() == [4, 8, 4, 7, 4.0]


def test_state_keys():
    st = analysis.state(synth(), 5)
    assert {"trend", "zone", "fvg", "ob", "liquidity", "atr14"} <= st.keys()


def test_kisa_closed_bars_drops_open_bar():
    from market import kisa
    idx = pd.date_range("2026-11-19 10:00", periods=4, freq="15min")
    df = pd.DataFrame({"close": [1, 2, 3, 4]}, index=idx)
    now = pd.Timestamp("2026-11-19 10:50")  # 10:45 barı açık
    assert list(kisa.closed_bars(df, "15min", now).close) == [1, 2, 3]


def test_replay_structure_is_causal():
    from market import replay
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 1, 400))
    h, l = c + rng.random(400), c - rng.random(400)
    full = replay.structure(h, l, c)
    for k in (60, 150, 299):
        part = replay.structure(h[:k], l[:k], c[:k])
        for a, b in zip(full, part):
            assert list(a[:k]) == list(b) or np.allclose(a[:k].astype(float), b.astype(float), equal_nan=True)


def test_replay_tick():
    from market import replay
    assert replay.tdown(19.987) == 19.98 and replay.tdown(87.37) == 87.35 and replay.tdown(1234.9) == 1234.0


def test_replay2_features_are_causal(tmp_path, monkeypatch):
    from market import replay2
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2024-01-01", periods=400)
    c = 100 * np.exp(np.cumsum(rng.normal(0, .02, 400)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * .99, "close": c, "volume": 1e6}, index=idx.rename("date"))
    (tmp_path / "adj").mkdir()
    monkeypatch.setattr(replay2, "D", tmp_path)
    df.to_csv(tmp_path / "adj" / "X.csv")
    full = replay2.prep("X")[1]
    df.iloc[:300].to_csv(tmp_path / "adj" / "X.csv")
    part = replay2.prep("X")[1]
    pd.testing.assert_frame_equal(full.iloc[:300], part)
