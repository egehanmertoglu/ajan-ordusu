import pandas as pd

from market import bekci

L = pd.DataFrame({"sym": ["A", "B", "C"], "stop": [10.0, 20.0, 5.0], "durum": ["AL listesi", "AL listesi", "tut (ilk 20)"], "lot": [1, 1, 0]})


def test_stop_bir_kez_uyarir():
    m, u = bekci.stop_kontrol(L, {"A": 9.5, "B": 25, "C": 1}, [])
    assert len(m) == 1 and "A" in m[0] and u == {"A"}  # C AL listesinde değil
    assert bekci.stop_kontrol(L, {"A": 9.0}, u)[0] == []  # aynı gün tekrar yok


def test_kap_ilk_tur_sessiz_sonra_yeni():
    h = [("A", "t", "x", "u1")]
    m, g = bekci.kap_kontrol(h, None)
    assert m == [] and g == {"u1"}
    m, g = bekci.kap_kontrol(h + [("A", "t", "y", "u2")], g)
    assert len(m) == 1 and "u2" in m[0] and g == {"u1", "u2"}


def test_liste_farki_ve_ay_sonu():
    y = L.assign(durum=["AL listesi", "tut (ilk 20)", "AL listesi"])
    assert bekci.liste_farki(L, y) == ["🟢 AL listesine girdi: C", "⚪ AL listesinden çıktı: B"]
    assert bekci.ay_sonu("2026-11-30") and not bekci.ay_sonu("2026-11-27") and not bekci.ay_sonu("2026-11-29")
