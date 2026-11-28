import json

import numpy as np
import pandas as pd
import pytest

import psa.reports as r


def fake_panel():
    days = pd.bdate_range("2013-12-02", periods=60)
    rng = np.random.default_rng(0)
    rows = []
    for s in ("A", "B", "C"):
        px = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
        for i, d in enumerate(days):
            rows.append({"date": d, "symbol": s, "adj_close": px[i], "close": px[i], "factor": 1.0,
                         "fut_near_settle": px[i] * 1.001, "ca_day": False,
                         "fut_near_expiry": pd.Timestamp("2013-12-26") if d.month == 12
                         else pd.Timestamp("2014-01-30")})
    return pd.DataFrame(rows)


def test_report_universe_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "DATA", tmp_path)
    monkeypatch.setattr(r, "_panel", lambda end: fake_panel())
    out = r.report_universe(tmp_path)
    d = json.loads((tmp_path / "universe.json").read_text())
    assert d["count"] and 0.99 < d["corr"] <= 1 and out
    assert (tmp_path / "universe.png").exists()


def test_report_pca_runs(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2013-01-01", "2014-12-31")
    mkt = rng.normal(0, 0.01, len(days))
    rows = []
    for j in range(25):
        px = 100 * np.cumprod(1 + mkt + rng.normal(0, 0.01, len(days)))
        for i, d in enumerate(days):
            rows.append({"date": d, "symbol": f"S{j}", "adj_close": px[i], "close": px[i],
                         "factor": 1.0, "fut_near_settle": px[i], "ca_day": False,
                         "fut_near_expiry": pd.Timestamp("2015-01-29")})
    monkeypatch.setattr(r, "DATA", tmp_path)
    monkeypatch.setattr(r, "_panel", lambda end: pd.DataFrame(rows))
    out = r.report_pca(tmp_path)
    d = json.loads((tmp_path / "pca.json").read_text())
    assert d["months"] and out and d["k_noise_median"] >= 1
    assert (tmp_path / "pca.png").exists()


def test_report_ou_runs(tmp_path, monkeypatch):
    idx = pd.bdate_range("2013-01-01", periods=330)
    rng = np.random.default_rng(2)
    cols = [f"S{j}" for j in range(20)]
    ret = pd.DataFrame(rng.normal(0, 0.01, (330, 20)), index=idx, columns=cols)
    monkeypatch.setattr(r, "DATA", tmp_path)
    monkeypatch.setattr(r, "_returns", lambda: (ret, ret.notna()))
    monkeypatch.setattr(r, "OU_KS", ("noise",))
    out = r.report_ou(tmp_path, paths=50)
    d = json.loads((tmp_path / "ou.json").read_text())
    assert d["synthetic"] and d["lake"] and out
    assert (tmp_path / "ou.png").exists()


def test_sharpe_diff_identical_is_zero():
    x = np.random.default_rng(3).normal(0, 0.01, 500)
    d = r.sharpe_diff(x, x)
    assert d["z"] == 0.0 and d["sr_gap"] == 0.0


def test_report_book_runs(tmp_path, monkeypatch):
    idx = pd.bdate_range("2013-01-01", periods=340)
    rng = np.random.default_rng(4)
    cols = [f"S{j}" for j in range(30)]
    ret = pd.DataFrame(rng.normal(0, 0.01, (340, 30)), index=idx, columns=cols)
    monkeypatch.setattr(r, "DATA", tmp_path)
    monkeypatch.setattr(r, "_returns", lambda: (ret, ret.notna()))
    monkeypatch.setattr(r, "OU_KS", ("noise",))
    out = r.report_book(tmp_path)
    d = json.loads((tmp_path / "book.json").read_text())
    assert "noise" in d["books"] and out
    assert (tmp_path / "book.png").exists()


def test_round_lots_drops_small_positions():
    days = pd.bdate_range("2019-01-01", periods=1)
    w = {days[0]: pd.Series({"A": 0.6, "B": -0.32, "C": -0.08})}
    out, dropped = r.round_lots(w, gross=1e6, lot=2e5)
    x = out[days[0]]
    # A: ₹600k → 3 lots; B: ₹320k → 2 lots; C: ₹80k → 0.4 of a lot → dropped
    assert x["A"] == pytest.approx(0.6) and "C" not in x.index
    assert dropped == pytest.approx(1 / 3)


def test_search_grid_is_24():
    runs = r.search_runs()
    assert sum(len(x["rules"]) for x in runs) == 24
    names = {r.variant_name(rule, x) for x in runs for rule in x["rules"]}
    assert len(names) == 24


def test_gate_passes_a_strong_series():
    idx = pd.bdate_range("2014-01-01", periods=750)
    rng = np.random.default_rng(6)
    nets = {f"v{j}": pd.Series(rng.normal(0, 0.01, 750), index=idx) for j in range(24)}
    nets["v0"] += 0.004
    g = r.gate(nets)
    assert g["winner"] == "v0" and g["pass"] and g["n"] == 24


def test_run_checks_refuses(tmp_path, monkeypatch):
    f = tmp_path / "check.json"
    f.write_text("{}")
    monkeypatch.setattr(r, "CHECK", f)
    with pytest.raises(FileExistsError):
        r.run_checks()


def test_report_verdict_reads_saved_results(tmp_path, monkeypatch):
    import shutil

    for f in ("costs", "search", "ou", "book"):
        shutil.copy(f"docs/data/{f}.json", tmp_path / f"{f}.json")
    monkeypatch.setattr(r, "DATA", tmp_path)
    out = r.report_verdict(tmp_path)
    assert any("waterfall" in k for k in out)
    assert (tmp_path / "verdict.png").exists()


def test_run_checks_reads_each_window_to_its_end(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(r, "CHECK", tmp_path / "check.json")
    monkeypatch.setattr(r, "_panel", lambda end: seen.append(end) or fake_panel())
    two = pd.Series([0.0, 0.01], index=pd.bdate_range("2020-01-01", periods=2))
    monkeypatch.setattr(r, "_net_variants", lambda *a: {"v": two})
    r.run_checks()
    assert set(seen) == {"2022-12-31", "2025-11-26"}


def test_recheck_writes_its_own_file_once(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "CHECK", tmp_path / "check.json")
    monkeypatch.setattr(r, "_panel", lambda end: fake_panel())
    two = pd.Series([0.0, 0.01], index=pd.bdate_range("2020-01-01", periods=2))
    monkeypatch.setattr(r, "_net_variants", lambda *a: {"v": two})
    target = tmp_path / "check_corrected.json"
    r.run_checks(target)
    assert target.exists() and not (tmp_path / "check.json").exists()
    with pytest.raises(FileExistsError):
        r.run_checks(target)
