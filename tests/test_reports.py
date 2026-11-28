import json

import numpy as np
import pandas as pd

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
