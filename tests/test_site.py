import json
import re
from pathlib import Path

from psa.site import build_html


def test_site_builds():
    d = {"universe": json.loads(Path("docs/data/universe.json").read_text()),
         "pca": json.loads(Path("docs/data/pca.json").read_text()),
         "ou": json.loads(Path("docs/data/ou.json").read_text()),
         "book": json.loads(Path("docs/data/book.json").read_text()),
         "costs": json.loads(Path("docs/data/costs.json").read_text()),
         "search": json.loads(Path("docs/data/search.json").read_text())}
    html = build_html(d)
    assert "Stat-arb lab" in html and "F&amp;O list each day" in html
    assert not re.search(r"\$[a-z_]+\b", html.split("<script")[0])
    assert "How much of each stock is shared" in html and "$pca" not in html
    assert "Does a high s-score come back?" in html and "$ou" not in html
    assert "The trading rules, before costs" in html and "$book" not in html
    assert "After futures costs" in html and "$costs" not in html and "$ratesdate" not in html
    assert "24 settings, then two later windows" in html and "$search" not in html
    assert "Futures against the stock" in html
    for cid in ("c-track", "c-costs", "c-search"):
        assert f'id="{cid}"' in html
    assert 'id="psa-charts" type="application/json"' in html
    assert "$bar" not in html and "$universe" not in html and ("quant" + "-lab") not in html.lower()
