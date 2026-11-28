"""The stat-arb lab: one static page built from the committed derived data (docs/data)."""

import datetime
import json
import re
from pathlib import Path
from string import Template

from psa import plots

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
ICON = (
    "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E"
    "%3Cpath d=%22M1 8h3l1-4 2 8 2-6 1 2h5%22 fill=%22none%22"
    " stroke=%22%232a78d6%22 stroke-width=%221.8%22 stroke-linejoin=%22round%22/%3E"
    "%3C/svg%3E"
)
HERE = Path(__file__).parent
LAB = (HERE / "lab.html").read_text(encoding="utf-8")
CHARTS = (HERE / "charts.js").read_text(encoding="utf-8")
PAGE = Template((HERE / "page.html").read_text(encoding="utf-8"))
REPO = "https://github.com/Dhirajdas18/pca-stat-arb"


def lab_section(d: dict) -> str:
    u = d["universe"]
    from psa.universe import RF

    lab = LAB.replace("$universe", json.dumps({"count": u["count"]}, separators=(",", ":")))
    fill = {"$days": f"{u['days']:,}", "$corr": f"{u['corr']:.4f}",
            "$diff": f"{100 * u['diff_mean_year']:+.2f}%", "$model": f"{-100 * RF:+.2f}%",
            "$gapsd": f"{100 * u['diff_sd']:.3f}%", "$stocksd": f"{100 * u['stock_sd']:.2f}%"}
    p = d["pca"]
    fill["$pca"] = json.dumps({"oos": p["oos"]}, separators=(",", ":"))
    lake = d["ou"]["lake"]
    fill["$ou"] = json.dumps({k: {"bucket_fwd5": v["bucket_fwd5"]} for k, v in lake.items()},
                             separators=(",", ":"))
    def thin(r: dict) -> dict:  # every 5th day is plenty for a 6-year line
        cum = dict(list(r["cum"].items())[::5])
        out = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
        return out | {"cum": cum}

    fill["$book"] = json.dumps({k: {r: thin(v[r]) for r in ("al", "reversal")}
                               for k, v in d["book"]["books"].items()}, separators=(",", ":"))
    c = d["costs"]
    fill["$costs"] = json.dumps({"rows": c["rows"], "grids": c["grids"]}, separators=(",", ":"))
    fill["$ratesdate"] = c["rates_date"]
    sr = d["search"]
    fill["$search"] = json.dumps({"sharpe": sr["sharpe"], "winner": sr["gate"]["winner"],
                                  "checks": sr.get("checks", {})}, separators=(",", ":"))
    fill["$bar"] = f"{sr['gate']['bar']:.2f}"
    fill["$gate"] = "it did" if sr["gate"]["pass"] else "it did not"
    for k, v in fill.items():
        lab = lab.replace(k, v)
    return lab + charts_js(d)


def charts_js(d: dict) -> str:
    """The results charts (charts.js), drawn in the browser from the saved numbers."""
    u, c, sr = d["universe"], d["costs"], d["search"]
    from psa.universe import RF

    data = {"track": {"diff": u["diff_mean_year"], "model": -RF,
                      "gapsd": u["diff_sd"], "stocksd": u["stock_sd"]},
            "costs": [{"name": r["name"], "gross_sharpe": r["gross_sharpe"], "sharpe": r["sharpe"],
                       "noslip": c["grids"][r["name"]]["slippage 0.00%"][1]} for r in c["rows"]],
            "search": {"sharpe": sr["sharpe"], "winner": sr["gate"]["winner"],
                       "bar": sr["gate"]["bar"],
                       "checks": sr.get("checks", {})}}
    return ('<script id="psa-charts" type="application/json">' + json.dumps(data) + "</script>\n"
            "<script>\n" + CHARTS + "</script>")


def method_section(_: dict) -> str:
    return """<ul class="plain">
<li>F&amp;O list: the stocks with a near-month future on that day, nothing filled forward.</li>
<li>A futures position is modelled as the stock’s split-adjusted return minus the cash rate
(6.5% a year), the shortcut used for pairs; the table above shows how far real near-month
futures sit from it.</li>
<li>Days when the contract rolled to the next month, or the stock had a split or bonus, are left
out of that comparison.</li>
<li>What to use: the rolling PCA shows how much of a book is the market (its first shared move
matches the equal-weight basket at 0.997), and the s-score does point the right way, but after
Zerodha’s futures charges, slippage and monthly rolls no setting cleared the luck bar. Treat it as a
view of exposure, not a strategy, at retail costs.</li>
</ul>"""


SECTIONS = [
    ("Stat-arb lab", "What the strategy can trade and how the numbers are built. Research only, "
     "not investment advice.", lab_section),
    ("Method and caveats", "What each number means.", method_section),
]


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_html(d: dict) -> str:
    parts, nav = [], []
    for title, blurb, make in SECTIONS:
        sid = _slug(title)
        nav.append(f'<li><a href="#{sid}">{title}</a></li>')
        parts.append(f'<section id="{sid}">\n<h2>{title}</h2>\n<p>{blurb}</p>\n{make(d)}\n'
                     "</section>")
    dk, s = plots.DARK, plots.SERIES
    return PAGE.substitute(
        updated=datetime.date.today().strftime("%d %b %Y").lstrip("0"),
        icon=ICON, font=FONT, repo=REPO,
        surface=plots.SURFACE, text=plots.TEXT, text2=plots.TEXT_2, grid=plots.GRID,
        accent=s[0], accent2=s[1], green=s[2], violet=s[6], muted=plots.MUTED,
        d_surface=dk[plots.SURFACE], d_text=dk[plots.TEXT], d_text2=dk[plots.TEXT_2],
        d_grid=dk[plots.GRID], d_accent=dk[s[0]], d_accent2=dk[s[1]], d_green=dk[s[2]],
        d_violet=dk[s[6]], d_muted="#6b6a64",
        nav="\n".join(nav), sections="\n".join(parts),
    )
