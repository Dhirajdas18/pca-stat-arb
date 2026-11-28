(() => {
  const D = JSON.parse(document.getElementById("psa-charts").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: 64 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid") }, x), yaxis: Object.assign({ gridcolor: css("--grid") }, y),
    legend: { orientation: "h", y: -0.38, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  function draw() {
    const t = D.track, pct = (v) => 100 * v;
    const lab = ["Futures minus stock, a year: real", "Futures minus stock, a year: modelled",
                 "Daily gap, standard deviation", "Stock’s own daily move, standard deviation"];
    Plotly.react("c-track", [{ type: "bar", orientation: "h", y: lab, x: [t.diff, t.model, t.gapsd, t.stocksd].map(pct),
      marker: { color: [css("--accent"), css("--muted"), css("--accent"), css("--muted")] },
      hovertemplate: "%{y}: %{x:.2f}%<extra></extra>" }],
      base({ title: "Percent", zeroline: true, zerolinecolor: css("--text-2") },
           { automargin: true, autorange: "reversed" }, { showlegend: false }), cfg);

    const names = D.costs.map((r) => r.name.replace(", ", "<br>"));
    const bars = [["Before costs", "gross_sharpe", "--muted"], ["After costs", "sharpe", "--accent"],
                  ["After costs, no slippage", "noslip", "--accent-2"]];
    Plotly.react("c-costs", bars.map(([n, k, c]) => ({ type: "bar", name: n, x: names, y: D.costs.map((r) => r[k]),
      marker: { color: css(c) }, hovertemplate: "%{x}<br>" + n + ": Sharpe %{y:.2f}<extra></extra>" })),
      base({ automargin: true }, { title: "Sharpe a year", zeroline: true, zerolinecolor: css("--text-2") },
           { barmode: "group" }), cfg);

    const S = D.search, ins = Object.keys(S.sharpe), win = [S.winner];
    const cols = ["--accent", "--accent-2"];
    const all = Object.values(S.checks).flatMap((c) => ins.map((n) => c[n].sharpe));
    const lo = Math.min(0, ...all), hi = Math.max(...all);
    const tr = Object.entries(S.checks).map(([l, c], i) => ({ x: ins.map((n) => S.sharpe[n]), y: ins.map((n) => c[n].sharpe),
      text: ins, mode: "markers", name: l, marker: { color: css(cols[i]), size: 8 },
      hovertemplate: "%{text}<br>2014-2019: %{x:.2f}<br>" + l + ": %{y:.2f}<extra></extra>" }));
    Object.entries(S.checks).forEach(([l, c], i) => tr.push({ x: [S.sharpe[S.winner]], y: [c[S.winner].sharpe], text: win,
      mode: "markers", name: "winner", showlegend: i === 0, legendgroup: "w",
      marker: { color: "rgba(0,0,0,0)", size: 16, line: { color: css("--text"), width: 2 } },
      hovertemplate: "winner: %{text}<br>" + l + ": %{y:.2f}<extra></extra>" }));
    tr.push({ x: [S.bar, S.bar], y: [lo, hi], mode: "lines", name: `luck bar ${S.bar.toFixed(2)}`,
      line: { color: css("--muted"), dash: "dash", width: 1 }, hoverinfo: "skip" });
    Plotly.react("c-search", tr, base({ title: "Sharpe a year, 2014-2019", zeroline: true, zerolinecolor: css("--text-2") },
      { title: "Sharpe a year, later window", zeroline: true, zerolinecolor: css("--text-2") }), cfg);
  }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
