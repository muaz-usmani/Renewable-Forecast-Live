"""An HTML page of stored forecasts and their scores (the daily job's index.html, the replay's report).

One interactive chart per site over the delivery days (Plotly): the actual value, the issued
model's median and 10-90 % band, and every model's median. Click a legend entry to hide or show
it (double-click: only that one), drag to zoom, double-click to zoom out; hovering lists every
value at that time. Days forecast as backfill (made later, not live) are shaded and labelled.
Tables: run steps, scores per technology and model, scores per site, and what happened on each
issue day (made live or as backfill, issued model, fallback level, check problems). Values are %
of installed capacity. The charts need plotly.js from its CDN (PLOTLY_JS); the tables do not.
"""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import pandas as pd

from rfl.core import dataset as ds
from rfl.live import score as live_score

PLOTLY_JS = "https://cdn.plot.ly/plotly-2.35.2.min.js"
CHART_HEIGHT = 340
NAMES = {"crps": "CRPS", "mae": "MAE of median", "bias": "bias of median", "inside_80": "inside 10–90 %",
         "site_days_without_forecast": "site-days without forecast"}
MODEL_COLOR = {"lightgbm": "--series-1", "persistence": "--series-2", "chronos2": "--series-3", "chronos2_ft": "--series-4"}
CREDITS = ("Generation: Bundesnetzagentur | SMARD.de · Weather: Open-Meteo.com (DWD ICON-EU) · "
           "Capacity: Marktstammdatenregister, © Bundesnetzagentur, dl-de/by-2-0")

CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --page:#f9f9f9; --text-primary:#191919; --text-secondary:#666666;
  --grid:#e7e7e7; --axis:#c2c2c2; --series-1:#257de0; --series-2:#f47230; --series-3:#1baa7c; --series-4:#9a5bd5;
  --actual:#191919; --border:rgba(11,11,11,0.10);
  --good:#006c10; --critical:#dc3c3d; --warning-ink:#8a5a00; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark; --surface-1:#191919;
  --page:#0b0b0b; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#303030; --axis:#474747; --series-1:#338ced;
  --series-2:#e76624; --series-3:#2fbf8f; --series-4:#a979e0;
  --actual:#efefef; --border:rgba(255,255,255,0.10); --good:#53c556; --critical:#eb6263; --warning-ink:#fbb315; } }
body { margin:0; background:var(--page); }
.viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--text-primary); background:var(--page);
  max-width:1000px; margin:0 auto; padding:24px 20px 48px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:32px 0 8px; } h3 { font-size:15px; margin:0 0 6px; }
p, li { font-size:14px; line-height:1.5; } .muted { color:var(--text-secondary); font-size:13px; }
.card { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; padding:14px 16px; margin:12px 0; }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--grid); } th { color:var(--text-secondary); font-weight:600; }
td.num, th.num { text-align:right; }
.ok::before { content:"✓ "; color:var(--good); font-weight:700; } .fail::before { content:"✗ "; color:var(--critical); font-weight:700; }
.warn::before { content:"! "; color:var(--warning-ink); font-weight:700; }
.chart { width:100%; min-height:340px; }
"""

JS = """
(function () {
  var css = getComputedStyle(document.querySelector('.viz-root'));
  function col(c) { return c.indexOf('--') === 0 ? css.getPropertyValue(c).trim() : c; }
  function rgba(c, a) {  // a CSS colour (#rrggbb) with opacity a
    var h = col(c).replace('#', ''); if (h.length !== 6) return col(c);
    return 'rgba(' + parseInt(h.slice(0, 2), 16) + ',' + parseInt(h.slice(2, 4), 16) + ',' + parseInt(h.slice(4, 6), 16) + ',' + a + ')';
  }
  document.querySelectorAll('.chart').forEach(function (el) {
    var d = JSON.parse(el.nextElementSibling.textContent);
    if (typeof Plotly === 'undefined') { el.textContent = 'The chart needs plotly.js, which did not load.'; return; }
    var traces = d.traces.map(function (t) {
      var tr = {x: d.x, y: t.y, name: t.name, type: 'scatter', mode: 'lines', legendgroup: t.group || t.name,
                showlegend: t.legend !== false, connectgaps: false, hovertemplate: '%{y:.1f} %<extra>' + t.name + '</extra>',
                line: {color: col(t.color), width: t.width || 1.8, dash: t.dash || 'solid'}};
      if (t.fill) { tr.fill = 'tonexty'; tr.fillcolor = rgba(t.color, 0.18); tr.line.width = 0; }
      if (t.edge) { tr.line.width = 0; tr.hoverinfo = 'skip'; tr.hovertemplate = null; }
      return tr;
    });
    var grid = col('--grid'), text = col('--text-secondary');
    var shapes = d.blocks.map(function (b) {
      return {type: 'rect', xref: 'x', yref: 'paper', x0: b.x0, x1: b.x1, y0: 0, y1: 1, layer: 'below', line: {width: 0},
              fillcolor: b.mode === 'live' ? 'rgba(0,0,0,0)' : rgba('--text-secondary', 0.12)};
    });
    var notes = d.blocks.map(function (b) {
      return {xref: 'x', yref: 'paper', x: b.mid, y: 1.0, yanchor: 'bottom', showarrow: false,
              text: b.mode === 'live' ? 'live' : 'backfill (made later)', font: {size: 11, color: text}};
    });
    Plotly.newPlot(el, traces, {
      height: d.height, margin: {l: 44, r: 12, t: 26, b: 36}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: {family: 'system-ui, -apple-system, Segoe UI, sans-serif', size: 12, color: text}, hovermode: 'x unified',
      legend: {orientation: 'h', y: -0.18, font: {size: 12}}, shapes: shapes, annotations: notes,
      xaxis: {gridcolor: grid, linecolor: col('--axis'), hoverformat: '%a %d %b %H:%M'},
      yaxis: {gridcolor: grid, zerolinecolor: col('--axis'), title: {text: '% of capacity', font: {size: 11}}, rangemode: 'tozero'}
    }, {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d']});
  });
})();
"""


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _values(s: pd.Series) -> list[float | None]:
    return [None if pd.isna(v) else round(float(v), 2) for v in s]


def day_blocks(times: pd.DatetimeIndex, modes: dict[str, str]) -> list[dict[str, str]]:
    """Runs of delivery days with the same mode (live, backfill), as x ranges in Berlin time."""
    days = sorted({t.date() for t in times.tz_convert(ds.TZ)})
    blocks: list[dict[str, Any]] = []
    for d in days:
        mode = modes.get(d.isoformat(), "live")
        if blocks and blocks[-1]["mode"] == mode and blocks[-1]["last"] == d - pd.Timedelta(days=1):
            blocks[-1]["last"] = d
        else:
            blocks.append({"mode": mode, "first": d, "last": d})
    fmt = "%Y-%m-%d %H:%M"
    return [{"mode": b["mode"], "x0": pd.Timestamp(b["first"]).strftime(fmt),
             "x1": (pd.Timestamp(b["last"]) + pd.Timedelta(days=1)).strftime(fmt),
             "mid": (pd.Timestamp(b["first"]) + (pd.Timestamp(b["last"]) + pd.Timedelta(days=1) - pd.Timestamp(b["first"])) / 2).strftime(fmt)}
            for b in blocks]


def site_chart(site: str, f: pd.DataFrame, act: pd.DataFrame, modes: dict[str, str] | None = None) -> str:
    """One site's interactive chart over the delivery days; modes: delivery day -> live or backfill."""
    d = f[(f["site"] == site) & (f["step"] >= ds.LEAD_STEPS)]
    if d.empty:
        return f"<p class='muted'>{_esc(site)}: no forecasts</p>"
    times = pd.DatetimeIndex(sorted(d["time_utc"].unique()))
    cap = d.drop_duplicates("time_utc").set_index("time_utc")["capacity_mw"].reindex(times)
    a = act[act["site"] == site].drop_duplicates("time_utc").set_index("time_utc")["mw"].reindex(times)
    pct = lambda s: s.reindex(times) * 100  # noqa: E731
    live = d[d["role"] == "live"].drop_duplicates("time_utc").set_index("time_utc")
    issued = sorted(live["model"].unique())
    color = MODEL_COLOR.get(issued[0], "--series-1") if len(issued) == 1 else "--series-1"
    label = f"issued ({', '.join(issued)})"
    traces: list[dict[str, Any]] = [
        {"name": "10–90 % band", "y": _values(pct(live["q90"])), "color": color, "group": "band", "edge": True, "legend": False},
        {"name": "10–90 % band", "y": _values(pct(live["q10"])), "color": color, "group": "band", "fill": True},
        {"name": label, "y": _values(pct(live["q50"])), "color": color, "width": 2.4},
    ]
    for m, g in sorted(d.groupby("model"), key=lambda kv: kv[0]):
        if issued == [m]:  # the issued line already shows it
            continue
        traces.append({"name": f"{m} median", "y": _values(pct(g.drop_duplicates("time_utc").set_index("time_utc")["q50"])),
                       "color": MODEL_COLOR.get(m, "--text-secondary"), "dash": "dot", "width": 1.4})
    traces.append({"name": "actual", "y": _values(a / cap * 100), "color": "--actual", "width": 2})
    data = {"x": [t.strftime("%Y-%m-%d %H:%M") for t in times.tz_convert(ds.TZ)], "traces": traces, "height": CHART_HEIGHT,
            "blocks": day_blocks(times, modes or {})}
    return (f"<div class='card'><h3>{_esc(site)}</h3><div class='chart'></div>"
            f"<script type='application/json'>{json.dumps(data)}</script></div>")


def _table(df: pd.DataFrame, pct_cols: tuple[str, ...] = ()) -> str:
    head = "".join(f"<th class='{'num' if c in pct_cols else ''}'>{_esc(c)}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in pct_cols:
                cells.append(f"<td class='num'>{'–' if pd.isna(v) else f'{v * 100:.2f}'}</td>")
            else:
                cells.append(f"<td>{'–' if v is None or (isinstance(v, float) and np.isnan(v)) else _esc(v)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def render(forecasts: pd.DataFrame, records: list[dict[str, Any]], scores: pd.DataFrame, act: pd.DataFrame,
           title: str, intro: str, steps: list[tuple[str, bool, str]]) -> str:
    """The whole page. steps: (name, passed, detail) for the run log."""
    step_rows = "".join(f"<li class='{'ok' if ok else 'fail'}'><b>{_esc(n)}</b>: {_esc(d)}</li>" for n, ok, d in steps)
    summ = live_score.summary(scores) if not scores.empty else pd.DataFrame()
    if not summ.empty and "mode" in summ.columns:  # live first, then backfill
        order = summ["mode"].map({"live": 0}).fillna(1)
        summ = summ.assign(_o=order).sort_values(["_o", "technology", "crps"]).drop(columns="_o")
    pct = ("crps", "mae", "bias")
    if not summ.empty:
        summ = summ.assign(inside_80=(summ["inside_80"] * 100).round(0).astype("Int64").astype(str) + " %")
    per_site = (scores[scores["status"] == "scored"].groupby(["site", "model"])[["crps", "mae", "bias"]].mean().reset_index()
                if not scores.empty else pd.DataFrame())
    day_rows = []
    for rec in records:
        errs = [c for c in rec["checks"] if c["severity"] == "error"]
        warns = [c for c in rec["checks"] if c["severity"] == "warning"]
        issued = sorted({f"{s['live_model']} (level {s['fallback_level']})" if s["live_model"] else "none" for s in rec["sites"]})
        fell_back = any(s["fallback_level"] for s in rec["sites"])
        status = "fail" if errs or any(s["live_model"] is None for s in rec["sites"]) else ("warn" if warns or fell_back else "ok")
        detail = "; ".join(f"{c['source']} {c['check']} {c['key']}" for c in errs + warns) or "–"
        made = "backfill (made later)" if rec.get("mode") == "backfill" else ("replay" if rec.get("mode") == "replay" else "live")
        day_rows.append(f"<tr><td class='{status}'>{_esc(rec['issue_day'])}</td><td>{_esc(made)}</td><td>{_esc(rec['delivery_day'])}</td>"
                        f"<td>{_esc(', '.join(issued))}</td>"
                        f"<td>{_esc(rec['inputs'].get('latest_generation_used_utc', ''))}</td><td>{_esc(detail)}</td></tr>")
    days_table = ("<table><thead><tr><th>issued (09:00)</th><th>made</th><th>for</th><th>issued model</th><th>newest generation used (UTC)</th>"
                  f"<th>check problems</th></tr></thead><tbody>{''.join(day_rows)}</tbody></table>")
    none = "<p class='muted'>nothing scored yet</p>"
    pct_named = tuple(NAMES.get(c, c) for c in pct)
    summary_table = _table(summ.rename(columns=NAMES), pct_named) if not summ.empty else none
    site_table = _table(per_site.rename(columns=NAMES), pct_named) if not per_site.empty else none
    sites = sorted(forecasts["site"].unique()) if not forecasts.empty else []
    modes = {r["delivery_day"]: r.get("mode", "live") for r in records}
    charts = "".join(site_chart(s, forecasts, act, modes) for s in sites)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title><style>{CSS}</style></head><body><div class="viz-root">
<h1>{_esc(title)}</h1><p class="muted">{_esc(intro)}</p>
<div class="card"><h3>Run</h3><ul style="margin:0;padding-left:18px;list-style:none">{step_rows}</ul></div>
<h2>Scores by technology</h2><p class="muted">Mean over scored days, in % of installed capacity (lower is better). CRPS of a point
forecast equals its mean absolute error. “inside 10–90 %” should be near 80 % for a calibrated model.</p>
<div class="card">{summary_table}</div>
<h2>Issue days</h2><div class="card">{days_table}</div>
<h2>Forecasts against what happened</h2><p class="muted">% of installed capacity, delivery days only (Berlin time on the axis).
Click a legend entry to hide or show it (double-click: only that one); drag to zoom, double-click the chart to zoom out.
Shaded days were forecast as backfill, made later with the inputs as known at each cut-off: not live forecasts.</p>{charts}
<h2>Scores by site</h2><div class="card">{site_table}</div>
<p class="muted">{_esc(CREDITS)}</p></div><script src="{PLOTLY_JS}" charset="utf-8"></script><script>{JS}</script></body></html>"""
