"""A self-contained HTML page of stored forecasts and their scores (the replay's report).

One chart per site over the issue days: the actual value, the issued (live) model's median and
10-90 % band, and the other models' medians; a crosshair with the values on hover. Tables: run
steps, scores per technology and model, scores per site, and what happened on each issue day
(issued model, fallback level, check problems). Values are % of installed capacity. No external
files or scripts: the page opens offline.
"""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import pandas as pd

from rfl.core import dataset as ds
from rfl.live import score as live_score

W, H = 960, 240
PAD = {"l": 44, "r": 12, "t": 12, "b": 26}
NAMES = {"crps": "CRPS", "mae": "MAE of median", "bias": "bias of median", "inside_80": "inside 10–90 %",
         "site_days_without_forecast": "site-days without forecast"}
MODEL_COLOR = {"lightgbm": "var(--series-1)", "persistence": "var(--series-2)", "chronos2": "var(--series-3)",
               "chronos2_ft": "var(--series-4)"}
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
.legend { display:flex; gap:18px; flex-wrap:wrap; font-size:13px; color:var(--text-secondary); margin:4px 0 6px; }
.key { display:inline-block; width:18px; height:0; border-top:2px solid; vertical-align:middle; margin-right:6px; }
.key.band { height:10px; border:0; opacity:.25; }
.chart { position:relative; } .chart svg { width:100%; height:auto; display:block; }
.tip { position:absolute; pointer-events:none; background:var(--surface-1); border:1px solid var(--border); border-radius:6px;
  padding:6px 8px; font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,.12); display:none; white-space:nowrap; font-variant-numeric:tabular-nums; }
svg text { fill:var(--text-secondary); font-size:11px; font-family:inherit; }
"""

JS = """
document.querySelectorAll('.chart').forEach(function (el) {
  var d = JSON.parse(el.querySelector('script').textContent), svg = el.querySelector('svg'), tip = el.querySelector('.tip');
  var line = svg.querySelector('.cross'), n = d.t.length;
  function show(ev) {
    var r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width * d.w;
    var i = Math.round((x - d.l) / (d.w - d.l - d.r) * (n - 1)); if (i < 0 || i >= n) { hide(); return; }
    var px = d.l + i / (n - 1) * (d.w - d.l - d.r);
    line.setAttribute('x1', px); line.setAttribute('x2', px); line.style.display = '';
    var rows = d.s.map(function (s) { var v = s.v[i]; return '<div><span style="color:' + s.c + '">\\u25CF</span> ' + s.n + ': ' +
      (v === null ? '\\u2013' : v.toFixed(1) + ' %') + '</div>'; }).join('');
    if (d.lo && d.lo[i] !== null) rows += '<div class="muted">10\\u201390 %: ' + d.lo[i].toFixed(1) + '\\u2013' + d.hi[i].toFixed(1) + ' %</div>';
    tip.innerHTML = '<div><b>' + d.t[i] + '</b></div>' + rows; tip.style.display = 'block';
    var left = (px / d.w) * r.width; tip.style.left = Math.min(left + 12, r.width - tip.offsetWidth) + 'px'; tip.style.top = '8px';
  }
  function hide() { tip.style.display = 'none'; line.style.display = 'none'; }
  svg.addEventListener('mousemove', show); svg.addEventListener('mouseleave', hide);
});
"""


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _path(xs: np.ndarray, ys: np.ndarray) -> str:
    """An SVG path through the points; NaN breaks the line."""
    parts, pen = [], False
    for x, y in zip(xs, ys, strict=True):
        if np.isnan(y):
            pen = False
            continue
        parts.append(f"{'L' if pen else 'M'}{x:.1f},{y:.1f}")
        pen = True
    return "".join(parts)


def _band(xs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> str:
    """Closed areas between lo and hi, one per run without NaN."""
    ok = ~(np.isnan(lo) | np.isnan(hi))
    out, i = [], 0
    while i < len(xs):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(xs) and ok[j]:
            j += 1
        top = "".join(f"{'M' if k == i else 'L'}{xs[k]:.1f},{hi[k]:.1f}" for k in range(i, j))
        bottom = "".join(f"L{xs[k]:.1f},{lo[k]:.1f}" for k in range(j - 1, i - 1, -1))
        out.append(top + bottom + "Z")
        i = j
    return "".join(out)


def site_chart(site: str, f: pd.DataFrame, act: pd.DataFrame) -> str:
    """One site's chart over the delivery days: actual, live median + band, other medians."""
    d = f[(f["site"] == site) & (f["step"] >= ds.LEAD_STEPS)]
    if d.empty:
        return f"<p class='muted'>{_esc(site)}: no forecasts</p>"
    times = pd.DatetimeIndex(sorted(d["time_utc"].unique()))
    pct = lambda s: s.reindex(times).to_numpy(dtype=float) * 100  # noqa: E731
    a = act[act["site"] == site].set_index("time_utc")["mw"]
    cap = d.drop_duplicates("time_utc").set_index("time_utc")["capacity_mw"]
    actual = pct(a.reindex(times) / cap.reindex(times))
    live = d[d["role"] == "live"].drop_duplicates("time_utc").set_index("time_utc")
    lo, med, hi = pct(live["q10"]), pct(live["q50"]), pct(live["q90"])
    live_model = live["model"].mode().iloc[0] if not live.empty else None
    others = {m: pct(g.drop_duplicates("time_utc").set_index("time_utc")["q50"]) for m, g in d[d["role"] != "live"].groupby("model")}
    series = [("actual", "var(--actual)", actual)]
    if live_model:
        series.append((f"{live_model} (issued)", MODEL_COLOR.get(live_model, "var(--series-1)"), med))
    series += [(m, MODEL_COLOR.get(m, "var(--text-secondary)"), v) for m, v in others.items() if m != live_model]
    top = max(10.0, float(np.nanmax([np.nanmax(v) if np.isfinite(v).any() else 0 for _, _, v in series] + [np.nanmax(hi) if np.isfinite(hi).any() else 0])))
    top = float(np.ceil(top / 10) * 10)
    n = len(times)
    xs = PAD["l"] + np.arange(n) / max(n - 1, 1) * (W - PAD["l"] - PAD["r"])
    y = lambda v: PAD["t"] + (1 - v / top) * (H - PAD["t"] - PAD["b"])  # noqa: E731
    grid = []
    for g in np.linspace(0, top, 5):
        yy = y(g)
        grid.append(f"<line x1='{PAD['l']}' x2='{W - PAD['r']}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='var(--{'axis' if g == 0 else 'grid'})' stroke-width='1'/>"
                    f"<text x='{PAD['l'] - 6}' y='{yy + 4:.1f}' text-anchor='end'>{g:.0f}</text>")
    local = times.tz_convert(ds.TZ)
    for i in np.flatnonzero((local.hour == 0) & (local.minute == 0)):
        grid.append(f"<line x1='{xs[i]:.1f}' x2='{xs[i]:.1f}' y1='{PAD['t']}' y2='{H - PAD['b']}' stroke='var(--grid)' stroke-width='1'/>"
                    f"<text x='{xs[i] + 3:.1f}' y='{H - 8}'>{local[i]:%d %b}</text>")
    marks = []
    if live_model:
        marks.append(f"<path d='{_band(xs, y(lo), y(hi))}' fill='{MODEL_COLOR.get(live_model, 'var(--series-1)')}' fill-opacity='0.18' stroke='none'/>")
    for name, color, v in reversed(series):
        width = 2 if name != "actual" else 1.6
        dash = " stroke-dasharray='5 3'" if name not in ("actual",) and "(issued)" not in name else ""
        marks.append(f"<path d='{_path(xs, y(v))}' fill='none' stroke='{color}' stroke-width='{width}' stroke-linejoin='round'{dash}/>")
    data = {"w": W, "l": PAD["l"], "r": PAD["r"], "t": [f"{t:%a %d %b %H:%M}" for t in local],
            "s": [{"n": n_, "c": c, "v": [None if np.isnan(x) else round(float(x), 2) for x in v]} for n_, c, v in series],
            "lo": [None if np.isnan(x) else round(float(x), 2) for x in lo] if live_model else None,
            "hi": [None if np.isnan(x) else round(float(x), 2) for x in hi] if live_model else None}
    legend = "".join(f"<span><span class='key' style='border-color:{c}'></span>{_esc(n_)}</span>" for n_, c, _ in series)
    if live_model:
        legend += f"<span><span class='key band' style='background:{MODEL_COLOR.get(live_model, 'var(--series-1)')}'></span>10–90 % band</span>"
    svg = (f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{_esc(site)}: forecast and actual, % of capacity'>"
           + "".join(grid) + "".join(marks)
           + f"<line class='cross' y1='{PAD['t']}' y2='{H - PAD['b']}' stroke='var(--text-secondary)' stroke-width='1' style='display:none'/></svg>")
    return (f"<div class='card'><h3>{_esc(site)}</h3><div class='legend'>{legend}</div>"
            f"<div class='chart'>{svg}<div class='tip'></div><script type='application/json'>{json.dumps(data)}</script></div></div>")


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
    charts = "".join(site_chart(s, forecasts, act) for s in sites)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title><style>{CSS}</style></head><body><div class="viz-root">
<h1>{_esc(title)}</h1><p class="muted">{_esc(intro)}</p>
<div class="card"><h3>Run</h3><ul style="margin:0;padding-left:18px;list-style:none">{step_rows}</ul></div>
<h2>Scores by technology</h2><p class="muted">Mean over scored days, in % of installed capacity (lower is better). CRPS of a point
forecast equals its mean absolute error. “inside 10–90 %” should be near 80 % for a calibrated model.</p>
<div class="card">{summary_table}</div>
<h2>Issue days</h2><div class="card">{days_table}</div>
<h2>Forecasts against what happened</h2><p class="muted">% of installed capacity, delivery days only (Berlin time on the axis).
Hover for values.</p>{charts}
<h2>Scores by site</h2><div class="card">{site_table}</div>
<p class="muted">{_esc(CREDITS)}</p></div><script>{JS}</script></body></html>"""
