"""The live page (the daily job's index.html; also the replay's report).

Laid out for a first-time visitor, most important first:

1. What the system is, in one sentence, with links to the code, the model and the plan.
2. Headline tiles: per technology, the issued model's CRPS against LightGBM over the last 30
   scored days (live days; backfill days only until a live day is scored, and then labelled),
   and how many days have been issued live.
3. One interactive chart (Plotly) for the area and technology chosen in the filter row: the
   actual generation, the issued forecast and its 10-90 % band; the other models start hidden,
   one click on the legend away. Days forecast as backfill (made later, not live) are shaded.
   Drag to zoom, double-click to zoom out; hovering lists every value at that time.
4. The chart's table view: per delivery day, how the issued model and the others scored.
5. How it works, in three steps.
6. Folded away: scores by technology and by area, every issue day, the run log, the data files.

Each model keeps one colour everywhere (validated palette, fixed order). Values are % of
installed capacity. The chart needs plotly.js from its CDN (PLOTLY_JS); everything else does not.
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
REPO = "https://github.com/muaz-usmani/Renewable-Forecast-Live"
MODEL_REPO = "https://huggingface.co/immuaz/rfl-chronos2-lora"
CHART_HEIGHT = 420
TILE_DAYS = 30
DEFAULT_SITE = "TenneT_wind_onshore"
NAMES = {"crps": "CRPS", "mae": "MAE of median", "bias": "bias of median", "inside_80": "inside 10–90 %",
         "site_days_without_forecast": "site-days without forecast"}
# One colour per model, everywhere: the validated categorical slots in fixed order.
MODEL_COLOR = {"lightgbm": "--series-1", "chronos2_ft": "--series-2", "chronos2": "--series-3", "persistence": "--series-4"}
MODEL_LABEL = {"lightgbm": "LightGBM", "chronos2_ft": "Chronos-2 fine-tuned", "chronos2": "Chronos-2 zero-shot",
               "persistence": "Persistence"}
TECH_LABEL = {"solar": "Solar", "wind_onshore": "Onshore wind"}
CREDITS = ("Generation: Bundesnetzagentur | SMARD.de · Weather: Open-Meteo.com (DWD ICON-EU) · "
           "Capacity: Marktstammdatenregister, © Bundesnetzagentur, dl-de/by-2-0")

_DARK = """--surface-1:#191919; --page:#0b0b0b; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#303030;
  --axis:#474747; --series-1:#338ced; --series-2:#e76624; --series-3:#00a888; --series-4:#d28e05; --actual:#efefef;
  --border:rgba(255,255,255,0.10); --good:#53c556; --critical:#eb6263; --warning-ink:#fbb315; --wash:rgba(255,255,255,0.06);"""
CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --page:#f9f9f9; --text-primary:#191919; --text-secondary:#666666;
  --grid:#e7e7e7; --axis:#c2c2c2; --series-1:#257de0; --series-2:#f47230; --series-3:#00b894; --series-4:#f2a600;
  --actual:#191919; --border:rgba(11,11,11,0.10); --good:#006c10; --critical:#dc3c3d; --warning-ink:#8a5a00;
  --wash:rgba(11,11,11,0.05); }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark; """ + _DARK + """ } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; """ + _DARK + """ }
body { margin:0; background:var(--page); }
.viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--text-primary); background:var(--page);
  max-width:1040px; margin:0 auto; padding:28px 20px 48px; }
h1 { font-size:26px; margin:0 0 6px; } h2 { font-size:17px; margin:36px 0 10px; } h3 { font-size:14px; margin:0 0 6px; }
p, li { font-size:14px; line-height:1.55; } .muted { color:var(--text-secondary); font-size:13px; }
a { color:inherit; text-underline-offset:2px; }
.lead { font-size:16px; line-height:1.5; margin:0 0 10px; max-width:780px; }
.links { display:flex; gap:16px; flex-wrap:wrap; font-size:13px; }
.card { background:var(--surface-1); border:1px solid var(--border); border-radius:10px; padding:16px 18px; margin:12px 0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin:20px 0 4px; }
.tile { background:var(--surface-1); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
.tile .label { font-size:13px; color:var(--text-secondary); margin-bottom:6px; }
.tile .value { font-size:30px; font-weight:600; line-height:1.1; }
.tile .value small { font-size:14px; font-weight:400; color:var(--text-secondary); }
.tile .note { font-size:12.5px; color:var(--text-secondary); margin-top:6px; line-height:1.4; }
.swatch { display:inline-block; width:14px; height:0; border-top:2px solid; vertical-align:middle; margin-right:6px; }
.filters { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin:8px 0 0; font-size:14px; }
.filters label { color:var(--text-secondary); font-size:13px; }
select { font:inherit; color:var(--text-primary); background:var(--surface-1); border:1px solid var(--border);
  border-radius:8px; padding:6px 10px; }
.chart { width:100%; min-height:420px; }
.steps { display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px; }
.steps .card { margin:0; } .steps b { display:block; margin-bottom:4px; }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--grid); } th { color:var(--text-secondary); font-weight:600; }
td.num, th.num { text-align:right; }
details { background:var(--surface-1); border:1px solid var(--border); border-radius:10px; margin:10px 0; }
summary { cursor:pointer; padding:12px 16px; font-weight:600; font-size:14px; }
details > div { padding:0 16px 14px; overflow-x:auto; }
.ok::before { content:"✓ "; color:var(--good); font-weight:700; } .fail::before { content:"✗ "; color:var(--critical); font-weight:700; }
.warn::before { content:"! "; color:var(--warning-ink); font-weight:700; }
.tag { display:inline-block; font-size:11.5px; padding:1px 7px; border-radius:999px; background:var(--wash); color:var(--text-secondary); }
"""

JS = """
(function () {
  var root = document.querySelector('.viz-root'), css = getComputedStyle(root);
  var D = JSON.parse(document.getElementById('chart-data').textContent);
  function col(c) { return c.indexOf('--') === 0 ? css.getPropertyValue(c).trim() : c; }
  function rgba(c, a) {
    var h = col(c).replace('#', ''); if (h.length !== 6) return col(c);
    return 'rgba(' + parseInt(h.slice(0, 2), 16) + ',' + parseInt(h.slice(2, 4), 16) + ',' + parseInt(h.slice(4, 6), 16) + ',' + a + ')';
  }
  document.querySelectorAll('.swatch[data-color]').forEach(function (s) { s.style.borderColor = col(s.dataset.color); });
  var area = document.getElementById('area'), tech = document.getElementById('tech'), el = document.getElementById('chart');
  function cell(tr, text, cls) { var td = document.createElement('td'); td.textContent = text; if (cls) td.className = cls; tr.appendChild(td); }
  function table(site) {
    var s = D.sites[site], head = document.getElementById('days-head'), body = document.getElementById('days-body');
    head.textContent = ''; body.textContent = '';
    var tr = document.createElement('tr');
    ['delivery day', 'made', 'issued by'].concat(s.models.map(function (m) { return D.labels[m] + ' CRPS %'; })).forEach(function (h, i) {
      var th = document.createElement('th'); th.textContent = h; if (i > 2) th.className = 'num'; tr.appendChild(th); });
    head.appendChild(tr);
    s.days.slice().reverse().forEach(function (d) {
      var r = document.createElement('tr');
      cell(r, d.day); cell(r, d.made); cell(r, d.issued ? D.labels[d.issued] || d.issued : '–');
      s.models.forEach(function (m) { var v = d.crps[m]; cell(r, v === undefined || v === null ? 'waiting' : v.toFixed(2), 'num'); });
      body.appendChild(r);
    });
  }
  function draw() {
    var site = area.value + '_' + tech.value, s = D.sites[site];
    if (!s) { el.textContent = 'No forecasts for this area and technology yet.'; return; }
    table(site);
    if (typeof Plotly === 'undefined') { el.textContent = 'The chart needs plotly.js, which did not load.'; return; }
    var traces = s.traces.map(function (t) {
      var tr = {x: s.x, y: t.y, name: t.name, type: 'scatter', mode: 'lines', legendgroup: t.group || t.name,
                showlegend: t.legend !== false, visible: t.visible, connectgaps: false,
                hovertemplate: '%{y:.1f} %<extra>' + t.name + '</extra>',
                line: {color: col(t.color), width: t.width || 2, dash: t.dash || 'solid', shape: 'linear'}};
      if (t.fill) { tr.fill = 'tonexty'; tr.fillcolor = rgba(t.color, 0.14); tr.line.width = 0; }
      if (t.edge) { tr.line.width = 0; tr.hoverinfo = 'skip'; tr.hovertemplate = null; }
      return tr;
    });
    var text = col('--text-secondary');
    var shapes = s.blocks.filter(function (b) { return b.mode !== 'live'; }).map(function (b) {
      return {type: 'rect', xref: 'x', yref: 'paper', x0: b.x0, x1: b.x1, y0: 0, y1: 1, layer: 'below', line: {width: 0},
              fillcolor: col('--wash')}; });
    var notes = s.blocks.map(function (b) {
      return {xref: 'x', yref: 'paper', x: b.mid, y: 1.0, yanchor: 'bottom', showarrow: false,
              text: b.mode === 'live' ? 'live' : 'backfill (made later)', font: {size: 11, color: text}}; });
    Plotly.react(el, traces, {
      height: D.height, margin: {l: 52, r: 16, t: 28, b: 40}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: {family: 'system-ui, -apple-system, Segoe UI, sans-serif', size: 12, color: text}, hovermode: 'x unified',
      legend: {orientation: 'h', y: -0.14, font: {size: 12}}, shapes: shapes, annotations: notes,
      xaxis: {gridcolor: col('--grid'), linecolor: col('--axis'), hoverformat: '%a %d %b %H:%M'},
      yaxis: {gridcolor: col('--grid'), zerolinecolor: col('--axis'), title: {text: '% of installed capacity', font: {size: 12}},
              rangemode: 'tozero', fixedrange: false}
    }, {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d']});
  }
  area.addEventListener('change', draw); tech.addEventListener('change', draw); draw();
})();
"""


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _values(s: pd.Series) -> list[float | None]:
    return [None if pd.isna(v) else round(float(v), 2) for v in s]


def berlin(ts: Any) -> str:
    """A time as German local time, e.g. '2026-12-18 08:15'; '' if missing."""
    if ts is None or ts == "" or (isinstance(ts, float) and np.isnan(ts)):
        return ""
    t = pd.Timestamp(ts)
    return (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(ds.TZ).strftime("%Y-%m-%d %H:%M")


def _label(model: str | None) -> str:
    return MODEL_LABEL.get(model or "", model or "–")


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


def site_data(site: str, f: pd.DataFrame, act: pd.DataFrame, records: list[dict[str, Any]], scores: pd.DataFrame,
              modes: dict[str, str]) -> dict[str, Any] | None:
    """One site's chart traces and its table view (per delivery day: made how, issued by, CRPS per model)."""
    d = f[(f["site"] == site) & (f["step"] >= ds.LEAD_STEPS)]
    if d.empty:
        return None
    times = pd.DatetimeIndex(sorted(d["time_utc"].unique()))
    cap = d.drop_duplicates("time_utc").set_index("time_utc")["capacity_mw"].reindex(times)
    a = act[act["site"] == site].drop_duplicates("time_utc").set_index("time_utc")["mw"].reindex(times)
    pct = lambda s: s.reindex(times) * 100  # noqa: E731
    live = d[d["role"] == "live"].drop_duplicates("time_utc").set_index("time_utc")
    issued = sorted(live["model"].unique())
    color = MODEL_COLOR.get(issued[0], "--series-1") if len(issued) == 1 else "--text-secondary"
    label = "Issued: " + " / ".join(_label(m) for m in issued)
    traces: list[dict[str, Any]] = [
        {"name": "10–90 % band", "y": _values(pct(live["q90"])), "color": color, "group": "band", "edge": True, "legend": False,
         "visible": True},
        {"name": "10–90 % band", "y": _values(pct(live["q10"])), "color": color, "group": "band", "fill": True, "visible": True},
        {"name": label, "y": _values(pct(live["q50"])), "color": color, "width": 2.5, "visible": True},
    ]
    models = sorted(d["model"].unique(), key=lambda m: list(MODEL_COLOR).index(m) if m in MODEL_COLOR else 99)
    for m in models:
        if issued == [m]:  # the issued line already shows it
            continue
        g = d[d["model"] == m].drop_duplicates("time_utc").set_index("time_utc")
        traces.append({"name": _label(m), "y": _values(pct(g["q50"])), "color": MODEL_COLOR.get(m, "--text-secondary"),
                       "dash": "dot", "width": 1.6, "visible": "legendonly"})
    traces.append({"name": "Actual", "y": _values(a / cap * 100), "color": "--actual", "width": 2, "visible": True})

    days = []
    sc = scores[(scores["site"] == site)] if not scores.empty else scores
    for rec in records:
        site_rec = next((x for x in rec["sites"] if x["site"] == site), None)
        if site_rec is None:
            continue
        mode = rec.get("mode", "live")
        rows = sc[(sc["issue_day"] == rec["issue_day"]) & (sc["status"] == "scored")] if not sc.empty else sc
        if "mode" in getattr(rows, "columns", []):
            rows = rows[rows["mode"] == (mode if mode in ("live", "backfill") else rows["mode"])]
        crps = {str(r["model"]): round(float(r["crps"]) * 100, 2) for _, r in rows.iterrows()} if not rows.empty else {}
        days.append({"day": rec["delivery_day"], "made": "backfill (made later)" if mode == "backfill" else mode,
                     "issued": site_rec["live_model"], "crps": crps})
    return {"x": [t.strftime("%Y-%m-%d %H:%M") for t in times.tz_convert(ds.TZ)], "traces": traces,
            "blocks": day_blocks(times, modes), "models": models, "days": days}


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


def headline(records: list[dict[str, Any]], scores: pd.DataFrame) -> list[str]:
    """Stat tiles: per technology the issued model against LightGBM; then the days issued live."""
    tiles = []
    latest = records[-1] if records else None
    for tech in ("solar", "wind_onshore"):
        issued = None
        if latest:
            names = [s["live_model"] for s in latest["sites"] if s["site"].endswith(tech) and s["live_model"]]
            issued = max(set(names), key=names.count) if names else None
        s = scores[(scores["status"] == "scored") & scores["site"].str.endswith(tech)] if not scores.empty else scores
        kind = "live"
        if "mode" in getattr(s, "columns", []):
            live_rows = s[s["mode"] == "live"]
            kind, s = ("live", live_rows) if not live_rows.empty else ("backfill", s[s["mode"] == "backfill"])
        days = sorted(s["issue_day"].unique())[-TILE_DAYS:] if not s.empty else []
        s = s[s["issue_day"].isin(days)] if days else s
        mean = s.groupby("model")["crps"].mean() * 100 if not s.empty else pd.Series(dtype=float)
        value, note = "–", "no day scored yet: SMARD publishes a day's actuals about a day later"
        if issued and issued in mean:
            value = f"{mean[issued]:.2f} %<small> CRPS</small>"
            ref = "LightGBM" if issued != "lightgbm" else "Chronos-2 fine-tuned"
            other = mean.get("lightgbm" if issued != "lightgbm" else "chronos2_ft")
            vs = f"{ref}: {other:.2f} %" if other is not None and not np.isnan(other) else ""
            n = len(days)
            plural = "" if n == 1 else "s"
            when = f"last {n} live day{plural}" if kind == "live" else f"{n} backfill day{plural} (made later), no live day scored yet"
            note = "; ".join(x for x in (vs, when) if x) + ". Lower is better."
        swatch = f"<span class='swatch' data-color='{MODEL_COLOR.get(issued or '', '--text-secondary')}'></span>"
        tiles.append(f"<div class='tile'><div class='label'>{_esc(TECH_LABEL[tech])}: issued by {swatch}{_esc(_label(issued))}</div>"
                     f"<div class='value'>{value}</div><div class='note'>{_esc(note)}</div></div>")
    live_days = [r for r in records if r.get("mode", "live") == "live"]
    since = live_days[0]["issue_day"] if live_days else None
    ok = all(s["live_model"] for r in live_days for s in r["sites"])
    tiles.append(f"<div class='tile'><div class='label'>Days issued live</div><div class='value'>{len(live_days)}</div>"
                 f"<div class='note'>{_esc(f'since {since}; ' if since else '')}"
                 f"{'every area forecast each day' if ok else 'some area-days had no forecast'}; each committed before its day starts.</div></div>")
    return tiles


def render(forecasts: pd.DataFrame, records: list[dict[str, Any]], scores: pd.DataFrame, act: pd.DataFrame,
           title: str, intro: str, steps: list[tuple[str, bool, str]]) -> str:
    """The whole page. steps: (name, passed, detail) for the run log."""
    records = sorted(records, key=lambda r: r["issue_day"])
    modes = {r["delivery_day"]: r.get("mode", "live") for r in records}
    sites = sorted(forecasts["site"].unique()) if not forecasts.empty else []
    data = {s: site_data(s, forecasts, act, records, scores, modes) for s in sites}
    data = {k: v for k, v in data.items() if v is not None}
    areas = sorted({s.split("_", 1)[0] for s in data})
    techs = [t for t in TECH_LABEL if any(s.endswith(t) for s in data)]
    default = DEFAULT_SITE if DEFAULT_SITE in data else (next(iter(data)) if data else "_")
    d_area, d_tech = default.split("_", 1)
    area_opts = "".join(f"<option value='{_esc(a)}'{' selected' if a == d_area else ''}>{_esc(a)}</option>" for a in areas)
    tech_opts = "".join(f"<option value='{_esc(t)}'{' selected' if t == d_tech else ''}>{_esc(TECH_LABEL[t])}</option>" for t in techs)
    payload = {"sites": data, "labels": MODEL_LABEL, "height": CHART_HEIGHT}

    step_rows = "".join(f"<li class='{'ok' if ok else 'fail'}'><b>{_esc(n)}</b>: {_esc(d)}</li>" for n, ok, d in steps)
    summ = live_score.summary(scores) if not scores.empty else pd.DataFrame()
    if not summ.empty:
        summ = summ.assign(model=summ["model"].map(_label), inside_80=(summ["inside_80"] * 100).round(0).astype("Int64").astype(str) + " %")
        if "mode" in summ.columns:
            summ = summ.assign(_o=summ["mode"].map({"live": 0}).fillna(1)).sort_values(["_o", "technology", "crps"]).drop(columns="_o")
    pct_named = tuple(NAMES.get(c, c) for c in ("crps", "mae", "bias"))
    none = "<p class='muted'>nothing scored yet</p>"
    summary_table = _table(summ.rename(columns=NAMES), pct_named) if not summ.empty else none
    per_site = (scores[scores["status"] == "scored"].groupby([c for c in ("mode", "site", "model") if c in scores.columns])
                [["crps", "mae", "bias"]].mean().reset_index() if not scores.empty else pd.DataFrame())
    site_table = _table(per_site.assign(model=per_site["model"].map(_label)).rename(columns=NAMES), pct_named) if not per_site.empty else none
    day_rows = []
    for rec in reversed(records):
        errs = [c for c in rec["checks"] if c["severity"] == "error"]
        warns = [c for c in rec["checks"] if c["severity"] == "warning"]
        issued = sorted({f"{_label(s['live_model'])} (level {s['fallback_level']})" if s["live_model"] else "none" for s in rec["sites"]})
        fell_back = any(s["fallback_level"] for s in rec["sites"])
        status = "fail" if errs or any(s["live_model"] is None for s in rec["sites"]) else ("warn" if warns or fell_back else "ok")
        detail = "; ".join(f"{c['source']} {c['check']} {c['key']}" for c in errs + warns) or "–"
        made = "backfill (made later)" if rec.get("mode") == "backfill" else ("replay" if rec.get("mode") == "replay" else "live")
        day_rows.append(f"<tr><td class='{status}'>{_esc(rec['issue_day'])}</td><td>{_esc(made)}</td><td>{_esc(rec['delivery_day'])}</td>"
                        f"<td>{_esc(', '.join(issued))}</td><td>{_esc(berlin(rec['inputs'].get('latest_generation_used_utc')))}</td>"
                        f"<td>{_esc(detail)}</td></tr>")
    days_table = ("<table><thead><tr><th>issued (09:00)</th><th>made</th><th>for</th><th>issued by (fallback level)</th>"
                  f"<th>newest generation value used</th><th>check problems</th></tr></thead><tbody>{''.join(day_rows)}</tbody></table>")
    branch = f"{REPO}/tree/live-data"
    files = "".join(f"<li><a href='{branch}/{p}'>{_esc(p)}</a>: {_esc(what)}</li>" for p, what in (
        ("forecasts", "every forecast issued live, never changed"),
        ("backfill/forecasts", "past days forecast later, the same way: not live"),
        ("weather", "the weather each forecast used, as issued before the cut-off"),
        ("actuals", "SMARD's actual generation per day"),
        ("scores.parquet", "every score, live and backfill"),
        ("runs.jsonl", "what every run did")))
    run_ok = all(ok for _, ok, _ in steps)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title><style>{CSS}</style></head><body><div class="viz-root">
<h1>{_esc(title)}</h1>
<p class="lead">{_esc(intro)}</p>
<div class="links"><a href="{REPO}">Code and how it works</a><a href="{REPO}/blob/main/docs/results.md">Backtest results</a>
<a href="{MODEL_REPO}">Fine-tuned model</a><a href="{branch}">All data</a></div>
<div class="tiles">{''.join(headline(records, scores))}</div>

<h2>Forecast against what happened</h2>
<div class="filters"><label for="area">Grid area</label><select id="area">{area_opts}</select>
<label for="tech">Technology</label><select id="tech">{tech_opts}</select></div>
<div class="card"><div id="chart" class="chart"></div>
<p class="muted">% of installed capacity; all times are German time. The band holds the actual value 80 % of the time if the forecast is
calibrated. Click a legend entry to show or hide it (the other models start hidden); drag to zoom, double-click to zoom out.
Shaded days were forecast as backfill: made later, the same way, with the inputs as known at each 09:00 cut-off, so they are
not live forecasts.</p></div>
<details><summary>Table view: score per day for this area</summary><div>
<p class="muted">CRPS in % of installed capacity for each model, per delivery day; lower is better.</p>
<table><thead id="days-head"></thead><tbody id="days-body"></tbody></table></div></details>

<h2>How it works</h2>
<div class="steps">
<div class="card"><b>1. Data in</b><span class="muted">Every morning: actual generation from SMARD, weather forecasts from
Open-Meteo made before 09:00, installed capacity from the federal register. Each input is checked.</span></div>
<div class="card"><b>2. Models</b><span class="muted">Chronos-2 fine-tuned on this data, LightGBM, Chronos-2 zero-shot and
persistence all forecast; the best model in the backtest is issued per technology, the others are fallbacks.</span></div>
<div class="card"><b>3. Published, then scored</b><span class="muted">The forecast is committed to the public data branch
before its day starts, then scored when SMARD publishes the actuals. Runs on GitHub Actions at no cost.</span></div>
</div>

<h2>Details</h2>
<details><summary>Scores by technology and model</summary><div>
<p class="muted">Mean over scored days, in % of installed capacity (lower is better). “inside 10–90 %” should be near 80 %.</p>
{summary_table}</div></details>
<details><summary>Every issue day</summary><div>{days_table}</div></details>
<details><summary>Scores by area</summary><div>{site_table}</div></details>
<details><summary class="{'ok' if run_ok else 'fail'}">Latest run</summary><div>
<ul style="margin:0;padding-left:18px;list-style:none">{step_rows}</ul></div></details>
<details><summary>Data files</summary><div><ul>{files}</ul></div></details>
<p class="muted">{_esc(CREDITS)}</p></div>
<script type="application/json" id="chart-data">{json.dumps(payload)}</script>
<script src="{PLOTLY_JS}" charset="utf-8"></script><script>{JS}</script></body></html>"""
