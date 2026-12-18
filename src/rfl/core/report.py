"""Write docs/results.md from every prediction file in data/predictions (docs/plan.md 5, phase 2).

Prediction files are named <model>_<split>.parquet (split: val or test). Each is
scored with rfl.core.evaluate. Add every new model to MODELS, so the report states what
it is, whether it uses weather inputs and how it was trained.

File names: zero-shot runs are <model>_<cov|nocov>, fine-tuned runs (stage 2)
<model>_ft_<cov|nocov>, so the two can never be confused or overwrite each other. A
fine-tuned run with a seed other than the default adds _seed<n>
(rfl.core.finetune.cli.run_name); the runs of one model with several seeds are reported
as one row: the mean CRPS over the seeds and its spread.

The report adds what the earlier benchmark lacked (rfl.backtest.stats): a 95 % interval
for each CRPS (block bootstrap over days), a Diebold-Mariano test of each model against
the best one, and the calibration of the quantiles. Sites are the grid areas, which are
public, so they are shown by name.

The test year is frozen once its last day is published; until then it ends on
30 November (docs/plan.md 3.5), or on --test-end.

Usage:
    python -m rfl.core.report
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from rfl import config
from rfl.backtest import stats
from rfl.core.dataset import load_benchmark
from rfl.core.evaluate import QCOLS, score_points

ZERO_SHOT = "zero-shot"
NONE = "none"
DEFAULT_SEED = 42  # rfl.core.finetune.cli.SEED, without importing the fine-tuning code


@dataclass(frozen=True)
class Model:
    name: str
    weather: bool
    training: str | dict[str, str]  # one value, or one per split


YEARS = config.splits()
FT = {"val": f"LoRA fine-tuned on {YEARS.span('train')}, steps tuned on {YEARS.span('val')}",
      "test": f"LoRA fine-tuned on {YEARS.span('train', 'val')}"}
TRANSFER = "LoRA fine-tuned elsewhere"  # rfl.backtest.transfer: weights from the earlier private benchmark
MODELS = {
    "persistence": Model("Persistence", False, NONE),
    "lightgbm": Model("LightGBM", True, {"val": f"{YEARS.span('train')}, rounds tuned on {YEARS.span('val')}",
                                         "test": YEARS.span("train", "val")}),
    "chronos2_nocov": Model("Chronos-2", False, ZERO_SHOT),
    "chronos2_cov": Model("Chronos-2", True, ZERO_SHOT),
    "tirex2_nocov": Model("TiRex-2", False, ZERO_SHOT),
    "tirex2_cov": Model("TiRex-2", True, ZERO_SHOT),
    "t0_nocov": Model("t0-gamma", False, ZERO_SHOT),
    "t0_cov": Model("t0-gamma", True, ZERO_SHOT),
    "ttm_nocov": Model("TTM-R3", False, ZERO_SHOT),
    "chronos2_ft_cov": Model("Chronos-2", True, FT),
    "t0_ft_cov": Model("t0-gamma", True, FT),
    "tirex2_ft_cov": Model("TiRex-2", True, FT),
    "chronos2_transfer_cov": Model("Chronos-2", True, TRANSFER),
    "t0_transfer_cov": Model("t0-gamma", True, TRANSFER),
    "tirex2_transfer_cov": Model("TiRex-2", True, TRANSFER),
}
SPLITS = {"val": f"Validation ({YEARS.val})", "test": f"Test ({YEARS.test})"}
TECHS = {"pv": "Solar", "wind": "Wind"}
FILE = re.compile(r"^(?P<model>.+)_(?P<split>val|test)\.parquet$")
SEEDED = re.compile(r"^(?P<model>.+?)(?:_seed(?P<seed>\d+))?$")
SIGNIFICANCE = 0.05


def split_seed(stem: str) -> tuple[str, int | None]:
    """'chronos2_ft_cov_seed1' -> ('chronos2_ft_cov', 1); a fine-tuned run without a suffix has the default seed."""
    m = SEEDED.match(stem)
    assert m is not None
    model, seed = m["model"], m["seed"]
    if seed is not None:
        return model, int(seed)
    return model, (DEFAULT_SEED if "_ft_" in model else None)


def default_test_end(forecasts: pd.DataFrame) -> date | None:
    """30 November of the test year until 31 December has been published (docs/plan.md 3.5)."""
    test = forecasts[forecasts["split"] == "test"]
    last = pd.to_datetime(test.loc[test["scored"], "delivery_date"]).max() if len(test) else None
    if last is None or pd.isna(last) or last.date() >= date(YEARS.test, 12, 31):
        return None
    return date(YEARS.test, 11, 30)


def cut_test(forecasts: pd.DataFrame, end: date | None) -> pd.DataFrame:
    """Forecasts with test-year delivery days after `end` no longer scored."""
    if end is None:
        return forecasts
    late = (forecasts["split"] == "test") & (pd.to_datetime(forecasts["delivery_date"]).dt.date > end)
    return forecasts.assign(scored=forecasts["scored"] & ~late)


# ---------------------------------------------------------------- scoring


@dataclass
class Scores:
    """Everything the report shows, per model (seeds combined), split and technology."""

    techs: pd.DataFrame  # model, split, asset_type, crps, nrmse, n_sites, n_days, ci_lo, ci_hi, n_seeds, crps_sd
    sites: pd.DataFrame  # model, split, asset_type, site, crps, nrmse, n_forecasts
    daily: dict[tuple[str, str, str], pd.Series]  # (model, split, asset_type) -> CRPS per issue day
    calibration: pd.DataFrame  # model, split, asset_type, below_q10 .. below_q90, max_abs_dev, cover_80, cover_60
    seeds: pd.DataFrame  # model, seed, split, asset_type, crps: one row per fine-tuned run
    test_end: date | None = None
    dm: pd.DataFrame = field(default_factory=pd.DataFrame)  # model, split, asset_type, best, mean_diff, p_value


def site_table(points: pd.DataFrame) -> pd.DataFrame:
    sites = (points.groupby(["asset_type", "site"])
             .agg(n_forecasts=("issue_time", "nunique"), crps=("crps", "mean"), mse=("sq_err", "mean"))
             .reset_index())
    sites["nrmse"] = np.sqrt(sites.pop("mse"))
    return sites


def score_runs(pred_dir: Path, series: pd.DataFrame, forecasts: pd.DataFrame) -> Iterable[tuple[str, int | None, str, pd.DataFrame]]:
    """(model, seed, split, scored points) for every prediction file."""
    for path in sorted(pred_dir.glob("*.parquet")):
        m = FILE.match(path.name)
        if not m:
            continue
        model, seed = split_seed(m["model"])
        points, _ = score_points(pd.read_parquet(path), series, forecasts, m["split"])
        yield model, seed, m["split"], points


def score_all(pred_dir: Path, data_dir: Path, test_end: date | None | str = "default") -> Scores:
    series, forecasts, _ = load_benchmark(data_dir)
    end = default_test_end(forecasts) if test_end == "default" else test_end
    assert end is None or isinstance(end, date)
    forecasts = cut_test(forecasts, end)
    runs = [(model, seed, split, pts) for model, seed, split, pts in score_runs(pred_dir, series, forecasts)]
    if not runs:
        raise SystemExit(f"no <model>_<split>.parquet files in {pred_dir}")
    return combine(runs, end)


def combine(runs: list[tuple[str, int | None, str, pd.DataFrame]], test_end: date | None = None) -> Scores:
    """Scores from the scored points of every run; runs of one model with several seeds are averaged."""
    sites, daily_rows, calib, seeds = [], [], [], []
    for model, seed, split, pts in runs:
        s = site_table(pts).assign(model=model, split=split, seed=seed)
        sites.append(s)
        daily_rows.append(stats.daily_losses(pts).assign(model=model, split=split, seed=seed))
        calib.append(stats.calibration(pts).assign(model=model, split=split, seed=seed))
        if seed is not None:
            t = s.groupby("asset_type")["crps"].mean().reset_index()
            seeds.append(t.assign(model=model, split=split, seed=seed))

    keys = ["model", "split", "asset_type"]
    site_df = pd.concat(sites, ignore_index=True)
    per_run = site_df.groupby([*keys, "seed"], dropna=False).agg(
        crps=("crps", "mean"), nrmse=("nrmse", "mean"), n_sites=("site", "size")).reset_index()
    techs = per_run.groupby(keys).agg(
        crps=("crps", "mean"), nrmse=("nrmse", "mean"), n_sites=("n_sites", "first"),
        n_seeds=("seed", "count"), crps_sd=("crps", "std")).reset_index()
    sites_out = site_df.groupby([*keys, "site"]).agg(
        crps=("crps", "mean"), nrmse=("nrmse", "mean"), n_forecasts=("n_forecasts", "first")).reset_index()

    daily_df = pd.concat(daily_rows, ignore_index=True)
    daily = {k: g.groupby("issue_time")["crps"].mean().sort_index()  # mean over seeds, day by day
             for k, g in daily_df.groupby(keys)}
    ci = {k: stats.bootstrap_ci(v.to_numpy()) for k, v in daily.items()}
    techs["n_days"] = [len(daily[tuple(r)]) for r in techs[keys].itertuples(index=False)]
    techs["ci_lo"] = [ci[tuple(r)][0] for r in techs[keys].itertuples(index=False)]
    techs["ci_hi"] = [ci[tuple(r)][1] for r in techs[keys].itertuples(index=False)]

    calib_df = pd.concat(calib, ignore_index=True).drop(columns=["seed", "n_points"]).groupby(keys).mean().reset_index()
    seeds_df = (pd.concat(seeds, ignore_index=True) if seeds
                else pd.DataFrame(columns=["model", "split", "asset_type", "seed", "crps"]))
    scores = Scores(techs=techs, sites=sites_out, daily=daily, calibration=calib_df, seeds=seeds_df, test_end=test_end)
    scores.dm = dm_against_best(scores)
    return scores


def dm_against_best(scores: Scores) -> pd.DataFrame:
    """Diebold-Mariano test of every model against the best (lowest CRPS) in its split and technology."""
    rows = []
    for (split, tech), g in scores.techs.groupby(["split", "asset_type"]):
        best = g.sort_values("crps")["model"].iloc[0]
        for model in g["model"]:
            if model == best:
                continue
            r = stats.diebold_mariano(scores.daily[(model, split, tech)], scores.daily[(best, split, tech)])
            rows.append({"model": model, "split": split, "asset_type": tech, "best": best,
                         "mean_diff": r.mean_diff, "p_value": r.p_value, "n_days": r.n_days})
    return pd.DataFrame(rows, columns=["model", "split", "asset_type", "best", "mean_diff", "p_value", "n_days"])


# ---------------------------------------------------------------- text


def pct(v: float) -> str:
    return f"{100 * v:.2f}"


def name(model: str) -> str:
    return MODELS[model].name if model in MODELS else model


def weather(model: str) -> str:
    return ("yes" if MODELS[model].weather else "no") if model in MODELS else "?"


def training(model: str, split: str) -> str:
    if model not in MODELS:
        return "?"
    t = MODELS[model].training
    t = t[split] if isinstance(t, dict) else t
    return t if t in (NONE, ZERO_SHOT) or t.startswith("LoRA") else f"trained on {t}"


def variant(model: str) -> str:
    """' (FT)' for a model fine-tuned here, ' (transfer)' for one fine-tuned in the earlier benchmark."""
    return " (FT)" if "_ft_" in model else " (transfer)" if "_transfer_" in model else ""


def label(model: str) -> str:
    """Short column label for the per-area tables."""
    if model not in MODELS:
        return model
    return MODELS[model].name + (" + weather" if MODELS[model].weather else "") + variant(model)


def crps_cell(r) -> str:
    """CRPS, with the spread over seeds when there are several."""
    if r.n_seeds > 1:
        return f"{pct(r.crps)} ± {pct(r.crps_sd)}"
    return pct(r.crps)


def p_cell(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def render(scores: Scores, selection: dict | None = None) -> str:
    techs, dm, calib = scores.techs, scores.dm, scores.calibration
    test_note = (f" Until 31 December {YEARS.test} is published, the test year ends on {scores.test_end.isoformat()}."
                 if scores.test_end else "")
    out = [
        "# Backtest results",
        "",
        f"Generated by `python -m rfl.core.report` on {date.today().isoformat()}. Do not edit by hand.",
        "",
        "CRPS (main metric) and nRMSE of the median, in % of installed capacity on the day (docs/plan.md 3.2).",
        "Lower is better. The four grid areas are weighted equally within a technology; only the delivery",
        "day is scored, without solar night steps.",
        "",
        f"- **{SPLITS['val']}** is used for every choice, including the first live model.",
        f"- **{SPLITS['test']}** is reported only. It is never used for any choice.{test_note}",
        "- **Training:** *none* means a rule with nothing learned (persistence). *zero-shot* means a",
        "  pretrained foundation model used as released, never trained on this data; it only sees each",
        "  forecast's context window. *trained on <years>* means the model was fitted on these areas in",
        "  those years. *LoRA fine-tuned* means a pretrained foundation model adapted with low-rank",
        "  adapters. *LoRA fine-tuned elsewhere* (transfer) means adapters fine-tuned in an earlier",
        "  private benchmark of the same models on other sites, used here as they are: never trained on",
        "  these areas, and given this dataset's weather columns, which differ from those they were",
        "  trained with.",
        "- **Weather inputs** are ICON-EU forecasts as they were issued before the 09:00 cut-off",
        "  (Open-Meteo `_previous_day2`, docs/plan.md 3.3), the same inputs a live forecast has. The scores are",
        "  therefore what day-ahead operation can expect, not optimistic like scores on short-range weather.",
        "- **95 % CI:** interval of the CRPS from a block bootstrap over days (weekly blocks).",
        "- **p vs best:** Diebold-Mariano test of equal accuracy against the best model of the table, on",
        f"  daily CRPS (Newey-West variance). Below {SIGNIFICANCE} the difference is unlikely to be chance.",
        "- **80 % band:** share of actual values inside the q10 to q90 band; 80 % if calibrated.",
        "- **Seeds:** fine-tuned models with several seeds show the mean CRPS ± its standard deviation",
        "  over the seeds; their intervals and tests use the daily CRPS averaged over the seeds.",
    ]
    if selection:
        out += render_selection(selection)
    for split, split_title in SPLITS.items():
        t = techs[techs["split"] == split]
        if t.empty:
            continue
        out += ["", f"## {split_title}"]
        for tech, tech_title in TECHS.items():
            tt = t[t["asset_type"] == tech].sort_values("crps")
            if tt.empty:
                continue
            d = dm[(dm["split"] == split) & (dm["asset_type"] == tech)].set_index("model")["p_value"]
            c = calib[(calib["split"] == split) & (calib["asset_type"] == tech)].set_index("model")["cover_80"]
            out += [
                "",
                f"### {tech_title}",
                "",
                "| Model | Training | Weather inputs | CRPS % | 95 % CI | nRMSE % | p vs best | 80 % band |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
            for r in tt.itertuples():
                p = "best" if r.model not in d.index else p_cell(d[r.model])
                cover = f"{100 * c[r.model]:.1f}" if r.model in c.index else "–"
                out.append(f"| {name(r.model)}{variant(r.model)} | {training(r.model, split)} | "
                           f"{weather(r.model)} | {crps_cell(r)} | {pct(r.ci_lo)}–{pct(r.ci_hi)} | {pct(r.nrmse)} | "
                           f"{p} | {cover} |")

    out += render_calibration(scores)
    out += render_seeds(scores)
    out += render_areas(scores)
    return "\n".join(out) + "\n"


def render_selection(selection: dict) -> list[str]:
    out = ["", f"## First live model (chosen on {SPLITS['val'].lower()} only)", "",
           "The lowest validation CRPS per technology goes live; the next best and LightGBM run in shadow",
           "(docs/plan.md 5, phase 2). `docs/live_model.json` records the choice.", "",
           "| Technology | Live model | Val CRPS % | p vs runner-up | Shadow |", "|---|---|---:|---:|---|"]
    for tech, choice in selection["technologies"].items():
        live = choice["live"]
        p = choice.get("p_vs_runner_up")
        shadow = ", ".join(label(s["model"]) for s in choice["shadow"]) or "–"
        out.append(f"| {TECHS.get(tech, tech)} | {label(live['model'])} | {pct(live['val_crps'])} | "
                   f"{'–' if p is None else p_cell(p)} | {shadow} |")
    return out


def render_calibration(scores: Scores) -> list[str]:
    out = ["", "## Calibration", "",
           "Share of actual values at or below each quantile, in %. A calibrated forecast puts 10 % below q10,",
           "20 % below q20, and so on; *max dev* is the largest gap, in points. The 60 % band is q20 to q80."]
    for split, split_title in SPLITS.items():
        c = scores.calibration[scores.calibration["split"] == split]
        if c.empty:
            continue
        for tech, tech_title in TECHS.items():
            ct = c[c["asset_type"] == tech]
            if ct.empty:
                continue
            order = scores.techs[(scores.techs["split"] == split) & (scores.techs["asset_type"] == tech)].sort_values("crps")["model"]
            ct = ct.set_index("model").loc[[m for m in order if m in set(ct["model"])]]
            out += ["", f"### {split_title}, {tech_title.lower()}", "",
                    "| Model | " + " | ".join(QCOLS) + " | max dev | 80 % band | 60 % band |",
                    "|---|" + "---:|" * (len(QCOLS) + 3)]
            for model, r in ct.iterrows():
                cells = [f"{100 * r[f'below_{q}']:.1f}" for q in QCOLS]
                out.append(f"| {label(str(model))} | " + " | ".join(cells) +
                           f" | {100 * r['max_abs_dev']:.1f} | {100 * r['cover_80']:.1f} | {100 * r['cover_60']:.1f} |")
    return out


def render_seeds(scores: Scores) -> list[str]:
    s = scores.seeds
    if s.empty:
        return []
    out = ["", "## Fine-tuning seeds", "", "CRPS % of each fine-tuning run, by seed (LoRA initialisation and example order).",
           "", "| Model | Split | Technology | " + " | ".join(f"seed {x}" for x in sorted(s["seed"].unique())) + " |",
           "|---|---|---|" + "---:|" * s["seed"].nunique()]
    for (model, split, tech), g in s.groupby(["model", "split", "asset_type"]):
        by = g.set_index("seed")["crps"]
        out.append(f"| {label(model)} | {split} | {TECHS.get(tech, tech)} | " +
                   " | ".join(pct(by[x]) if x in by.index else "–" for x in sorted(s["seed"].unique())) + " |")
    return out


def render_areas(scores: Scores) -> list[str]:
    out = ["", "## Per area", "", "CRPS % / nRMSE % for every grid area, for a closer look."]
    for split, split_title in SPLITS.items():
        t, s = scores.techs[scores.techs["split"] == split], scores.sites[scores.sites["split"] == split]
        if t.empty:
            continue
        for tech, tech_title in TECHS.items():
            st = s[s["asset_type"] == tech]
            if st.empty:
                continue
            models = list(t[t["asset_type"] == tech].sort_values("crps")["model"])
            out += [
                "",
                f"### {split_title}, {tech_title.lower()}",
                "",
                "| Area | " + " | ".join(label(m) for m in models) + " | Forecasts |",
                "|---|" + "---:|" * len(models) + "---:|",
            ]
            for site, g in st.groupby("site"):
                g = g.set_index("model")
                cells = [f"{pct(g.loc[m, 'crps'])} / {pct(g.loc[m, 'nrmse'])}" if m in g.index else "–" for m in models]
                out.append(f"| {site} | " + " | ".join(cells) + f" | {int(g['n_forecasts'].iloc[0])} |")
    return out


def main(argv: list[str] | None = None) -> None:
    from rfl.backtest import select

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, default=Path("data/predictions"))
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--out", type=Path, default=Path("docs/results.md"))
    p.add_argument("--selection", type=Path, default=select.SELECTION,
                   help="the live-model choice to show (python -m rfl.backtest.select writes it)")
    p.add_argument("--test-end", type=date.fromisoformat, default=None,
                   help=f"last scored test day (default: {YEARS.test}-11-30 until {YEARS.test}-12-31 is published)")
    args = p.parse_args(argv)
    scores = score_all(args.predictions, args.data, args.test_end or "default")
    selection = select.load(args.selection)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(scores, selection), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
