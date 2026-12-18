"""Proxy live test: run the daily forecast for past days, score it, and write a report.

For each issue day D, rfl.live.forecast.issue runs exactly as the 09:00 job will: inputs as
known at the cut-off, checks, every model with its fallbacks, the stored record. Then
rfl.live.score scores every day whose delivery day is published, and rfl.live.report writes
data/replay/report.html.

Days: by default the last --days issue days whose delivery day SMARD has complete. They fall in
the 2026 test year: replay scores are for checking the pipeline, never for choosing a model
(docs/plan.md 3.5). The models are those of config.toml [live]; LightGBM is trained as it will be
(on 2024-2025) from data/benchmark the first time and then reused (rfl.live.models).

Replay files go to data/replay/ and are replaced on every run; live files (data/live/) never are.

Usage:
    python -m rfl.live.replay                    # last 14 days
    python -m rfl.live.replay --days 30
    python -m rfl.live.replay --update           # rfl.rebuild first: new data, then the replay
    python -m rfl.live.replay --live chronos2 --device cpu --threads 2 --out data/replay_chronos2

--live replaces the live model of config.toml for this run only (both technologies). The time each
model took per day is in every day's record and summed in <out>/timing.json. Chronos-2 needs
torch; on ClearML: python -m rfl.backtest.jobs replay (rfl.core.remote.replay_task).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import time
import webbrowser
from datetime import date, timedelta
from pathlib import Path

from rfl import build, config, rebuild
from rfl.core import dataset as ds
from rfl.live import forecast as live_forecast
from rfl.live import models as live_models
from rfl.live import report as live_report
from rfl.live import score as live_score

log = logging.getLogger(__name__)

REPLAY_DIR = Path("data/replay")
DAYS = 14


def replay_days(inp: live_forecast.Inputs, n: int, end: date | None = None) -> list[date]:
    """The last n issue days whose delivery day is complete (or whose delivery day is <= end)."""
    last_delivery = build.last_complete_day(inp.gen, live_forecast.SERIES)
    if end is not None:
        last_delivery = min(last_delivery, end + timedelta(days=1))
    last_issue = last_delivery - timedelta(days=1)
    return [last_issue - timedelta(days=i) for i in range(n - 1, -1, -1)]


def live_settings(live_model: str | None = None) -> config.Live:
    """config.toml [live], with the live model of both technologies replaced if live_model is given."""
    live = config.live()
    if live_model is None:
        return live
    if live_model not in live.specs:
        raise SystemExit(f"--live {live_model}: not a configured model ({sorted(live.specs)})")
    return dataclasses.replace(live, models=dict.fromkeys(live.models, live_model))


def timing(records: list[dict], seconds_loading: float) -> dict:
    """Seconds per model and technology: total, mean and max per issue day."""
    per: dict[str, list[float]] = {}
    for rec in records:
        for a, models in rec.get("model_seconds", {}).items():
            for m, s in models.items():
                per.setdefault(f"{m} {a}", []).append(s)
    return {"loading_seconds": round(seconds_loading, 1), "days": len(records),
            "per_day": {k: {"total": round(sum(v), 1), "mean": round(sum(v) / len(v), 2), "max": round(max(v), 2)}
                        for k, v in sorted(per.items())}}


def run(n_days: int = DAYS, end: date | None = None, out_dir: Path = REPLAY_DIR, retrain: bool = False,
        live_model: str | None = None, device: str | None = None, threads: int | None = None) -> Path:
    steps: list[tuple[str, bool, str]] = []
    if threads:
        import torch

        torch.set_num_threads(threads)
    t = time.monotonic()
    inp = live_forecast.load_inputs()
    steps.append(("load inputs", True, f"generation downloaded up to {inp.versions['generation_last_download_utc']}, "
                  f"capacity export {inp.versions['capacity_export']} ({time.monotonic() - t:.0f} s)"))
    t = time.monotonic()
    models = live_models.build(live_settings(live_model), ["pv", "wind"], benchmark=lambda: ds.load_benchmark(build.OUT_DIR),
                               retrain=retrain, device=device)
    seconds_loading = time.monotonic() - t
    loaded = "; ".join(f"{a}: " + ", ".join(f"{m.name} {m.version}" for m in ms) for a, ms in models.models.items())
    load_failed = "; ".join(f"{f['model']} ({f['asset_type']}) did not load: {f['error']}" for f in models.failed)
    steps.append(("models", not models.failed, loaded + (f"; {load_failed}" if load_failed else "") + f" ({time.monotonic() - t:.0f} s)"))

    days = replay_days(inp, n_days, end)
    if (out_dir / "forecasts").exists():
        shutil.rmtree(out_dir / "forecasts")
    t = time.monotonic()
    failed = []
    for d in days:
        try:
            f, rec = live_forecast.issue(d, inp, models, mode="replay")
            live_forecast.store(f, rec, out_dir, overwrite=True)
            log.info("%s: %s", d, sorted({s["live_model"] or "none" for s in rec["sites"]}))
        except Exception as e:  # a day that cannot be issued is reported, the others go on
            log.exception("issue day %s failed", d)
            failed.append(f"{d}: {type(e).__name__}: {e}")
    steps.append(("forecast", not failed, f"{len(days) - len(failed)} of {len(days)} issue days, {days[0]} to {days[-1]} "
                  f"({time.monotonic() - t:.0f} s)" + (f"; failed: {failed}" if failed else "")))

    forecasts, records = live_forecast.load_stored(out_dir)
    times = timing(records, seconds_loading)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "timing.json").write_text(json.dumps({**times, "device": device, "threads": threads}, indent=2), encoding="utf-8")
    steps.append(("timing", True, f"loading {times['loading_seconds']} s; per issue day, mean (max): "
                  + "; ".join(f"{k} {v['mean']} s ({v['max']} s)" for k, v in times["per_day"].items())))
    scores = live_score.score(forecasts, records, inp.gen)
    scores.to_parquet(out_dir / "scores.parquet", index=False)
    n_scored = int((scores["status"] == "scored").sum())
    no_fc = int((scores["status"] == "no forecast").sum())
    steps.append(("score", no_fc == 0, f"{n_scored} site-model-days scored, {no_fc} site-days without a forecast"))

    intro = (f"Proxy live test: the 09:00 forecast replayed for {len(days)} past issue days with the inputs known at the cut-off "
             f"(generation published {live_forecast.PUBLICATION_LAG.total_seconds() / 60:.0f} min after each interval, assumed). "
             "These days are in the 2026 test year: use the scores to check the pipeline, not to choose models.")
    page = live_report.render(forecasts, records, scores, live_score.actuals(inp.gen), "Renewable Forecast Live: replay", intro, steps)
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=DAYS)
    p.add_argument("--end", type=date.fromisoformat, default=None, help="last issue day (default: the latest with a complete delivery day)")
    p.add_argument("--update", action="store_true", help="run rfl.rebuild first (downloads new data, rebuilds data/benchmark)")
    p.add_argument("--retrain", action="store_true", help="train LightGBM again from data/benchmark")
    p.add_argument("--open", action="store_true", help="open the report in the browser")
    p.add_argument("--live", default=None, help="live model for this run instead of config.toml's, e.g. chronos2")
    p.add_argument("--device", default=None, help="cpu or cuda for Chronos-2 (default: cuda if available)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads, e.g. 2 as on a GitHub runner")
    p.add_argument("--out", type=Path, default=REPLAY_DIR)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.update:
        try:
            rebuild.run(rebuild.Options())
        except rebuild.RebuildError as e:
            log.error("update stopped: %s", e)
            return 1
    path = run(args.days, args.end, args.out, retrain=args.retrain, live_model=args.live, device=args.device, threads=args.threads)
    print(f"report: {path.resolve()}")
    if args.open:
        webbrowser.open(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
