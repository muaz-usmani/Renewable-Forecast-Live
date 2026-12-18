"""Choose the first live model per technology, on the validation year only (docs/plan.md 5, phase 2).

The model with the lowest validation CRPS goes live. The next best (SHADOW_RUNNERS_UP) and
LightGBM run in shadow. The test year is never read here: choosing on it would make its scores
optimistic.

For a fine-tuned model with several seeds, the reported score is the mean over the seeds, and
the run that goes live is the seed with the lowest validation CRPS for that technology. Its
refit weights (trained on the train and val years) are the file to load.

Writes docs/live_model.json: the choice, the scores it rests on, and where each model's
weights are (with a sha256 when the file is present locally), so the choice can be checked
and reproduced. The live pipeline loads the chosen model from it once the pipeline supports
foundation models (phase 3); until then it runs LightGBM.

Usage:
    python -m rfl.backtest.select
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from rfl import config
from rfl.backtest import stats
from rfl.core import report
from rfl.core.finetune.cli import run_name

SELECTION = Path("docs/live_model.json")
SHADOW_RUNNERS_UP = 2
ALWAYS_SHADOW = ("lightgbm",)


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights(model: str, tech: str, seed: int | None, pred_dir: Path, finetune_dir: Path) -> dict[str, Any]:
    """Where a model's trained state lives."""
    if model == "persistence":
        return {"kind": "rule", "note": "nothing learned"}
    if model == "lightgbm":
        return {"kind": "lightgbm", "note": "trained by rfl.live.models into data/models/lightgbm/" + tech}
    if "_transfer_" in model:
        info_path = pred_dir / f"{model}_val.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        w = info.get("technologies", {}).get(tech, {}).get("weights", {})
        return {"kind": "lora", "source": "earlier private benchmark", **w}
    if "_ft_" in model:
        base = model.split("_ft_")[0]
        path = finetune_dir / "models" / f"{run_name(base, seed if seed is not None else report.DEFAULT_SEED)}_{tech}_refit.pt"
        return {"kind": "lora", "file": path.as_posix(), "sha256": sha256(path)}
    info_path = pred_dir / f"{model}_val.json"
    checkpoint = json.loads(info_path.read_text(encoding="utf-8")).get("checkpoint") if info_path.exists() else None
    return {"kind": "pretrained", "checkpoint": checkpoint}


def entry(scores: report.Scores, model: str, tech: str, pred_dir: Path, finetune_dir: Path) -> dict[str, Any]:
    r = scores.techs.set_index(["model", "split", "asset_type"]).loc[(model, "val", tech)]
    out: dict[str, Any] = {"model": model, "name": report.label(model), "val_crps": float(r["crps"]),
                           "val_ci": [float(r["ci_lo"]), float(r["ci_hi"])]}
    seed = None
    s = scores.seeds
    if not s.empty:
        runs = s[(s["model"] == model) & (s["split"] == "val") & (s["asset_type"] == tech)]
        if len(runs):
            best = runs.sort_values("crps").iloc[0]
            seed = int(best["seed"])
            out["seeds"] = {str(int(x)): float(c) for x, c in zip(runs["seed"], runs["crps"], strict=True)}
            out["live_seed"] = seed
    out["weights"] = weights(model, tech, seed, pred_dir, finetune_dir)
    return out


def choose(scores: report.Scores, pred_dir: Path = Path("data/predictions"),
           finetune_dir: Path = Path("data/finetune")) -> dict[str, Any]:
    val = scores.techs[scores.techs["split"] == "val"]
    if val.empty:
        raise SystemExit("no validation predictions: the live model is chosen on the validation year only")
    techs: dict[str, Any] = {}
    for tech, g in val.groupby("asset_type"):
        ranked = list(g.sort_values("crps")["model"])
        live = ranked[0]
        shadow = ranked[1 : 1 + SHADOW_RUNNERS_UP] + [m for m in ALWAYS_SHADOW if m in ranked[1 + SHADOW_RUNNERS_UP :]]
        choice: dict[str, Any] = {
            "live": entry(scores, live, str(tech), pred_dir, finetune_dir),
            "shadow": [entry(scores, m, str(tech), pred_dir, finetune_dir) for m in shadow],
            "ranking": [{"model": m, "val_crps": float(g.set_index("model").loc[m, "crps"])} for m in ranked],
        }
        if len(ranked) > 1:
            dm = stats.diebold_mariano(scores.daily[(live, "val", tech)], scores.daily[(ranked[1], "val", tech)])
            choice["p_vs_runner_up"] = dm.p_value
        techs[str(tech)] = choice
    years = config.splits()
    return {
        "chosen": date.today().isoformat(),
        "rule": f"lowest CRPS on the validation year {years.val}; the test year {years.test} is not used",
        "technologies": techs,
    }


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, default=Path("data/predictions"))
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--finetune", type=Path, default=Path("data/finetune"))
    p.add_argument("--out", type=Path, default=SELECTION)
    args = p.parse_args(argv)
    scores = report.score_all(args.predictions, args.data)
    selection = choose(scores, args.predictions, args.finetune)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    for tech, c in selection["technologies"].items():
        print(f"{tech}: live {c['live']['name']} (val CRPS {100 * c['live']['val_crps']:.2f} %), "
              f"shadow {', '.join(s['name'] for s in c['shadow']) or 'none'}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
