"""The models the daily run uses: the live model chosen in phase 2, LightGBM and persistence.

- lightgbm: rfb's LightGBM, trained as the live model will be: the number of rounds per quantile
  is chosen by early stopping on the val year (trained on the train year), then the model is
  refit on train + val with those rounds (rfl.core.lgbm, the "test" path). Needs weather.
- persistence: day N+1 is day N-1 (rfl.core.persistence). Needs generation.

Trained files go to data/models/lightgbm/<asset type>/: one LightGBM text file per quantile and
model.json (version, rounds, features, sites, the benchmark it was trained on). The version is a
hash of that information, so a retrained model gets a new version.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from rfl import config
from rfl.core import lgbm
from rfl.core.dataset import ISSUE_STEP, LEAD_STEPS, STEPS_PER_DAY
from rfl.core.evaluate import QCOLS

log = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")
PERSISTENCE_DAYS_BACK = 6  # as rfl.core.persistence: day N-1, then older days back to N-6


def code_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class LightGBM:
    asset_type: str
    boosters: dict[str, lgb.Booster]
    info: dict[str, Any] = field(default_factory=dict)

    name = "lightgbm"
    needs = ("weather",)

    @property
    def version(self) -> str:
        return str(self.info.get("version", "unsaved"))

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Quantiles (n, 9) for the given series rows."""
        return lgbm.predict(self.boosters, rows, self.info["features"], self.info["sites"])


@dataclass
class Persistence:
    name = "persistence"
    needs = ("generation",)
    version = "1"

    def predict_window(self, target: np.ndarray, issue_row: int) -> np.ndarray:
        """Quantiles (156, 9) for the horizon starting at issue_row: day N+1 from day N-1 (lead steps from day N-1 too)."""
        day_n = issue_row - ISSUE_STEP
        out = np.full(LEAD_STEPS + STEPS_PER_DAY, np.nan)
        for back in range(1, PERSISTENCE_DAYS_BACK + 1):
            lead = target[day_n - back * STEPS_PER_DAY + ISSUE_STEP : day_n - (back - 1) * STEPS_PER_DAY]
            delivery = target[day_n - back * STEPS_PER_DAY : day_n - (back - 1) * STEPS_PER_DAY]
            src = np.concatenate([lead, delivery])
            fill = np.isnan(out)
            out[fill] = src[fill]
        return np.repeat(out[:, None], len(QCOLS), axis=1)


def _version(info: dict[str, Any]) -> str:
    keys = {k: info[k] for k in ("asset_type", "rounds", "features", "sites", "trained_on", "benchmark_files")}
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def train_lightgbm(series: pd.DataFrame, meta: dict[str, Any], asset_type: str) -> LightGBM:
    """Rounds by early stopping on the val year, then the final fit on train + val."""
    s = config.splits()
    features = lgbm.feature_columns(meta, asset_type)
    sites = sorted(series.loc[series["asset_type"] == asset_type, "site"].unique())
    t = time.monotonic()
    _, rounds = lgbm.fit(lgbm.training_rows(series, asset_type, ("train",)), features, sites,
                         valid=lgbm.training_rows(series, asset_type, ("val",)))
    boosters, _ = lgbm.fit(lgbm.training_rows(series, asset_type, ("train", "val")), features, sites, rounds=rounds)
    info: dict[str, Any] = {
        "model": "lightgbm", "asset_type": asset_type, "rounds": rounds, "features": features, "sites": sites,
        "trained_on": s.span("train", "val"), "rounds_from": f"early stopping on {s.span('val')}",
        "benchmark_files": meta.get("files", {}), "trained_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": code_commit(), "seconds": round(time.monotonic() - t),
    }
    info["version"] = _version(info)
    return LightGBM(asset_type, boosters, info)


def save(model: LightGBM, root: Path = MODELS_DIR) -> Path:
    d = root / "lightgbm" / model.asset_type
    d.mkdir(parents=True, exist_ok=True)
    for q, b in model.boosters.items():
        b.save_model(str(d / f"{q}.txt"))
    (d / "model.json").write_text(json.dumps(model.info, indent=2), encoding="utf-8")
    return d


def load(asset_type: str, root: Path = MODELS_DIR) -> LightGBM | None:
    d = root / "lightgbm" / asset_type
    if not (d / "model.json").exists():
        return None
    info = json.loads((d / "model.json").read_text(encoding="utf-8"))
    boosters = {q: lgb.Booster(model_file=str(d / f"{q}.txt")) for q in QCOLS}
    return LightGBM(asset_type, boosters, info)


def ensure_lightgbm(asset_types: list[str], benchmark: tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None,
                    root: Path = MODELS_DIR, retrain: bool = False) -> dict[str, LightGBM]:
    """Saved models, trained from the benchmark (series, forecasts, meta) where missing or if retrain."""
    out = {}
    for a in asset_types:
        m = None if retrain else load(a, root)
        if m is None:
            if benchmark is None:
                raise FileNotFoundError(f"no trained LightGBM for {a} in {root}, and no benchmark to train one")
            series, _, meta = benchmark
            log.info("training LightGBM for %s ...", a)
            m = train_lightgbm(series, meta, a)
            save(m, root)
            log.info("LightGBM %s: version %s, %s s", a, m.version, m.info["seconds"])
        out[a] = m
    return out
