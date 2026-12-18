"""The models of the daily run, behind one interface (docs/plan.md 6.4).

Data in: a Window, one technology's sites for one issue day as rfb series rows (days D-7 .. D+1,
target empty from the cut-off, weather, sun position, calendar, capacity). The pipeline builds it;
no model reads raw data. Data out: per site a (156, 9) array, the 156 steps from the 09:00 cut-off,
quantiles 0.1 .. 0.9, as fractions of capacity. A site a model cannot forecast is left out. The
pipeline checks, stores and scores the output; no model writes files.

Which models run is set in config.toml [live] (rfl.config.Live); build() loads them.

- chronos2: Chronos-2 with weather, zero-shot, or with a LoRA adapter per technology (fine-tuned,
  phase 5). The same covariates and context as the backtest (rfl.core.zeroshot.batch), so its live
  forecasts are comparable with its backtest scores. Needs torch, loaded only when configured.
- lightgbm: rfb's LightGBM, trained as the live model will be: the number of rounds per quantile
  is chosen by early stopping on the val year (trained on the train year), then the model is
  refit on train + val with those rounds (rfl.core.lgbm, the "test" path). Needs weather.
- persistence: day N+1 is day N-1 (rfl.core.persistence). Needs generation.

Trained files go to data/models/lightgbm/<asset type>/: one LightGBM text file per quantile and
model.json (version, rounds, features, sites, the benchmark it was trained on). The version is a
hash of that information, so a retrained model gets a new version.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd

from rfl import config
from rfl.core import lgbm
from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS, ISSUE_STEP, LEAD_STEPS, STEPS_PER_DAY
from rfl.core.evaluate import QCOLS
from rfl.core.zeroshot.batch import SUN, TIME_OF_DAY, Batch, fill_gaps

log = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")
PERSISTENCE_DAYS_BACK = 6  # as rfl.core.persistence: day N-1, then older days back to N-6


def code_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


Quantiles = dict[str, np.ndarray]  # site -> (HORIZON_STEPS, 9)


@dataclass(frozen=True)
class Window:
    """The standard model input: every site of one technology for one issue day."""

    asset_type: str
    rows: pd.DataFrame  # rfb series rows, sorted by site and time; target empty from the cut-off
    issue_time: pd.Timestamp  # 09:00 on the issue day, wall clock (the `time` column)
    weather_columns: tuple[str, ...]  # this technology's weather columns

    def sites(self) -> list[str]:
        return sorted(self.rows["site"].unique())

    def site(self, site: str) -> tuple[pd.DataFrame, int]:
        """One site's rows and the row of the issue time."""
        g = self.rows[self.rows["site"] == site].reset_index(drop=True)
        hits = np.flatnonzero(g["time"].to_numpy() == np.datetime64(self.issue_time))
        if len(hits) != 1:
            raise ValueError(f"{site}: issue time {self.issue_time} found {len(hits)} times")
        return g, int(hits[0])

    def horizon(self, site: str) -> pd.DataFrame:
        g, i = self.site(site)
        return g.iloc[i : i + HORIZON_STEPS]


class Forecaster(Protocol):
    """What every model of the daily run provides."""

    name: str  # the name in config.toml, stored with each forecast

    @property
    def needs(self) -> tuple[str, ...]: ...  # inputs it cannot run without: "generation", "weather"

    @property
    def version(self) -> str: ...  # changes when the weights change

    def summary(self) -> dict[str, Any]: ...  # a few facts for the stored record

    def predict(self, window: Window) -> Quantiles: ...


def valid(q: np.ndarray) -> bool:
    """A usable forecast: the right shape and every delivery-day value finite (the lead part may be empty)."""
    return q.shape == (HORIZON_STEPS, len(QCOLS)) and bool(np.isfinite(q[LEAD_STEPS:]).all())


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

    def summary(self) -> dict[str, Any]:
        return {"trained_on": self.info.get("trained_on")}

    def predict_rows(self, rows: pd.DataFrame) -> np.ndarray:
        """Quantiles (n, 9) for the given series rows."""
        return lgbm.predict(self.boosters, rows, self.info["features"], self.info["sites"])

    def predict(self, window: Window) -> Quantiles:
        """Every site whose horizon has all the weather the model was trained with."""
        weather = [c for c in self.info["features"] if c != "site"]
        out = {}
        for site in window.sites():
            h = window.horizon(site)
            if len(h) == HORIZON_STEPS and not h[weather].isna().any().any():
                out[site] = self.predict_rows(h)
        return out


@dataclass
class Persistence:
    name = "persistence"
    needs = ("generation",)
    version = "1"

    def summary(self) -> dict[str, Any]:
        return {}

    def predict(self, window: Window) -> Quantiles:
        out = {}
        for site in window.sites():
            g, i = window.site(site)
            out[site] = self.predict_window(g["target"].to_numpy(dtype=float), i)
        return out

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


@dataclass
class Chronos2:
    """Chronos-2 with weather; zero-shot, or fine-tuned when an adapter file is given.

    predictor: anything with predict(Batch) -> [B, 156, 9], normally the backtest's Chronos-2
    adapter (rfl.core.zeroshot.adapters.chronos2), so live and backtest forecasts are made the same way.
    """

    asset_type: str
    predictor: Any
    name: str = "chronos2"
    adapter: str | None = None  # LoRA file or hf:// address, None for zero-shot
    adapter_sha256: str | None = None
    needs = ("generation", "weather")

    @property
    def version(self) -> str:
        if self.adapter_sha256:
            return f"lora-{self.adapter_sha256[:12]}"
        try:
            return f"zero-shot, chronos-forecasting {metadata.version('chronos-forecasting')}"
        except metadata.PackageNotFoundError:
            return "zero-shot"

    def summary(self) -> dict[str, Any]:
        return {"checkpoint": "amazon/chronos-2", "adapter": self.adapter, "device": getattr(self.predictor, "device", None)}

    def predict(self, window: Window) -> Quantiles:
        """Every site with a full context and weather over the whole horizon; one batch for all of them."""
        weather = list(window.weather_columns)
        names = [*weather, *SUN, *TIME_OF_DAY]  # rfl.core.zeroshot.batch.covariate_columns
        sites, targets, covs, times = [], [], [], []
        for site in window.sites():
            g, i = window.site(site)
            if i < CONTEXT_STEPS or i + HORIZON_STEPS > len(g):
                continue
            if g.iloc[i : i + HORIZON_STEPS][weather].isna().any().any():
                continue
            full = np.arange(i - CONTEXT_STEPS, i + HORIZON_STEPS)
            sites.append(site)
            targets.append(g["target"].to_numpy(dtype=np.float32)[i - CONTEXT_STEPS : i])
            covs.append(g[names].to_numpy(dtype=np.float32)[full].T)
            times.append(g["time"].to_numpy()[i : i + HORIZON_STEPS])
        if not sites:
            return {}
        batch = Batch(asset_type=self.asset_type, keys=pd.DataFrame({"site": sites, "issue_time": window.issue_time}),
                      times=np.stack(times), target=np.stack(targets), covariates=fill_gaps(np.stack(covs)),
                      covariate_names=names)
        q = np.asarray(self.predictor.predict(batch), dtype=float)
        if q.shape != (len(sites), HORIZON_STEPS, len(QCOLS)):
            raise ValueError(f"Chronos-2 returned shape {q.shape}, expected {(len(sites), HORIZON_STEPS, len(QCOLS))}")
        q = np.clip(np.sort(q, axis=-1), 0.0, None)  # as rfl.core.zeroshot.run.postprocess
        return {s: q[k] for k, s in enumerate(sites) if np.isfinite(q[k]).all()}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HF_PREFIX = "hf://"


def parse_hf(ref: str) -> tuple[str, str, str | None] | None:
    """hf://<user>/<repo>/<file>[@<revision>] -> (repo id, file, revision); None for a local path."""
    if not ref.startswith(HF_PREFIX):
        return None
    rest, _, revision = ref[len(HF_PREFIX):].partition("@")
    parts = rest.split("/")
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"{ref!r}: expected hf://<user>/<repo>/<file>[@<revision>]")
    return "/".join(parts[:2]), "/".join(parts[2:]), revision or None


def resolve_adapter(ref: str) -> Path:
    """A local file for an adapter: the path itself, or the Hugging Face file downloaded (and cached)."""
    hf = parse_hf(ref)
    if hf is None:
        return Path(ref)
    from huggingface_hub import hf_hub_download

    repo, filename, revision = hf
    return Path(hf_hub_download(repo, filename, revision=revision))


CHRONOS2_CHECKPOINT = "amazon/chronos-2"


def prefetch(live: config.Live, asset_types: list[str], retries: int = 3, wait_s: float = 30.0,
             sleep: Callable[[float], None] = time.sleep) -> list[str]:
    """Download the Hugging Face files the configured models need into the local cache, each with
    retries, so a brief Hub outage does not leave a model unloaded. Raises after the last try."""
    wanted: list[tuple[str, Callable[[], Any]]] = []
    seen: set[str] = set()
    for a in asset_types:
        for spec in live.order(a):
            if spec.kind != "chronos2":
                continue
            if CHRONOS2_CHECKPOINT not in seen:
                seen.add(CHRONOS2_CHECKPOINT)

                def base() -> Any:
                    from huggingface_hub import snapshot_download

                    return snapshot_download(CHRONOS2_CHECKPOINT)

                wanted.append((CHRONOS2_CHECKPOINT, base))
            ref = spec.adapters.get(a)
            if ref and parse_hf(ref) and ref not in seen:
                seen.add(ref)
                wanted.append((ref, functools.partial(resolve_adapter, ref)))
    done = []
    for name, fetch in wanted:
        for attempt in range(1, retries + 1):
            try:
                fetch()
                done.append(name if attempt == 1 else f"{name} (try {attempt})")
                break
            except Exception as e:
                if attempt == retries:
                    raise RuntimeError(f"{name}: {type(e).__name__}: {e}") from e
                log.warning("%s: %s; trying again in %.0f s", name, e, wait_s * attempt)
                sleep(wait_s * attempt)
    return done


def load_chronos2(spec: config.ModelSpec, asset_type: str, device: str | None = None,
                  cache: dict[str | None, Any] | None = None) -> Chronos2:
    """Zero-shot shares one loaded pipeline between technologies (cache); an adapter is loaded per file."""
    cache = {} if cache is None else cache
    ref = spec.adapters.get(asset_type)
    if ref is None:
        if None not in cache:
            from rfl.core.zeroshot.adapters.chronos2 import Chronos2 as Adapter

            cache[None] = Adapter(device)
        return Chronos2(asset_type, cache[None], name=spec.name)
    from rfl.core.finetune.models import load_finetuned

    path = resolve_adapter(ref)
    ft = load_finetuned(path, device)
    trained = ft.saved.get("meta", {}).get("technology")
    if ft.name != "chronos2" or trained not in (None, asset_type):
        raise ValueError(f"{path} is a {ft.name} {trained} model, not chronos2 {asset_type}")
    return Chronos2(asset_type, ft.adapter(), name=spec.name, adapter=ref, adapter_sha256=_sha256(path))


@dataclass
class ModelSet:
    """The loaded models per technology, in fallback order, and those that failed to load."""

    models: dict[str, list[Forecaster]]
    failed: list[dict[str, str]] = field(default_factory=list)  # asset type, model, error


def build(live: config.Live, asset_types: list[str],
          benchmark: Callable[[], tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]] | None = None,
          root: Path = MODELS_DIR, retrain: bool = False, device: str | None = None) -> ModelSet:
    """Load every configured model. A model that fails to load is recorded and skipped, so the
    day is still issued by the next one in the fallback order; the record shows the fallback.

    benchmark: called only if a LightGBM has to be trained.
    """
    out: dict[str, list[Forecaster]] = {}
    failed: list[dict[str, str]] = []
    pipelines: dict[str | None, Any] = {}
    for a in asset_types:
        out[a] = []
        for spec in live.order(a):
            try:
                if spec.kind == "lightgbm":
                    m: Forecaster = ensure_lightgbm([a], benchmark() if benchmark and (retrain or load(a, root) is None) else None,
                                                    root, retrain)[a]
                elif spec.kind == "persistence":
                    m = Persistence()
                else:
                    m = load_chronos2(spec, a, device, pipelines)
            except Exception as e:  # recorded; the fallbacks still issue the day
                log.exception("model %s for %s did not load", spec.name, a)
                failed.append({"asset_type": a, "model": spec.name, "error": f"{type(e).__name__}: {e}"})
                continue
            m.name = spec.name
            out[a].append(m)
    return ModelSet(out, failed)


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
