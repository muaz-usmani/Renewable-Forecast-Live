"""Project settings from config.toml at the repository root.

The file is read once per process. The environment variable RFL_CONFIG points to
another file; the tests use it to pin the years their synthetic data covers.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ENV_VAR = "RFL_CONFIG"
SPLIT_LABELS = ("train", "val", "test")
ASSET_TYPES = ("pv", "wind")
MODEL_KINDS = ("lightgbm", "persistence", "chronos2")
# Models known without a [models.<name>] section: the kind is the name.
BUILTIN_MODELS = MODEL_KINDS


@dataclass(frozen=True)
class Splits:
    """The delivery year of each split; one year each, consecutive."""

    train: int
    val: int
    test: int

    def __post_init__(self) -> None:
        if not (self.val == self.train + 1 and self.test == self.val + 1):
            raise ValueError(f"split years must be consecutive, got train {self.train}, val {self.val}, test {self.test}")

    def by_year(self) -> dict[int, str]:
        return {self.train: "train", self.val: "val", self.test: "test"}

    def span(self, *labels: str) -> str:
        """The years of the given splits as text: span("train") -> "2024", span("train", "val") -> "2024–2025"."""
        years = sorted(getattr(self, label) for label in labels)
        return str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"


@dataclass(frozen=True)
class ModelSpec:
    """One configured model: its kind (the class that runs it) and, for chronos2, LoRA adapter files."""

    name: str
    kind: str
    adapters: dict[str, str] = field(default_factory=dict)  # asset type -> LoRA file (chronos2 only)


@dataclass(frozen=True)
class Live:
    """Which model the daily run issues per technology, and which run next to it (docs/plan.md 6.4).

    The order is the fallback order: the live model first, then the baselines.
    """

    models: dict[str, str]  # asset type -> live model name
    baselines: tuple[str, ...]
    specs: dict[str, ModelSpec]

    def order(self, asset_type: str) -> list[ModelSpec]:
        names = [self.models[asset_type], *self.baselines]
        return [self.specs[n] for n in dict.fromkeys(names)]


DEFAULT_LIVE = {"pv": "lightgbm", "wind": "lightgbm", "baselines": ["lightgbm", "persistence"]}


@dataclass(frozen=True)
class Config:
    splits: Splits
    live: Live


def path() -> Path:
    return Path(os.environ.get(ENV_VAR) or ROOT / "config.toml")


def parse(text: str) -> Config:
    raw = tomllib.loads(text)
    splits = raw["splits"]
    unknown = set(splits) - set(SPLIT_LABELS)
    if unknown:
        raise ValueError(f"unknown keys in [splits]: {sorted(unknown)}")
    return Config(splits=Splits(**{k: int(splits[k]) for k in SPLIT_LABELS}),
                  live=parse_live(raw.get("live", DEFAULT_LIVE), raw.get("models", {})))


def parse_live(live: dict[str, Any], models: dict[str, Any]) -> Live:
    specs = {n: ModelSpec(n, n) for n in BUILTIN_MODELS}
    for name, m in models.items():
        unknown = set(m) - {"kind", "adapters"}
        if unknown:
            raise ValueError(f"unknown keys in [models.{name}]: {sorted(unknown)}")
        kind = m.get("kind", name)
        if kind not in MODEL_KINDS:
            raise ValueError(f"[models.{name}] kind {kind!r} is not one of {list(MODEL_KINDS)}")
        adapters = dict(m.get("adapters", {}))
        if adapters and kind != "chronos2":
            raise ValueError(f"[models.{name}]: adapters are only for kind chronos2")
        if set(adapters) - set(ASSET_TYPES):
            raise ValueError(f"[models.{name}] adapters: keys must be among {list(ASSET_TYPES)}")
        specs[name] = ModelSpec(name, kind, adapters)
    unknown = set(live) - {*ASSET_TYPES, "baselines"}
    if unknown:
        raise ValueError(f"unknown keys in [live]: {sorted(unknown)}")
    missing = [a for a in ASSET_TYPES if a not in live]
    if missing:
        raise ValueError(f"[live] needs a model for {missing}")
    chosen = {a: str(live[a]) for a in ASSET_TYPES}
    baselines = tuple(str(b) for b in live.get("baselines", ()))
    for model in [*chosen.values(), *baselines]:
        if model not in specs:
            raise ValueError(f"[live] names model {model!r}, which is neither built in {list(BUILTIN_MODELS)} nor in [models]")
    for a, model in chosen.items():
        if specs[model].adapters and a not in specs[model].adapters:
            raise ValueError(f"[live] {a} = {model!r}, but [models.{model}] has no adapter for {a}")
    return Live(models=chosen, baselines=baselines, specs=specs)


@cache
def load() -> Config:
    return parse(path().read_text(encoding="utf-8"))


def splits() -> Splits:
    return load().splits


def live() -> Live:
    return load().live
