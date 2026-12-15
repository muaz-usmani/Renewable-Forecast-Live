"""Project settings from config.toml at the repository root.

The file is read once per process. The environment variable RFL_CONFIG points to
another file; the tests use it to pin the years their synthetic data covers.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_VAR = "RFL_CONFIG"
SPLIT_LABELS = ("train", "val", "test")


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
class Config:
    splits: Splits


def path() -> Path:
    return Path(os.environ.get(ENV_VAR) or ROOT / "config.toml")


def parse(text: str) -> Config:
    raw = tomllib.loads(text)
    splits = raw["splits"]
    unknown = set(splits) - set(SPLIT_LABELS)
    if unknown:
        raise ValueError(f"unknown keys in [splits]: {sorted(unknown)}")
    return Config(splits=Splits(**{k: int(splits[k]) for k in SPLIT_LABELS}))


@cache
def load() -> Config:
    return parse(path().read_text(encoding="utf-8"))


def splits() -> Splits:
    return load().splits
