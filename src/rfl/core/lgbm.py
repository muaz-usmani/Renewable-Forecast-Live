"""LightGBM quantile baseline (protocol 3.2).

One set of 9 quantile models per technology, trained on all its sites. Each
15-min step is predicted from the covariates at that step: the weather columns
available for the technology, sun position, smooth calendar features and the
site. No past power values are used.

Procedure (protocol 1.4):
1. Validation run: train on the train year, early-stop each quantile model on the
   val year and record its number of boosting rounds. Its val-year forecasts are the
   val predictions.
2. Refit: train on the train and val years with the same settings and rounds, no
   early stopping. Its test-year forecasts are the test predictions.

The years come from config.toml.

Quantiles are sorted after prediction so they never cross, and clipped at 0.

Usage:
    python -m rfl.core.lgbm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from rfl import config
from rfl.core.dataset import STEPS_PER_DAY, delivery_rows, load_benchmark
from rfl.core.evaluate import QCOLS, QUANTILES

PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 0,
    "deterministic": True,
    "verbose": -1,
}
MAX_ROUNDS = 5000
EARLY_STOPPING_ROUNDS = 100

SUN = ["solar_elevation", "solar_azimuth"]
CALENDAR = ["tod_sin", "tod_cos", "doy_sin", "doy_cos"]
TRAIN_YEARS = {"val": ("train",), "test": ("train", "val")}  # by split label of the step


def training_description() -> dict[str, str]:
    s = config.splits()
    return {"val": f"trained on {s.span('train')}, early-stopped on {s.span('val')}",
            "test": f"trained on {s.span('train', 'val')}"}


def feature_columns(meta: dict, asset_type: str) -> list[str]:
    weather = [c for c, info in meta["weather_columns"].items() if asset_type in info["available_for"]]
    return weather + SUN + CALENDAR + ["site"]


def design(df: pd.DataFrame, features: list[str], sites: list[str]) -> pd.DataFrame:
    X = df[features].copy()
    X["site"] = pd.Categorical(X["site"], categories=sites)
    return X


def fit(
    train: pd.DataFrame,
    features: list[str],
    sites: list[str],
    valid: pd.DataFrame | None = None,
    rounds: dict[str, int] | None = None,
    params: dict | None = None,
    max_rounds: int = MAX_ROUNDS,
) -> tuple[dict[str, lgb.Booster], dict[str, int]]:
    """Train one model per quantile.

    With `valid`, each model early-stops on it. With `rounds`, each model trains
    for exactly that many rounds.
    """
    params = {**PARAMS, **(params or {})}
    dtrain = lgb.Dataset(design(train, features, sites), train["target"], free_raw_data=False)
    models, used = {}, {}
    for q, col in zip(QUANTILES, QCOLS, strict=True):
        p = {**params, "alpha": float(q)}
        if valid is not None:
            dvalid = lgb.Dataset(design(valid, features, sites), valid["target"], reference=dtrain)
            m = lgb.train(
                p,
                dtrain,
                num_boost_round=max_rounds,
                valid_sets=[dvalid],
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            used[col] = int(m.best_iteration)
        else:
            assert rounds is not None, "fit needs valid (early stopping) or rounds"
            m = lgb.train(p, dtrain, num_boost_round=rounds[col])
            used[col] = rounds[col]
        models[col] = m
    return models, used


def predict(models: dict[str, lgb.Booster], df: pd.DataFrame, features: list[str], sites: list[str]) -> np.ndarray:
    X = design(df, features, sites)
    q = np.column_stack([models[c].predict(X, num_iteration=models[c].best_iteration or None) for c in QCOLS])
    return np.clip(np.sort(q, axis=1), 0.0, None)


def predictions_for_split(
    models, series: pd.DataFrame, forecasts: pd.DataFrame, split: str, asset_type: str, features, sites
) -> pd.DataFrame:
    f = forecasts[forecasts["scored"] & (forecasts["split"] == split) & (forecasts["asset_type"] == asset_type)]
    rows = series.iloc[delivery_rows(f).ravel()]
    out = pd.DataFrame(
        {
            "site": rows["site"].to_numpy(),
            "issue_time": np.repeat(f["issue_time"].to_numpy(), STEPS_PER_DAY),
            "time": rows["time"].to_numpy(),
        }
    )
    out[QCOLS] = predict(models, rows, features, sites)
    return out


def training_rows(series: pd.DataFrame, asset_type: str, splits: tuple[str, ...]) -> pd.DataFrame:
    s = series[(series["asset_type"] == asset_type) & series["split"].isin(splits)]
    return s[s["target"].notna()]


def run(series: pd.DataFrame, forecasts: pd.DataFrame, meta: dict, params=None, max_rounds=MAX_ROUNDS):
    """Return {"val": predictions, "test": predictions} and the rounds used per technology."""
    preds: dict[str, list[pd.DataFrame]] = {"val": [], "test": []}
    rounds_used = {}
    for asset_type in sorted(series["asset_type"].unique()):
        features = feature_columns(meta, asset_type)
        sites = sorted(series.loc[series["asset_type"] == asset_type, "site"].unique())

        models, rounds = fit(
            training_rows(series, asset_type, TRAIN_YEARS["val"]),
            features,
            sites,
            valid=training_rows(series, asset_type, ("val",)),
            params=params,
            max_rounds=max_rounds,
        )
        preds["val"].append(predictions_for_split(models, series, forecasts, "val", asset_type, features, sites))

        models, _ = fit(
            training_rows(series, asset_type, TRAIN_YEARS["test"]), features, sites, rounds=rounds, params=params
        )
        preds["test"].append(predictions_for_split(models, series, forecasts, "test", asset_type, features, sites))
        rounds_used[asset_type] = rounds
    return {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}, rounds_used


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--out", type=Path, default=Path("data/predictions"))
    return p


def write(args: argparse.Namespace, saved=lambda path: None) -> None:
    """Train, predict and write the prediction files; saved(path) is called for every file written."""
    series, forecasts, meta = load_benchmark(args.data)
    preds, rounds = run(series, forecasts, meta)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, df in preds.items():
        df.to_parquet(args.out / f"lightgbm_{split}.parquet", index=False)
        saved(args.out / f"lightgbm_{split}.parquet")
    info = {
        "training": training_description(),
        "params": PARAMS, "max_rounds": MAX_ROUNDS, "early_stopping_rounds": EARLY_STOPPING_ROUNDS, "rounds": rounds}
    (args.out / "lightgbm_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    saved(args.out / "lightgbm_info.json")
    print(f"Wrote lightgbm_val.parquet, lightgbm_test.parquet and lightgbm_info.json to {args.out}")
    print(json.dumps(rounds, indent=2))


def main(argv: list[str] | None = None) -> None:
    write(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
