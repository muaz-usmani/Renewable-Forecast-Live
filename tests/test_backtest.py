"""Queuing phase 2's runs on ClearML, without a server and without torch."""

import json

import numpy as np
import pandas as pd
import pytest
from synthetic import build

from rfl.backtest import jobs
from rfl.core.dataset import delivery_rows
from rfl.core.evaluate import QCOLS
from rfl.core.finetune import cli
from rfl.core.remote import launch


def test_run_names_keep_the_default_seed_unchanged():
    assert cli.run_name("chronos2", cli.SEED) == "chronos2"
    assert cli.run_name("chronos2", 1) == "chronos2_seed1"


def test_finetune_arguments_need_no_torch():
    import subprocess
    import sys

    code = "import sys, rfl.core.finetune.cli, rfl.core.remote.launch; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    args = cli.build_parser().parse_args(["--model", "t0", "--seed", "2"])
    assert args.seed == 2 and args.device is None
    assert dict(launch.finetune_overrides("t0", "both", ["--seed", "2"])) == {"model": "t0", "seed": "2"}


def test_task_specs():
    assert launch.task_spec("lgbm", None, "both", []) == ("lightgbm", [])
    name, args = launch.task_spec("finetune", "chronos2", "both", ["--seed", "1"])
    assert name == "finetune chronos2 both seed=1" and dict(args) == {"model": "chronos2", "seed": "1"}
    assert launch.task_spec("finetune", "t0", "pv", [])[0] == "finetune t0 pv seed=42"
    name, _ = launch.task_spec("zeroshot", "tirex2", "both", [])
    assert name == "zeroshot tirex2 covariates=both split=both"
    for bad in (("lgbm", "t0", "both", []), ("finetune", None, "both", []), ("zeroshot", "t0", "pv", [])):
        with pytest.raises(SystemExit):
            launch.task_spec(*bad)


def test_lgbm_job_installs_no_model_packages():
    names = {launch.package_name(r) for r in launch.requirements("lgbm")}
    assert {"lightgbm", "pandas", "clearml"} <= names and not {"chronos-forecasting", "peft"} & names
    assert set(launch.REMOTE_SCRIPTS) == {"finetune", "zeroshot", "lgbm"}


def test_queue_records_every_task(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "main", lambda argv: calls.append(argv) or f"task{len(calls)}")
    state_path = tmp_path / "jobs.json"
    jobs.save_state({"dataset_id": "ds1", "tasks": []}, state_path)
    jobs.main(["zeroshot", "--queue", "gpu", "--models", "chronos2", "t0", "--state", str(state_path)])
    jobs.main(["lgbm", "--queue", "cpu", "--state", str(state_path)])
    state = json.loads(state_path.read_text())
    assert [(t["id"], t["job"], t["model"], t["queue"]) for t in state["tasks"]] == [
        ("task1", "zeroshot", "chronos2", "gpu"), ("task2", "zeroshot", "t0", "gpu"), ("task3", "lgbm", None, "cpu")]
    assert calls[0] == ["--job", "zeroshot", "--queue", "gpu", "--dataset-id", "ds1", "--model", "chronos2"]
    with pytest.raises(SystemExit, match="needs --queue"):
        jobs.main(["lgbm", "--state", str(state_path)])


def test_queue_needs_an_uploaded_dataset(tmp_path):
    with pytest.raises(SystemExit, match="upload"):
        jobs.main(["lgbm", "--queue", "cpu", "--state", str(tmp_path / "none.json")])


def test_finetune_queues_the_best_zero_shot_models_with_every_seed(tmp_path, monkeypatch):
    series, forecasts = build("2024-01-01", "2024-02-29")
    monkeypatch.setattr("rfl.core.dataset.load_benchmark", lambda _: (series, forecasts, {}))
    f = forecasts[forecasts.scored & (forecasts.split == "val")]
    rows = series.iloc[delivery_rows(f).ravel()]
    for model, err in (("chronos2_cov", 0.05), ("tirex2_cov", 0.02), ("t0_nocov", 0.03)):
        pred = pd.DataFrame({"site": rows["site"].to_numpy(), "issue_time": np.repeat(f["issue_time"].to_numpy(), 96),
                             "time": rows["time"].to_numpy()})
        pred[QCOLS] = np.repeat(rows["target"].fillna(0).to_numpy()[:, None] + err, len(QCOLS), axis=1)
        pred.to_parquet(tmp_path / f"{model}_val.parquet")
    assert [m for m, _ in jobs.rank_zeroshot(tmp_path, tmp_path)] == ["tirex2", "t0", "chronos2"]

    calls = []
    monkeypatch.setattr(launch, "main", lambda argv: calls.append(argv) or f"task{len(calls)}")
    state_path = tmp_path / "jobs.json"
    jobs.save_state({"dataset_id": "ds1", "tasks": []}, state_path)
    jobs.main(["finetune", "--queue", "gpu", "--top", "2", "--seeds", "42", "7", "--predictions", str(tmp_path),
               "--state", str(state_path)])
    queued = [(t["model"], t["seed"]) for t in json.loads(state_path.read_text())["tasks"]]
    assert queued == [("tirex2", 42), ("tirex2", 7), ("t0", 42), ("t0", 7)]
    assert calls[1][-3:] == ["--", "--seed", "7"]
