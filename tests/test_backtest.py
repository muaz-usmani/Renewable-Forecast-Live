"""Queuing phase 2's runs on ClearML, without a server and without torch."""

import json

import pytest

from rfl.backtest import jobs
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
    assert set(launch.REMOTE_SCRIPTS) == {"finetune", "zeroshot", "lgbm", "transfer", "replay"}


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


def test_transfer_weights_come_from_the_newest_task_that_has_them():
    tasks = [{"id": "old", "completed": "2026-12-11 12:50", "artifacts": {"tirex2_wind_refit.pt"}},
             {"id": "new", "completed": "2026-12-12 00:36", "artifacts": {"tirex2_pv_refit.pt", "tirex2_wind_refit.pt"}},
             {"id": "other", "completed": "2026-12-13 00:00", "artifacts": {"t0_pv_refit.pt"}}]
    assert jobs.newest_with(tasks, "tirex2_wind_refit.pt")["id"] == "new"
    assert jobs.newest_with(tasks, "chronos2_pv_refit.pt") is None


def test_transfer_queues_each_model_with_its_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "source_tasks", lambda project, m: {"pv": f"{m}-pv", "wind": f"{m}-wind"})
    calls = []
    monkeypatch.setattr(launch, "main", lambda argv: calls.append(argv) or f"task{len(calls)}")
    state_path = tmp_path / "jobs.json"
    jobs.save_state({"dataset_id": "ds1", "tasks": []}, state_path)
    jobs.main(["transfer", "--queue", "gpu", "--models", "chronos2", "t0", "--state", str(state_path)])
    tasks = json.loads(state_path.read_text())["tasks"]
    assert [(t["job"], t["model"], t["weights_from"]["wind"]) for t in tasks] == [
        ("transfer", "chronos2", "chronos2-wind"), ("transfer", "t0", "t0-wind")]
    assert calls[0][-5:] == ["--", "--pv-task", "chronos2-pv", "--wind-task", "chronos2-wind"]


def test_transfer_task_spec():
    name, args = launch.task_spec("transfer", "t0", "both", ["--pv-task", "a", "--wind-task", "b"])
    assert name == "transfer t0" and dict(args) == {"model": "t0", "pv_task": "a", "wind_task": "b"}
    with pytest.raises(SystemExit):
        launch.task_spec("transfer", "t0", "pv", [])


def test_replay_task_spec():
    name, args = launch.task_spec("replay", None, "both", ["--live", "chronos2", "--device", "cpu", "--threads", "2"])
    assert name == "replay live=chronos2 device=cpu threads=2"
    assert dict(args) == {"live": "chronos2", "device": "cpu", "threads": "2"}
    assert "replay" in launch.REMOTE_SCRIPTS and any("chronos" in r for r in launch.requirements("replay"))
    with pytest.raises(SystemExit, match="no --model"):
        launch.task_spec("replay", "chronos2", "both", [])


def test_replay_queues_with_its_own_dataset(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "main", lambda argv: calls.append(argv) or "task1")
    state_path = tmp_path / "jobs.json"
    jobs.save_state({"dataset_id": "bench", "tasks": []}, state_path)
    with pytest.raises(SystemExit, match="replay-upload"):
        jobs.main(["replay", "--queue", "gpu", "--state", str(state_path)])
    jobs.save_state({"dataset_id": "bench", "replay_dataset_id": "inputs", "tasks": []}, state_path)
    jobs.main(["replay", "--queue", "gpu", "--device", "cpu", "--threads", "2", "--state", str(state_path)])
    assert calls[0] == ["--job", "replay", "--queue", "gpu", "--dataset-id", "inputs",
                        "--", "--live", "chronos2", "--out", "data/replay_chronos2", "--device", "cpu", "--threads", "2"]
    t = json.loads(state_path.read_text())["tasks"][0]
    assert (t["job"], t["dataset_id"], t["live"], t["device"], t["threads"]) == ("replay", "inputs", "chronos2", "cpu", 2)


def test_replay_inputs_need_every_folder(tmp_path):
    (tmp_path / "raw" / "smard").mkdir(parents=True)
    with pytest.raises((SystemExit, FileNotFoundError)):
        jobs.replay_files(tmp_path)
    for d in ("raw/openmeteo", "models/lightgbm", "standard/mastr/20261218"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "standard/mastr/20261218/capacity_daily.parquet").write_bytes(b"")  # without units.parquet
    assert [dest for _, dest in jobs.replay_files(tmp_path)] == ["raw/smard", "raw/openmeteo", "models/lightgbm", "standard/mastr/20261218"]


def test_finetune_queues_chronos2(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "main", lambda argv: calls.append(argv) or f"task{len(calls)}")
    state_path = tmp_path / "jobs.json"
    jobs.save_state({"dataset_id": "ds1", "tasks": []}, state_path)
    jobs.main(["finetune", "--queue", "gpu", "--state", str(state_path)])
    jobs.main(["finetune", "--queue", "gpu", "--seed", "1", "--state", str(state_path)])
    assert calls[0] == ["--job", "finetune", "--queue", "gpu", "--dataset-id", "ds1", "--model", "chronos2", "--",
                        "--fixed-lr", "0.0001", "--fixed-epochs-pv", "0.1309", "--fixed-epochs-wind", "0.1247"]
    assert calls[1][-2:] == ["--seed", "1"]
    assert [(t["job"], t["model"], t["seed"]) for t in json.loads(state_path.read_text())["tasks"]] == [
        ("finetune", "chronos2", None), ("finetune", "chronos2", 1)]
    name, _ = launch.task_spec("finetune", "chronos2", "both", [])
    assert name == "finetune chronos2 both seed=42"
    name, args = launch.task_spec("finetune", "chronos2", "both", calls[0][9:])
    assert name == "finetune chronos2 both seed=42 fixed lr=0.0001"
    assert dict(args) == {"model": "chronos2", "fixed_lr": "0.0001", "fixed_epochs_pv": "0.1309", "fixed_epochs_wind": "0.1247"}
    jobs.main(["finetune", "--queue", "gpu", "--search", "--state", str(state_path)])
    assert calls[2] == ["--job", "finetune", "--queue", "gpu", "--dataset-id", "ds1", "--model", "chronos2"]
