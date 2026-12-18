"""The ClearML layer, without a server: hooks, artifact paths, launch arguments."""

import pytest
from synthetic import make_source
from test_finetune import Tiny

from rfl.core import dataset as ds
from rfl.core.finetune.examples import ExampleSource
from rfl.core.finetune.run import Progress, train
from rfl.core.remote import ROOT, fetch, launch
from rfl.core.remote import task as remote_task


class Recording(Progress):
    def __init__(self, *a):
        super().__init__(*a)
        self.metrics = []

    def metric(self, title, series, step, value):
        self.metrics.append((title, series, step, value))


def test_train_reports_metrics(tmp_path):
    df, meta = make_source("2023-12-01", "2023-12-31")
    src = ExampleSource(ds.build_series(df, meta), "wind", ["temperature_2m"])
    progress = Recording(tmp_path, "tiny", {})
    train(Tiny("cpu"), src, src.start_rows(("train",)), 0.01, 4, progress, "run A", max_steps=10,
          evaluate=iter([0.5, 0.4, 0.3]).__next__, eval_every=5, patience=3)
    val = [(step, value) for title, series, step, value in progress.metrics if title == "val CRPS (%)"]
    assert val == [(0, 50.0), (5, 40.0), (10, 30.0)]
    assert {s for t, s, *_ in progress.metrics} == {"run A"}
    assert [step for title, _, step, _ in progress.metrics if title == "train loss"] == [5, 10]


class FakeTask:
    def __init__(self):
        self.uploads = []
        self.scalars = []

    def get_logger(self):
        return self

    def report_scalar(self, **kw):
        self.scalars.append(kw)

    def upload_artifact(self, **kw):
        self.uploads.append(kw)


def test_clearml_progress_forwards_metrics_and_files(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_task, "ROOT", tmp_path)
    work = tmp_path / "data" / "finetune"
    task = FakeTask()
    progress = remote_task.ClearMLProgress(work, "chronos2", {}, task=task)
    progress.metric("val CRPS (%)", "run A", 200, 4.3)
    model = work / "models" / "chronos2_pv_refit.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    progress.saved(model)
    assert task.scalars == [{"title": "val CRPS (%)", "series": "run A", "value": 4.3, "iteration": 200}]
    up = task.uploads[0]
    assert up["name"] == "chronos2_pv_refit.pt" and up["metadata"] == {"dir": "data/finetune/models"}


def test_fetch_destination_stays_in_data():
    assert fetch.destination("a.pt", "data/finetune/models") == (ROOT / "data/finetune/models/a.pt").resolve()
    assert fetch.destination("a.pt", "../elsewhere") is None
    assert fetch.destination("a.pt", "src") is None
    assert fetch.destination("a.pt", None) is None


def test_requirements_come_from_pyproject():
    names = {launch.package_name(r) for r in launch.requirements()}
    assert {"chronos-forecasting", "tfc-t0", "tirex-2", "peft", "clearml", "pandas"} <= names


def test_finetune_overrides_only_non_defaults():
    pairs = dict(launch.finetune_overrides("t0", "both", ["--batch-size", "8", "--lrs", "1e-4", "5e-4"]))
    assert pairs == {"model": "t0", "batch_size": "8", "lrs": "[0.0001, 0.0005]"}
    assert dict(launch.finetune_overrides("chronos2", "wind", [])) == {"model": "chronos2", "tech": "wind"}
    with pytest.raises(SystemExit):
        launch.finetune_overrides("t0", "both", ["--no-such-flag"])


def test_zeroshot_overrides_only_non_defaults():
    pairs = dict(launch.zeroshot_overrides("tirex2", ["--covariates", "yes", "--batch-size", "64"]))
    assert pairs == {"model": "tirex2", "covariates": "yes", "batch_size": "64"}
    assert set(launch.REMOTE_SCRIPTS) == {"finetune", "zeroshot", "lgbm", "transfer", "replay"}
