"""The transfer test with a stand-in model: saved weights are loaded and predict both years."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from synthetic import build  # noqa: E402

from rfl.backtest import transfer  # noqa: E402
from rfl.core.finetune import models  # noqa: E402
from rfl.core.finetune.models import FineTunable  # noqa: E402


class Shift(FineTunable):
    """Stand-in model: predicts its trained bias for every step and quantile."""

    name, display_name, checkpoint, targets = "chronos2", "Shift", "-", ["bias"]

    def reset(self):
        self.net = torch.nn.Linear(1, 1)
        for n, p in self.net.named_parameters():
            p.requires_grad = n == "bias"
        self.n_trainable = 1

    @property
    def module(self):
        return self.net

    def adapter(self):
        bias = float(self.net.bias.item())

        class A:
            def predict(self, batch):
                return np.full((len(batch), batch.times.shape[1], 9), bias, dtype=np.float32)

        return A()


def test_transfer_predicts_both_years_with_the_saved_weights(tmp_path, monkeypatch):
    monkeypatch.setitem(models.MODELS, "chronos2", Shift)
    series, forecasts = build("2024-01-01", "2025-01-31")
    monkeypatch.setattr("rfl.core.dataset.load_benchmark", lambda _: (series, forecasts, {"weather_columns": {}}))
    files = {}
    for tech, bias in (("pv", 0.3), ("wind", 0.6)):
        m = Shift("cpu")
        with torch.no_grad():
            m.net.bias.fill_(bias)
        files[tech] = m.save(tmp_path / f"chronos2_{tech}_refit.pt", technology=tech, covariates=["cloud_cover", "solar_elevation"])
    args = transfer.build_parser().parse_args(["--model", "chronos2", "--out", str(tmp_path / "pred"), "--device", "cpu"])
    saved = []
    transfer.run(args, weights=lambda t: files[t], source=lambda t: {"clearml_task": f"task-{t}"}, saved=saved.append)

    for split in ("val", "test"):
        pred = pd.read_parquet(tmp_path / "pred" / f"chronos2_transfer_cov_{split}.parquet")
        by_site = pred.groupby("site")["q50"].unique()
        assert np.allclose(by_site["SunA"], 0.3) and np.allclose(by_site["WindB"], 0.6)
        n = int((forecasts.scored & (forecasts.split == split)).sum())
        assert len(pred) == 96 * n
    info = json.loads((tmp_path / "pred" / "chronos2_transfer_cov_val.json").read_text())
    pv = info["technologies"]["pv"]
    assert pv["weights"]["clearml_task"] == "task-pv" and len(pv["weights"]["sha256"]) == 64
    assert pv["covariates_trained_with"] == ["cloud_cover", "solar_elevation"]
    assert pv["covariates_in_both"] == ["solar_elevation"]
    assert len(saved) == 4


def test_a_model_of_the_wrong_technology_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(models.MODELS, "chronos2", Shift)
    series, forecasts = build("2024-01-01", "2024-02-29")
    monkeypatch.setattr("rfl.core.dataset.load_benchmark", lambda _: (series, forecasts, {"weather_columns": {}}))
    path = Shift("cpu").save(tmp_path / "w.pt", technology="wind", covariates=[])
    args = transfer.build_parser().parse_args(["--model", "chronos2", "--out", str(tmp_path), "--device", "cpu"])
    with pytest.raises(ValueError, match="wind model, not pv"):
        transfer.run(args, weights=lambda t: path, source=lambda t: {})
