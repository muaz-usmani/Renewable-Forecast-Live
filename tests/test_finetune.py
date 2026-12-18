import json

import numpy as np
import pandas as pd
import pytest
import torch
from synthetic import make_source

from rfl.core import dataset as ds
from rfl.core.finetune.examples import LOSS_STEPS, ExampleSource
from rfl.core.finetune.models import FineTunable
from rfl.core.finetune.run import Progress, fmt_duration, subset_crps, train


@pytest.fixture(scope="module")
def series():
    df, meta = make_source("2023-12-01", "2024-01-31")
    return ds.build_series(df, meta)


def test_examples_start_every_hour_and_stay_in_splits(series):
    src = ExampleSource(series, "wind", ["temperature_2m"])
    starts = src.start_rows(("train",))
    assert len(starts) > 0 and (series["step"].to_numpy()[starts] % 4 == 0).all()
    assert (series["site"].to_numpy()[starts] == "WindB").all()
    last_loss = series["split"].to_numpy()[starts + 155]
    assert set(last_loss) == {"train"}  # every loss step is in 2023
    # the last example ends exactly at 2023-12-31 23:45; hourly examples over 3 weeks of 2023
    assert series["time"].iloc[starts.max() + 155] == pd.Timestamp("2023-12-31 23:45")


def test_examples_need_context_and_loss_coverage():
    df, meta = make_source("2024-01-01", "2024-01-31")
    full = ExampleSource(ds.build_series(df, meta), "wind", ["temperature_2m"]).start_rows(("val",))
    gap = (df.site.astype(str) == "WindB") & (pd.to_datetime(df.time).dt.date == pd.Timestamp("2024-01-20").date())
    df.loc[gap, "target_kw"] = np.nan
    s = ds.build_series(df, meta)
    starts = ExampleSource(s, "wind", ["temperature_2m"]).start_rows(("val",))
    target = s["target"].to_numpy()
    loss_cov = (~np.isnan(target[starts[:, None] + np.arange(60, 156)])).mean(axis=1)
    assert (loss_cov >= 0.9).all() and len(starts) < len(full)  # a full-day gap removes the examples it spoils


def test_batch_loss_mask(series):
    src = ExampleSource(series, "pv", ["temperature_2m"])
    starts = src.start_rows(("train",))[:3]
    b = src.batch(starts)
    assert b.target.shape == (3, 672) and b.covariates.shape == (3, 1, 828) and b.future.shape == (3, 156)
    assert (b.loss_mask[:, :60] == 0).all()  # lead steps carry no loss
    night = ~series["scored_step"].to_numpy()[starts[:, None] + np.arange(156)]
    assert (b.loss_mask[night] == 0).all()  # solar night carries no loss
    assert b.loss_mask[:, 60:].sum() > 0 and LOSS_STEPS == 96


class Tiny(FineTunable):
    """Stand-in model: one trainable offset added to a constant forecast."""

    name, display_name, checkpoint, targets = "tiny", "Tiny", "-", ["bias"]

    def reset(self):
        self.net = torch.nn.Linear(1, 1)
        for n, p in self.net.named_parameters():
            p.requires_grad = n == "bias"
        self.n_trainable = 1

    @property
    def module(self):
        return self.net

    def forward(self, batch):
        x = torch.zeros(batch.future.shape[0], 156, 9)
        return x + self.net.bias


def test_train_keeps_best_step_and_stops_on_patience(series, tmp_path):
    m = Tiny("cpu")
    src = ExampleSource(series, "wind", ["temperature_2m"])
    starts = src.start_rows(("train",))
    scores = iter([0.5, 0.4, 0.3, 0.35, 0.36, 0.37, 0.38])
    progress = Progress(tmp_path, "tiny", {})
    res = train(m, src, starts, 0.01, 4, progress, "tiny", max_steps=100, evaluate=lambda: next(scores),
                eval_every=5, patience=3)
    assert res["best"]["step"] == 10 and res["best"]["crps"] == pytest.approx(0.3)
    assert res["steps"] == 25  # stopped after 3 evaluations without improvement
    status = json.loads((tmp_path / "tiny_status.json").read_text())
    assert status["current"]["best_step"] == 10 and "eta_total_at_most" in status
    assert "val CRPS" in (tmp_path / "tiny.log").read_text()


def test_restoring_best_state(series, tmp_path):
    m = Tiny("cpu")
    src = ExampleSource(series, "wind", ["temperature_2m"])
    res = train(m, src, src.start_rows(("train",)), 0.05, 4, Progress(tmp_path, "tiny", {}), "tiny",
                max_steps=20, evaluate=iter([0.2, 0.1, 0.3, 0.3, 0.3]).__next__, eval_every=5, patience=3)
    best_bias = res["best"]["state"]["bias"].item()
    assert m.net.bias.item() != best_bias
    m.load_lora_state(res["best"]["state"])
    assert m.net.bias.item() == best_bias


def test_subset_crps_weights_sites_equally(series):
    forecasts = ds.build_forecasts(series)
    f = forecasts[forecasts.scored & (forecasts.split == "val")]
    rows = ds.delivery_rows(f).ravel()
    pred = pd.DataFrame({"q10": series["target"].to_numpy()[rows]})
    for c in ["q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90"]:
        pred[c] = pred["q10"]
    assert subset_crps(pred, series, f) == pytest.approx(0.0)


def test_fmt_duration():
    assert fmt_duration(3725) == "1h02m" and fmt_duration(65) == "1m05s" and fmt_duration(float("nan")) == "unknown yet"


def test_save_and_load_finetuned(tmp_path, monkeypatch):
    from rfl.core.finetune import models

    monkeypatch.setitem(models.MODELS, "tiny", Tiny)
    m = Tiny("cpu")
    with torch.no_grad():
        m.net.bias.fill_(0.123)
    path = m.save(tmp_path / "tiny_pv_refit.pt", technology="pv", learning_rate=1e-4, steps=7, trained_on="2023-2024")
    loaded = models.load_finetuned(path, device="cpu")
    assert loaded.net.bias.item() == pytest.approx(0.123)
    assert loaded.saved["meta"]["steps"] == 7 and loaded.saved["meta"]["technology"] == "pv"
    assert loaded.saved["lora"]["target_modules"] == ["bias"]


def test_load_refuses_mismatched_layout(tmp_path, monkeypatch):
    from rfl.core.finetune import models

    monkeypatch.setitem(models.MODELS, "tiny", Tiny)
    path = Tiny("cpu").save(tmp_path / "t.pt")
    monkeypatch.setattr(Tiny, "targets", ["other"])
    with pytest.raises(ValueError, match="LoRA layout"):
        models.load_finetuned(path, device="cpu")


def test_seed_sets_lora_initialisation_and_training(series, tmp_path):
    from rfl.core.finetune.run import fresh

    m = Tiny("cpu")

    def init(seed):
        fresh(m, seed)
        return m.net.bias.item()

    assert init(1) == init(1) and init(1) != init(2)  # Tiny's bias is its random "LoRA" initialisation
    src = ExampleSource(series, "wind", ["temperature_2m"])

    def trained(seed):
        fresh(m, seed)
        train(m, src, src.start_rows(("train",)), 0.05, 4, Progress(tmp_path, "tiny", {}), "tiny", max_steps=10, seed=seed)
        return m.net.bias.item()

    assert trained(3) == trained(3) and trained(3) != trained(4)


def test_fixed_mode_trains_once_on_train_and_val(series, tmp_path, monkeypatch):
    from rfl.core.finetune import run as ft

    monkeypatch.setattr(ft, "predict_forecasts", lambda *a, **k: pd.DataFrame({"site": ["x"]}))  # Tiny has no adapter
    calls, real = [], ft.train
    monkeypatch.setattr(ft, "train", lambda *a, **k: calls.append((len(a[2]), a[3], k["max_steps"])) or real(*a, **k))
    args = ft.build_parser().parse_args(["--model", "chronos2", "--fixed-lr", "0.01", "--fixed-epochs-pv", "0.5",
                                         "--fixed-epochs-wind", "0.25", "--work", str(tmp_path)])
    meta = {"weather_columns": {"temperature_2m": {"available_for": ["pv", "wind"]}}}
    res = ft.run_tech_fixed(Tiny("cpu"), series, ds.build_forecasts(series), meta, "wind", args, Progress(tmp_path, "tiny", {}), 0)
    n = len(ExampleSource(series, "wind", ["temperature_2m"]).start_rows(("train", "val")))
    assert calls == [(n, 0.01, round(0.25 * n / 4))]  # one training, on train + val, epochs x examples / batch size
    assert res["val_pred"] is None and res["info"]["mode"] == "fixed" and res["info"]["refit_steps"] == round(0.25 * n / 4)
    saved = torch.load(tmp_path / "models" / "tiny_wind_refit.pt", weights_only=False)
    assert saved["meta"]["settings"] == "fixed" and saved["meta"]["learning_rate"] == 0.01 and saved["meta"]["technology"] == "wind"


def test_fixed_mode_needs_epochs_for_every_technology():
    from rfl.core.finetune import run as ft

    p = ft.build_parser()
    with pytest.raises(SystemExit, match="fixed-epochs-wind"):
        ft.check_fixed(p.parse_args(["--model", "chronos2", "--fixed-lr", "1e-4", "--fixed-epochs-pv", "0.1"]), ["pv", "wind"])
    ft.check_fixed(p.parse_args(["--model", "chronos2", "--fixed-lr", "1e-4", "--fixed-epochs-pv", "0.1"]), ["pv"])
    with pytest.raises(SystemExit, match="need --fixed-lr"):
        ft.check_fixed(p.parse_args(["--model", "chronos2", "--fixed-epochs-pv", "0.1"]), ["pv"])
    assert ft.fixed_steps(0.1309, 67432, 4) == 2207
