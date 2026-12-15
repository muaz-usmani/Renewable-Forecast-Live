import pandas as pd

from rfl.core.report import render, training


def frames():
    rows = []
    for split in ("val", "test"):
        for model, crps in (("lightgbm", 0.04), ("chronos2_cov", 0.05), ("persistence", 0.11)):
            rows.append({"split": split, "model": model, "asset_type": "pv", "site": "SunA", "crps": crps,
                         "nrmse": 2 * crps, "n_forecasts": 300, "n_sites": 1})
    df = pd.DataFrame(rows)
    return df.drop(columns=["site", "n_forecasts"]), df.drop(columns="n_sites")


def test_training_labels():
    assert training("persistence", "val") == "none"
    assert training("chronos2_cov", "test") == "zero-shot"
    assert training("lightgbm", "val") == "trained on 2023, rounds tuned on 2024"
    assert training("lightgbm", "test") == "trained on 2023–2024"
    assert training("unknown_model", "val") == "?"


def test_aggregates_first_and_per_site_last():
    text = render(*frames())
    assert "| Model | Training | Weather inputs | CRPS % | nRMSE % |" in text
    assert "| Chronos-2 | zero-shot | yes | 5.00 | 10.00 |" in text
    per_site = text.index("## Per site")
    assert text.index("## Validation (2024)") < text.index("## Test (2025)") < per_site
    assert text.index("### Validation (2024), solar") > per_site
    assert "| SunA | 4.00 / 8.00 | 5.00 / 10.00 | 11.00 / 22.00 | 300 |" in text


def test_aliases_numbered_by_technology():
    from rfl.core.report import make_aliases

    meta = {"sites": [{"site": "Zeta", "asset_type": "pv"}, {"site": "Alpha", "asset_type": "pv"},
                      {"site": "Gamma", "asset_type": "wind"}]}
    assert make_aliases(meta) == {"Alpha": "PV1", "Zeta": "PV2", "Gamma": "W1"}


def test_anonymize_replaces_names_and_refuses_unknown_sites():
    import pytest

    from rfl.core.report import anonymize

    _, sites = frames()
    out = anonymize(sites, {"SunA": "PV1"})
    assert set(out["site"]) == {"PV1"} and "SunA" not in render(frames()[0], out)
    with pytest.raises(ValueError, match="no alias"):
        anonymize(sites, {})
