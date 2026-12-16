"""The one-command rebuild, with every download and build step replaced by a fake."""

from datetime import date
from pathlib import Path

import pytest

from rfl import rebuild
from rfl.ingest import capacity, mastr, openmeteo

TODAY = date(2026, 12, 16)


def test_steps_run_in_order_and_report(monkeypatch):
    calls = []
    monkeypatch.setattr(rebuild, "STEPS", [(n, lambda o, n=n: calls.append(n) or f"{n} ok") for n in ("a", "b", "c")])
    steps = rebuild.run(rebuild.Options())
    assert calls == ["a", "b", "c"] and [s.summary for s in steps] == ["a ok", "b ok", "c ok"]


def test_first_failure_stops_and_names_the_step(monkeypatch):
    calls = []

    def boom(opts):
        raise ValueError("no network")

    monkeypatch.setattr(rebuild, "STEPS", [("a", lambda o: calls.append("a") or ""), ("b", boom), ("c", lambda o: calls.append("c") or "")])
    with pytest.raises(rebuild.RebuildError, match="step b failed: ValueError: no network"):
        rebuild.run(rebuild.Options())
    assert calls == ["a"]


def test_main_returns_1_on_failure(monkeypatch):
    def stop(opts):
        raise rebuild.RebuildError("budget")

    monkeypatch.setattr(rebuild, "STEPS", [("a", stop)])
    assert rebuild.main([]) == 1
    monkeypatch.setattr(rebuild, "STEPS", [("a", lambda o: "fine")])
    assert rebuild.main(["--offline"]) == 0


def test_offline_skips_the_downloads(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("downloaded while offline")

    monkeypatch.setattr(rebuild.smard, "sync", no_network)
    monkeypatch.setattr(openmeteo, "sync", no_network)
    opts = rebuild.Options(offline=True)
    assert rebuild.step_smard(opts) == "offline: skipped" and rebuild.step_openmeteo(opts) == "offline: skipped"


def test_openmeteo_budget_stop_is_reported(monkeypatch):
    monkeypatch.setattr(openmeteo, "sync", lambda *a, **k: openmeteo.SyncReport(stopped="daily budget used"))
    with pytest.raises(rebuild.RebuildError, match="daily budget used. Run again later"):
        rebuild.step_openmeteo(rebuild.Options(today=TODAY))


def test_openmeteo_fills_gaps_after_the_sync(monkeypatch):
    seen = {}
    monkeypatch.setattr(openmeteo, "sync", lambda *a, **k: openmeteo.SyncReport())
    monkeypatch.setattr(openmeteo, "load", lambda **k: "points")
    monkeypatch.setattr(openmeteo, "missing_days", lambda pts: {("TenneT", "kiel"): [TODAY]})

    def fill(client, store, missing):
        seen["offset"], seen["missing"] = store.offset, missing
        return openmeteo.SyncReport()

    monkeypatch.setattr(openmeteo, "fill", fill)
    assert "for 1 points with gaps: 0 files downloaded, 0 already stored" in rebuild.step_openmeteo(rebuild.Options(today=TODAY))
    assert seen == {"offset": openmeteo.FALLBACK, "missing": {("TenneT", "kiel"): [TODAY]}}


@pytest.fixture
def fake_mastr(monkeypatch):
    """A MaStR world in the test folder: record downloads, extracts and capacity builds."""
    log = []
    monkeypatch.setattr(mastr, "latest_export_url", lambda s: "https://example.org/Gesamtdatenexport_20261216_26.2.zip")

    def download(url, session=None):
        log.append("download")
        p = mastr.RAW_DIR / url.rsplit("/", 1)[1]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"zip")
        return p

    def extract(zip_path):
        log.append("extract")
        d = mastr.OUT_DIR / f"{mastr.export_date(zip_path):%Y%m%d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "units.parquet").write_bytes(b"")
        return d / "units.parquet"

    monkeypatch.setattr(mastr, "download", download)
    monkeypatch.setattr(mastr, "extract", extract)
    monkeypatch.setattr(capacity, "build", lambda export: log.append(f"capacity {export}"))
    return log


def stored_export(day: str, extracted: bool = True) -> None:
    z = mastr.RAW_DIR / f"Gesamtdatenexport_{day}_26.2.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    z.write_bytes(b"zip")
    if extracted:
        (mastr.OUT_DIR / day).mkdir(parents=True, exist_ok=True)
        (mastr.OUT_DIR / day / "units.parquet").write_bytes(b"")


def test_mastr_from_nothing_downloads_extracts_and_builds(fake_mastr):
    summary = rebuild.step_mastr(rebuild.Options(today=TODAY))
    assert fake_mastr == ["download", "extract", "capacity 20261216"]
    assert "downloaded Gesamtdatenexport_20261216_26.2.zip" in summary


def test_mastr_keeps_a_recent_export(fake_mastr):
    stored_export("20261212")
    summary = rebuild.step_mastr(rebuild.Options(today=TODAY))
    assert fake_mastr == ["capacity 20261212"] and "4 days old" in summary


def test_mastr_downloads_when_the_export_is_old(fake_mastr):
    stored_export("20261201")
    rebuild.step_mastr(rebuild.Options(today=TODAY, mastr_max_age_days=7))
    assert fake_mastr == ["download", "extract", "capacity 20261216"]


def test_mastr_extracts_a_stored_but_unextracted_export(fake_mastr):
    stored_export("20261215", extracted=False)
    rebuild.step_mastr(rebuild.Options(today=TODAY, offline=True))
    assert fake_mastr == ["extract", "capacity 20261215"]


def test_mastr_offline_without_any_export_fails(fake_mastr):
    with pytest.raises(rebuild.RebuildError, match="no Marktstammdatenregister export"):
        rebuild.step_mastr(rebuild.Options(today=TODAY, offline=True))


def test_build_errors_become_rebuild_errors(monkeypatch):
    def fail(end=None):
        raise rebuild.build.BuildError("checks failed")

    monkeypatch.setattr(rebuild.build, "build", fail)
    with pytest.raises(rebuild.RebuildError, match="checks failed"):
        rebuild.step_build(rebuild.Options())


def test_tests_run_outside_the_project():
    assert not Path("data").exists()
