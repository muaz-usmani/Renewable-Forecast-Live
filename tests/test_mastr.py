"""Marktstammdatenregister export: parsing, zones and download, on tiny synthetic files."""

import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from rfl.ingest import mastr

FIFTY, AMPRION, TENNET = "1000001", "1000010", "1001564"


def xml(root, tag, rows):
    """An export file: UTF-16 XML with one <tag> element per row dict."""
    fields = ("".join(f"<{k}>{v}</{k}>" for k, v in r.items() if v is not None) for r in rows)
    body = "".join(f"<{tag}>{f}</{tag}>" for f in fields)
    return f"<?xml version='1.0' encoding='UTF-16'?><{root}>{body}</{root}>".encode("utf-16")


def unit(n, kw, location=None, zone=None, municipality="01001000", commissioned="2024-05-01", registered="2024-05-10", status="35", **extra):
    return {"EinheitMastrNummer": f"SEE{n}", "LokationMaStRNummer": location, "VorlaeufigeRegelzonenDerEinheit": zone,
            "Nettonennleistung": kw, "Bruttoleistung": kw, "Inbetriebnahmedatum": commissioned, "Registrierungsdatum": registered,
            "EinheitBetriebsstatus": status, "EinheitSystemstatus": "472", "Gemeindeschluessel": municipality, **extra}


def point(location, zone, kw):
    return {"NetzanschlusspunktMastrNummer": f"SAN{location}", "LokationMaStRNummer": location, "RegelzoneNetzanschlusspunkt": zone,
            "Nettoengpassleistung": kw}


# ---------------------------------------------------------------- parsing


def test_parse_units_solar():
    data = xml("EinheitenSolar", "EinheitSolar", [unit(1, "9.900", location="SEL1", status="38", DatumEndgueltigeStilllegung="2025-02-03"),
                                                  unit(2, "4.000")])
    df = mastr.parse_units(io.TextIOWrapper(io.BytesIO(data), encoding="utf-16"), "EinheitSolar", "solar")
    assert df["unit"].tolist() == ["SEE1", "SEE2"]
    assert df["net_kw"].tolist() == [9.9, 4.0]
    assert df["status"].tolist() == ["decommissioned", "operating"]
    assert df["decommissioned"].iloc[0] == pd.Timestamp("2025-02-03") and pd.isna(df["decommissioned"].iloc[1])
    assert set(df["technology"]) == {"solar"}
    assert df["location"].iloc[0] == "SEL1" and pd.isna(df["location"].iloc[1])


def test_parse_units_wind_on_and_offshore():
    data = xml("EinheitenWind", "EinheitWind", [unit(1, "3000", WindAnLandOderAufSee="888"), unit(2, "9000", WindAnLandOderAufSee="889")])
    df = mastr.parse_units(io.TextIOWrapper(io.BytesIO(data), encoding="utf-16"), "EinheitWind", None)
    assert df["technology"].tolist() == ["wind_onshore", "wind_offshore"]


def test_parse_connection_points_keeps_known_zones():
    data = xml("Netzanschlusspunkte", "Netzanschlusspunkt", [point("SEL1", TENNET, "10"), point("SEL2", "999", "5"), point("SEL3", None, "5")])
    df = mastr.parse_connection_points(io.TextIOWrapper(io.BytesIO(data), encoding="utf-16"))
    assert df.values.tolist() == [["SEL1", "TenneT", 10.0]]


# ---------------------------------------------------------------- zones


def test_single_zone():
    assert mastr.single_zone(FIFTY) == "50Hertz"
    assert mastr.single_zone(f"{FIFTY} {FIFTY}") == "50Hertz"
    assert mastr.single_zone(f"{FIFTY} {AMPRION}") is None
    assert mastr.single_zone(None) is None and mastr.single_zone(float("nan")) is None


def test_assign_zones_in_order_of_preference():
    units = pd.DataFrame({
        "unit": ["a", "b", "c", "d", "e"],
        "location": ["L1", "L2", None, None, None],
        "zone_unit": [AMPRION, None, AMPRION, None, None],
        "municipality": ["m1", "m1", "m1", "m1", "m2"],
        "net_kw": [10.0, 10.0, 5.0, 1.0, 1.0],
    })
    points = pd.DataFrame({"location": ["L1", "L2", "L2"], "zone": ["TenneT", "50Hertz", "Amprion"], "kw": [1.0, 2.0, 9.0]})
    out = mastr.assign_zones(units, points).set_index("unit")
    assert out.loc["a", "zone"] == "TenneT" and out.loc["a", "zone_source"] == "connection_point"  # beats the unit's own zone
    assert out.loc["b", "zone"] == "Amprion"  # the larger connection point
    assert out.loc["c", "zone"] == "Amprion" and out.loc["c", "zone_source"] == "unit"
    assert out.loc["d", "zone"] == "Amprion" and out.loc["d", "zone_source"] == "municipality"  # m1: Amprion 15 kW, TenneT 10 kW
    assert pd.isna(out.loc["e", "zone"]) and pd.isna(out.loc["e", "zone_source"])


def test_extract_end_to_end(tmp_path):
    zip_path = tmp_path / "Gesamtdatenexport_20261216_26.2.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("EinheitenSolar_1.xml", xml("EinheitenSolar", "EinheitSolar", [unit(1, "10", location="SEL1")]))
        z.writestr("EinheitenSolar_2.xml", xml("EinheitenSolar", "EinheitSolar", [unit(2, "20", zone=TENNET)]))
        z.writestr("EinheitenWind.xml", xml("EinheitenWind", "EinheitWind", [unit(3, "3000", location="SEL3", WindAnLandOderAufSee="888")]))
        z.writestr("Netzanschlusspunkte_1.xml", xml("Netzanschlusspunkte", "Netzanschlusspunkt", [point("SEL1", FIFTY, "10"), point("SEL3", AMPRION, "3000")]))
        z.writestr("Katalogwerte.xml", b"")
    dest = mastr.extract(zip_path, tmp_path / "out", workers=1)
    assert dest == tmp_path / "out" / "20261216" / "units.parquet"
    u = mastr.load_units(tmp_path / "out").set_index("unit")
    assert u.loc[["SEE1", "SEE2", "SEE3"], "zone"].tolist() == ["50Hertz", "TenneT", "Amprion"]
    assert u.loc["SEE3", "technology"] == "wind_onshore"


def test_export_names():
    assert mastr.export_date(mastr.Path("Gesamtdatenexport_20261216_26.2.zip")) == date(2026, 12, 16)
    with pytest.raises(ValueError):
        mastr.export_date(mastr.Path("other.zip"))


# ---------------------------------------------------------------- download


class Resp:
    def __init__(self, status, body, error=None):
        self.status_code, self.body, self.error = status, body, error

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def iter_content(self, n):
        yield self.body
        if self.error:
            raise self.error


class Session:
    """Holds one file; the first request breaks off after `cut` bytes, later ones honour Range."""

    def __init__(self, payload, cut):
        self.payload, self.cut, self.headers, self.ranges = payload, cut, {}, []

    def get(self, url, headers=None, stream=True, timeout=None):
        rng = (headers or {}).get("Range")
        self.ranges.append(rng)
        if rng is None:
            return Resp(200, self.payload[: self.cut], mastr.requests.ConnectionError("reset"))
        start = int(rng.split("=")[1].rstrip("-"))
        return Resp(206, self.payload[start:])


def zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.txt", "hello")
    return buf.getvalue()


def test_download_resumes_after_a_reset(tmp_path):
    s = Session(zip_bytes(), cut=7)
    dest = mastr.download("https://example.org/Gesamtdatenexport_20261216_26.2.zip", tmp_path, session=s, sleep=lambda _: None)
    assert dest == tmp_path / "Gesamtdatenexport_20261216_26.2.zip"
    assert dest.read_bytes() == s.payload
    assert s.ranges == [None, "bytes=7-"]
    assert not list(tmp_path.glob("*.part"))


def test_download_refuses_a_broken_zip(tmp_path):
    s = Session(b"not a zip at all", cut=100)
    s.get = lambda url, headers=None, stream=True, timeout=None: Resp(200, b"not a zip at all")
    with pytest.raises(zipfile.BadZipFile):
        mastr.download("https://example.org/Gesamtdatenexport_20261216_26.2.zip", tmp_path, session=s, sleep=lambda _: None)
    assert not (tmp_path / "Gesamtdatenexport_20261216_26.2.zip").exists()
