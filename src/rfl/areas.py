"""The four German transmission-grid areas and the weather points in each (docs/plan.md 3.3, v1).

Each area is described by points spread over it; the area's weather is their mean.
They are towns, chosen for spread, not for where solar and wind capacity is: v2 weights
points by the installed capacity near them (Marktstammdatenregister).

The areas follow the transmission system operators:
- 50Hertz: Berlin, Brandenburg, Hamburg, Mecklenburg-Vorpommern, Saxony, Saxony-Anhalt, Thuringia
- TenneT: Schleswig-Holstein, Bremen, most of Lower Saxony, northern and eastern Hesse, most of Bavaria
- Amprion: North Rhine-Westphalia, Rhineland-Palatinate, Saarland, south-west Lower Saxony, Bavarian Swabia
- TransnetBW: Baden-Württemberg
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    name: str
    lat: float
    lon: float


def _points(*rows: tuple[str, float, float]) -> tuple[Point, ...]:
    return tuple(Point(*r) for r in rows)


AREAS: dict[str, tuple[Point, ...]] = {
    "50Hertz": _points(
        ("hamburg", 53.55, 9.99),
        ("rostock", 54.09, 12.13),
        ("stralsund", 54.31, 13.09),
        ("schwerin", 53.63, 11.41),
        ("neubrandenburg", 53.56, 13.26),
        ("perleberg", 53.07, 11.86),
        ("stendal", 52.61, 11.86),
        ("berlin", 52.52, 13.40),
        ("frankfurt_oder", 52.35, 14.55),
        ("magdeburg", 52.13, 11.63),
        ("cottbus", 51.76, 14.33),
        ("halle", 51.48, 11.97),
        ("leipzig", 51.34, 12.37),
        ("dresden", 51.05, 13.74),
        ("erfurt", 50.98, 11.03),
        ("chemnitz", 50.83, 12.92),
    ),
    "TenneT": _points(
        ("flensburg", 54.78, 9.44),
        ("husum", 54.48, 9.05),
        ("kiel", 54.32, 10.13),
        ("cuxhaven", 53.86, 8.69),
        ("emden", 53.37, 7.21),
        ("oldenburg", 53.14, 8.21),
        ("bremen", 53.08, 8.80),
        ("lueneburg", 53.25, 10.41),
        ("hannover", 52.37, 9.74),
        ("braunschweig", 52.27, 10.52),
        ("goettingen", 51.54, 9.93),
        ("kassel", 51.31, 9.48),
        ("wuerzburg", 49.79, 9.95),
        ("bayreuth", 49.95, 11.58),
        ("nuernberg", 49.45, 11.08),
        ("regensburg", 49.01, 12.10),
        ("ingolstadt", 48.76, 11.42),
        ("passau", 48.57, 13.43),
        ("muenchen", 48.14, 11.58),
        ("rosenheim", 47.86, 12.12),
    ),
    "Amprion": _points(
        ("osnabrueck", 52.28, 8.05),
        ("muenster", 51.96, 7.63),
        ("bielefeld", 52.02, 8.53),
        ("paderborn", 51.72, 8.75),
        ("dortmund", 51.51, 7.47),
        ("duesseldorf", 51.23, 6.78),
        ("koeln", 50.94, 6.96),
        ("aachen", 50.78, 6.08),
        ("siegen", 50.87, 8.02),
        ("koblenz", 50.36, 7.59),
        ("trier", 49.75, 6.64),
        ("mainz", 50.00, 8.27),
        ("kaiserslautern", 49.44, 7.77),
        ("saarbruecken", 49.24, 6.99),
        ("augsburg", 48.37, 10.90),
    ),
    "TransnetBW": _points(
        ("mannheim", 49.49, 8.47),
        ("heilbronn", 49.14, 9.22),
        ("schwaebisch_hall", 49.11, 9.74),
        ("karlsruhe", 49.01, 8.40),
        ("aalen", 48.84, 10.09),
        ("stuttgart", 48.78, 9.18),
        ("tuebingen", 48.52, 9.06),
        ("offenburg", 48.47, 7.94),
        ("ulm", 48.40, 9.99),
        ("villingen_schwenningen", 48.06, 8.46),
        ("freiburg", 47.99, 7.85),
        ("ravensburg", 47.78, 9.61),
        ("konstanz", 47.66, 9.18),
    ),
}


def centre(area: str) -> tuple[float, float]:
    """Mean latitude and longitude of an area's points (v1 stand-in for the capacity-weighted centre)."""
    pts = AREAS[area]
    return sum(p.lat for p in pts) / len(pts), sum(p.lon for p in pts) / len(pts)


def all_points() -> list[tuple[str, Point]]:
    return [(area, p) for area, pts in AREAS.items() for p in pts]
