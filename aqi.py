from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

MIN_POLLUTANTS = 3
PARTICULATES = {"PM2.5", "PM10"}


@dataclass(frozen=True)
class Category:
    name: str
    low: int
    high: int
    color: str
    health_impact: str


CATEGORIES: list[Category] = [
    Category("Good", 0, 50, "#00B050", "Minimal impact."),
    Category("Satisfactory", 51, 100, "#92D050",
             "Minor breathing discomfort for sensitive people."),
    Category("Moderate", 101, 200, "#E6C700",
             "Breathing discomfort for people with lung or heart disease, children and older adults."),
    Category("Poor", 201, 300, "#FF9900",
             "Breathing discomfort for most people on prolonged exposure."),
    Category("Very Poor", 301, 400, "#FF0000",
             "Respiratory illness on prolonged exposure."),
    Category("Severe", 401, 500, "#C00000",
             "Affects healthy people and seriously impacts those with existing diseases."),
]

CATEGORY_ORDER = [c.name for c in CATEGORIES]
CATEGORY_COLORS = {c.name: c.color for c in CATEGORIES}
CATEGORY_BY_NAME = {c.name: c for c in CATEGORIES}


def categorize(aqi: float) -> str | None:
    if aqi is None or pd.isna(aqi):
        return None
    for cat in CATEGORIES:
        if aqi <= cat.high:
            return cat.name
    return CATEGORIES[-1].name


def station_aqi(readings: pd.DataFrame) -> pd.DataFrame:
    valid = readings.dropna(subset=["pollutant_avg"])
    attrs = [c for c in ["state", "city", "latitude", "longitude", "last_update"]
             if c in readings.columns]

    top = valid.loc[valid.groupby("station")["pollutant_avg"].idxmax()]
    out = top[["station", *attrs, "pollutant_avg", "pollutant_id"]].rename(
        columns={"pollutant_avg": "aqi", "pollutant_id": "prominent_pollutant"})

    stats = valid.groupby("station").agg(
        n_pollutants=("pollutant_id", "nunique"),
        has_pm=("pollutant_id", lambda s: bool(PARTICULATES & set(s))),
    )
    out = out.merge(stats, on="station")
    out["aqi_valid"] = (out["n_pollutants"] >= MIN_POLLUTANTS) & out["has_pm"]
    out["category"] = pd.Categorical(out["aqi"].map(categorize),
                                     categories=CATEGORY_ORDER, ordered=True)
    return out.drop(columns="has_pm").reset_index(drop=True)
