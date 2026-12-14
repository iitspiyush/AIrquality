import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aqi


@pytest.mark.parametrize("value, expected", [
    (0, "Good"), (50, "Good"), (51, "Satisfactory"), (100, "Satisfactory"),
    (101, "Moderate"), (200, "Moderate"), (201, "Poor"), (300, "Poor"),
    (301, "Very Poor"), (400, "Very Poor"), (401, "Severe"), (500, "Severe"), (650, "Severe"),
])
def test_categorize_cpcb_bands(value, expected):
    assert aqi.categorize(value) == expected


def test_categorize_missing():
    assert aqi.categorize(float("nan")) is None


def _readings(rows):
    return pd.DataFrame(rows, columns=["station", "state", "city", "pollutant_id", "pollutant_avg"])


def test_station_aqi_takes_highest_sub_index():
    df = _readings([
        ("A", "S", "C", "PM10", 120), ("A", "S", "C", "NO2", 40), ("A", "S", "C", "CO", 210),
    ])
    out = aqi.station_aqi(df).iloc[0]
    assert out["aqi"] == 210
    assert out["prominent_pollutant"] == "CO"
    assert out["category"] == "Poor"
    assert out["aqi_valid"]


def test_validity_needs_three_pollutants_and_particulates():
    df = _readings([
        ("two", "S", "C", "PM2.5", 80), ("two", "S", "C", "NO2", 30),
        ("nopm", "S", "C", "NO2", 30), ("nopm", "S", "C", "SO2", 20), ("nopm", "S", "C", "CO", 25),
        ("ok", "S", "C", "PM2.5", 80), ("ok", "S", "C", "NO2", 30), ("ok", "S", "C", "SO2", 10),
    ])
    valid = aqi.station_aqi(df).set_index("station")["aqi_valid"]
    assert not valid["two"]
    assert not valid["nopm"]
    assert valid["ok"]


def test_missing_readings_are_ignored():
    df = _readings([
        ("A", "S", "C", "PM10", None), ("A", "S", "C", "NO2", 40),
        ("A", "S", "C", "SO2", 10), ("A", "S", "C", "PM2.5", 60),
    ])
    out = aqi.station_aqi(df).iloc[0]
    assert out["aqi"] == 60 and out["n_pollutants"] == 3
