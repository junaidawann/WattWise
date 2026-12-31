import math

import numpy as np
import pandas as pd
import pytest

from tests.conftest import ROOT
from wattwise.data_wrangling import (add_features, clean_appliance_catalog, clean_meter_log, daily_summary,
                                     hourly_profile, parse_power, project_month_end)


@pytest.mark.parametrize("raw,watts", [("1.5 kW", 1500), ("1500W", 1500), (" 2000w ", 2000), ("200", 200),
                                       ("2", 2000), ("0.35 kW", 350), ("-500 W", -500)])
def test_parse_power(raw, watts):
    assert parse_power(raw) == pytest.approx(watts)


@pytest.mark.parametrize("raw", [None, float("nan"), "", "lots", "1.5 kVA"])
def test_parse_power_invalid(raw):
    assert math.isnan(parse_power(raw))


def test_catalog_cleaning():
    raw = pd.read_csv(ROOT / "data" / "raw" / "appliance_catalog_raw.csv")
    clean, rep = clean_appliance_catalog(raw)
    assert rep["dropped_invalid_power"] == 3          # missing, negative, zero
    assert rep["merged_duplicates"] == 2              # AC and iron listed twice
    assert rep["filled_missing_hours"] == 2
    assert clean["power_w"].gt(0).all() and clean["hours_per_day"].notna().all()
    assert clean["appliance"].str.lower().is_unique
    ac = clean[clean["appliance"] == "Air Conditioner (1.5 ton inverter)"].iloc[0]
    assert ac["power_w"] == 1200 and ac["daily_kwh"] == pytest.approx(9.6)


def small_log():
    ts = pd.date_range("2026-06-01", periods=48, freq="h")
    df = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M"), "kwh": [1.0] * 48}).astype(object)
    df.loc[5, "timestamp"] = "01/06/2026 05:00"     # second format, same hour
    df.loc[10, "kwh"] = -1                           # negative
    df.loc[11, "kwh"] = 999                          # spike
    df.loc[12, "kwh"] = "ERR"                        # text
    df = df.drop(index=[30, 31])                     # 2-hour gap
    df = pd.concat([df, df.iloc[[0]]])               # duplicate row
    df.loc[len(df) + 100] = ["garbage", 1.0]
    return df


def test_meter_cleaning():
    clean, rep = clean_meter_log(small_log(), sanctioned_kw=3)
    assert rep.unparseable_timestamps == 1
    assert rep.duplicate_timestamps == 1
    assert rep.negative_values == 1 and rep.spikes_removed == 1 and rep.non_numeric_values == 1
    assert rep.missing_hours == 2
    assert len(clean) == 48 and clean.index.is_monotonic_increasing
    assert clean["kwh"].between(0, 9).all()
    assert clean["kwh"].sum() == pytest.approx(48.0)   # every repaired hour back to 1.0 by interpolation


def test_meter_cleaning_needs_columns():
    with pytest.raises(ValueError):
        clean_meter_log(pd.DataFrame({"time": [], "value": []}), 3)


def test_features_profile_and_projection(book):
    hours = pd.date_range("2026-06-01", "2026-06-20 23:00", freq="h")
    clean = pd.DataFrame({"kwh": np.where(hours.hour == 20, 2.0, 0.5)}, index=hours)
    feats = add_features(clean, book.peak_windows)
    assert feats.loc[feats["hour"] == 20, "is_peak"].all()          # June peak 19-23
    assert not feats.loc[feats["hour"] == 12, "is_peak"].any()
    prof = hourly_profile(feats)
    assert prof.loc[20, "all_days"] == pytest.approx(2.0)
    daily = daily_summary(feats)
    assert daily["kwh"].iloc[0] == pytest.approx(23 * 0.5 + 2.0)
    assert daily["peak_kwh"].iloc[0] == pytest.approx(3 * 0.5 + 2.0)

    proj = project_month_end(daily, "2026-06-01", 30, thresholds=[300, 500, 600])
    per_day = 13.5
    assert proj.days_elapsed == 20 and proj.remaining_days == 10
    assert proj.units_so_far == pytest.approx(20 * per_day)
    assert proj.projected_units == pytest.approx(30 * per_day)
    assert proj.projected_units_trend == pytest.approx(30 * per_day)
    assert proj.std_daily == pytest.approx(0)
    assert proj.crossing_probability == {300: 1.0, 500: 0.0, 600: 0.0}


def test_projection_interval_widens_with_noise():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-06-01", periods=15, freq="D")
    daily = pd.DataFrame({"kwh": rng.normal(10, 2, 15), "peak_kwh": 2.0}, index=idx)
    p = project_month_end(daily, "2026-06-01", 30, lookback=15, thresholds=[300])
    assert p.low_95 < p.projected_units < p.high_95
    assert 0 < p.crossing_probability[300] < 1


def test_projection_errors():
    idx = pd.date_range("2026-06-01", periods=30, freq="D")
    daily = pd.DataFrame({"kwh": 10.0, "peak_kwh": 2.0}, index=idx)
    with pytest.raises(ValueError):
        project_month_end(daily, "2026-06-01", 30)          # cycle already complete
    with pytest.raises(ValueError):
        project_month_end(daily, "2026-08-01", 30)          # no data in cycle


def test_sample_log_end_to_end(book):
    raw = pd.read_csv(ROOT / "data" / "raw" / "meter_log_raw.csv")
    clean, rep = clean_meter_log(raw, 3.0)
    assert rep.duplicate_timestamps == 12 and rep.missing_hours == 6 and rep.unparseable_timestamps == 2
    daily = daily_summary(add_features(clean, book.peak_windows))
    p = project_month_end(daily, "2026-06-01", 30)
    assert p.days_elapsed == 12
    assert p.units_so_far == pytest.approx(292, abs=3)      # true synthetic value is 292.7
