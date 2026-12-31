"""Data wrangling & consumption profiling with Pandas / NumPy.

1. clean_appliance_catalog  - messy wattage table -> clean catalog
2. clean_meter_log          - messy hourly meter export -> clean hourly series
3. add_features / profiles  - hour-of-day load profile, daily totals, peak share
4. project_month_end        - statistical extrapolation of this month's units,
                              with a 95% interval and slab-crossing probabilities
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .timeutils import interval_to_slots

# ------------------------------------------------------------ 1. catalog
_POWER_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(kw|w)?\s*$", re.IGNORECASE)
SHIFTABLE_CATEGORIES = {"Laundry", "Water", "Cleaning", "Water Heating", "Transport", "Backup"}


def parse_power(value) -> float:
    """'1.5 kW' -> 1500.0, '1500W' -> 1500.0, '200' -> 200.0 (watts). Invalid -> NaN.

    A bare number is read as watts unless it is below 20, in which case it is
    almost certainly kW (nobody types '2' meaning 2 W for a heater).
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    m = _POWER_RE.match(str(value))
    if not m:
        return float("nan")
    number = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "kw" or (unit == "" and 0 < number < 20):
        number *= 1000
    return number


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name)).strip()
    return name[:1].upper() + name[1:] if name else name


def clean_appliance_catalog(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw wattage table. Returns (clean_df, report)."""
    df = raw.copy()
    df.columns = [c.strip().lower().replace(" ", "_").replace("/", "_per_") for c in df.columns]
    report = {"rows_in": len(df)}
    df["appliance"] = df["appliance"].map(_clean_name)
    df["category"] = df["category"].fillna("Other").map(lambda c: str(c).strip().title())
    df["power_w"] = df["power"].map(parse_power)
    df["hours_per_day"] = pd.to_numeric(df["typical_hours_per_day"], errors="coerce")

    invalid = df["power_w"].isna() | (df["power_w"] <= 0)
    report["dropped_invalid_power"] = int(invalid.sum())
    df = df[~invalid].copy()

    df["key"] = df["appliance"].str.lower()
    before = len(df)
    df = (df.groupby("key", as_index=False)
            .agg(appliance=("appliance", "first"), category=("category", "first"),
                 power_w=("power_w", "median"), hours_per_day=("hours_per_day", "median")))
    report["merged_duplicates"] = before - len(df)

    missing = df["hours_per_day"].isna()
    report["filled_missing_hours"] = int(missing.sum())
    cat_median = df.groupby("category")["hours_per_day"].transform("median")
    df["hours_per_day"] = df["hours_per_day"].fillna(cat_median).fillna(df["hours_per_day"].median())

    # feature engineering
    df["daily_kwh"] = (df["power_w"] / 1000 * df["hours_per_day"]).round(3)
    df["monthly_units"] = (df["daily_kwh"] * 30).round(1)
    df["load_class"] = pd.cut(df["power_w"], bins=[0, 100, 1000, np.inf],
                              labels=["Light (<=100 W)", "Medium (100 W-1 kW)", "Heavy (>1 kW)"])
    df["shiftable_hint"] = df["category"].isin(SHIFTABLE_CATEGORIES)
    df = df.drop(columns="key").sort_values(["category", "power_w"], ascending=[True, False])
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report


# ------------------------------------------------------------ 2. meter log
_FORMATS = ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S")


def _parse_timestamps(s: pd.Series) -> pd.Series:
    parsed = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in _FORMATS:
        todo = parsed.isna()
        if not todo.any():
            break
        parsed[todo] = pd.to_datetime(s[todo].astype(str).str.strip(), format=fmt, errors="coerce")
    return parsed


@dataclass
class CleaningReport:
    rows_in: int = 0
    unparseable_timestamps: int = 0
    duplicate_timestamps: int = 0
    blank_values: int = 0
    non_numeric_values: int = 0
    negative_values: int = 0
    spikes_removed: int = 0
    missing_hours: int = 0
    interpolated: int = 0
    filled_from_profile: int = 0
    rows_out: int = 0

    def as_frame(self) -> pd.DataFrame:
        labels = {
            "rows_in": "Raw rows", "unparseable_timestamps": "Unreadable timestamps dropped",
            "duplicate_timestamps": "Duplicate timestamps dropped",
            "blank_values": "Blank readings", "non_numeric_values": "Non-numeric readings (e.g. ERR)", "negative_values": "Negative readings",
            "spikes_removed": "Impossible spikes removed", "missing_hours": "Hours missing from the log",
            "interpolated": "Short gaps interpolated (<= 3 h)",
            "filled_from_profile": "Long gaps filled from hour-of-day median",
            "rows_out": "Clean hourly rows",
        }
        return pd.DataFrame({"Step": list(labels.values()),
                             "Count": [getattr(self, k) for k in labels]})


def clean_meter_log(raw: pd.DataFrame, sanctioned_kw: float) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean an hourly meter export with columns 'timestamp' and 'kwh'.

    Returns a DataFrame indexed by hour with column 'kwh' and a CleaningReport.
    A reading is impossible if it is negative or above 3 x sanctioned load x 1 h
    (demand can briefly exceed the sanctioned load, but not triple it for a whole
    hour without the breaker tripping).
    """
    rep = CleaningReport(rows_in=len(raw))
    df = raw.rename(columns=str.lower).copy()
    if not {"timestamp", "kwh"} <= set(df.columns):
        raise ValueError("Meter log needs 'timestamp' and 'kwh' columns")
    df["timestamp"] = _parse_timestamps(df["timestamp"])
    rep.unparseable_timestamps = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.floor("h")

    raw_kwh = df["kwh"]
    df["kwh"] = pd.to_numeric(raw_kwh, errors="coerce")
    rep.blank_values = int((raw_kwh.isna() | (raw_kwh.astype(str).str.strip() == "")).sum())
    rep.non_numeric_values = int((df["kwh"].isna() & raw_kwh.notna()
                                  & (raw_kwh.astype(str).str.strip() != "")).sum())

    rep.duplicate_timestamps = int(df.duplicated("timestamp").sum())
    df = df.drop_duplicates("timestamp", keep="first").set_index("timestamp").sort_index()

    neg = df["kwh"] < 0
    rep.negative_values = int(neg.sum())
    limit = 3.0 * sanctioned_kw
    spike = df["kwh"] > limit
    rep.spikes_removed = int(spike.sum())
    df.loc[neg | spike, "kwh"] = np.nan

    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    rep.missing_hours = len(full) - len(df)
    df = df.reindex(full)
    df.index.name = "timestamp"

    before = df["kwh"].isna().sum()
    df["kwh"] = df["kwh"].interpolate(limit=3, limit_area="inside")
    rep.interpolated = int(before - df["kwh"].isna().sum())
    still = df["kwh"].isna()
    if still.any():
        hour_median = df.groupby(df.index.hour)["kwh"].transform("median")
        df.loc[still, "kwh"] = hour_median[still]
        rep.filled_from_profile = int(still.sum())
    df["kwh"] = df["kwh"].fillna(0.0).clip(lower=0)
    rep.rows_out = len(df)
    return df[["kwh"]], rep


# ------------------------------------------------------------ 3. features
def add_features(hourly: pd.DataFrame, peak_windows: dict[int, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Calendar features + peak-hour flag (NEPRA peak window of that month)."""
    df = hourly.copy()
    idx = df.index
    df["date"] = idx.date
    df["hour"] = idx.hour
    df["month"] = idx.month
    df["weekday"] = idx.day_name()
    df["is_weekend"] = idx.dayofweek >= 5
    if peak_windows:
        peak_hours = {m: {s // 2 for s in interval_to_slots(*w)} for m, w in peak_windows.items()}
        df["is_peak"] = [h in peak_hours.get(m, set()) for h, m in zip(df["hour"], df["month"])]
    else:
        df["is_peak"] = False
    return df


def hourly_profile(features: pd.DataFrame) -> pd.DataFrame:
    """Average kWh in each hour of the day (= average kW), overall / weekday / weekend."""
    overall = features.groupby("hour")["kwh"].mean()
    wd = features[~features["is_weekend"]].groupby("hour")["kwh"].mean()
    we = features[features["is_weekend"]].groupby("hour")["kwh"].mean()
    out = pd.DataFrame({"all_days": overall, "weekdays": wd, "weekends": we}).reindex(range(24))
    return out.fillna(0.0)


def daily_summary(features: pd.DataFrame) -> pd.DataFrame:
    tmp = features.assign(peak_kwh=features["kwh"] * features["is_peak"])
    daily = tmp.groupby("date").agg(kwh=("kwh", "sum"), peak_kwh=("peak_kwh", "sum"),
                                    max_hour_kwh=("kwh", "max"))
    daily.index = pd.to_datetime(daily.index)
    daily["rolling_7d"] = daily["kwh"].rolling(7, min_periods=1).mean()
    daily["peak_share"] = np.where(daily["kwh"] > 0, daily["peak_kwh"] / daily["kwh"], 0.0)
    daily["load_factor"] = np.where(daily["max_hour_kwh"] > 0,
                                    (daily["kwh"] / 24) / daily["max_hour_kwh"], 0.0)
    return daily


# ------------------------------------------------------------ 4. projection
def _normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


@dataclass
class Projection:
    cycle_start: pd.Timestamp
    as_of: pd.Timestamp
    days_elapsed: int
    remaining_days: int
    units_so_far: float
    peak_units_so_far: float
    mean_daily: float
    std_daily: float
    trend_per_day: float
    projected_units: float
    projected_units_trend: float
    low_95: float
    high_95: float
    crossing_probability: dict[int, float] = field(default_factory=dict)


def project_month_end(daily: pd.DataFrame, cycle_start: str | pd.Timestamp, cycle_days: int = 30,
                      lookback: int = 14, thresholds: list[int] | None = None) -> Projection:
    """Extrapolate this billing cycle's total units from the clean daily series.

    * units so far    = sum of complete days since cycle_start
    * mean projection = so_far + mean(last `lookback` days) x remaining days
    * trend projection= so_far + sum of a fitted straight line (np.polyfit) over remaining days
    * 95% interval    = mean projection +/- 1.96 x std x sqrt(remaining days)
      (days treated as independent; the interval widens with the days left)
    * P(cross T)      = P(total > T) under that normal approximation
    """
    cycle_start = pd.Timestamp(cycle_start).normalize()
    in_cycle = daily[daily.index >= cycle_start]
    if in_cycle.empty:
        raise ValueError("No meter data inside the current billing cycle")
    days_elapsed = len(in_cycle)
    if days_elapsed >= cycle_days:
        raise ValueError("The billing cycle is already complete")
    remaining = cycle_days - days_elapsed
    so_far = float(in_cycle["kwh"].sum())
    peak_so_far = float(in_cycle["peak_kwh"].sum())

    recent = daily["kwh"].iloc[-lookback:]
    mean = float(recent.mean())
    std = float(recent.std(ddof=1)) if len(recent) > 1 else 0.0
    x = np.arange(len(recent))
    slope, intercept = np.polyfit(x, recent.to_numpy(), 1) if len(recent) > 1 else (0.0, mean)
    future_x = np.arange(len(recent), len(recent) + remaining)
    trend_total = float(np.clip(intercept + slope * future_x, 0, None).sum())

    projected = so_far + mean * remaining
    half = 1.96 * std * math.sqrt(remaining)
    probs = {}
    for t in thresholds or []:
        sd_total = std * math.sqrt(remaining)
        if sd_total == 0:
            probs[t] = 1.0 if projected > t else 0.0
        else:
            probs[t] = 1 - _normal_cdf((t + 0.5 - projected) / sd_total)
    return Projection(cycle_start, in_cycle.index.max(), days_elapsed, remaining, so_far, peak_so_far,
                      mean, std, float(slope), projected, so_far + trend_total,
                      max(so_far, projected - half), projected + half, probs)
