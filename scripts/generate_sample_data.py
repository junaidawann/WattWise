"""Generate the SYNTHETIC hourly meter log used in the demo (data/raw/meter_log_raw.csv).

Real smart-meter exports are not publicly available for Pakistani homes, so this
script simulates one realistic household (the 'Summer AC home' preset) for
1 May - 12 June 2026 and then deliberately damages the file the way real exports
are damaged, so the cleaning pipeline has something real to do:

  * two timestamp formats (ISO and dd/mm/yyyy)
  * duplicated rows, a 6-hour meter outage (missing rows), blank and 'ERR' readings
  * negative readings and impossible spikes (999 kWh)

Run:  python scripts/generate_sample_data.py
The output is deterministic (fixed random seed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "meter_log_raw.csv"
SEED = 7


def simulate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    hours = pd.date_range("2026-05-01 00:00", "2026-06-12 23:00", freq="h")
    kw = np.zeros(len(hours))
    day_index = (hours.normalize() - hours[0].normalize()).days.to_numpy()
    hod = hours.hour.to_numpy()
    weekend = hours.dayofweek.to_numpy() >= 5
    heat = 0.95 + 0.20 * day_index / day_index.max()          # May -> June gets hotter

    kw += 0.15 + 0.03                                          # fridge + router, always on
    kw += 0.30 * heat                                          # fans
    kw += np.where((hod >= 18) | (hod == 0), 0.12, 0.0)        # lights
    kw += np.where((hod >= 20) & (hod < 23), 0.10, 0.0)        # TV
    ac_on = ((hod >= 21) | (hod < 1)) | ((hod >= 2) & (hod < 6))
    kw += np.where(ac_on, 1.2 * heat, 0.0)                     # AC two night blocks
    kw += np.where(weekend & (hod >= 14) & (hod < 17), 1.2 * heat, 0.0)   # weekend afternoon AC
    kw += np.where((hod == 7) | (hod == 18), 0.75, 0.0)        # water pump
    kw += np.where((hod == 10) | (hod == 11), 0.30, 0.0)       # washing machine (part hours)
    kw += np.where(hod == 21, 0.5, 0.0)                        # iron (half hour)
    kw += np.where((hod >= 8) & (hod < 22), 0.12, 0.0)         # kitchen, chargers, misc
    kw *= rng.normal(1.0, 0.08, len(hours)).clip(0.7, 1.3)     # behaviour noise
    outage = np.isin(hod, [7, 11, 15, 23])                     # medium-loss feeder
    kw[outage] = 0.0
    return pd.DataFrame({"timestamp": hours, "kwh": kw.round(3)})


def damage(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    df = df.copy()
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    df["kwh"] = df["kwh"].astype(object)
    n = len(df)
    slash = rng.choice(n, size=n // 6, replace=False)          # second timestamp format
    df.loc[slash, "timestamp"] = pd.to_datetime(df.loc[slash, "timestamp"]).dt.strftime("%d/%m/%Y %H:%M")
    blank = rng.choice(n, size=18, replace=False)
    df.loc[blank, "kwh"] = ""
    df.loc[rng.choice(n, size=4, replace=False), "kwh"] = "ERR"
    df.loc[rng.choice(n, size=5, replace=False), "kwh"] = -0.4
    df.loc[rng.choice(n, size=4, replace=False), "kwh"] = 999.0
    gap = df.index[(df["timestamp"] >= "2026-05-20 08:00") & (df["timestamp"] <= "2026-05-20 13:00")]
    df = df.drop(index=gap)                                    # meter offline for 6 hours
    dupes = df.sample(12, random_state=SEED)
    df = pd.concat([df, dupes]).sort_index(kind="stable")
    bad = pd.DataFrame({"timestamp": ["not a date", "2026-13-40 25:00"], "kwh": [0.5, 0.4]})
    return pd.concat([df, bad], ignore_index=True)


if __name__ == "__main__":
    clean = simulate()
    june = clean[clean["timestamp"] >= "2026-06-01"]["kwh"].sum()
    raw = damage(clean)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(OUT, index=False)
    print(f"Wrote {len(raw)} rows to {OUT}")
    print(f"True units 1-12 June: {june:.1f} kWh; true daily mean (June): {june / 12:.2f} kWh")
