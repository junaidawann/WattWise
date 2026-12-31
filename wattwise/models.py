"""Household energy model: Appliance, Household and OutageSchedule classes."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .timeutils import (SLOT_HOURS, SLOTS_PER_DAY, interval_to_slots, minutes_to_slots,
                        occupied_slots, parse_time, slot_to_time, time_to_slot)

CATEGORIES = ("lifeline", "protected", "unprotected")
METERS = ("standard", "tou")
PHASES = ("single", "three")


@dataclass
class Appliance:
    """One household appliance.

    shiftable=True  -> WattWise decides when it runs (washing machine, pump, iron...).
    shiftable=False -> runs at its usual time(s) every day (fridge, lights, fans);
                       it still counts toward load, units and the load limit.

    window_start / window_end : comfort window in which a run must start AND finish.
    usual_starts              : the household's current habit (used for the naive baseline;
                                for fixed appliances these are the actual run times).
    min_duration_min          : if set (and Eco mode is on) the optimizer may shorten the
                                run down to this length when that lowers the bill a lot.
    min_gap_min               : minimum rest between two runs of the same appliance.
    after                     : name of an appliance whose FIRST run must finish before this
                                appliance starts (e.g. washing machine after water pump).
    """
    name: str
    power_w: float
    duration_min: int
    window_start: str = "00:00"
    window_end: str = "24:00"
    usual_starts: list[str] = field(default_factory=list)
    runs_per_day: int = 1
    shiftable: bool = True
    min_duration_min: int | None = None
    min_gap_min: int = 0
    after: str | None = None

    def __post_init__(self):
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("Appliance name cannot be empty")
        self.power_w = float(self.power_w)
        if not 0 < self.power_w <= 20000:
            raise ValueError(f"{self.name}: power must be between 1 W and 20,000 W")
        self.duration_min = int(self.duration_min)
        if not 0 < self.duration_min <= 1440:
            raise ValueError(f"{self.name}: duration must be between 1 and 1440 minutes")
        self.runs_per_day = int(self.runs_per_day)
        if self.runs_per_day < 1:
            raise ValueError(f"{self.name}: runs per day must be at least 1")
        if self.runs_per_day * self.n_slots > SLOTS_PER_DAY:
            raise ValueError(f"{self.name}: runs x duration is longer than a day")
        if isinstance(self.usual_starts, str):
            self.usual_starts = [s for s in re.split(r"[;,\s]+", self.usual_starts) if s]
        self.usual_starts = [slot_to_time(time_to_slot(s)) for s in self.usual_starts]
        if not self.usual_starts:
            self.usual_starts = [self.window_start] * self.runs_per_day
        if len(self.usual_starts) != self.runs_per_day:
            raise ValueError(f"{self.name}: give {self.runs_per_day} usual start time(s), "
                             f"got {len(self.usual_starts)}")
        parse_time(self.window_start)
        parse_time(self.window_end)
        if self.min_duration_min in ("", 0) or self.min_duration_min is None or \
                (isinstance(self.min_duration_min, float) and np.isnan(self.min_duration_min)):
            self.min_duration_min = None
        else:
            self.min_duration_min = int(self.min_duration_min)
            if not 0 < self.min_duration_min <= self.duration_min:
                raise ValueError(f"{self.name}: minimum duration must be between 1 and the "
                                 f"normal duration ({self.duration_min} min)")
        self.min_gap_min = int(self.min_gap_min or 0)
        if self.after is not None and (str(self.after).strip() == "" or
                                       (isinstance(self.after, float) and np.isnan(self.after))):
            self.after = None
        if self.after is not None:
            self.after = str(self.after).strip()
            if self.after == self.name:
                raise ValueError(f"{self.name} cannot depend on itself")
        if self.shiftable and self.n_slots > len(self.window_slots):
            raise ValueError(f"{self.name}: a {self.duration_min}-minute run does not fit in "
                             f"the window {self.window_start}-{self.window_end}")

    # --- derived values ---------------------------------------------------
    @property
    def power_kw(self) -> float:
        return self.power_w / 1000.0

    @property
    def n_slots(self) -> int:
        return minutes_to_slots(self.duration_min)

    @property
    def min_slots(self) -> int:
        if self.min_duration_min is None:
            return self.n_slots
        return minutes_to_slots(self.min_duration_min)

    @property
    def gap_slots(self) -> int:
        return 0 if self.min_gap_min <= 0 else minutes_to_slots(self.min_gap_min)

    @property
    def window_slots(self) -> set[int]:
        return interval_to_slots(self.window_start, self.window_end, conservative="inside")

    @property
    def usual_start_slots(self) -> list[int]:
        return [time_to_slot(s) for s in self.usual_starts]

    @property
    def daily_kwh(self) -> float:
        return self.power_kw * self.n_slots * SLOT_HOURS * self.runs_per_day

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usual_starts"] = ", ".join(self.usual_starts)
        return d


class OutageSchedule:
    """Daily load-shedding schedule (repeats every day)."""

    def __init__(self, intervals: list[tuple[str, str]] | None = None, name: str = "Custom"):
        self.name = name
        self.intervals: list[tuple[str, str]] = []
        for start, end in intervals or []:
            parse_time(start)
            parse_time(end)
            if parse_time(start) % 1440 == parse_time(end) % 1440:
                raise ValueError(f"Outage {start}-{end} has zero length or covers the whole day")
            self.intervals.append((str(start).strip(), str(end).strip()))
        self.slots: frozenset[int] = frozenset().union(
            *[interval_to_slots(s, e, conservative="cover") for s, e in self.intervals]) \
            if self.intervals else frozenset()

    @classmethod
    def from_string(cls, text: str, name: str = "Custom") -> "OutageSchedule":
        """Parse '09:00-11:00, 15:00-16:00' (commas, semicolons or new lines)."""
        intervals = []
        for part in re.split(r"[,;\n]+", text or ""):
            part = part.strip()
            if not part:
                continue
            bits = re.split(r"\s*(?:-|to|–)\s*", part)
            if len(bits) != 2:
                raise ValueError(f"Could not read outage '{part}'. Use HH:MM-HH:MM")
            intervals.append((bits[0], bits[1]))
        return cls(intervals, name)

    @classmethod
    def presets(cls, csv_path: str | Path) -> dict[str, "OutageSchedule"]:
        df = pd.read_csv(csv_path)
        out = {}
        for name, grp in df.groupby("schedule", sort=False):
            pairs = [(r.start, r.end) for r in grp.itertuples() if isinstance(r.start, str)]
            out[name] = cls(pairs, name)
        return out

    @property
    def mask(self) -> np.ndarray:
        m = np.zeros(SLOTS_PER_DAY, dtype=bool)
        if self.slots:
            m[list(self.slots)] = True
        return m

    @property
    def hours_per_day(self) -> float:
        return len(self.slots) * SLOT_HOURS

    def is_out(self, slot: int) -> bool:
        return (slot % SLOTS_PER_DAY) in self.slots

    def blocks(self) -> list[tuple[int, int]]:
        """Contiguous outage blocks as (start_slot, n_slots), for charts."""
        if not self.slots:
            return []
        if len(self.slots) == SLOTS_PER_DAY:
            return [(0, SLOTS_PER_DAY)]
        blocks = []
        # start scanning at a slot that has power so wrap-around blocks stay whole
        first_on = next(s for s in range(SLOTS_PER_DAY) if s not in self.slots)
        run_start, length = None, 0
        for k in range(1, SLOTS_PER_DAY + 1):
            s = (first_on + k) % SLOTS_PER_DAY
            if s in self.slots:
                if run_start is None:
                    run_start, length = s, 0
                length += 1
            elif run_start is not None:
                blocks.append((run_start, length))
                run_start = None
        if run_start is not None:
            blocks.append((run_start, length))
        return sorted(blocks)

    def describe(self) -> str:
        if not self.slots:
            return "No load-shedding"
        return ", ".join(f"{slot_to_time(s)}-{slot_to_time(s + n)}" for s, n in self.blocks())


@dataclass
class Household:
    """A household, its connection details and its appliances."""
    name: str
    appliances: list[Appliance]
    sanctioned_load_kw: float = 3.0
    category: str = "unprotected"
    meter: str = "standard"
    phase: str = "single"
    max_load_kw: float | None = None
    month: int = 6
    units_so_far: float = 0.0
    peak_units_so_far: float | None = None
    days_elapsed: int = 0
    cycle_days: int = 30

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"Category must be one of {CATEGORIES}")
        if self.meter not in METERS:
            raise ValueError(f"Meter must be one of {METERS}")
        if self.phase not in PHASES:
            raise ValueError(f"Phase must be one of {PHASES}")
        self.sanctioned_load_kw = float(self.sanctioned_load_kw)
        if self.sanctioned_load_kw <= 0:
            raise ValueError("Sanctioned load must be positive")
        if self.max_load_kw in (None, 0) or (isinstance(self.max_load_kw, float) and np.isnan(self.max_load_kw)):
            self.max_load_kw = self.sanctioned_load_kw
        self.max_load_kw = float(self.max_load_kw)
        if not 1 <= int(self.month) <= 12:
            raise ValueError("Month must be 1-12")
        self.month = int(self.month)
        self.cycle_days = int(self.cycle_days)
        self.days_elapsed = int(self.days_elapsed)
        if not 1 <= self.cycle_days <= 31:
            raise ValueError("Billing cycle must be 1-31 days")
        if not 0 <= self.days_elapsed < self.cycle_days:
            raise ValueError("Days elapsed must be between 0 and cycle length - 1")
        self.units_so_far = float(self.units_so_far or 0)
        if self.units_so_far < 0:
            raise ValueError("Units so far cannot be negative")
        if self.peak_units_so_far is not None:
            if isinstance(self.peak_units_so_far, float) and np.isnan(self.peak_units_so_far):
                self.peak_units_so_far = None
            elif not 0 <= float(self.peak_units_so_far) <= self.units_so_far:
                raise ValueError("Peak units so far must be between 0 and units so far")
        names = [a.name.lower() for a in self.appliances]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"Appliance names must be unique (duplicate: {', '.join(sorted(dupes))})")
        known = {a.name for a in self.appliances}
        for a in self.appliances:
            if a.after and a.after not in known:
                raise ValueError(f"{a.name} must run after '{a.after}', which is not in the list")
            if a.after and not a.shiftable:
                raise ValueError(f"{a.name}: only shiftable appliances can have an 'after' rule")
            if a.after and not self.appliance(a.after).shiftable:
                raise ValueError(f"{a.name}: '{a.after}' must be shiftable to be used in an 'after' rule")

    @property
    def remaining_days(self) -> int:
        return self.cycle_days - self.days_elapsed

    @property
    def shiftable(self) -> list[Appliance]:
        return [a for a in self.appliances if a.shiftable]

    @property
    def fixed(self) -> list[Appliance]:
        return [a for a in self.appliances if not a.shiftable]

    def appliance(self, name: str) -> Appliance:
        for a in self.appliances:
            if a.name == name:
                return a
        raise KeyError(name)

    def base_load_profile(self, outage: OutageSchedule | None = None) -> np.ndarray:
        """kW drawn each slot by non-shiftable appliances (zero during outages)."""
        profile = np.zeros(SLOTS_PER_DAY)
        for a in self.fixed:
            for start in a.usual_start_slots:
                profile[occupied_slots(start, a.n_slots)] += a.power_kw
        if outage is not None and outage.slots:
            profile[outage.mask] = 0.0
        return profile

    # --- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "appliances"}
        d["appliances"] = [a.to_dict() for a in self.appliances]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Household":
        data = dict(data)
        apps = [Appliance(**a) for a in data.pop("appliances")]
        data = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(appliances=apps, **data)

    def appliances_frame(self) -> pd.DataFrame:
        return pd.DataFrame([a.to_dict() for a in self.appliances])


def load_households(path: str | Path) -> dict[str, dict]:
    """Sample household presets (raw dicts, so the UI can edit them)."""
    with open(path, encoding="utf-8") as f:
        return {h["name"]: h for h in json.load(f)}
