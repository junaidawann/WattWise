"""Time helpers.

WattWise splits one day into 48 slots of 30 minutes each:
slot 0 = 00:00-00:30, slot 1 = 00:30-01:00, ..., slot 47 = 23:30-24:00.

30 minutes is used because Pakistani meters record Maximum Demand (MDI) over
30-minute intervals, and most appliance runs are a multiple of 30 minutes.
The day is treated as *cyclic*: a run that starts at 23:00 and lasts 2 hours
occupies 23:00-24:00 and 00:00-01:00 (the plan repeats every day).
"""
from __future__ import annotations

import math
import re

SLOT_MINUTES = 30
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES  # 48
SLOT_HOURS = SLOT_MINUTES / 60.0  # 0.5 h

_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*$")


def parse_time(value: str | int | float) -> int:
    """Convert 'HH:MM' (or an hour number) to minutes after midnight.

    '24:00' is allowed and means the end of the day (1440).
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minutes = int(round(float(value) * 60))
    else:
        match = _TIME_RE.match(str(value))
        if not match:
            raise ValueError(f"Invalid time '{value}'. Use HH:MM, e.g. 09:30")
        hours = int(match.group(1))
        mins = int(match.group(2) or 0)
        if mins >= 60:
            raise ValueError(f"Invalid minutes in time '{value}'")
        minutes = hours * 60 + mins
    if not 0 <= minutes <= 1440:
        raise ValueError(f"Time '{value}' must be between 00:00 and 24:00")
    return minutes


def time_to_slot(value: str | int | float, round_up: bool = False) -> int:
    """Convert a clock time to a slot index (0..48).

    round_up=False floors (09:15 -> slot of 09:00); round_up=True ceils
    (09:15 -> slot of 09:30). Returns 48 for '24:00'.
    """
    minutes = parse_time(value)
    if round_up:
        return math.ceil(minutes / SLOT_MINUTES)
    return minutes // SLOT_MINUTES


def slot_to_time(slot: int) -> str:
    """Slot index -> 'HH:MM' (wraps around the day)."""
    minutes = (slot % SLOTS_PER_DAY) * SLOT_MINUTES
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def slot_range_label(start: int, n_slots: int) -> str:
    """'09:00-10:30' style label for a run."""
    return f"{slot_to_time(start)}-{slot_to_time(start + n_slots)}"


def minutes_to_slots(minutes: int | float) -> int:
    """Number of slots needed to cover a duration (rounded up, minimum 1)."""
    if minutes <= 0:
        raise ValueError("Duration must be positive")
    return max(1, math.ceil(minutes / SLOT_MINUTES))


def occupied_slots(start: int, n_slots: int) -> list[int]:
    """Slots used by a run starting at `start` for `n_slots` (cyclic)."""
    return [(start + k) % SLOTS_PER_DAY for k in range(n_slots)]


def interval_to_slots(start: str, end: str, conservative: str = "cover") -> set[int]:
    """Slots inside a clock interval. Handles intervals that cross midnight.

    conservative='cover'  -> every slot that *touches* the interval
                             (used for outages: 09:15-10:00 blocks 09:00-10:00).
    conservative='inside' -> only slots fully inside the interval
                             (used for allowed windows: 09:15-12:00 starts at 09:30).
    If start == end the interval is the whole day.
    """
    start_m = parse_time(start) % 1440
    end_m = parse_time(end) % 1440
    if start_m == end_m:
        return set(range(SLOTS_PER_DAY))
    if end_m < start_m:  # crosses midnight -> unroll onto a 48 h line
        end_m += 1440
    if conservative == "cover":
        s = start_m // SLOT_MINUTES
        e = math.ceil(end_m / SLOT_MINUTES)
    elif conservative == "inside":
        s = math.ceil(start_m / SLOT_MINUTES)
        e = end_m // SLOT_MINUTES
    else:
        raise ValueError("conservative must be 'cover' or 'inside'")
    if e - s >= SLOTS_PER_DAY:
        return set(range(SLOTS_PER_DAY))
    return {k % SLOTS_PER_DAY for k in range(s, e)}


def cyclic_distance(a: int, b: int) -> int:
    """Shortest distance in slots between two slot indices on a 24 h clock."""
    d = abs(a - b) % SLOTS_PER_DAY
    return min(d, SLOTS_PER_DAY - d)
