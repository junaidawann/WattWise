"""Turn a schedule into a load profile, monthly units and a bill (the cost model).

Vocabulary used across the project
----------------------------------
RunKey   = (appliance_name, run_index)      one daily run of a shiftable appliance
RunValue = (start_slot, n_slots)            when it starts and how long it runs
Assignment = {RunKey: RunValue}             a complete daily schedule
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Household, OutageSchedule
from .tariff import BillBreakdown, TariffBook
from .timeutils import SLOT_HOURS, SLOTS_PER_DAY, cyclic_distance

RunKey = tuple[str, int]
RunValue = tuple[int, int]
Assignment = dict[RunKey, RunValue]

_OFFSETS = np.arange(SLOTS_PER_DAY)


def run_slots(start: int, n_slots: int) -> np.ndarray:
    return (start + _OFFSETS[:n_slots]) % SLOTS_PER_DAY


def habitual_assignment(household: Household) -> Assignment:
    """The household's current habits: usual start times, full duration."""
    return {(a.name, i): (s, a.n_slots)
            for a in household.shiftable
            for i, s in enumerate(a.usual_start_slots)}


def load_profile(household: Household, assignment: Assignment, base: np.ndarray) -> np.ndarray:
    """kW drawn in each of the 48 slots: background load + scheduled runs."""
    profile = base.copy()
    for (name, _), (start, n) in assignment.items():
        profile[run_slots(start, n)] += household.appliance(name).power_kw
    return profile


@dataclass
class UsageSummary:
    profile: np.ndarray          # kW per slot
    daily_kwh: float
    daily_peak_kwh: float
    mdi_kw: float                # maximum 30-min demand
    month_units: float           # projected units for the whole billing cycle
    month_peak_units: float


@dataclass
class Evaluation:
    objective: float             # what the optimizer minimises (Rs)
    bill: BillBreakdown
    usage: UsageSummary
    comfort_penalty: float
    disruption_penalty: float


class CostModel:
    """Projected monthly bill of a daily schedule + small penalties.

    objective = projected bill (Rs)
              + comfort penalty   (only when Eco mode shortens a run)
              + disruption penalty (tiny tie-breaker: prefer usual times)
    """

    def __init__(self, household: Household, outage: OutageSchedule, book: TariffBook, *,
                 tax_rate: float = 0.0, comfort_factor: float = 1.05,
                 disruption_weight: float = 0.10):
        self.household = household
        self.outage = outage
        self.book = book
        self.tax_rate = tax_rate
        self.base = household.base_load_profile(outage)
        self.peak_mask = np.zeros(SLOTS_PER_DAY, dtype=bool)
        self.peak_mask[list(book.peak_slots(household.month))] = True
        self.meter = book.meter_type(household.sanctioned_load_kw, household.meter)
        self.kw = {a.name: a.power_kw for a in household.appliances}
        self.full_slots = {a.name: a.n_slots for a in household.appliances}
        self.usual = {(a.name, i): s for a in household.shiftable
                      for i, s in enumerate(a.usual_start_slots)}
        # Rs per kWh of comfort lost when a run is shortened. Set just above the most
        # expensive unit, so shortening only wins when it pushes the bill into a cheaper
        # slab (a "slab cliff"), never for ordinary per-unit savings.
        self.comfort_rate = comfort_factor * book.max_rate() * (1 + tax_rate)
        self.disruption_weight = disruption_weight
        if household.peak_units_so_far is not None:
            self.peak_units_so_far = float(household.peak_units_so_far)
        else:   # estimate from the household's habitual daily pattern
            habit = self.usage(habitual_assignment(household), _skip_history=True)
            share = habit.daily_peak_kwh / habit.daily_kwh if habit.daily_kwh > 0 else 0.0
            self.peak_units_so_far = household.units_so_far * share

    def usage(self, assignment: Assignment, _skip_history: bool = False) -> UsageSummary:
        profile = self.base.copy()
        for (name, _), (start, n) in assignment.items():
            profile[run_slots(start, n)] += self.kw[name]
        daily_kwh = float(profile.sum() * SLOT_HOURS)
        daily_peak = float(profile[self.peak_mask].sum() * SLOT_HOURS)
        days = self.household.remaining_days
        peak_hist = 0.0 if _skip_history else self.peak_units_so_far
        return UsageSummary(profile, daily_kwh, daily_peak, float(profile.max()),
                            self.household.units_so_far + daily_kwh * days,
                            peak_hist + daily_peak * days)

    def bill_for(self, usage: UsageSummary, meter: str | None = None,
                 category: str | None = None) -> BillBreakdown:
        h = self.household
        return self.book.bill(units=usage.month_units, sanctioned_kw=h.sanctioned_load_kw,
                              category=category or h.category, meter=meter or h.meter,
                              peak_units=min(usage.month_peak_units, usage.month_units),
                              mdi_kw=usage.mdi_kw, phase=h.phase, tax_rate=self.tax_rate)

    def comfort_penalty(self, assignment: Assignment) -> float:
        trimmed_kwh = sum((self.full_slots[name] - n) * self.kw[name] * SLOT_HOURS
                          for (name, _), (_, n) in assignment.items())
        return trimmed_kwh * self.household.remaining_days * self.comfort_rate

    def disruption_penalty(self, assignment: Assignment) -> float:
        moved = sum(cyclic_distance(start, self.usual[key])
                    for key, (start, _) in assignment.items() if key in self.usual)
        return moved * self.disruption_weight

    def evaluate(self, assignment: Assignment) -> Evaluation:
        usage = self.usage(assignment)
        bill = self.bill_for(usage)
        comfort = self.comfort_penalty(assignment)
        disruption = self.disruption_penalty(assignment)
        return Evaluation(bill.total + comfort + disruption, bill, usage, comfort, disruption)
