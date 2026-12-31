"""Tariff model and slab-aware bill calculator.

Class design (OOP / polymorphism):

    Tariff (abstract)          -> common interface: bill(...)
      |- SlabTariff            -> lifeline, protected, un-protected consumers
      |- TimeOfUseTariff       -> peak / off-peak consumers (>= 5 kW)
    TariffBook                 -> loads the official JSON, picks the right
                                  tariff for a household and handles category
                                  changes (e.g. protected -> un-protected
                                  when a month crosses 200 units).

All rates come from data/tariff_nepra_2026.json (S.R.O. 279(I)/2026).
Bills here are the *tariff* part of the bill (energy + fixed charges). Taxes
can be estimated with `tax_rate`; FCA and other surcharges are excluded.
"""
from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from .timeutils import interval_to_slots

DEFAULT_TARIFF_PATH = Path(__file__).resolve().parent.parent / "data" / "tariff_nepra_2026.json"


def round_units(x: float) -> int:
    """Meters bill whole units; round half up (200.5 -> 201)."""
    if x < -1e-9:
        raise ValueError("Units cannot be negative")
    # round(x, 6) first removes floating-point noise (118.49999999 vs 118.50000001),
    # so equal energy always gives equal units
    return int(math.floor(round(max(x, 0.0), 6) + 0.5))


@dataclass(frozen=True)
class Slab:
    lower: int            # first unit of the slab (1, 101, 201, ...)
    upper: int | None     # last unit of the slab (None = no upper limit)
    rate: float           # Rs per unit
    fixed_per_kw: float   # Rs per kW of sanctioned load per month

    @property
    def label(self) -> str:
        if self.upper is None:
            return f"Above {self.lower - 1} units"
        return f"{self.lower}-{self.upper} units"


@dataclass
class BillBreakdown:
    """Everything the dashboard and the advisor need to explain a bill."""
    category: str
    category_label: str
    units: int
    energy_charge: float
    fixed_charge: float
    min_charge_adjustment: float = 0.0
    tax: float = 0.0
    slab_label: str = ""
    rate_description: str = ""
    peak_units: int | None = None
    offpeak_units: int | None = None
    billed_kw: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def subtotal(self) -> float:
        return self.energy_charge + self.fixed_charge + self.min_charge_adjustment

    @property
    def total(self) -> float:
        return self.subtotal + self.tax

    def as_dict(self) -> dict:
        return {
            "category": self.category_label,
            "units": self.units,
            "slab": self.slab_label,
            "energy_charge": round(self.energy_charge, 2),
            "fixed_charge": round(self.fixed_charge, 2),
            "min_charge_adjustment": round(self.min_charge_adjustment, 2),
            "tax": round(self.tax, 2),
            "total": round(self.total, 2),
        }


class Tariff(ABC):
    """Common interface for every tariff type."""

    def __init__(self, key: str, label: str):
        self.key = key
        self.label = label

    @abstractmethod
    def bill(self, units: float, sanctioned_kw: float, *, peak_units: float | None = None,
             mdi_kw: float | None = None, phase: str = "single", tax_rate: float = 0.0) -> BillBreakdown:
        """Monthly bill for the given consumption."""

    @property
    @abstractmethod
    def max_rate(self) -> float:
        """Highest per-unit rate in this tariff (used by the comfort penalty)."""


class SlabTariff(Tariff):
    """Slab (block) tariff.

    billing='single_slab'           -> every unit at the rate of the slab reached
                                       (un-protected and lifeline consumers).
    billing='previous_slab_benefit' -> units up to the start of the current slab are
                                       charged at the previous slab's rate, the rest at
                                       the current rate (protected consumers).
    """

    def __init__(self, key: str, label: str, slabs: list[Slab], billing: str,
                 max_units: int | None = None, min_charge: dict | None = None):
        super().__init__(key, label)
        if billing not in ("single_slab", "previous_slab_benefit"):
            raise ValueError(f"Unknown billing rule '{billing}'")
        if not slabs:
            raise ValueError("A slab tariff needs at least one slab")
        self.slabs = slabs
        self.billing = billing
        self.max_units = max_units
        self.min_charge = min_charge or {}

    @classmethod
    def from_dict(cls, key: str, data: dict) -> "SlabTariff":
        slabs, lower = [], 1
        for row in data["slabs"]:
            upper = row["upto"]
            slabs.append(Slab(lower, upper, float(row["rate"]), float(row["fixed_per_kw"])))
            lower = (upper or 0) + 1
        return cls(key, data.get("label", key), slabs, data["billing"],
                   data.get("max_units"), data.get("min_charge"))

    @property
    def max_rate(self) -> float:
        return max(s.rate for s in self.slabs)

    @property
    def thresholds(self) -> list[int]:
        """Upper limits of each slab, e.g. [100, 200, 300, ...]."""
        return [s.upper for s in self.slabs if s.upper is not None]

    def slab_index(self, units: int) -> int:
        for i, slab in enumerate(self.slabs):
            if slab.upper is None or units <= slab.upper:
                return i
        if self.max_units is not None:
            raise ValueError(f"{units} units exceeds the {self.label} limit of {self.max_units}")
        return len(self.slabs) - 1

    def energy_charge(self, units: int) -> tuple[float, str]:
        idx = self.slab_index(units)
        slab = self.slabs[idx]
        if self.billing == "single_slab" or idx == 0:
            return units * slab.rate, f"{units} units x Rs {slab.rate:.2f}"
        prev = self.slabs[idx - 1]
        below = slab.lower - 1                  # units billed at previous slab rate
        above = units - below
        return (below * prev.rate + above * slab.rate,
                f"{below} units x Rs {prev.rate:.2f} + {above} units x Rs {slab.rate:.2f}")

    def bill(self, units: float, sanctioned_kw: float, *, peak_units: float | None = None,
             mdi_kw: float | None = None, phase: str = "single", tax_rate: float = 0.0) -> BillBreakdown:
        if sanctioned_kw <= 0:
            raise ValueError("Sanctioned load must be positive")
        u = round_units(units)
        idx = self.slab_index(u)
        slab = self.slabs[idx]
        energy, desc = self.energy_charge(u)
        fixed = slab.fixed_per_kw * sanctioned_kw
        min_adj = 0.0
        notes = []
        if fixed == 0 and self.min_charge:
            minimum = float(self.min_charge.get(phase, self.min_charge.get("single", 0)))
            if energy < minimum:
                min_adj = minimum - energy
                notes.append(f"Minimum monthly charge of Rs {minimum:.0f} applied")
        b = BillBreakdown(self.key, self.label, u, energy, fixed, min_adj, 0.0,
                          slab.label, desc, notes=notes)
        b.tax = tax_rate * b.subtotal
        return b


class TimeOfUseTariff(Tariff):
    """Peak / off-peak tariff with fixed charge on max(50% sanctioned load, MDI)."""

    def __init__(self, key: str, label: str, peak_rate: float, offpeak_rate: float,
                 fixed_per_kw: float, fixed_load_fraction: float = 0.5):
        super().__init__(key, label)
        self.peak_rate = peak_rate
        self.offpeak_rate = offpeak_rate
        self.fixed_per_kw = fixed_per_kw
        self.fixed_load_fraction = fixed_load_fraction

    @classmethod
    def from_dict(cls, key: str, data: dict) -> "TimeOfUseTariff":
        return cls(key, data.get("label", key), float(data["peak_rate"]),
                   float(data["offpeak_rate"]), float(data["fixed_per_kw"]),
                   float(data.get("fixed_load_fraction", 0.5)))

    @property
    def max_rate(self) -> float:
        return max(self.peak_rate, self.offpeak_rate)

    def bill(self, units: float, sanctioned_kw: float, *, peak_units: float | None = None,
             mdi_kw: float | None = None, phase: str = "single", tax_rate: float = 0.0) -> BillBreakdown:
        if sanctioned_kw <= 0:
            raise ValueError("Sanctioned load must be positive")
        if peak_units is None:
            raise ValueError("Time-of-Use billing needs peak units")
        if peak_units > units + 1e-9:
            raise ValueError("Peak units cannot exceed total units")
        peak = round_units(peak_units)
        total = round_units(units)
        offpeak = max(0, total - peak)
        energy = peak * self.peak_rate + offpeak * self.offpeak_rate
        billed_kw = max(self.fixed_load_fraction * sanctioned_kw, mdi_kw or 0.0)
        fixed = self.fixed_per_kw * billed_kw
        desc = (f"{peak} peak units x Rs {self.peak_rate:.2f} + "
                f"{offpeak} off-peak units x Rs {self.offpeak_rate:.2f}")
        b = BillBreakdown(self.key, self.label, total, energy, fixed, 0.0, 0.0,
                          "Time of Use", desc, peak_units=peak, offpeak_units=offpeak,
                          billed_kw=billed_kw)
        b.notes.append(f"Fixed charge on {billed_kw:.2f} kW = max(50% of {sanctioned_kw:g} kW "
                       f"sanctioned, MDI {mdi_kw or 0:.2f} kW)")
        b.tax = tax_rate * b.subtotal
        return b


class TariffBook:
    """The full residential tariff schedule plus the rules that pick a tariff."""

    CATEGORY_ORDER = ("lifeline", "protected", "unprotected")

    def __init__(self, data: dict):
        self.data = data
        self.source = data.get("source", "")
        self.tariffs: dict[str, Tariff] = {}
        for key, cat in data["categories"].items():
            if cat["type"] == "slab":
                self.tariffs[key] = SlabTariff.from_dict(key, cat)
            elif cat["type"] == "tou":
                self.tariffs[key] = TimeOfUseTariff.from_dict(key, cat)
            else:
                raise ValueError(f"Unknown tariff type {cat['type']}")
        self.tou_mandatory_from_kw = float(data.get("tou_mandatory_from_kw", 5))
        self.peak_windows = {int(m): tuple(w) for m, w in data["peak_hours"]["windows"].items()}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TARIFF_PATH) -> "TariffBook":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def __getitem__(self, key: str) -> Tariff:
        return self.tariffs[key]

    # ---- rules -------------------------------------------------------------
    def meter_type(self, sanctioned_kw: float, requested: str = "standard") -> str:
        """ToU is mandatory at 5 kW and above; optional below."""
        if sanctioned_kw >= self.tou_mandatory_from_kw:
            return "tou"
        return "tou" if requested == "tou" else "standard"

    def peak_window(self, month: int) -> tuple[str, str]:
        if month not in self.peak_windows:
            raise ValueError("Month must be 1-12")
        return self.peak_windows[month]

    def peak_slots(self, month: int) -> set[int]:
        start, end = self.peak_window(month)
        return interval_to_slots(start, end, conservative="cover")

    def effective_category(self, category: str, units: float) -> tuple[str, str | None]:
        """Category actually used for this month's bill.

        A lifeline consumer above 100 units, or a protected consumer above 200
        units, is billed at the next category (and loses the status).
        """
        if category not in self.CATEGORY_ORDER:
            raise ValueError(f"Unknown category '{category}'")
        u = round_units(units)
        cat = category
        note = None
        while True:
            t = self.tariffs[cat]
            assert isinstance(t, SlabTariff)
            if t.max_units is None or u <= t.max_units:
                break
            nxt = self.CATEGORY_ORDER[self.CATEGORY_ORDER.index(cat) + 1]
            note = (f"{u} units is above the {t.label} limit of {t.max_units}; "
                    f"billed as {self.tariffs[nxt].label}")
            cat = nxt
        return cat, note

    def bill(self, *, units: float, sanctioned_kw: float, category: str = "unprotected",
             meter: str = "standard", peak_units: float | None = None, mdi_kw: float | None = None,
             phase: str = "single", tax_rate: float = 0.0) -> BillBreakdown:
        """Bill a household for one month, choosing the correct tariff."""
        if self.meter_type(sanctioned_kw, meter) == "tou":
            return self.tariffs["tou"].bill(units, sanctioned_kw, peak_units=peak_units,
                                            mdi_kw=mdi_kw, phase=phase, tax_rate=tax_rate)
        cat, note = self.effective_category(category, units)
        b = self.tariffs[cat].bill(units, sanctioned_kw, phase=phase, tax_rate=tax_rate)
        if note:
            b.notes.insert(0, note)
        return b

    def slab_tariff_for(self, category: str) -> SlabTariff:
        t = self.tariffs[category]
        assert isinstance(t, SlabTariff)
        return t

    def max_rate(self) -> float:
        return max(t.max_rate for t in self.tariffs.values())
