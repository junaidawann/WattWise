"""Rule-based advisor: turns numbers into plain-language advice.

Each rule is a small function `rule(result) -> list[Advice]` with an IF part
(condition on the plan) and a THEN part (a message with rupee amounts).
`advise()` fires every rule in order (forward chaining) and collects the advice.
`explain_runs()` gives one reason per appliance run ("why this time?").
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .energy import Assignment, run_slots
from .tariff import round_units
from .timeutils import SLOT_HOURS, SLOT_MINUTES, slot_to_time

LEVELS = ("error", "warning", "success", "info")


@dataclass
class Advice:
    level: str      # error | warning | success | info
    title: str
    message: str
    rule: str = ""

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")


def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _active(result):
    """Schedule the advice should talk about: the plan, or the baseline if infeasible."""
    return result.optimized or result.baseline


# ----------------------------------------------------------------- rules
def rule_infeasible(result) -> list[Advice]:
    if result.feasible:
        return []
    r = result.csp_result
    return [Advice("error", "No valid schedule exists", " ".join([r.reason or ""] + r.details),
                   "R1 infeasible")]


def rule_savings(result) -> list[Advice]:
    if not result.feasible:
        return []
    s = result.savings
    base_v = len(result.baseline.violations)
    if s > 1:
        msg = (f"Projected bill falls from {rs(result.baseline.bill.total)} to "
               f"{rs(result.optimized.bill.total)} ({result.savings_pct:.1f}% lower).")
        if base_v:
            msg += f" It also fixes {base_v} problem(s) in the current routine."
        return [Advice("success", f"WattWise saves about {rs(s)} this month", msg, "R2 savings")]
    if s < -1:
        return [Advice("info", f"The valid plan costs {rs(-s)} more than your current routine",
                       "Your current routine is not actually possible: it runs appliances during "
                       "load-shedding or above the load limit (see the problems below). The extra cost "
                       "is the price of a schedule that really works.", "R2 savings")]
    if result.meter == "standard":
        msg = ("On a standard (non-ToU) meter every unit costs the same at any hour, so moving "
               "appliances does not change the bill. The value of this plan is a routine with no "
               "load-shedding clashes and no overloads.")
        if not result.settings.eco_mode:
            msg += " Turn on Eco mode to let WattWise look for slab savings."
        return [Advice("info", "Same bill, safer routine", msg, "R2 savings")]
    return [Advice("info", "Your routine is already close to optimal",
                   "No cheaper valid arrangement was found.", "R2 savings")]


def rule_baseline_problems(result) -> list[Advice]:
    v = result.baseline.violations
    if not v:
        return []
    fixed = " WattWise's plan avoids all of them." if result.feasible else ""
    return [Advice("warning", f"Your current routine has {len(v)} problem(s)",
                   "; ".join(v) + "." + fixed, "R3 baseline conflicts")]


def _slab_context(result):
    """(effective SlabTariff, units) for standard meters, else None."""
    if result.meter != "standard":
        return None
    h = result.household
    units = _active(result).usage.month_units
    cat, _ = result.book.effective_category(h.category, units)
    return result.book.slab_tariff_for(cat), round_units(units), cat


def _bill_at(result, units: float, category: str | None = None) -> float:
    h = result.household
    return result.book.bill(units=units, sanctioned_kw=h.sanctioned_load_kw,
                            category=category or h.category, meter="standard",
                            phase=h.phase, tax_rate=result.settings.tax_rate).total


def _cut_suggestion(result, kwh_per_day: float) -> str:
    """How long the most powerful flexible appliance would need to run less."""
    h = result.household
    # prefer appliances the user marked as shortenable, then the biggest daily users
    candidates = sorted(h.shiftable, key=lambda a: (a.min_duration_min is not None, a.daily_kwh),
                        reverse=True)
    if not candidates or kwh_per_day <= 0:
        return ""
    a = candidates[0]
    minutes = kwh_per_day / a.power_kw * 60
    return (f" That is about {kwh_per_day:.2f} kWh/day, e.g. running the {a.name} "
            f"{minutes:.0f} min less per day.")


def _eco_hint(result) -> str:
    if result.settings.eco_mode:
        if any(a.min_duration_min for a in result.household.shiftable):
            return (" Eco mode did not shorten anything: the saving was smaller than the comfort value, "
                    "or no shorter run fits the constraints.")
        return " Give a flexible appliance a minimum duration so Eco mode can shorten it."
    if any(a.min_duration_min for a in result.household.shiftable):
        return " Turn on Eco mode to let WattWise do this automatically."
    return " Give a flexible appliance a minimum duration and turn on Eco mode to let WattWise do this automatically."


def rule_slab_position(result) -> list[Advice]:
    ctx = _slab_context(result)
    if ctx is None:
        return []
    tariff, u, cat = ctx
    h = result.household
    out = []
    days = h.remaining_days
    for t in tariff.thresholds:
        margin = max(10, round(0.05 * t))
        if t - margin <= u <= t:                                   # just below a cliff
            extra = _bill_at(result, t + 1) - _bill_at(result, t)
            budget = (t - h.units_so_far) / days
            if cat == "protected" and t == tariff.max_units:
                why = "above 200 units protected status is lost and every unit is billed at un-protected rates"
            elif cat == "lifeline" and t == tariff.max_units:
                why = "above 100 units lifeline status is lost"
            elif tariff.billing == "single_slab":
                why = "the new slab rate applies to every unit, not just the extra ones"
            else:
                why = "units above the limit pay the next slab's rate and the fixed charge per kW rises"
            out.append(Advice(
                "warning", f"Only {t - u} units left before the {t}-unit slab limit",
                f"Projected {u} units. Crossing {t} units raises the bill by about {rs(extra)} at once "
                f"({why}). To stay under, keep usage below {max(budget, 0):.1f} kWh/day for the "
                f"remaining {days} days (plan: {_active(result).usage.daily_kwh:.1f} kWh/day).",
                "R4 slab cliff ahead"))
        elif t < u <= t + margin:                                  # just above a cliff
            saving = _bill_at(result, u) - _bill_at(result, t)
            need = (u - t) / days
            out.append(Advice(
                "warning", f"{u - t} units above the {t}-unit slab limit",
                f"Cutting {u - t} units this month would save about {rs(saving)}."
                + _cut_suggestion(result, need) + _eco_hint(result), "R5 slab cliff crossed"))
    return out


def rule_protected_status(result) -> list[Advice]:
    h = result.household
    if result.meter != "standard" or h.category == "unprotected":
        return []
    u = round_units(_active(result).usage.month_units)
    limit = 100 if h.category == "lifeline" else 200
    label = "lifeline" if h.category == "lifeline" else "protected"
    if u <= limit:
        return []
    keep = _bill_at(result, limit)
    now = _bill_at(result, u)
    msg = (f"Projected {u} units is above {limit}. This month's bill jumps to {rs(now)} "
           f"(vs {rs(keep)} at {limit} units).")
    if h.category == "protected":
        msg += (" One month above 200 units also removes protected status for the next 6 months, "
                "so future bills are charged at un-protected rates too.")
    return [Advice("error", f"You will lose {label} status", msg, "R6 protected status")]


def rule_eco_trims(result) -> list[Advice]:
    if not result.feasible:
        return []
    opt = result.optimized
    trimmed = [(k, v) for k, v in opt.assignment.items()
               if v[1] < result.household.appliance(k[0]).n_slots]
    if not trimmed:
        return []
    full: Assignment = {k: (s, result.household.appliance(k[0]).n_slots)
                        for k, (s, _) in opt.assignment.items()}
    untrimmed_bill = result.cost_model.bill_for(result.cost_model.usage(full)).total
    gain = untrimmed_bill - opt.bill.total
    parts = [f"{k[0]} -{(result.household.appliance(k[0]).n_slots - v[1]) * SLOT_MINUTES} min"
             for k, v in trimmed]
    rate = result.cost_model.comfort_rate
    if result.meter == "standard":
        return [Advice("success", f"Eco mode: shortening {len(trimmed)} run(s) saves {rs(gain)}",
                       "Shortened: " + ", ".join(parts) + f". This keeps the month at "
                       f"{round_units(opt.usage.month_units)} units ({opt.bill.slab_label}).",
                       "R7 eco trimming")]
    return [Advice("success", f"Eco mode shortened {len(trimmed)} run(s)",
                   "Shortened: " + ", ".join(parts) + ". A shorter run fits outside peak hours and "
                   f"away from other heavy loads. Eco mode only does this when the bill falls by more "
                   f"than the comfort value of the energy given up (Rs {rate:.2f} per kWh).",
                   "R7 eco trimming")]


def rule_tou(result) -> list[Advice]:
    if result.meter != "tou" or not result.feasible:
        return []
    out = []
    b, o = result.baseline.usage, result.optimized.usage
    start, end = result.book.peak_window(result.household.month)
    tou = result.book["tou"]
    moved_kwh = b.daily_peak_kwh - o.daily_peak_kwh
    if moved_kwh > 0.01:
        out.append(Advice("success", f"{moved_kwh:.2f} kWh/day moved out of peak hours ({start}-{end})",
                          f"Each unit moved saves Rs {tou.peak_rate - tou.offpeak_rate:.2f} "
                          f"(peak Rs {tou.peak_rate:.2f} vs off-peak Rs {tou.offpeak_rate:.2f}).",
                          "R8 peak shifting"))
    h = result.household
    floor = tou.fixed_load_fraction * h.sanctioned_load_kw
    if b.mdi_kw - o.mdi_kw > 0.01:
        billed_b, billed_o = max(floor, b.mdi_kw), max(floor, o.mdi_kw)
        out.append(Advice("success" if billed_b > billed_o else "info",
                          f"Maximum demand down from {b.mdi_kw:.2f} to {o.mdi_kw:.2f} kW",
                          f"Fixed charges are billed on max(50% of sanctioned load = {floor:g} kW, MDI). "
                          f"Billed load: {billed_b:.2f} -> {billed_o:.2f} kW "
                          f"({rs((billed_b - billed_o) * tou.fixed_per_kw)}/month).", "R9 MDI"))
    fixed_peak = float(result.cost_model.base[result.cost_model.peak_mask].sum() * SLOT_HOURS)
    if fixed_peak > 0.5:
        out.append(Advice("info", f"Fixed appliances still use {fixed_peak:.1f} kWh/day in peak hours",
                          "Lights, fridge and fans cannot be shifted. Efficient LED lights, an inverter "
                          "fridge or DC fans reduce this part of the bill.", "R10 fixed peak load"))
    return out


def rule_tou_comparison(result) -> list[Advice]:
    h = result.household
    if result.meter != "standard" or h.sanctioned_load_kw >= result.book.tou_mandatory_from_kw:
        return []
    usage = _active(result).usage
    std = _active(result).bill.total
    tou = result.cost_model.bill_for(usage, meter="tou").total
    if std - tou > 100:
        return [Advice("info", f"A ToU meter could be {rs(std - tou)} cheaper for this plan",
                       f"Standard meter: {rs(std)}; Time-of-Use meter: {rs(tou)} (same usage). "
                       "Connections below 5 kW may opt for ToU metering; confirm with your DISCO.",
                       "R11 tariff comparison")]
    return []


def rule_load_and_outage(result) -> list[Advice]:
    if not result.feasible:
        return []
    h, o = result.household, result.optimized.usage
    msg = (f"Highest load in the plan is {o.mdi_kw:.2f} kW (limit {h.max_load_kw:g} kW). ")
    if result.outage.slots:
        msg += (f"Load-shedding ({result.outage.describe()}, {result.outage.hours_per_day:g} h/day) "
                "is avoided by every flexible appliance.")
    else:
        msg += "No load-shedding entered."
    return [Advice("info", "Safety checks passed", msg, "R12 load & outage")]


RULES = [rule_infeasible, rule_savings, rule_baseline_problems, rule_protected_status,
         rule_slab_position, rule_eco_trims, rule_tou, rule_tou_comparison, rule_load_and_outage]


def advise(result) -> list[Advice]:
    advice: list[Advice] = []
    for rule in RULES:
        advice.extend(rule(result))
    return advice


# ------------------------------------------------------- per-run reasons
def explain_runs(result) -> pd.DataFrame:
    """One row per run: usual time, planned time and why."""
    if not result.feasible:
        return pd.DataFrame()
    h = result.household
    csp = result.csp
    peak = result.peak_slots
    opt = result.optimized.assignment
    opt_load = csp.load_of(opt)
    opt_mdi = float(opt_load.max())
    rows = []
    tou = result.book["tou"] if result.meter == "tou" else None
    days = h.remaining_days
    for key, (s, n) in sorted(opt.items(), key=lambda kv: kv[1][0]):
        a = h.appliance(key[0])
        us, un = result.baseline.assignment[key]
        u_occ, p_occ = list(run_slots(us, un)), list(run_slots(s, n))
        reasons = []
        if s != us:
            if not all(t in a.window_slots for t in u_occ):
                reasons.append(f"usual time is outside the allowed window {a.window_start}-{a.window_end}")
            clash = [t for t in u_occ if t in result.outage.slots]
            if clash:
                reasons.append(f"usual time clashes with load-shedding at {slot_to_time(clash[0])}")
            # what the load would be if ONLY this run went back to its usual time
            load_wo = opt_load.copy()
            load_wo[p_occ] -= a.power_kw
            at_usual = float((load_wo[u_occ] + a.power_kw).max())
            if at_usual > h.max_load_kw + 1e-9:
                reasons.append(f"at the usual time total load would reach {at_usual:.2f} kW "
                               f"(limit {h.max_load_kw:g} kW)")
            elif tou is not None and at_usual > opt_mdi + 1e-9:
                reasons.append(f"at the usual time maximum demand would rise to {at_usual:.2f} kW, "
                               "raising the MDI-based fixed charge")
            trial = dict(opt)
            trial[key] = (us, n)
            for u in csp.neighbors[key]:
                if u[0] != key[0] and not csp.binary_ok(key, (us, n), u, trial[u]):
                    reasons.append(f"must start after {u[0]} finishes")
            if tou is not None:
                before = sum(1 for t in u_occ if t in peak) * a.power_kw * SLOT_HOURS
                after = sum(1 for t in p_occ if t in peak) * a.power_kw * SLOT_HOURS
                if before - after > 1e-9:
                    gain = (before - after) * (tou.peak_rate - tou.offpeak_rate) * days
                    reasons.append(f"moved out of peak hours, saving about {rs(gain)} this month")
        if n < a.n_slots:
            goal = ("to stay in a cheaper slab" if tou is None
                    else "so it fits outside peak hours and away from other heavy loads")
            reasons.append(f"shortened by {(a.n_slots - n) * SLOT_MINUTES} min (Eco mode) {goal}")
        if not reasons:
            if s == us:
                reasons.append("kept at your usual time" + (": it fits with every constraint"
                               if n == un else ""))
            else:
                reasons.append("moved so that its other runs or other appliances can fit "
                               "within the constraints")
        text = "; ".join(reasons)
        rows.append({
            "Appliance": a.name + (f" (run {key[1] + 1})" if a.runs_per_day > 1 else ""),
            "Usual time": f"{slot_to_time(us)}-{slot_to_time(us + un)}",
            "Planned time": f"{slot_to_time(s)}-{slot_to_time(s + n)}",
            "Why": text[:1].upper() + text[1:],
        })
    return pd.DataFrame(rows)
