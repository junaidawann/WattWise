"""End-to-end pipeline: baseline -> CSP -> local search -> advisor.

    result = plan(household, outage)          # uses the bundled NEPRA tariff
    result.savings                            # Rs per month vs current habits
    result.optimized.runs_frame()             # the recommended timetable
    for a in result.advice: print(a.title)    # plain-language explanations
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .csp import SchedulingCSP, SolveResult
from .energy import Assignment, CostModel, Evaluation, habitual_assignment, run_slots
from .models import Household, OutageSchedule
from .optimizer import LocalSearchOptimizer, SearchStats
from .tariff import TariffBook
from .timeutils import SLOT_HOURS, SLOT_MINUTES, SLOTS_PER_DAY, slot_to_time


@dataclass
class PlanSettings:
    algorithm: str = "sa"          # 'sa' = simulated annealing, 'hill' = hill climbing
    iterations: int = 3000         # local-search iterations per restart
    restarts: int = 3
    seed: int = 42
    eco_mode: bool = False         # allow shortening runs that have a minimum duration
    comfort_factor: float = 1.05   # Eco mode: comfort value of 1 kWh = factor x highest rate
    tax_rate: float = 0.0          # e.g. 0.18 to add an 18% GST estimate
    max_nodes: int = 200_000       # CSP search budget


@dataclass
class ScheduleReport:
    name: str
    household: Household
    assignment: Assignment
    evaluation: Evaluation
    violations: list[str] = field(default_factory=list)

    @property
    def bill(self):
        return self.evaluation.bill

    @property
    def usage(self):
        return self.evaluation.usage

    def runs_frame(self, peak_slots: set[int] | None = None) -> pd.DataFrame:
        rows = []
        for (name, i), (s, n) in sorted(self.assignment.items(), key=lambda kv: (kv[1][0], kv[0])):
            a = self.household.appliance(name)
            occ = run_slots(s, n)
            row = {
                "Appliance": name,
                "Run": i + 1,
                "Start": slot_to_time(s),
                "End": slot_to_time(s + n),
                "Minutes": n * SLOT_MINUTES,
                "Power (W)": a.power_w,
                "kWh/day": round(a.power_kw * n * SLOT_HOURS, 3),
            }
            if peak_slots is not None:
                row["Peak-hour kWh"] = round(sum(1 for t in occ if t in peak_slots)
                                             * a.power_kw * SLOT_HOURS, 3)
            rows.append(row)
        return pd.DataFrame(rows)


@dataclass
class PlanResult:
    household: Household
    outage: OutageSchedule
    settings: PlanSettings
    book: TariffBook
    cost_model: CostModel
    csp: SchedulingCSP
    baseline: ScheduleReport
    csp_result: SolveResult
    optimized: ScheduleReport | None
    csp_report: ScheduleReport | None
    search: SearchStats | None
    advice: list = field(default_factory=list)
    explanations: pd.DataFrame | None = None

    @property
    def feasible(self) -> bool:
        return self.optimized is not None

    @property
    def meter(self) -> str:
        return self.cost_model.meter

    @property
    def peak_slots(self) -> set[int]:
        return self.book.peak_slots(self.household.month)

    @property
    def savings(self) -> float:
        if self.optimized is None:
            return 0.0
        return self.baseline.bill.total - self.optimized.bill.total

    @property
    def savings_pct(self) -> float:
        b = self.baseline.bill.total
        return 100.0 * self.savings / b if b > 0 else 0.0

    def summary(self) -> dict:
        d = {
            "household": self.household.name,
            "meter": self.meter,
            "baseline_units": round(self.baseline.usage.month_units, 1),
            "baseline_bill": round(self.baseline.bill.total, 2),
            "baseline_violations": len(self.baseline.violations),
            "feasible": self.feasible,
        }
        if self.optimized is not None:
            d.update({
                "optimized_units": round(self.optimized.usage.month_units, 1),
                "optimized_bill": round(self.optimized.bill.total, 2),
                "savings_rs": round(self.savings, 2),
                "savings_pct": round(self.savings_pct, 2),
                "baseline_mdi_kw": round(self.baseline.usage.mdi_kw, 2),
                "optimized_mdi_kw": round(self.optimized.usage.mdi_kw, 2),
                "csp_nodes": self.csp_result.stats.nodes,
                "csp_backtracks": self.csp_result.stats.backtracks,
                "search_iterations": self.search.iterations if self.search else 0,
            })
        return d


def price_hint(book: TariffBook, household: Household) -> np.ndarray:
    """Per-slot Rs/kWh signal used to order CSP values (cheap slots first)."""
    hint = np.zeros(SLOTS_PER_DAY)
    if book.meter_type(household.sanctioned_load_kw, household.meter) == "tou":
        tou = book["tou"]
        hint[:] = tou.offpeak_rate
        hint[list(book.peak_slots(household.month))] = tou.peak_rate
    return hint


def plan(household: Household, outage: OutageSchedule | None = None,
         book: TariffBook | None = None, settings: PlanSettings | None = None) -> PlanResult:
    from .advisor import advise, explain_runs   # local import avoids a cycle

    outage = outage or OutageSchedule([], "No load-shedding")
    book = book or TariffBook.load()
    settings = settings or PlanSettings()

    cost = CostModel(household, outage, book, tax_rate=settings.tax_rate,
                     comfort_factor=settings.comfort_factor)
    csp = SchedulingCSP(household, outage, allow_trim=settings.eco_mode,
                        price_hint=price_hint(book, household))

    habit = habitual_assignment(household)
    baseline = ScheduleReport("Current habits (baseline)", household, habit,
                              cost.evaluate(habit), csp.violations(habit))

    solved = csp.solve(max_nodes=settings.max_nodes)
    optimized = csp_report = search = None
    if solved.solved:
        csp_report = ScheduleReport("CSP first solution", household, solved.assignment,
                                    cost.evaluate(solved.assignment))
        start = solved.assignment
        # If the household's own routine is already valid, let the search start from
        # whichever is better, so the plan can never cost more than the valid baseline.
        if not baseline.violations and csp.is_complete_and_valid(habit) and \
                baseline.evaluation.objective < csp_report.evaluation.objective:
            start = habit
        optimizer = LocalSearchOptimizer(csp, cost, algorithm=settings.algorithm,
                                         iterations=settings.iterations, restarts=settings.restarts,
                                         seed=settings.seed)
        best, best_eval, search = optimizer.optimize(start)
        assert csp.is_complete_and_valid(best), "optimizer returned an invalid schedule"
        optimized = ScheduleReport("WattWise plan", household, best, best_eval)

    result = PlanResult(household, outage, settings, book, cost, csp, baseline, solved,
                        optimized, csp_report, search)
    result.advice = advise(result)
    result.explanations = explain_runs(result)
    return result
