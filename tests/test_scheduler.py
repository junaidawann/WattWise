"""CSP solver, local search and the full planner."""
import itertools

import pytest

from tests.conftest import fridge, make_household
from wattwise import Appliance, OutageSchedule, PlanSettings, plan
from wattwise.csp import SchedulingCSP
from wattwise.energy import CostModel, run_slots
from wattwise.optimizer import LocalSearchOptimizer
from wattwise.planner import price_hint

NO_OUTAGE = OutageSchedule([], "none")


def assert_valid(csp, assignment):
    assert csp.is_complete_and_valid(assignment)
    for (name, _), (s, n) in assignment.items():
        a = csp.app[name]
        occ = set(run_slots(s, n).tolist())
        assert occ <= a.window_slots
        assert not occ & csp.outage.slots
    assert csp.load_of(assignment).max() <= csp.max_load + 1e-9


class TestCSP:
    def test_respects_outage_window_and_load(self):
        h = make_household([
            fridge(),
            Appliance("Washer", 500, 90, "08:00", "14:00", "09:00"),
            Appliance("Iron", 1000, 30, "08:00", "12:00", "09:00"),
            Appliance("Pump", 750, 60, "06:00", "12:00", "09:00"),
        ], max_load_kw=1.5)
        o = OutageSchedule.from_string("09:00-11:00")
        res = SchedulingCSP(h, o).solve()
        assert res.solved
        assert_valid(SchedulingCSP(h, o), res.assignment)

    def test_multiple_runs_ordered_with_gap(self):
        h = make_household([Appliance("Pump", 750, 60, "05:00", "22:00", "07:00, 18:00", runs_per_day=2,
                                      min_gap_min=240)])
        csp = SchedulingCSP(h, NO_OUTAGE)
        res = csp.solve()
        (s0, n0), (s1, _) = res.assignment[("Pump", 0)], res.assignment[("Pump", 1)]
        assert s0 < s1 and s1 - (s0 + n0) >= 8

    def test_after_dependency(self):
        h = make_household([Appliance("Pump", 750, 60, "06:00", "20:00", "10:00"),
                            Appliance("Washer", 500, 60, "06:00", "20:00", "07:00", after="Pump")])
        res = SchedulingCSP(h, NO_OUTAGE).solve()
        ps, pn = res.assignment[("Pump", 0)]
        assert res.assignment[("Washer", 0)][0] >= ps + pn

    def test_infeasible_window_fully_blacked_out(self):
        h = make_household([Appliance("Washer", 500, 120, "09:00", "12:00", "09:00")])
        res = SchedulingCSP(h, OutageSchedule.from_string("10:00-11:00")).solve()
        assert not res.solved
        assert "no valid time" in res.reason
        assert "load-shedding" in res.details[0]

    def test_infeasible_combination(self):
        h = make_household([Appliance("Iron", 1000, 60, "08:00", "09:00", "08:00"),
                            Appliance("Heater", 1000, 60, "08:00", "09:00", "08:00")], max_load_kw=1.5)
        res = SchedulingCSP(h, NO_OUTAGE).solve()
        assert not res.solved
        assert "same time" in res.reason
        assert res.stats.backtracks >= 1

    def test_base_load_over_limit(self):
        h = make_household([Appliance("AC", 2000, 1440, usual_starts="00:00", shiftable=False),
                            Appliance("Iron", 500, 30)], max_load_kw=1.5)
        res = SchedulingCSP(h, NO_OUTAGE).solve()
        assert not res.solved and "Fixed appliances" in res.reason

    def test_dependency_cycle(self):
        h = make_household([Appliance("A", 100, 30, after="B"), Appliance("B", 100, 30, after="A")])
        res = SchedulingCSP(h, NO_OUTAGE).solve()
        assert not res.solved and "loop" in res.reason

    def test_mrv_picks_smallest_domain(self):
        h = make_household([Appliance("Free", 100, 30), Appliance("Tight", 100, 60, "10:00", "11:30")])
        csp = SchedulingCSP(h, NO_OUTAGE)
        assert csp._select_mrv(csp.domains, {}) == ("Tight", 0)

    def test_forward_checking_prunes(self):
        h = make_household([Appliance("Iron", 1000, 60, "08:00", "12:00", "08:00"),
                            Appliance("Heater", 1000, 60, "08:00", "12:00", "08:00")], max_load_kw=1.5)
        res = SchedulingCSP(h, NO_OUTAGE).solve()
        assert res.solved and res.stats.fc_prunes > 0

    def test_eco_mode_allows_shorter_runs(self):
        a = Appliance("AC", 1200, 240, "20:00", "24:00", "20:00", min_duration_min=180)
        h = make_household([a])
        assert {n for _, n in SchedulingCSP(h, NO_OUTAGE).domains[("AC", 0)]} == {8}
        assert {n for _, n in SchedulingCSP(h, NO_OUTAGE, allow_trim=True).domains[("AC", 0)]} == {6, 7, 8}


class TestOptimizer:
    def tou_household(self):
        return make_household([
            fridge(),
            Appliance("EV", 3600, 120, "17:00", "08:00", "19:00"),
            Appliance("Washer", 500, 60, "08:00", "22:00", "19:00"),
            Appliance("Iron", 1000, 30, "08:00", "22:00", "20:00"),
        ], sanctioned_load_kw=7, meter="tou", month=6, max_load_kw=7)

    def run(self, h, algorithm="sa", seed=1, iterations=1500):
        csp = SchedulingCSP(h, NO_OUTAGE, price_hint=price_hint(_book(), h))
        cost = CostModel(h, NO_OUTAGE, _book())
        start = csp.solve().assignment
        opt = LocalSearchOptimizer(csp, cost, algorithm=algorithm, iterations=iterations, seed=seed)
        best, ev, stats = opt.optimize(start)
        return csp, cost, start, best, ev, stats

    @pytest.mark.parametrize("algorithm", ["sa", "hill"])
    def test_valid_and_never_worse(self, algorithm):
        csp, cost, start, best, ev, stats = self.run(self.tou_household(), algorithm)
        assert_valid(csp, best)
        assert ev.objective <= cost.evaluate(start).objective + 1e-9
        assert stats.best_objective == pytest.approx(ev.objective)

    def test_moves_load_out_of_peak(self):
        csp, cost, start, best, ev, _ = self.run(self.tou_household())
        assert ev.usage.daily_peak_kwh == pytest.approx(cost.usage({}).daily_peak_kwh)  # only the fridge left

    def test_matches_brute_force_optimum(self):
        """Exhaustive search over every valid combination gives the same best bill."""
        h = self.tou_household()
        csp, cost, *_ , ev, _ = self.run(h)
        best = min(cost.evaluate(dict(zip(csp.variables, combo))).objective
                   for combo in itertools.product(*(csp.domains[v] for v in csp.variables))
                   if csp.is_complete_and_valid(dict(zip(csp.variables, combo))))
        assert ev.objective == pytest.approx(best)

    def test_deterministic_with_seed(self):
        a = self.run(self.tou_household(), seed=7)[3]
        b = self.run(self.tou_household(), seed=7)[3]
        assert a == b


def _book():
    from wattwise import TariffBook
    return TariffBook.load()


class TestPlanner:
    @pytest.mark.parametrize("eco", [False, True])
    def test_presets(self, presets, outage_presets, eco):
        from wattwise import Household
        for data in presets.values():
            h = Household.from_dict(data)
            r = plan(h, outage_presets[data["outage_preset"]], settings=PlanSettings(eco_mode=eco))
            assert r.feasible
            assert r.csp.is_complete_and_valid(r.optimized.assignment)
            assert r.baseline.violations, "every sample routine has at least one problem to fix"
            assert r.advice and r.explanations is not None and len(r.explanations) == len(r.csp.variables)
            if not eco:   # without shortening runs, energy is identical
                assert r.optimized.usage.daily_kwh == pytest.approx(r.baseline.usage.daily_kwh)

    def test_tou_preset_saves_money(self, presets, outage_presets):
        from wattwise import Household
        data = presets["Large home with EV (7 kW, Time-of-Use meter)"]
        r = plan(Household.from_dict(data), outage_presets[data["outage_preset"]])
        assert r.savings > 5000
        assert r.optimized.usage.mdi_kw < r.baseline.usage.mdi_kw
        assert r.optimized.usage.mdi_kw <= data["max_load_kw"]

    def test_eco_keeps_protected_status(self, presets, outage_presets):
        from wattwise import Household
        data = presets["Winter protected home (2 kW)"]
        normal = plan(Household.from_dict(data), outage_presets[data["outage_preset"]])
        eco = plan(Household.from_dict(data), outage_presets[data["outage_preset"]],
                   settings=PlanSettings(eco_mode=True))
        assert normal.optimized.bill.category == "unprotected"
        assert any(a.level == "error" and "protected" in a.title for a in normal.advice)
        assert eco.optimized.bill.category == "protected"
        assert eco.optimized.bill.units <= 200
        assert eco.savings > 4000

    def test_valid_baseline_is_never_beaten_by_worse_plan(self):
        h = make_household([fridge(), Appliance("Iron", 1000, 30, "07:00", "22:00", "08:00")],
                           sanctioned_load_kw=6, meter="tou")
        r = plan(h, NO_OUTAGE)
        assert not r.baseline.violations
        assert r.optimized.bill.total <= r.baseline.bill.total + 1e-9

    def test_infeasible_plan_reports_error(self):
        h = make_household([Appliance("Washer", 500, 120, "09:00", "12:00", "09:00")])
        r = plan(h, OutageSchedule.from_string("10:00-11:00"))
        assert not r.feasible and r.savings == 0
        assert r.advice[0].level == "error"

    def test_standard_meter_time_shift_has_no_bill_effect(self):
        h = make_household([fridge(), Appliance("Iron", 1000, 30, "07:00", "22:00", "09:00")])
        r = plan(h, OutageSchedule.from_string("09:00-10:00"))
        assert r.optimized.bill.total == pytest.approx(r.baseline.bill.total)
        assert any("Same bill" in a.title for a in r.advice)
