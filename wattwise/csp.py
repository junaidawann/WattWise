"""Constraint-satisfaction scheduler (backtracking + MRV + forward checking).

CSP formulation
---------------
Variables : one variable per daily run of each shiftable appliance,
            e.g. ("Water Pump", 0), ("Water Pump", 1), ("Washing Machine", 0).
Domains   : (start_slot, n_slots) pairs. n_slots is the normal duration; in Eco mode
            shorter durations down to the appliance's minimum are also allowed.
Constraints
  C1 unary  - the whole run lies inside the appliance's comfort window
  C2 unary  - the run never overlaps a load-shedding slot
  C3 unary  - background load + this appliance <= max load (in every slot it uses)
  C4 global - background load + all runs <= max load in every slot
  C5 binary - runs of the same appliance are in order, do not overlap and keep the
              minimum gap between them
  C6 binary - 'after' rule: dependent runs start after the first run of the
              prerequisite appliance has finished

Search: depth-first backtracking.
  * MRV (minimum remaining values) picks the variable with the smallest domain;
    ties are broken by degree (most constraints) and then by power (biggest first).
  * Value ordering tries full-length runs first, then the cheapest slots, then the
    slots closest to the household's usual time.
  * Forward checking removes values that became impossible from the domains of
    unassigned variables after every assignment; an empty domain triggers an
    immediate backtrack (a "wipe-out").
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .energy import Assignment, RunKey, RunValue, run_slots
from .models import Appliance, Household, OutageSchedule
from .timeutils import SLOT_HOURS, SLOTS_PER_DAY, slot_to_time

EPS = 1e-9


@dataclass
class CSPStats:
    nodes: int = 0             # values tried
    backtracks: int = 0        # assignments undone
    fc_prunes: int = 0         # values removed by forward checking
    wipeouts: Counter = field(default_factory=Counter)  # variable -> times its domain emptied
    time_ms: float = 0.0
    initial_domain_sizes: dict = field(default_factory=dict)
    budget_exceeded: bool = False


@dataclass
class SolveResult:
    assignment: Assignment | None
    stats: CSPStats
    reason: str | None = None
    details: list[str] = field(default_factory=list)

    @property
    def solved(self) -> bool:
        return self.assignment is not None


class _Budget(Exception):
    pass


class SchedulingCSP:
    def __init__(self, household: Household, outage: OutageSchedule, *,
                 allow_trim: bool = False, price_hint: np.ndarray | None = None):
        self.household = household
        self.outage = outage
        self.allow_trim = allow_trim
        self.max_load = household.max_load_kw
        self.base = household.base_load_profile(outage)
        self.app: dict[str, Appliance] = {a.name: a for a in household.shiftable}
        self.variables: list[RunKey] = [(a.name, i) for a in household.shiftable
                                        for i in range(a.runs_per_day)]
        self.price = np.zeros(SLOTS_PER_DAY) if price_hint is None else np.asarray(price_hint, float)
        self.unary_counts: dict[RunKey, dict[str, int]] = {}
        self.domains: dict[RunKey, list[RunValue]] = {v: self._unary_domain(v) for v in self.variables}
        self.domain_sets = {v: set(d) for v, d in self.domains.items()}
        self.neighbors: dict[RunKey, set[RunKey]] = {v: set() for v in self.variables}
        for v in self.variables:
            for u in self.variables:
                if u != v and self._linked(v, u):
                    self.neighbors[v].add(u)

    # ------------------------------------------------------------------ domains
    def durations(self, a: Appliance) -> list[int]:
        if self.allow_trim:
            return list(range(a.n_slots, a.min_slots - 1, -1))
        return [a.n_slots]

    def _unary_domain(self, var: RunKey) -> list[RunValue]:
        a = self.app[var[0]]
        window = a.window_slots
        out = self.outage.slots
        counts = {"window": 0, "window+outage": 0, "window+outage+load": 0}
        values = []
        for n in self.durations(a):
            for s in range(SLOTS_PER_DAY):
                occ = [(s + k) % SLOTS_PER_DAY for k in range(n)]
                if not all(t in window for t in occ):                       # C1
                    continue
                counts["window"] += 1
                if any(t in out for t in occ):                                # C2
                    continue
                counts["window+outage"] += 1
                if any(self.base[t] + a.power_kw > self.max_load + EPS for t in occ):  # C3
                    continue
                counts["window+outage+load"] += 1
                values.append((s, n))
        self.unary_counts[var] = counts
        return values

    def _linked(self, v: RunKey, u: RunKey) -> bool:
        if v[0] == u[0]:
            return True
        return self.app[v[0]].after == u[0] or self.app[u[0]].after == v[0]

    # -------------------------------------------------------------- constraints
    def binary_ok(self, v: RunKey, val: RunValue, u: RunKey, uval: RunValue) -> bool:
        """C5 and C6 between two runs."""
        (vname, vi), (vs, vn) = v, val
        (uname, ui), (us, un) = u, uval
        if vname == uname:                                                    # C5
            if (vi < ui and not vs < us) or (vi > ui and not vs > us):
                return False
            gap = self.app[vname].gap_slots
            guarded = {(vs - gap + k) % SLOTS_PER_DAY for k in range(vn + 2 * gap)}
            if any((us + k) % SLOTS_PER_DAY in guarded for k in range(un)):
                return False
            return True
        if self.app[vname].after == uname and ui == 0:                       # C6
            return vs >= us + un
        if self.app[uname].after == vname and vi == 0:
            return us >= vs + vn
        return True

    def capacity_ok(self, var: RunKey, val: RunValue, load_without_var: np.ndarray) -> bool:
        """C4: does the run fit on top of everything else that is running?"""
        s, n = val
        kw = self.app[var[0]].power_kw
        return bool(np.all(load_without_var[run_slots(s, n)] + kw <= self.max_load + EPS))

    def consistent(self, var: RunKey, val: RunValue, assignment: Assignment,
                   load_without_var: np.ndarray | None = None) -> bool:
        """Full check of one value against a (partial) assignment."""
        if val not in self.domain_sets[var]:
            return False
        if load_without_var is None:
            load_without_var = self.load_of(assignment, exclude=var)
        if not self.capacity_ok(var, val, load_without_var):
            return False
        for u in self.neighbors[var]:
            if u in assignment and not self.binary_ok(var, val, u, assignment[u]):
                return False
        return True

    def load_of(self, assignment: Assignment, exclude: RunKey | None = None) -> np.ndarray:
        load = self.base.copy()
        for key, (s, n) in assignment.items():
            if key != exclude:
                load[run_slots(s, n)] += self.app[key[0]].power_kw
        return load

    def is_complete_and_valid(self, assignment: Assignment) -> bool:
        if set(assignment) != set(self.variables):
            return False
        return all(self.consistent(v, assignment[v], assignment) for v in self.variables)

    def violations(self, assignment: Assignment) -> list[str]:
        """Human-readable list of every broken constraint (used for the baseline)."""
        msgs = []
        for v, (s, n) in assignment.items():
            a = self.app[v[0]]
            occ = list(run_slots(s, n))
            label = f"{a.name}" + (f" (run {v[1] + 1})" if a.runs_per_day > 1 else "")
            if not all(t in a.window_slots for t in occ):
                msgs.append(f"{label} at {slot_to_time(s)} is outside its window "
                            f"{a.window_start}-{a.window_end}")
            hit = [t for t in occ if t in self.outage.slots]
            if hit:
                msgs.append(f"{label} at {slot_to_time(s)} runs into load-shedding "
                            f"({len(hit) * SLOT_HOURS:g} h of the run has no power)")
        load = self.load_of(assignment)
        over = np.where(load > self.max_load + EPS)[0]
        if len(over):
            worst = int(over[np.argmax(load[over])])
            msgs.append(f"Load exceeds the {self.max_load:g} kW limit in {len(over)} slot(s); "
                        f"worst {load[worst]:.2f} kW at {slot_to_time(worst)}")
        keys = list(assignment)
        for i, v in enumerate(keys):
            for u in keys[i + 1:]:
                if u in self.neighbors[v] and not self.binary_ok(v, assignment[v], u, assignment[u]):
                    if v[0] == u[0]:
                        msgs.append(f"{v[0]} runs overlap or are closer than the minimum gap")
                    else:
                        first, second = (u, v) if self.app[v[0]].after == u[0] else (v, u)
                        msgs.append(f"{second[0]} should start after {first[0]} finishes")
        return msgs

    # ------------------------------------------------------------------ search
    def _value_key(self, var: RunKey, val: RunValue):
        s, n = val
        a = self.app[var[0]]
        cost = float(self.price[run_slots(s, n)].sum()) * a.power_kw * SLOT_HOURS
        usual = a.usual_start_slots[min(var[1], len(a.usual_start_slots) - 1)]
        d = abs(s - usual) % SLOTS_PER_DAY
        return (-n, round(cost, 6), min(d, SLOTS_PER_DAY - d), s)

    def _select_mrv(self, domains, assignment) -> RunKey:
        unassigned = [v for v in self.variables if v not in assignment]
        return min(unassigned, key=lambda v: (
            len(domains[v]),
            -sum(1 for u in self.neighbors[v] if u not in assignment),
            -self.app[v[0]].power_kw,
            self.variables.index(v)))

    def _forward_check(self, var, val, assignment, domains, load, stats):
        new_domains = dict(domains)
        for u in self.variables:
            if u in assignment:
                continue
            kept = []
            for uval in domains[u]:
                if not self.capacity_ok(u, uval, load):
                    continue
                if u in self.neighbors[var] and not self.binary_ok(u, uval, var, val):
                    continue
                kept.append(uval)
            stats.fc_prunes += len(domains[u]) - len(kept)
            if not kept:
                stats.wipeouts[u] += 1
                return None
            new_domains[u] = kept
        return new_domains

    def solve(self, max_nodes: int = 200_000, use_mrv: bool = True, use_fc: bool = True) -> SolveResult:
        """Backtracking search. use_mrv / use_fc switch the heuristics off for experiments
        (without MRV variables are taken in list order; without FC, conflicts are only
        found when a value is tried)."""
        stats = CSPStats(initial_domain_sizes={v: len(d) for v, d in self.domains.items()})
        t0 = time.perf_counter()
        pre = self._precheck()
        if pre:
            stats.time_ms = (time.perf_counter() - t0) * 1000
            return SolveResult(None, stats, pre[0], pre[1])
        assignment: Assignment = {}
        load = self.base.copy()

        def backtrack(domains) -> bool:
            if len(assignment) == len(self.variables):
                return True
            var = (self._select_mrv(domains, assignment) if use_mrv
                   else next(v for v in self.variables if v not in assignment))
            kw = self.app[var[0]].power_kw
            for val in sorted(domains[var], key=lambda x: self._value_key(var, x)):
                stats.nodes += 1
                if stats.nodes > max_nodes:
                    raise _Budget
                if not self.consistent(var, val, assignment, load):
                    continue
                assignment[var] = val
                idx = run_slots(*val)
                load[idx] += kw
                pruned = (self._forward_check(var, val, assignment, domains, load, stats) if use_fc
                          else domains)
                if pruned is not None and backtrack(pruned):
                    return True
                load[idx] -= kw
                del assignment[var]
                stats.backtracks += 1
            return False

        try:
            ok = backtrack(self.domains)
        except _Budget:
            ok = False
            stats.budget_exceeded = True
        stats.time_ms = (time.perf_counter() - t0) * 1000
        if ok:
            return SolveResult(dict(assignment), stats)
        if stats.budget_exceeded:
            return SolveResult(None, stats, "The search budget ran out before a schedule was found.",
                               ["Try fewer runs, wider comfort windows or a higher load limit."])
        culprits = [f"{v[0]}" + (f" (run {v[1] + 1})" if self.app[v[0]].runs_per_day > 1 else "")
                    for v, _ in stats.wipeouts.most_common(3)]
        details = ["Every appliance fits on its own, but not all together."]
        if culprits:
            details.append("Appliances most often left with no valid time: " + ", ".join(culprits) + ".")
        details.append(f"Fixes: raise the load limit above {self.max_load:g} kW, widen comfort "
                       "windows, reduce runs per day, or allow Eco mode to shorten flexible runs.")
        return SolveResult(None, stats, "No schedule satisfies all constraints at the same time.", details)

    def _precheck(self) -> tuple[str, list[str]] | None:
        """Cheap checks that explain infeasibility before any search."""
        over = np.where(self.base > self.max_load + EPS)[0]
        if len(over):
            t = int(over[0])
            return ("Fixed appliances alone exceed the load limit.",
                    [f"Background load is {self.base[t]:.2f} kW at {slot_to_time(t)} but the limit "
                     f"is {self.max_load:g} kW."])
        # dependency cycles (A after B after A)
        for a in self.app.values():
            seen, cur = {a.name}, a.after
            while cur:
                if cur in seen:
                    return ("The 'after' rules form a loop.",
                            [f"{a.name} and {cur} each wait for the other."])
                seen.add(cur)
                cur = self.app[cur].after if cur in self.app else None
        details = []
        for v in self.variables:
            if self.domains[v]:
                continue
            a = self.app[v[0]]
            c = self.unary_counts[v]
            if c["window"] == 0:
                details.append(f"{a.name}: a {a.duration_min}-min run cannot fit inside "
                               f"{a.window_start}-{a.window_end}.")
            elif c["window+outage"] == 0:
                details.append(f"{a.name}: load-shedding ({self.outage.describe()}) leaves no "
                               f"{a.duration_min}-min gap with power inside {a.window_start}-{a.window_end}.")
            else:
                details.append(f"{a.name} ({a.power_w:g} W) plus the background load exceeds the "
                               f"{self.max_load:g} kW limit at every possible time.")
        if details:
            return ("Some appliances have no valid time at all.", details)
        for a in self.app.values():
            if a.runs_per_day > 1:
                need = a.runs_per_day * (min(self.durations(a)) + a.gap_slots)
                if need > SLOTS_PER_DAY:
                    return ("Runs per day do not fit.",
                            [f"{a.name}: {a.runs_per_day} runs plus a {a.min_gap_min}-min gap "
                             f"need more than 24 hours."])
        return None
