"""Local-search cost optimizer: hill climbing and simulated annealing.

The CSP gives a *valid* schedule. Local search then improves it:

  1. propose a neighbour schedule:
       - move one run (shift it by 30-120 min, or jump to a random valid time,
         or - in Eco mode - change its length), or
       - move two runs at once (a "pair move"; needed when two heavy appliances
         must swap places, e.g. an EV charger and an AC, to lower peak demand);
  2. reject the neighbour if it breaks any constraint (checked by the CSP);
  3. hill climbing accepts only neighbours that lower the objective;
     simulated annealing also accepts worse neighbours with probability
     exp(-delta / T); the temperature T falls geometrically from T0 to T0/1000,
     which lets the search escape local minima early and settle down later;
  4. the search is restarted a few times from the CSP solution with fresh
     randomness, and the best schedule ever seen is kept, so the result is
     never worse than the starting schedule;
  5. a final steepest-descent "polish" pass tries every valid value of every
     run and applies the best improving move until none is left.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np

from .csp import SchedulingCSP
from .energy import Assignment, CostModel, Evaluation, RunKey, RunValue
from .timeutils import SLOTS_PER_DAY


@dataclass
class SearchStats:
    algorithm: str
    restarts: int = 0
    iterations: int = 0
    proposals_rejected: int = 0     # neighbours that broke a constraint
    accepted: int = 0
    improvements: int = 0           # times a new best was found
    uphill_accepted: int = 0        # worse moves accepted (SA only)
    polish_moves: int = 0           # improvements found by the final steepest-descent pass
    start_objective: float = 0.0
    best_objective: float = 0.0
    initial_temperature: float = 0.0
    time_ms: float = 0.0
    best_history: list[float] = field(default_factory=list)
    current_history: list[float] = field(default_factory=list)


class LocalSearchOptimizer:
    PAIR_MOVE_PROB = 0.2

    def __init__(self, csp: SchedulingCSP, cost: CostModel, *, algorithm: str = "sa",
                 iterations: int = 4000, restarts: int = 3, seed: int = 42):
        if algorithm not in ("sa", "hill"):
            raise ValueError("algorithm must be 'sa' (simulated annealing) or 'hill' (hill climbing)")
        if iterations < 1 or restarts < 1:
            raise ValueError("iterations and restarts must be positive")
        self.csp = csp
        self.cost = cost
        self.algorithm = algorithm
        self.iterations = iterations
        self.restarts = restarts
        self.rng = random.Random(seed)
        self.by_length = {v: {} for v in csp.variables}
        for v, values in csp.domains.items():
            for s, n in values:
                self.by_length[v].setdefault(n, []).append((s, n))

    # ------------------------------------------------------------- neighbours
    def _propose(self, var: RunKey, cur: RunValue) -> RunValue:
        s, n = cur
        r = self.rng.random()
        if r < 0.5:                                    # small shift, same length
            step = self.rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
            return ((s + step) % SLOTS_PER_DAY, n)
        if r < 0.85 or len(self.by_length[var]) == 1:  # jump, same length
            return self.rng.choice(self.by_length[var][n])
        return self.rng.choice(self.csp.domains[var])  # jump, any allowed length

    def _neighbour(self, assignment: Assignment, stats: SearchStats, tries: int = 25) -> Assignment | None:
        variables = self.csp.variables
        for _ in range(tries):
            k = 2 if len(variables) > 1 and self.rng.random() < self.PAIR_MOVE_PROB else 1
            trial = dict(assignment)
            ok = True
            for var in self.rng.sample(variables, k):
                cand = self._propose(var, trial[var])
                if cand == trial[var] or not self.csp.consistent(var, cand, trial):
                    ok = False
                    break
                trial[var] = cand
            if ok:
                return trial
            stats.proposals_rejected += 1
        return None

    def _initial_temperature(self, assignment: Assignment, current: float, samples: int = 80) -> float:
        """T0 = average size of an uphill step, so ~37% of typical uphill moves are accepted at first."""
        probe = SearchStats("probe")
        deltas = []
        for _ in range(samples):
            trial = self._neighbour(assignment, probe)
            if trial is None:
                continue
            d = self.cost.evaluate(trial).objective - current
            if d > 0:
                deltas.append(d)
        return float(np.mean(deltas)) if deltas else 1.0

    # ---------------------------------------------------------------- search
    def optimize(self, initial: Assignment) -> tuple[Assignment, Evaluation, SearchStats]:
        if not self.csp.is_complete_and_valid(initial):
            raise ValueError("Local search needs a complete, valid starting schedule")
        t0 = time.perf_counter()
        stats = SearchStats(self.algorithm)
        start_eval = self.cost.evaluate(initial)
        best, best_eval = dict(initial), start_eval
        stats.start_objective = start_eval.objective
        if not self.csp.variables:
            stats.best_objective = best_eval.objective
            return best, best_eval, stats

        if self.algorithm == "sa":
            stats.initial_temperature = self._initial_temperature(initial, start_eval.objective)
        record_every = max(1, self.iterations // 150)

        for _ in range(self.restarts):
            stats.restarts += 1
            current, cur_eval = dict(initial), start_eval
            t_start = stats.initial_temperature
            t_end = t_start * 1e-3
            for k in range(self.iterations):
                stats.iterations += 1
                trial = self._neighbour(current, stats)
                if trial is not None:
                    trial_eval = self.cost.evaluate(trial)
                    delta = trial_eval.objective - cur_eval.objective
                    if self.algorithm == "hill":
                        accept = delta < -1e-9
                    else:
                        temp = t_start * (t_end / t_start) ** (k / max(1, self.iterations - 1))
                        accept = delta < -1e-9 or (temp > 0 and self.rng.random() < math.exp(-delta / temp))
                        if accept and delta > 1e-9:
                            stats.uphill_accepted += 1
                    if accept:
                        stats.accepted += 1
                        current, cur_eval = trial, trial_eval
                        if cur_eval.objective < best_eval.objective - 1e-9:
                            best, best_eval = dict(current), cur_eval
                            stats.improvements += 1
                if k % record_every == 0 or k == self.iterations - 1:
                    stats.best_history.append(best_eval.objective)
                    stats.current_history.append(cur_eval.objective)

        best, best_eval, stats.polish_moves = self.polish(best, best_eval)
        while True:      # pair polish: try moving two runs together, then re-polish
            improved = self.pair_polish(best, best_eval)
            if improved is None:
                break
            best, best_eval = improved
            best, best_eval, extra = self.polish(best, best_eval)
            stats.polish_moves += 1 + extra
        if stats.polish_moves:
            stats.best_history.append(best_eval.objective)
            stats.current_history.append(best_eval.objective)
        stats.best_objective = best_eval.objective
        stats.time_ms = (time.perf_counter() - t0) * 1000
        return best, best_eval, stats

    def polish(self, assignment: Assignment, evaluation: Evaluation, max_passes: int = 20):
        """Steepest-descent clean-up: try every valid value of every run and take the
        single best improving move, until no move helps. The result is a local optimum
        with respect to moving any one run."""
        current, cur_eval, moves = dict(assignment), evaluation, 0
        for _ in range(max_passes):
            best_move, best_eval = None, cur_eval
            for var in self.csp.variables:
                load_wo = self.csp.load_of(current, exclude=var)
                for val in self.csp.domains[var]:
                    if val == current[var] or not self.csp.consistent(var, val, current, load_wo):
                        continue
                    trial = dict(current)
                    trial[var] = val
                    ev = self.cost.evaluate(trial)
                    if ev.objective < best_eval.objective - 1e-9:
                        best_move, best_eval = (var, val), ev
            if best_move is None:
                break
            current[best_move[0]] = best_move[1]
            cur_eval = best_eval
            moves += 1
        return current, cur_eval, moves

    def pair_polish(self, assignment: Assignment, evaluation: Evaluation,
                    max_evaluations: int = 60_000):
        """Best improving move of TWO runs at once among the heaviest runs (the ones that
        decide peak demand). Returns (assignment, evaluation) or None if nothing helps.
        Skipped when the neighbourhood is too large (keeps the app responsive)."""
        heavy = sorted(self.csp.variables, key=lambda v: self.csp.app[v[0]].power_kw, reverse=True)[:5]
        pairs = [(a, b) for i, a in enumerate(heavy) for b in heavy[i + 1:]]
        size = sum(len(self.csp.domains[a]) * len(self.csp.domains[b]) for a, b in pairs)
        if not pairs or size > max_evaluations:
            return None
        best = None
        best_obj = evaluation.objective - 1e-9
        for a, b in pairs:
            base = {k: v for k, v in assignment.items() if k not in (a, b)}
            for va in self.csp.domains[a]:
                if not self.csp.consistent(a, va, base):
                    continue
                with_a = dict(base)
                with_a[a] = va
                for vb in self.csp.domains[b]:
                    if (va, vb) == (assignment[a], assignment[b]):
                        continue
                    if not self.csp.consistent(b, vb, with_a):
                        continue
                    trial = dict(with_a)
                    trial[b] = vb
                    ev = self.cost.evaluate(trial)
                    if ev.objective < best_obj:
                        best, best_obj = (trial, ev), ev.objective
        return best
