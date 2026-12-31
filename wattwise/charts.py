"""Matplotlib charts for the dashboard and the report.

Colour roles (validated categorical palette, light mode):
  plan     = blue   #257de0      baseline = neutral grey #8c8c8c
  peak     = yellow #f2a600 (shaded window)   outage = grey hatching
  limit    = red    #ec4647 (status colour, always labelled)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .timeutils import SLOT_HOURS, SLOTS_PER_DAY  # noqa: E402

PLAN = "#257de0"
BASE = "#8c8c8c"
PEAK = "#f2a600"
LIMIT = "#ec4647"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SLAB_RAMP = ["#dbeafb", "#bcd7f6", "#9cc3f1", "#7cafec", "#5c9be6", "#3f86dd", "#2a6fc4", "#1d5aa3"]


def _style(ax, title: str | None = None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=10)


def _hour_axis(ax):
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)], rotation=0)
    ax.set_xlabel("Time of day", color=MUTED, fontsize=9)


def _spans(slot_set):
    """Contiguous blocks (start_hour, length_hours) from a set of slots."""
    blocks, run = [], None
    for s in range(SLOTS_PER_DAY):
        if s in slot_set:
            run = [s, 1] if run is None else [run[0], run[1] + 1]
        elif run is not None:
            blocks.append(run)
            run = None
    if run is not None:
        blocks.append(run)
    return [(b[0] * SLOT_HOURS, b[1] * SLOT_HOURS) for b in blocks]


def _shade(ax, result, show_peak: bool):
    handles = []
    for start, length in _spans(result.outage.slots):
        ax.axvspan(start, start + length, facecolor="#f2f2f2", edgecolor="#9e9e9e",
                   hatch="///", linewidth=0, zorder=0)
    if result.outage.slots:
        handles.append(Patch(facecolor="#f2f2f2", edgecolor="#9e9e9e", hatch="///",
                             label="Load-shedding"))
    if show_peak:
        for start, length in _spans(result.peak_slots):
            ax.axvspan(start, start + length, color=PEAK, alpha=0.14, linewidth=0, zorder=0)
        handles.append(Patch(color=PEAK, alpha=0.3, label="Peak hours (ToU)"))
    return handles


def _bar_segments(start_slot: int, n_slots: int):
    """Split a run that wraps past midnight into (x, width) pieces in hours."""
    s, e = start_slot, start_slot + n_slots
    if e <= SLOTS_PER_DAY:
        return [(s * SLOT_HOURS, n_slots * SLOT_HOURS)]
    return [(s * SLOT_HOURS, (SLOTS_PER_DAY - s) * SLOT_HOURS), (0, (e - SLOTS_PER_DAY) * SLOT_HOURS)]


def schedule_timeline(result):
    """Gantt chart: usual time (grey) vs WattWise plan (blue) for every run."""
    keys = sorted(result.baseline.assignment, key=lambda k: (result.household.appliance(k[0]).name, k[1]))
    n = max(1, len(keys))
    fig, ax = plt.subplots(figsize=(10, 0.55 * n + 1.6))
    handles = _shade(ax, result, result.meter == "tou")
    labels = []
    for row, key in enumerate(keys):
        a = result.household.appliance(key[0])
        labels.append(a.name + (f" #{key[1] + 1}" if a.runs_per_day > 1 else ""))
        y = n - 1 - row
        segs = _bar_segments(*result.baseline.assignment[key])
        ax.broken_barh(segs, (y + 0.02, 0.30), facecolors=BASE, edgecolor="white", linewidth=1)
        if result.optimized is not None:
            segs = _bar_segments(*result.optimized.assignment[key])
            ax.broken_barh(segs, (y - 0.36, 0.36), facecolors=PLAN, edgecolor="white", linewidth=1)
    ax.set_yticks([n - 1 - i for i in range(len(keys))])
    ax.set_yticklabels(labels, fontsize=9, color=TEXT)
    ax.set_ylim(-0.7, n - 0.3)
    _hour_axis(ax)
    _style(ax, "Daily schedule: usual time vs WattWise plan")
    handles = [Patch(color=BASE, label="Usual time"), Patch(color=PLAN, label="WattWise plan")] + handles
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
              frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def load_profile_chart(result):
    """Total kW drawn through the day, before vs after, with the load limit."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    handles = _shade(ax, result, result.meter == "tou")
    x = np.arange(SLOTS_PER_DAY + 1) * SLOT_HOURS
    b = result.baseline.usage.profile
    ax.step(x, np.append(b, b[-1]), where="post", color=BASE, linewidth=2, label="Usual routine")
    if result.optimized is not None:
        p = result.optimized.usage.profile
        ax.step(x, np.append(p, p[-1]), where="post", color=PLAN, linewidth=2, label="WattWise plan")
    limit = result.household.max_load_kw
    ax.axhline(limit, color=LIMIT, linestyle="--", linewidth=1.5)
    ax.text(0.2, limit, f" Load limit {limit:g} kW", color=LIMIT, va="bottom", fontsize=9)
    top = max(limit, b.max(), result.optimized.usage.profile.max() if result.optimized else 0)
    ax.set_ylim(0, top * 1.18)
    ax.set_ylabel("kW", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _hour_axis(ax)
    _style(ax, "Household load through the day")
    lines = ax.get_legend_handles_labels()[0]
    ax.legend(handles=lines + handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4,
              frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def cost_comparison_chart(result):
    """Stacked bars: energy + fixed (+ tax) for the usual routine and the plan."""
    reports = [result.baseline] + ([result.optimized] if result.optimized else [])
    names = ["Usual routine", "WattWise plan"][:len(reports)]
    energy = [r.bill.energy_charge + r.bill.min_charge_adjustment for r in reports]
    fixed = [r.bill.fixed_charge for r in reports]
    tax = [r.bill.tax for r in reports]
    fig, ax = plt.subplots(figsize=(7, 2.2 + 0.4 * len(reports)))
    y = np.arange(len(reports))[::-1]
    ax.barh(y, energy, color=PLAN, height=0.55, label="Energy charge", edgecolor="white", linewidth=2)
    ax.barh(y, fixed, left=energy, color="#7cafec", height=0.55, label="Fixed charge",
            edgecolor="white", linewidth=2)
    if any(tax):
        ax.barh(y, tax, left=np.add(energy, fixed), color="#c9def7", height=0.55, label="Tax (estimate)",
                edgecolor="white", linewidth=2)
    for yi, r in zip(y, reports):
        ax.text(r.bill.total, yi, f"  Rs {r.bill.total:,.0f}", va="center", fontsize=10, color=TEXT,
                fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10, color=TEXT)
    ax.set_xlim(0, max(r.bill.total for r in reports) * 1.25)
    ax.set_xlabel("Projected bill for this month (Rs)", color=MUTED, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _style(ax, "Projected monthly bill")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def slab_tracker_chart(result):
    """Where this month's units sit on the slab ladder (or peak/off-peak split for ToU)."""
    h = result.household
    so_far = h.units_so_far
    base_u = result.baseline.usage.month_units
    plan_u = result.optimized.usage.month_units if result.optimized else None
    if result.meter == "tou":
        reports = [("Usual routine", result.baseline)] + (
            [("WattWise plan", result.optimized)] if result.optimized else [])
        fig, ax = plt.subplots(figsize=(10, 2.0 + 0.4 * len(reports)))
        y = np.arange(len(reports))[::-1]
        for yi, (_, r) in zip(y, reports):
            pk, op = r.bill.peak_units, r.bill.offpeak_units
            ax.barh(yi, op, color=PLAN, height=0.55, edgecolor="white", linewidth=2)
            ax.barh(yi, pk, left=op, color=PEAK, height=0.55, edgecolor="white", linewidth=2)
            ax.text(op + pk, yi, f"  {pk} peak / {op} off-peak units", va="center", fontsize=9, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, _ in reports], fontsize=10, color=TEXT)
        ax.set_xlim(0, max(r.bill.units for _, r in reports) * 1.45)
        ax.set_xlabel("Projected units this month", color=MUTED, fontsize=9)
        _style(ax, "Time-of-Use tracker: peak vs off-peak units")
        ax.legend(handles=[Patch(color=PLAN, label="Off-peak units"), Patch(color=PEAK, label="Peak units")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False, fontsize=9)
        fig.tight_layout()
        return fig

    # Build the ladder the household actually climbs: its own slabs, then (above the
    # protected / lifeline limit) the slabs of the category it would fall into.
    order = result.book.CATEGORY_ORDER
    ladder, covered = [], 0
    for cat in order[order.index(h.category):]:
        for s in result.book.slab_tariff_for(cat).slabs:
            if s.lower - 1 >= covered:
                ladder.append((s.lower - 1, s.upper, s.rate, cat))
                covered = s.upper if s.upper is not None else float("inf")
    top_units = max(so_far, base_u, plan_u or 0)
    k = next(i for i, seg in enumerate(ladder) if seg[1] is None or top_units <= seg[1])
    k = min(k + 1, len(ladder) - 1)                              # show one slab beyond the top
    end = ladder[k][1] if ladder[k][1] is not None else ladder[k][0] + 100
    end = max(end, top_units * 1.08)
    segments = [(lo, min(hi if hi is not None else end, end), rate, cat)
                for lo, hi, rate, cat in ladder if lo < end]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    for i, (lo, hi, rate, cat) in enumerate(segments):
        ax.barh(0, hi - lo, left=lo, height=0.5, color=SLAB_RAMP[min(i, len(SLAB_RAMP) - 1)],
                edgecolor="white", linewidth=2)
        if hi - lo >= end * 0.06:
            star = "" if cat == h.category else "*"
            ax.text((lo + hi) / 2, 0, f"Rs {rate:.2f}{star}", ha="center", va="center", fontsize=8,
                    color=TEXT if i < 4 else "white")
    bounds = [s[0] for s in segments] + [end]
    marks = [("So far", so_far, MUTED, 0.42), ("Usual routine", base_u, BASE, 0.62)]
    if plan_u is not None:
        marks.append(("WattWise plan", plan_u, PLAN, 0.82))
    pad = end * 0.008
    for label, u, color, y in marks:
        ax.plot([u, u], [-0.25, y], color=color, linewidth=2)
        ax.plot(u, y, marker="o", markersize=7, color=color, markeredgecolor="white")
        # label beside the dot, on the side away from the other projection, so labels never cross lines
        others = [m[1] for m in marks[1:] if m[0] != label]
        left = label != "So far" and others and u < max(others)
        ax.text(u - pad if left else u + pad, y, f"{label}: {u:.0f}", ha="right" if left else "left",
                va="center", fontsize=9, color=TEXT)
    ax.set_ylim(-0.45, 1.15)
    ax.set_yticks([])
    ax.set_xlim(0, end)
    ax.set_xticks([b for b in bounds if b < end] + ([end] if ladder[k][1] is not None and
                                                     end == ladder[k][1] else []))
    label = f"Units this billing month (rate per unit, {result.book[h.category].label} consumer"
    if any(cat != h.category for *_, cat in segments):
        label += "; * = rate after losing that status"
    ax.set_xlabel(label + ")", color=MUTED, fontsize=9)
    ax.spines["left"].set_visible(False)
    _style(ax, "Monthly slab tracker")
    fig.tight_layout()
    return fig


def convergence_chart(search):
    """Objective (Rs) of the current and best schedule during local search."""
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.linspace(0, search.iterations, len(search.current_history))
    ax.plot(x, search.current_history, color="#9cc3f1", linewidth=1.2, label="Current schedule")
    ax.plot(x, search.best_history, color=PLAN, linewidth=2, label="Best so far")
    ax.set_xlabel("Iteration", color=MUTED, fontsize=9)
    ax.set_ylabel("Objective (Rs)", color=MUTED, fontsize=9)
    span = max(search.current_history + search.best_history) - min(search.current_history + search.best_history)
    fmt = "{:,.2f}" if span < 5 else "{:,.0f}"
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt.format(v)))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    name = "Simulated annealing" if search.algorithm == "sa" else "Hill climbing"
    _style(ax, f"{name}: search progress")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def hourly_profile_chart(profile):
    """Average kW by hour of day from the cleaned meter log."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    hours = np.arange(24)
    ax.bar(hours + 0.5, profile["all_days"], width=0.8, color=PLAN, label="All days")
    ax.plot(hours + 0.5, profile["weekends"], color="#f47230", marker="o", markersize=4, linewidth=1.5,
            label="Weekends")
    ax.set_ylabel("Average kW", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _hour_axis(ax)
    _style(ax, "Average hourly load profile (cleaned meter data)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def projection_chart(daily, projection, thresholds):
    """Cumulative units in the billing cycle with the projected end and 95% interval."""
    cyc = daily[daily.index >= projection.cycle_start]
    cum = cyc["kwh"].cumsum()
    days = np.arange(1, len(cum) + 1)
    total_days = projection.days_elapsed + projection.remaining_days
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(days, cum.to_numpy(), color=PLAN, linewidth=2, marker="o", markersize=4, label="Actual so far")
    fut = np.arange(projection.days_elapsed, total_days + 1)
    k = fut - projection.days_elapsed
    mid = projection.units_so_far + projection.mean_daily * k
    half = 1.96 * projection.std_daily * np.sqrt(k)
    ax.plot(fut, mid, color=PLAN, linestyle="--", linewidth=1.5, label="Projection (recent average)")
    ax.fill_between(fut, mid - half, mid + half, color=PLAN, alpha=0.15, linewidth=0, label="95% interval")
    top = projection.high_95 * 1.1
    for t in thresholds:
        if t <= top:
            ax.axhline(t, color="#bdbdbd", linewidth=1)
            ax.text(1, t, f"{t} units", fontsize=8, color=MUTED, va="bottom")
    ax.set_xlim(1, total_days)
    ax.set_ylim(0, top)
    ax.set_xlabel("Day of billing cycle", color=MUTED, fontsize=9)
    ax.set_ylabel("Cumulative units", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style(ax, "Month-end projection")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


def daily_chart(daily):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(daily.index, daily["kwh"], color="#9cc3f1", width=0.8, label="Daily units")
    ax.plot(daily.index, daily["rolling_7d"], color=PLAN, linewidth=2, label="7-day average")
    ax.set_ylabel("kWh per day", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style(ax, "Daily consumption")
    ax.legend(frameon=False, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
