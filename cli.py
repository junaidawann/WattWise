"""Command-line demo (no browser needed - works in a terminal or Google Colab).

    python cli.py                      # first sample household
    python cli.py --preset 2 --eco     # second household, Eco mode
    python cli.py --preset 3 --algorithm hill --outage "09:00-10:00, 15:00-16:00"
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wattwise import Household, OutageSchedule, PlanSettings, TariffBook, plan
from wattwise.models import load_households

ROOT = Path(__file__).resolve().parent


def main():
    presets = load_households(ROOT / "data" / "sample_households.json")
    names = list(presets)
    p = argparse.ArgumentParser(description="WattWise appliance scheduler")
    p.add_argument("--preset", type=int, default=1, choices=range(1, len(names) + 1),
                   help=" | ".join(f"{i + 1}: {n}" for i, n in enumerate(names)))
    p.add_argument("--eco", action="store_true", help="allow shortening runs that have a minimum duration")
    p.add_argument("--algorithm", choices=["sa", "hill"], default="sa")
    p.add_argument("--outage", help="custom load-shedding, e.g. '09:00-10:00, 15:00-16:00'")
    p.add_argument("--gst", action="store_true", help="add an 18%% GST estimate")
    args = p.parse_args()

    data = presets[names[args.preset - 1]]
    household = Household.from_dict(data)
    outages = OutageSchedule.presets(ROOT / "data" / "outage_schedules.csv")
    outage = OutageSchedule.from_string(args.outage) if args.outage else outages[data["outage_preset"]]
    result = plan(household, outage, TariffBook.load(),
                  PlanSettings(algorithm=args.algorithm, eco_mode=args.eco, tax_rate=0.18 if args.gst else 0.0))

    print(f"\n=== {household.name} ===")
    print(f"Load-shedding: {outage.describe()}")
    print(f"Usual routine : Rs {result.baseline.bill.total:,.0f}  ({result.baseline.bill.units} units, "
          f"{result.baseline.bill.slab_label})")
    if result.feasible:
        print(f"WattWise plan : Rs {result.optimized.bill.total:,.0f}  ({result.optimized.bill.units} units, "
              f"{result.optimized.bill.slab_label})")
        print(f"Saving        : Rs {result.savings:,.0f} ({result.savings_pct:.1f}%)\n")
        print(result.explanations.to_string(index=False))
    print("\nAdvice:")
    for a in result.advice:
        print(f"  [{a.level.upper()}] {a.title}: {a.message}")
    if result.search:
        s = result.search
        print(f"\nCSP: {result.csp_result.stats.nodes} values tried, {result.csp_result.stats.backtracks} backtracks"
              f" | local search: {s.iterations} iterations, {s.improvements} improvements, {s.time_ms / 1000:.2f} s")


if __name__ == "__main__":
    main()
