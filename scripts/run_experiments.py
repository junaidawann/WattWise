"""Reproduce every number in results/RESULTS.md.

    python scripts/run_experiments.py

E1  Savings on the three sample households (normal and Eco mode)
E2  Simulated annealing vs hill climbing (10 random seeds each)
E3  CSP heuristics ablation: plain backtracking vs +MRV vs +MRV+forward checking
    on 30 randomly generated, tightly constrained households
E4  Effect of load-shedding severity on the summer household
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wattwise import Appliance, Household, OutageSchedule, PlanSettings, TariffBook, plan  # noqa: E402
from wattwise.csp import SchedulingCSP  # noqa: E402
from wattwise.models import load_households  # noqa: E402

OUT = ROOT / "results"
FIG = OUT / "figures"
BLUE, GREY, ORANGE = "#257de0", "#8c8c8c", "#f47230"


def style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)


def e1_savings(book, presets, outages):
    rows = []
    for name, data in presets.items():
        for eco in (False, True):
            t = time.perf_counter()
            r = plan(Household.from_dict(data), outages[data["outage_preset"]], book, PlanSettings(eco_mode=eco))
            rows.append({
                "Household": name, "Mode": "Eco" if eco else "Normal",
                "Usual units": round(r.baseline.usage.month_units), "Plan units": round(r.optimized.usage.month_units),
                "Usual bill (Rs)": round(r.baseline.bill.total), "Plan bill (Rs)": round(r.optimized.bill.total),
                "Saving (Rs)": round(r.savings), "Saving (%)": round(r.savings_pct, 1),
                "Problems fixed": len(r.baseline.violations),
                "Peak demand (kW)": f"{r.baseline.usage.mdi_kw:.2f} -> {r.optimized.usage.mdi_kw:.2f}",
                "Runtime (s)": round(time.perf_counter() - t, 2),
            })
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [f"{n.split(' (')[0]}\n{m}" for n, m in zip(df["Household"], df["Mode"])]
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["Usual bill (Rs)"], 0.4, color=GREY, label="Usual routine")
    ax.bar([i + 0.2 for i in x], df["Plan bill (Rs)"], 0.4, color=BLUE, label="WattWise plan")
    for i, s in zip(x, df["Saving (%)"]):
        ax.text(i + 0.2, df["Plan bill (Rs)"][i], f"-{s:g}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Projected monthly bill (Rs)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style(ax, "E1 - Projected bill: usual routine vs WattWise plan")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "e1_savings.png", dpi=150)
    plt.close(fig)
    return df


def e2_sa_vs_hill(book, presets, outages, seeds=10):
    rows = []
    for name, data in presets.items():
        for eco in (False, True):
            res = {}
            for alg in ("sa", "hill"):
                objs, times = [], []
                for seed in range(seeds):
                    t = time.perf_counter()
                    r = plan(Household.from_dict(data), outages[data["outage_preset"]], book,
                             PlanSettings(algorithm=alg, eco_mode=eco, seed=seed))
                    times.append(time.perf_counter() - t)
                    objs.append(r.search.best_objective)
                res[alg] = (objs, times)
            best_known = min(min(res["sa"][0]), min(res["hill"][0]))
            for alg, (objs, times) in res.items():
                rows.append({
                    "Household": name.split(" (")[0], "Mode": "Eco" if eco else "Normal",
                    "Algorithm": "Simulated annealing" if alg == "sa" else "Hill climbing",
                    "Mean objective (Rs)": round(sum(objs) / len(objs), 1),
                    "Worst objective (Rs)": round(max(objs), 1),
                    "Runs reaching best known": f"{sum(abs(o - best_known) < 0.5 for o in objs)}/{seeds}",
                    "Mean time (s)": round(sum(times) / len(times), 2),
                })
    return pd.DataFrame(rows)


def random_household(rng: random.Random, n_shiftable: int) -> tuple[Household, OutageSchedule]:
    kinds = [("Pump", 750), ("Washer", 500), ("Iron", 1000), ("Heater", 1000), ("Kettle", 1500),
             ("Microwave", 1200), ("Vacuum", 1200), ("Dryer", 1800), ("Geyser", 2000), ("Charger", 900)]
    apps = [Appliance("Fridge", 150, 1440, usual_starts="00:00", shiftable=False)]
    for i in range(n_shiftable):
        kind, watts = rng.choice(kinds)
        dur = rng.choice([30, 60, 60, 90, 120])
        start = rng.randint(6, 17)
        length = rng.randint(max(3, dur // 60 + 2), 7)
        apps.append(Appliance(f"{kind} {i + 1}", watts, dur, f"{start:02d}:00", f"{min(start + length, 24):02d}:00",
                              f"{start:02d}:00"))
    outs = []
    for _ in range(rng.randint(1, 3)):
        h = rng.randint(6, 21)
        outs.append((f"{h:02d}:00", f"{h + 1:02d}:00"))
    h = Household("Random", apps, sanctioned_load_kw=3.0, max_load_kw=rng.choice([2.0, 2.5, 3.0]), month=6)
    return h, OutageSchedule(outs, "random")


def e3_ablation(n_instances=30, n_shiftable=12, budget=100_000):
    rng = random.Random(2026)
    variants = [("Plain backtracking", False, False), ("+ MRV", True, False), ("+ MRV + forward checking", True, True)]
    rows = []
    made = 0
    while made < n_instances:
        h, o = random_household(rng, n_shiftable)
        made += 1
        for label, mrv, fc in variants:
            csp = SchedulingCSP(h, o)
            t = time.perf_counter()
            r = csp.solve(max_nodes=budget, use_mrv=mrv, use_fc=fc)
            rows.append({"instance": made, "variant": label, "solved": r.solved,
                         "proved_infeasible": (not r.solved) and not r.stats.budget_exceeded,
                         "gave_up": r.stats.budget_exceeded, "nodes": r.stats.nodes,
                         "backtracks": r.stats.backtracks, "ms": (time.perf_counter() - t) * 1000})
    df = pd.DataFrame(rows)
    summary = df.groupby("variant", sort=False).agg(
        **{"Solved": ("solved", "sum"), "Proved infeasible": ("proved_infeasible", "sum"),
           "Gave up (budget)": ("gave_up", "sum"), "Median values tried": ("nodes", "median"),
           "Mean values tried": ("nodes", "mean"), "Mean backtracks": ("backtracks", "mean"),
           "Mean time (ms)": ("ms", "mean")}).round(1).reset_index().rename(columns={"variant": "Variant"})
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(summary["Variant"], summary["Mean values tried"], color=[GREY, ORANGE, BLUE])
    ax.set_yscale("log")
    ax.set_ylabel("Mean values tried (log scale)")
    style(ax, f"E3 - CSP search effort on {n_instances} random households ({n_shiftable} shiftable appliances)")
    for i, v in enumerate(summary["Mean values tried"]):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "e3_csp_ablation.png", dpi=150)
    plt.close(fig)
    return summary, df


def e4_outages(book, presets, outages):
    name = "Summer AC home (3 kW, standard meter)"
    rows = []
    for oname, o in outages.items():
        r = plan(Household.from_dict(presets[name]), o, book)
        rows.append({"Load-shedding": oname, "Hours/day": o.hours_per_day, "Valid plan": r.feasible,
                     "Clashes in usual routine": sum("load-shedding" in v for v in r.baseline.violations),
                     "Plan units": round(r.optimized.usage.month_units) if r.feasible else None,
                     "Plan bill (Rs)": round(r.optimized.bill.total) if r.feasible else None,
                     "CSP values tried": r.csp_result.stats.nodes})
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    book = TariffBook.load()
    presets = load_households(ROOT / "data" / "sample_households.json")
    outages = OutageSchedule.presets(ROOT / "data" / "outage_schedules.csv")
    e1 = e1_savings(book, presets, outages)
    print("E1 done")
    e2 = e2_sa_vs_hill(book, presets, outages)
    print("E2 done")
    e3, e3_raw = e3_ablation()
    print("E3 done")
    e4 = e4_outages(book, presets, outages)
    for df, fname in [(e1, "e1_savings.csv"), (e2, "e2_sa_vs_hill.csv"), (e3, "e3_csp_ablation.csv"),
                      (e3_raw, "e3_csp_ablation_raw.csv"), (e4, "e4_outages.csv")]:
        df.to_csv(OUT / fname, index=False)
    md = ["# WattWise - experiment results", "",
          "Generated by `python scripts/run_experiments.py`. Bills are projected monthly tariff charges "
          "(energy + fixed) under S.R.O. 279(I)/2026, without taxes, FCA or other surcharges.", "",
          "## E1 - Savings on the sample households", "", e1.to_markdown(index=False), "",
          "![E1](figures/e1_savings.png)", "",
          "## E2 - Simulated annealing vs hill climbing (10 seeds)", "", e2.to_markdown(index=False), "",
          "## E3 - CSP heuristics ablation (30 random households, 12 shiftable appliances, budget 100,000 values)",
          "", e3.to_markdown(index=False), "", "![E3](figures/e3_csp_ablation.png)", "",
          "## E4 - Load-shedding severity (Summer AC home)", "", e4.to_markdown(index=False), ""]
    (OUT / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print((OUT / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
