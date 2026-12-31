# ⚡ WattWise

**A constraint-based smart home energy scheduler for tariff-aware and load-shedding-aware bill reduction**

COMP-212L Programming for AI Lab - Semester Project - Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology
Track: AI Agent / Search

| Member | Role | Main files |
|---|---|---|
| Junaid Ahmed (Lead) | Backend & Streamlit interface | `models.py`, `tariff.py`, `app.py`, `charts.py` |
| Syed Muhammad Muhib Ali Bukhari | Core algorithm design (CSP scheduler & optimizer) | `csp.py`, `optimizer.py`, `planner.py` |
| Ahsan Khan | Data wrangling & feature engineering | `data_wrangling.py`, `energy.py`, `advisor.py`, `scripts/` |

---

![WattWise dashboard - EV home on a Time-of-Use meter](docs/screenshots/plan_ev.png)

## The problem

Pakistani electricity bills are slab-based. For an un-protected consumer, crossing a slab limit re-prices
**every** unit of the month, not just the extra ones: 200 units cost Rs 6,682 but 201 units cost Rs 7,703
(energy + fixed charges, 3 kW connection). A protected household that crosses 200 units loses its protected status for
six months. Homes of 5 kW and above pay Time-of-Use (ToU) rates, where a peak-hour unit costs Rs 46.85 and an
off-peak unit Rs 34.53, plus a fixed charge based on their maximum demand. On top of that, scheduled
load-shedding makes some hours unusable.

Families run heavy appliances (washing machine, iron, pump, AC, EV charger) at habitual times, so they pay
more than necessary, trip breakers, and cross slab limits without noticing.

## The solution

WattWise treats a household's day as a **constraint-satisfaction and optimisation problem**:

1. **Household energy model (OOP)** - `Appliance`, `Household`, `OutageSchedule`, `Tariff` → `SlabTariff` /
   `TimeOfUseTariff`, `TariffBook`, and a slab-aware bill calculator using the official NEPRA tariff
   (S.R.O. 279(I)/2026).
2. **Data wrangling & profiling (Pandas/NumPy)** - cleans a messy appliance wattage table and a messy hourly
   meter log, builds hourly load profiles, daily totals and features, and projects month-end units with a
   95% interval and slab-crossing probabilities.
3. **CSP scheduler** - backtracking search with **MRV** and **forward checking** places every appliance run inside
   its comfort window, outside load-shedding, under the maximum simultaneous load, with run gaps and
   "A after B" rules. If no schedule exists, it explains why.
4. **Cost optimizer** - **simulated annealing** or **hill climbing** (with restarts and a steepest-descent polish)
   lowers the projected monthly bill. Eco mode may shorten flexible runs, but only when that saves more than
   the comfort it costs (in practice: to stay under a slab cliff).
5. **Rule-based advisor** - twelve IF-THEN rules turn the numbers into plain-language advice: savings,
   problems in the current routine, slab warnings, protected-status risk, peak shifting, maximum demand,
   and a "why this time?" reason for every appliance.
6. **Streamlit dashboard** - edit appliances and tariff, then see the schedule timeline with outage and peak
   overlay, before/after bill, slab tracker, load profile, search statistics and convergence, all as
   Matplotlib charts.

No model training is needed: everything is search, rules and data processing from the course labs.

## Results (from `python scripts/run_experiments.py`)

| Sample household | Mode | Usual bill | WattWise bill | Saving | Problems fixed |
|---|---|---:|---:|---:|---:|
| Summer AC home (3 kW, standard meter) | Normal | Rs 35,159 | Rs 35,159 | Rs 0 | 4 |
| Summer AC home (3 kW, standard meter) | Eco | Rs 35,159 | Rs 30,943 | **Rs 4,216 (12.0%)** | 4 |
| Large home with EV (7 kW, ToU meter) | Normal | Rs 66,132 | Rs 59,437 | **Rs 6,695 (10.1%)** | 1 |
| Large home with EV (7 kW, ToU meter) | Eco | Rs 66,132 | Rs 58,152 | **Rs 7,980 (12.1%)** | 1 |
| Winter protected home (2 kW) | Normal | Rs 7,386 | Rs 7,386 | Rs 0 | 1 |
| Winter protected home (2 kW) | Eco | Rs 7,386 | Rs 2,890 | **Rs 4,496 (60.9%)** | 1 |

* **On a standard meter, moving appliances in time does not change the bill** (every unit costs the same
  at any hour). There WattWise's value is a routine with no load-shedding clashes and no overloads, plus slab
  savings in Eco mode: shortening the AC by one hour a day keeps the summer home under 700 units, and
  shortening the heater by 30 minutes keeps the winter home protected.
* On a ToU meter, shifting the EV, lounge AC, iron, pump and washer out of the 19:00-23:00 June peak and
  apart from each other cuts peak units and the maximum-demand fixed charge (8.15 kW → 4.40 kW).
* **CSP heuristics:** on 30 random 12-appliance households, MRV + forward checking needed **8.8 values tried
  on average vs 10,437 for plain backtracking**, which gave up on 2 instances within the 100,000-value budget.
* **SA vs hill climbing:** both reach the best known plan on most cases, but on the EV home hill climbing gets stuck
  in all 10 runs (bill Rs 59,656, peak demand 5.6 kW) while simulated annealing reaches Rs 59,437 (4.4 kW) in 10/10.

Full tables and charts: [`results/RESULTS.md`](results/RESULTS.md).

## Quick start

```bash
# Python 3.10 or newer
pip install -r requirements.txt

streamlit run app.py            # dashboard at http://localhost:8501
python cli.py --preset 2        # terminal / Google Colab demo (--eco, --algorithm hill, --outage "09:00-10:00")
python -m pytest                # 90 tests
python scripts/run_experiments.py   # regenerate results/
```

In the dashboard: choose a sample household in the sidebar (or edit the **Appliances** tab), set the month,
units used so far, load-shedding schedule and load limit, then press **Optimize schedule**.

## How it works

```mermaid
flowchart LR
    A[Appliances, tariff, outages, units so far] --> B[Household model<br/>OOP classes]
    M[Raw meter log] --> W[Data wrangling<br/>clean, profile, project] --> A
    B --> BL[Baseline<br/>usual habits]
    B --> CSP[CSP solver<br/>backtracking + MRV + FC]
    CSP -->|first valid plan| LS[Local search<br/>SA / hill climbing + polish]
    LS --> CM[Cost model<br/>projected monthly bill]
    CM --> LS
    BL --> ADV[Rule-based advisor]
    LS --> ADV
    ADV --> UI[Streamlit dashboard<br/>Matplotlib charts]
```

* **Time model.** A day is 48 slots of 30 minutes (meters record maximum demand over 30-minute intervals).
  The plan repeats daily and wraps around midnight.
* **CSP.** One variable per appliance run; a value is `(start slot, length)`. Unary constraints (window, outage,
  load on its own) shrink each domain before search; the global load constraint, run order/gap and
  "after" rules are checked during search. Forward checking removes values that became impossible after each
  assignment; an empty domain triggers an immediate backtrack.
* **Cost model.** Projected units = units so far + plan's daily kWh × remaining days. The bill uses the exact
  tariff rules (single-slab pricing for un-protected, previous-slab benefit for protected, minimum charge for
  lifeline, ToU peak/off-peak with fixed charge on max(50% sanctioned load, MDI)). The optimizer minimises
  `bill + comfort penalty (Eco) + tiny penalty for moving away from the usual time`.
* **Local search.** Neighbours move one run (shift or jump) or two runs at once. SA accepts worse moves with
  probability `exp(-Δ/T)`, `T` cooling from the average uphill step to 1/1000 of it. Three restarts; the best plan
  ever seen is kept, then a steepest-descent pass (single and pair moves) polishes it.

More detail: [`docs/TECHNICAL_GUIDE.md`](docs/TECHNICAL_GUIDE.md).

## Project structure

```
wattwise/
├── app.py                      Streamlit dashboard (5 tabs)
├── cli.py                      Terminal / Colab demo
├── wattwise/
│   ├── timeutils.py            30-minute slots, HH:MM parsing, midnight wrap-around
│   ├── tariff.py               Slab, Tariff, SlabTariff, TimeOfUseTariff, TariffBook, BillBreakdown
│   ├── models.py               Appliance, Household, OutageSchedule
│   ├── energy.py               Load profiles, usage projection, CostModel (objective function)
│   ├── data_wrangling.py       Catalog + meter-log cleaning, features, profiles, month-end projection
│   ├── csp.py                  SchedulingCSP: backtracking, MRV, forward checking, diagnosis
│   ├── optimizer.py            Simulated annealing, hill climbing, restarts, polish
│   ├── advisor.py              Rule-based advisor and per-run explanations
│   ├── planner.py              End-to-end pipeline: plan(household, outage) -> PlanResult
│   └── charts.py               Matplotlib charts
├── data/
│   ├── tariff_nepra_2026.json  Official residential tariff and peak hours
│   ├── sample_households.json  3 demo households
│   ├── outage_schedules.csv    Illustrative feeder load-shedding patterns
│   └── raw/                    Messy appliance catalog + synthetic meter log
├── scripts/                    generate_sample_data.py, run_experiments.py
├── tests/                      90 pytest tests (tariff, models, CSP, optimizer, data, app)
├── results/                    RESULTS.md, CSVs, figures
└── docs/                       Technical guide, screenshots
```

## Data sources and assumptions

* **Tariff:** NEPRA uniform residential tariff, S.R.O. 279(I)/2026 (February 2026), from the
  [IESCO tariff guide](https://www.iesco.com.pk/tariff-guide). Rates exclude GST, electricity duty, FCA and quarterly
  adjustments; an 18% GST estimate can be switched on. Update `data/tariff_nepra_2026.json` when NEPRA revises rates.
* **Peak hours:** NEPRA decision TCD-01 PESCO (2025): Dec-Feb 17:00-21:00, Mar-May and Sep-Nov 18:00-22:00, Jun-Aug 19:00-23:00.
* **Appliance wattages** are typical ratings for common appliances; users should enter their nameplate values.
* **Load-shedding presets** are illustrative feeder patterns; users can type their own feeder's schedule.
* **The meter log is synthetic** (generated by `scripts/generate_sample_data.py`, then deliberately damaged),
  because real Pakistani smart-meter exports are not publicly available.
* The plan assumes the remaining days of the month look like the planned day; the MDI used for ToU fixed charges
  is the plan's highest 30-minute demand; dependencies (`after`) are within the same calendar day.
* Protected/lifeline status rules are simplified to this month's units (the real rule also looks at the previous 6 months).
