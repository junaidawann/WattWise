# WattWise - Technical guide

This guide explains every part of the system in plain language, in the order the data flows.

---

## 1. Time model (`timeutils.py`)

* One day = **48 slots of 30 minutes**. Slot 0 is 00:00-00:30, slot 47 is 23:30-24:00.
* Why 30 minutes? Pakistani meters measure **Maximum Demand (MDI)** as the highest average load over a
  30-minute interval, and most appliance runs are multiples of 30 minutes.
* The day is **cyclic**: a 2-hour run starting at 23:00 uses slots 46, 47, 0, 1. Windows such as `21:00-09:00`
  and outages such as `23:00-01:00` cross midnight correctly.
* Outages are rounded **outwards** (09:15-10:00 blocks the whole 09:00-09:30 slot: there is no power for part of it).
  Comfort windows are rounded **inwards** (a window starting 09:15 lets a run start at 09:30 at the earliest).
  Both choices are the safe ones.

## 2. Tariff and bill calculator (`tariff.py`)

Class hierarchy (inheritance + polymorphism):

```
Tariff (abstract: bill(), max_rate)
├── SlabTariff        lifeline, protected, un-protected
└── TimeOfUseTariff   peak / off-peak
TariffBook            loads the JSON, chooses the tariff, handles status changes
BillBreakdown         energy, fixed, minimum-charge adjustment, tax, total, explanation
```

Rules implemented (S.R.O. 279(I)/2026):

| Rule | Example |
|---|---|
| Un-protected: **all** units at the rate of the slab reached | 250 units → 250 × 33.10 |
| Protected: benefit of **one previous slab** | 150 units → 100 × 10.54 + 50 × 13.01 |
| Lifeline: no slab benefit, no fixed charge, minimum charge Rs 75 (1-phase) / Rs 150 (3-phase) | 10 units → Rs 75 |
| Fixed charge (non-ToU) = slab's Rs/kW/month × sanctioned load | 250 units, 3 kW → 350 × 3 |
| Status change: lifeline > 100 → protected; protected > 200 → un-protected | 201 units "protected" → billed un-protected |
| ToU mandatory at ≥ 5 kW; peak Rs 46.85, off-peak Rs 34.53 | |
| ToU fixed charge = 675 × max(50% sanctioned load, MDI) | 7 kW, MDI 4.2 → 675 × 4.2 |

Units are rounded half-up to whole units (a meter bills whole units). The value is first rounded to 6 decimals, so
floating-point noise (118.4999999 vs 118.5000001) can never put two equal schedules in different slabs; a test
caught exactly this bug.

## 3. Household model (`models.py`)

* `Appliance` - power, run length, runs per day, comfort window, usual start time(s), shiftable or fixed,
  optional minimum length (Eco mode), minimum gap between runs, optional `after` rule. It validates itself
  (e.g. a 2-hour run cannot fit a 1-hour window) and computes its slots and daily kWh.
* `OutageSchedule` - parses text like `09:00-10:00, 23:00-01:00`, gives a 48-slot mask and contiguous blocks.
* `Household` - connection (sanctioned load, category, meter, phase), maximum simultaneous load, billing
  month, units so far, days elapsed. It validates names and rules and builds the **background load profile**
  (fixed appliances; zero during outages because there is no grid power).

## 4. Data wrangling and profiling (`data_wrangling.py`)

**Appliance catalog** (`data/raw/appliance_catalog_raw.csv`, 42 messy rows → 37 clean):
parse power written as `1.5 kW`, `1500W`, `200`; drop missing/negative/zero power; merge duplicates
(case-insensitive, median power); fill missing hours with the category median; add features: daily kWh,
monthly units, load class (light/medium/heavy, `pd.cut`), shiftable hint.

**Meter log** (`data/raw/meter_log_raw.csv`, synthetic, 1,040 messy hourly rows → 1,032 clean):

| Step | Pandas / NumPy |
|---|---|
| Read two timestamp formats, drop unreadable | `pd.to_datetime(format=...)` per format |
| Blank / `ERR` readings → missing | `pd.to_numeric(errors="coerce")` |
| Drop duplicate hours | `drop_duplicates` |
| Remove negative readings and impossible spikes (> 3 × sanctioned load in one hour) | boolean masks |
| Complete hourly timeline | `reindex(pd.date_range(freq="h"))` |
| Fill short gaps (≤ 3 h) | `interpolate(limit=3, limit_area="inside")` |
| Fill longer gaps | median of the same hour of day (`groupby().transform("median")`) |

Features: date, hour, weekday, weekend flag, NEPRA peak-hour flag, daily totals, peak kWh, 7-day rolling mean,
peak share, load factor; hour-of-day profile for all days / weekdays / weekends.

**Month-end projection** (statistical extrapolation):

* units so far = sum of the days in the current billing cycle
* mean projection = units so far + (average of the last 14 days) × remaining days
* trend projection = units so far + straight line fitted with `np.polyfit`, extended over the remaining days
* 95% interval = mean projection ± 1.96 × σ × √(remaining days) (days treated as independent)
* P(month ends above a slab limit T) = 1 - Φ((T + 0.5 - projection) / (σ√days)), using `math.erf`

## 5. Cost model (`energy.py`)

For a schedule (an **assignment** `{(appliance, run): (start slot, length)}`):

1. load profile (kW per slot) = background + each run's power in its slots (NumPy)
2. daily kWh = Σ profile × 0.5 h; daily peak kWh = Σ over NEPRA peak slots; MDI = max(profile)
3. projected units = units so far + daily kWh × remaining days (same for peak units)
4. bill = `TariffBook.bill(...)` with the correct category/meter
5. **objective** = bill + comfort penalty + disruption penalty

* **Comfort penalty** (Eco mode only) = kWh given up × remaining days × (1.05 × the highest unit rate).
  Because this is more than any unit costs, shortening a run never pays off for ordinary per-unit savings. It only
  pays off when it drops the whole month into a cheaper slab (or, on ToU, lets heavy loads stop overlapping).
* **Disruption penalty** = Rs 0.10 per slot moved from the usual time. It is tiny, so it never beats a real saving;
  it only breaks ties, so appliances stay at their usual time when moving them gains nothing.

The **baseline** is the household's current habits (usual start times, full length), costed with the same model.
Its constraint violations are listed by `SchedulingCSP.violations()`.

## 6. CSP scheduler (`csp.py`)

**Variables:** one per daily run of each shiftable appliance.
**Values:** `(start slot, length)`.
**Constraints:**

| ID | Type | Meaning |
|---|---|---|
| C1 | unary | run lies completely inside its comfort window |
| C2 | unary | run never overlaps load-shedding |
| C3 | unary | background load + this appliance ≤ max load |
| C4 | global | background + all runs ≤ max load in every slot |
| C5 | binary | runs of one appliance are ordered, don't overlap, keep the minimum gap (cyclic) |
| C6 | binary | `after` rule: dependent runs start after the prerequisite's first run ends |

**Algorithm:**

```
node-consistency: apply C1-C3 to build each domain
pre-checks: background over limit? 'after' loop? any empty domain? -> explain and stop
backtrack(domains):
    if every variable assigned: return success
    var = MRV(domains)                 # smallest domain; tie -> most constraints -> biggest power
    for value in ordered(domains[var]):  # full length first, cheapest slots, closest to usual time
        if consistent(var, value):
            assign; add its load
            new_domains = forward_check(var, value)   # prune C4/C5/C6 conflicts from unassigned vars
            if no domain is empty and backtrack(new_domains): return success
            undo; backtracks += 1
    return failure
```

When search fails, the solver reports which appliances most often had their domain wiped out and suggests
fixes (raise the load limit, widen windows, fewer runs, Eco mode). A node budget (200,000 values) guarantees
the app never hangs.

**Why the heuristics matter (experiment E3):** on 30 random 12-appliance households, plain backtracking tried
10,437 values on average and gave up twice; MRV alone tried 259; MRV + forward checking tried 8.8.

## 7. Local search optimizer (`optimizer.py`)

The CSP returns the *first* valid schedule. Local search makes it *cheap*:

* **Neighbours:** move one run (50%: shift ±30-120 min; 35%: jump to any valid start; 15%: jump with any allowed
  length in Eco mode), or with probability 0.2 move **two** runs at once. Invalid neighbours are rejected by
  `csp.consistent()`, so the search only ever visits valid schedules.
* **Hill climbing:** accept only improvements.
* **Simulated annealing:** also accept a worse neighbour with probability `exp(-Δ / T)`.
  `T0` = average size of an uphill step (measured with 80 random moves), cooled geometrically to `T0 / 1000`.
* **Restarts:** 3 runs from the CSP solution with fresh randomness; the best plan ever seen is kept.
* **Polish:** steepest descent over every single-run move, then over every pair of the five heaviest runs,
  repeated until nothing improves.
* If the household's usual routine is already valid and better than the CSP's plan, the search starts from it, so
  the plan can never cost more than a valid routine.

**Why SA (experiment E2):** on the 7 kW EV home, hill climbing gets stuck with the EV and the bedroom AC overlapping
(maximum demand 5.6 kW); escaping needs a temporarily worse move. SA reaches the better plan (4.4 kW) in 10/10 seeds.
A brute-force test (`test_matches_brute_force_optimum`) checks that the optimizer finds the true optimum on a small
instance.

## 8. Rule-based advisor (`advisor.py`)

Forward-chaining: every rule is `IF condition THEN advice`, all rules fire in order.

| ID | IF | THEN |
|---|---|---|
| R1 | CSP failed | explain why, with fixes |
| R2 | plan cheaper / same / dearer | savings summary (and why "same" on a standard meter) |
| R3 | usual routine breaks constraints | list outage clashes, overloads, broken rules |
| R4 | projected units just **below** a slab limit | Rs jump if crossed + daily kWh budget to stay under |
| R5 | projected units just **above** a slab limit | Rs saved by cutting back + which appliance, how many minutes |
| R6 | protected/lifeline consumer over its limit | status loss warning with both bills |
| R7 | Eco mode shortened runs | what was shortened and why |
| R8 | ToU and peak kWh fell | kWh moved out of peak and Rs per unit saved |
| R9 | ToU and maximum demand fell | MDI before/after and fixed-charge effect |
| R10 | fixed appliances use peak energy | efficiency tip |
| R11 | standard meter < 5 kW and ToU would be cheaper | tariff comparison |
| R12 | plan feasible | safety summary (highest load, outages avoided) |

`explain_runs()` gives each run a reason: outside window, outage clash, overload if moved back, higher MDI if moved
back, `after` rule, peak saving in Rs, shortened (Eco), or kept at the usual time.

## 9. Dashboard (`app.py`, `charts.py`)

| Tab | Content |
|---|---|
| Plan | 4 KPIs, advice cards, schedule timeline (usual vs plan with outage/peak overlay), "why" table, CSV download, slab tracker, bill comparison, load profile vs limit |
| Appliances | editable table (add/remove rows), validation messages, cleaned wattage catalog |
| Consumption analysis | upload or sample meter log, cleaning report, hourly profile, daily chart, month-end projection with interval, "use these figures" button |
| Algorithms | CSP variables, domain sizes after each unary constraint, values tried, backtracks, FC prunes; SA statistics and convergence chart; bill calculation details |
| Tariff | full tariff table, rules, peak hours, quick bill calculator |

## 10. Testing

`python -m pytest` runs 90 tests: hand-calculated bills for every slab and category, time wrap-around, model
validation, CSP correctness and failure diagnosis, MRV choice, forward-checking pruning, optimizer validity,
determinism and brute-force optimality, end-to-end plans for every preset, data-cleaning counts, projection maths,
and a headless run of the Streamlit app. Verified on Python 3.10 (pandas 2.1, NumPy 1.26, Streamlit 1.50) and
Python 3.13 (pandas 3.0, NumPy 2.5, Streamlit 1.68).

## 11. Limitations and future work

* The plan is one representative day repeated for the rest of the month; weekday/weekend plans are a natural extension.
* Status rules use this month only; the real protected rule looks at the last 6 months.
* Taxes, FCA and quarterly adjustments are excluded (GST can be estimated).
* Rooftop solar / net metering and battery (UPS) charging are not modelled.
* Load-shedding is assumed known in advance; real schedules change, so the plan should be re-run when they do.
