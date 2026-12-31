"""WattWise - Streamlit dashboard.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from wattwise import charts
from wattwise.data_wrangling import (add_features, clean_appliance_catalog, clean_meter_log,
                                     daily_summary, hourly_profile, project_month_end)
from wattwise.models import Appliance, Household, OutageSchedule, load_households
from wattwise.planner import PlanSettings, plan
from wattwise.tariff import SlabTariff, TariffBook

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
CATEGORY_LABELS = {"unprotected": "Un-protected", "protected": "Protected (<= 200 units for 6 months)",
                   "lifeline": "Lifeline (<= 100 units)"}
EDITOR_COLUMNS = ["name", "power_w", "duration_min", "runs_per_day", "shiftable", "window_start",
                  "window_end", "usual_starts", "min_duration_min", "min_gap_min", "after"]

st.set_page_config(page_title="WattWise", page_icon="⚡", layout="wide")


# ------------------------------------------------------------------ cached data
@st.cache_resource
def tariff_book() -> TariffBook:
    return TariffBook.load(DATA / "tariff_nepra_2026.json")


@st.cache_data
def presets() -> dict:
    return load_households(DATA / "sample_households.json")


@st.cache_data
def outage_presets_raw() -> pd.DataFrame:
    return pd.read_csv(DATA / "outage_schedules.csv", dtype=str)


def outage_presets() -> dict[str, OutageSchedule]:
    return OutageSchedule.presets(DATA / "outage_schedules.csv")


@st.cache_data
def appliance_catalog():
    return clean_appliance_catalog(pd.read_csv(DATA / "raw" / "appliance_catalog_raw.csv"))


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


# ------------------------------------------------------------------ state
def load_preset(name: str):
    p = presets()[name]
    df = pd.DataFrame(p["appliances"])
    for col, default in [("runs_per_day", 1), ("shiftable", True), ("window_start", "00:00"),
                         ("window_end", "24:00"), ("min_duration_min", None), ("min_gap_min", 0),
                         ("after", None), ("usual_starts", "")]:
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].where(df[col].notna(), default)
    df["min_duration_min"] = pd.to_numeric(df["min_duration_min"], errors="coerce")
    df["after"] = df["after"].astype(object).where(df["after"].notna(), "")
    st.session_state.appliances = df[EDITOR_COLUMNS].reset_index(drop=True)
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
    for key, cast in (("sanctioned_load_kw", float), ("category", str), ("meter", str), ("phase", str),
                      ("max_load_kw", float), ("month", int), ("units_so_far", float),
                      ("days_elapsed", int), ("cycle_days", int)):
        st.session_state[f"in_{key}"] = cast(p[key])
    st.session_state.in_peak_so_far = float(p.get("peak_units_so_far") or 0.0)
    st.session_state.in_peak_known = p.get("peak_units_so_far") is not None
    st.session_state.in_outage_preset = p.get("outage_preset", "No load-shedding")
    st.session_state.in_custom_outage = ""
    st.session_state.preset_description = p.get("description", "")
    st.session_state.loaded_preset = name
    st.session_state.result = None


def on_preset_change():
    load_preset(st.session_state.preset_choice)


def apply_projection(units: float, days: int, peak: float, month: int):
    """Button callback: runs before the next rerun, so widget values may be changed here."""
    st.session_state.in_units_so_far = units
    st.session_state.in_days_elapsed = days
    st.session_state.in_peak_so_far = peak
    st.session_state.in_peak_known = True
    st.session_state.in_month = month


if "loaded_preset" not in st.session_state:
    load_preset(next(iter(presets())))
    st.session_state.preset_choice = st.session_state.loaded_preset


def rows_to_appliances(df: pd.DataFrame) -> tuple[list[Appliance], list[str]]:
    apps, errors = [], []
    for i, row in df.iterrows():
        if pd.isna(row.get("name")) or str(row.get("name")).strip() == "":
            continue
        try:
            def num(key, default=None):
                v = row.get(key)
                return default if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else v
            apps.append(Appliance(
                name=str(row["name"]), power_w=num("power_w"), duration_min=num("duration_min"),
                runs_per_day=int(num("runs_per_day", 1)), shiftable=bool(num("shiftable", True)),
                window_start=str(num("window_start", "00:00")), window_end=str(num("window_end", "24:00")),
                usual_starts=str(num("usual_starts", "")), min_duration_min=num("min_duration_min"),
                min_gap_min=int(num("min_gap_min", 0)), after=(str(num("after", "")).strip() or None)))
        except (ValueError, TypeError) as exc:
            errors.append(f"Row {i + 1} ({row.get('name')}): {exc}")
    return apps, errors


# ------------------------------------------------------------------ sidebar
book = tariff_book()
with st.sidebar:
    st.title("⚡ WattWise")
    st.caption("Tariff-aware and load-shedding-aware appliance scheduler")
    st.selectbox("Sample household", list(presets()), key="preset_choice", on_change=on_preset_change)

    st.subheader("Connection")
    sanctioned = st.number_input("Sanctioned load (kW)", 0.5, 50.0, step=0.5, key="in_sanctioned_load_kw")
    tou_forced = sanctioned >= book.tou_mandatory_from_kw
    category = st.selectbox("Consumer category", list(CATEGORY_LABELS), key="in_category",
                            format_func=CATEGORY_LABELS.get, disabled=tou_forced)
    if tou_forced:
        st.caption(f"{sanctioned:g} kW is 5 kW or more, so the Time-of-Use tariff is mandatory.")
        meter = "tou"
    else:
        meter = st.radio("Meter", ["standard", "tou"], key="in_meter", horizontal=True,
                         format_func={"standard": "Standard", "tou": "Time-of-Use"}.get)
    phase = st.radio("Supply", ["single", "three"], key="in_phase", horizontal=True,
                     format_func={"single": "Single phase", "three": "Three phase"}.get)
    max_load = st.number_input("Max simultaneous load (kW)", 0.5, 50.0, step=0.1, key="in_max_load_kw",
                               help="Keep total load under this to avoid breaker trips / high MDI.")

    st.subheader("Billing month")
    month = st.selectbox("Month", list(range(1, 13)), key="in_month", format_func=lambda m: MONTHS[m - 1])
    cycle = st.number_input("Days in billing cycle", 28, 31, key="in_cycle_days")
    if st.session_state.in_days_elapsed >= cycle:
        st.session_state.in_days_elapsed = int(cycle) - 1
    elapsed = st.slider("Days already passed", 0, int(cycle) - 1, key="in_days_elapsed")
    so_far = st.number_input("Units used so far this month", 0.0, 10000.0, step=1.0, key="in_units_so_far",
                             help="Current meter reading minus last bill's reading.")
    peak_so_far = None
    if meter == "tou":
        known = st.checkbox("I know my peak units so far", key="in_peak_known")
        if known:
            st.session_state.in_peak_so_far = float(min(st.session_state.get("in_peak_so_far", 0.0), so_far))
            peak_so_far = st.number_input("Peak units so far", 0.0, float(max(so_far, 0.0)), step=1.0,
                                          key="in_peak_so_far")
    p_start, p_end = book.peak_window(month)
    st.caption(f"Peak hours in {MONTHS[month - 1]}: {p_start}-{p_end}")

    st.subheader("Load-shedding")
    opts = list(outage_presets())
    outage_choice = st.selectbox("Feeder schedule", opts + ["Custom"], key="in_outage_preset")
    custom = ""
    if outage_choice == "Custom":
        custom = st.text_area("Outage times", key="in_custom_outage", placeholder="09:00-10:00, 15:00-16:00")

    st.subheader("Optimizer")
    algorithm = st.radio("Local search", ["sa", "hill"], horizontal=True, key="algo",
                         format_func={"sa": "Simulated annealing", "hill": "Hill climbing"}.get)
    eco = st.toggle("Eco mode (may shorten flexible runs)", value=False, key="eco",
                    help="Only for appliances with a minimum duration. Runs are shortened only when the "
                         "bill falls by more than the comfort value of the energy given up.")
    comfort = 1.05
    if eco:
        comfort = st.slider("Comfort value (x highest unit rate)", 1.0, 3.0, 1.05, 0.05,
                            help="Higher = shorten runs only for bigger savings.")
    gst = st.toggle("Add 18% GST estimate", value=False, key="gst")
    with st.expander("Advanced"):
        iterations = st.slider("Iterations per restart", 500, 10000, 3000, 500)
        restarts = st.slider("Restarts", 1, 8, 3)
        seed = st.number_input("Random seed", 0, 10_000, 42)
    run = st.button("Optimize schedule", type="primary", width="stretch", key="run")

# ------------------------------------------------------------------ build inputs
st.title("WattWise: smart home energy scheduler")
if st.session_state.get("preset_description"):
    st.caption(st.session_state.preset_description)

tab_plan, tab_apps, tab_data, tab_algo, tab_tariff = st.tabs(
    ["📅 Plan", "🔌 Appliances", "📈 Consumption analysis", "🧠 Algorithms", "🧾 Tariff"])

with tab_apps:
    st.subheader("Household appliances")
    st.markdown("**Shiftable** appliances are scheduled by WattWise. Others run at their usual time every "
                "day (fridge, fans, lights). Times use 24-hour `HH:MM`; a window like `21:00`-`09:00` crosses "
                "midnight. Several usual starts are separated by commas.")
    edited = st.data_editor(
        st.session_state.appliances, num_rows="dynamic", width="stretch", hide_index=True,
        key=f"editor_{st.session_state.editor_version}",
        column_config={
            "name": st.column_config.TextColumn("Appliance", required=True),
            "power_w": st.column_config.NumberColumn("Power (W)", min_value=1, max_value=20000, step=10),
            "duration_min": st.column_config.NumberColumn("Minutes per run", min_value=1, max_value=1440, step=15),
            "runs_per_day": st.column_config.NumberColumn("Runs/day", min_value=1, max_value=6, step=1),
            "shiftable": st.column_config.CheckboxColumn("Shiftable"),
            "window_start": st.column_config.TextColumn("Window start"),
            "window_end": st.column_config.TextColumn("Window end"),
            "usual_starts": st.column_config.TextColumn("Usual start(s)"),
            "min_duration_min": st.column_config.NumberColumn("Min minutes (Eco)", min_value=1, step=15),
            "min_gap_min": st.column_config.NumberColumn("Gap between runs (min)", min_value=0, step=15),
            "after": st.column_config.TextColumn("Must run after"),
        })
    apps, app_errors = rows_to_appliances(edited)
    for e in app_errors:
        st.error(e)
    total_kwh = sum(a.daily_kwh for a in apps)
    st.caption(f"{len(apps)} appliances, about {total_kwh:.1f} kWh/day before load-shedding.")
    with st.expander("Appliance wattage catalog (cleaned with Pandas)"):
        cat_df, cat_rep = appliance_catalog()
        st.caption(f"Raw rows: {cat_rep['rows_in']} - invalid power dropped: {cat_rep['dropped_invalid_power']} "
                   f"- duplicates merged: {cat_rep['merged_duplicates']} - missing hours filled: "
                   f"{cat_rep['filled_missing_hours']} - clean rows: {cat_rep['rows_out']}. "
                   "Typical ratings; check the nameplate of your own appliance.")
        st.dataframe(cat_df, hide_index=True, width="stretch")

household, input_error = None, None
try:
    outage = (OutageSchedule.from_string(custom, "Custom") if outage_choice == "Custom"
              else outage_presets()[outage_choice])
    household = Household(name=st.session_state.loaded_preset, appliances=apps,
                          sanctioned_load_kw=sanctioned, category=category, meter=meter, phase=phase,
                          max_load_kw=max_load, month=month, units_so_far=so_far,
                          peak_units_so_far=peak_so_far, days_elapsed=elapsed, cycle_days=cycle)
    if app_errors:
        raise ValueError("Fix the appliance table errors first.")
    if not household.shiftable:
        raise ValueError("Mark at least one appliance as shiftable.")
except ValueError as exc:
    input_error = str(exc)

settings = PlanSettings(algorithm=algorithm, iterations=iterations, restarts=restarts, seed=int(seed),
                        eco_mode=eco, comfort_factor=comfort, tax_rate=0.18 if gst else 0.0)
signature = json.dumps([household.to_dict() if household else None,
                        outage.describe() if household else None, settings.__dict__], default=str)

if (run or st.session_state.get("result") is None) and household and not input_error:
    with st.spinner("Searching for the cheapest valid schedule..."):
        st.session_state.result = plan(household, outage, book, settings)
        st.session_state.signature = signature

result = st.session_state.get("result")

# ------------------------------------------------------------------ plan tab
with tab_plan:
    if input_error:
        st.error(input_error)
    if result is None:
        st.info("Enter your household and press **Optimize schedule**.")
    else:
        if st.session_state.get("signature") != signature:
            st.warning("Inputs changed since this plan was made. Press **Optimize schedule** to update it.")
        base, opt = result.baseline, result.optimized
        shown = opt or base
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Usual routine (projected)", rs(base.bill.total), border=True)
        if opt:
            delta = (f"-{rs(result.savings)}" if result.savings > 0.5 else
                     f"+{rs(-result.savings)}" if result.savings < -0.5 else None)
            c2.metric("WattWise plan (projected)", rs(opt.bill.total), delta=delta, delta_color="inverse",
                      border=True)
        else:
            c2.metric("WattWise plan", "No valid plan", border=True)
        c3.metric("Projected units", f"{shown.usage.month_units:,.0f}",
                  help=f"{shown.bill.slab_label} - {shown.bill.category_label}", border=True)
        c4.metric("Highest load", f"{shown.usage.mdi_kw:.2f} kW", help=f"Limit {household.max_load_kw:g} kW"
                  if household else None, border=True)
        st.caption(f"Tariff: {shown.bill.category_label} - {shown.bill.slab_label}. Bills are projected for the "
                   f"whole billing month ({result.household.units_so_far:.0f} units so far + plan x "
                   f"{result.household.remaining_days} remaining days). Excludes FCA and other surcharges"
                   + ("; includes 18% GST estimate." if gst else "; taxes not included."))

        st.subheader("What WattWise recommends")
        icons = {"error": "🚫", "warning": "⚠️", "success": "✅", "info": "ℹ️"}
        for a in result.advice:
            getattr(st, a.level)(f"**{a.title}**  \n{a.message}", icon=icons[a.level])

        if opt is not None:
            st.subheader("Your daily plan")
            show(charts.schedule_timeline(result))
            st.table(result.explanations.set_index("Appliance"))
            table = opt.runs_frame(result.peak_slots if result.meter == "tou" else None)
            st.download_button("Download plan (CSV)", table.to_csv(index=False).encode(), "wattwise_plan.csv",
                               "text/csv")
        st.subheader("Bill and slab position")
        show(charts.slab_tracker_chart(result))
        col_a, _ = st.columns([3, 1])
        with col_a:
            show(charts.cost_comparison_chart(result))
        st.subheader("Load through the day")
        show(charts.load_profile_chart(result))

# ------------------------------------------------------------------ data tab
with tab_data:
    st.subheader("Clean a meter log and project the month-end bill")
    st.markdown("Upload an hourly export with columns `timestamp` and `kwh`, or use the sample log. "
                "The sample is **synthetic** (generated by `scripts/generate_sample_data.py` and deliberately "
                "damaged) because real Pakistani smart-meter exports are not public.")
    up = st.file_uploader("Hourly meter CSV", type="csv")
    raw = pd.read_csv(up) if up is not None else pd.read_csv(DATA / "raw" / "meter_log_raw.csv")
    try:
        clean, report = clean_meter_log(raw, sanctioned)
        feats = add_features(clean, book.peak_windows)
        daily = daily_summary(feats)
        prof = hourly_profile(feats)
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown("**Cleaning report**")
            st.table(report.as_frame().set_index("Step"))
        with c2:
            st.markdown("**What the cleaning does**")
            st.markdown("1. Reads both timestamp formats (`2026-06-01 13:00` and `01/06/2026 13:00`), drops "
                        "unreadable ones.\n2. Drops duplicate hours, turns blanks and text like `ERR` into "
                        "missing values.\n3. Removes impossible readings: negative, or above 3 x sanctioned "
                        "load for a whole hour.\n4. Re-indexes to a complete hourly timeline, interpolates gaps "
                        "of up to 3 hours, and fills longer gaps with the median of the same hour of day.\n"
                        "5. Adds features: date, hour, weekday/weekend, NEPRA peak-hour flag, daily totals, "
                        "7-day rolling mean, peak share and load factor.")
        show(charts.hourly_profile_chart(prof))
        show(charts.daily_chart(daily))

        dates = sorted(set(daily.index.date))
        default_start = pd.Timestamp(dates[-1]).replace(day=1).date()
        if default_start < dates[0]:
            default_start = dates[0]
        cc1, cc2 = st.columns(2)
        cycle_start = cc1.date_input("Billing cycle started on", default_start, min_value=dates[0],
                                     max_value=dates[-1])
        lookback = cc2.slider("Days used for the average", 7, 28, 14)
        slab = book.slab_tariff_for("unprotected")
        proj = project_month_end(daily, cycle_start, int(cycle), lookback, slab.thresholds)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Units so far", f"{proj.units_so_far:.0f}", help=f"{proj.days_elapsed} days", border=True)
        m2.metric("Average per day", f"{proj.mean_daily:.1f} kWh", help=f"std {proj.std_daily:.2f} kWh",
                  border=True)
        m3.metric("Projected month-end", f"{proj.projected_units:.0f} units",
                  help=f"95% interval {proj.low_95:.0f}-{proj.high_95:.0f}; trend line gives "
                       f"{proj.projected_units_trend:.0f}", border=True)
        near = min(slab.thresholds, key=lambda t: abs(t - proj.projected_units))
        m4.metric(f"Chance of going above {near}", f"{100 * proj.crossing_probability[near]:.1f}%",
                  help="Normal approximation using the daily standard deviation.", border=True)
        show(charts.projection_chart(daily, proj, slab.thresholds))
        st.caption(f"Mean projection = units so far + recent daily average x {proj.remaining_days} remaining days. "
                   "The 95% interval assumes days vary independently around the average.")
        st.button("Use these figures in the planner", on_click=apply_projection,
                  args=(round(proj.units_so_far, 1), int(min(proj.days_elapsed, int(cycle) - 1)),
                        round(proj.peak_units_so_far, 1), int(pd.Timestamp(proj.as_of).month)),
                  help="Copies units so far, days passed, peak units and month into the sidebar.")
    except (ValueError, KeyError) as exc:
        st.error(f"Could not process this file: {exc}")

# ------------------------------------------------------------------ algorithm tab
with tab_algo:
    if result is None:
        st.info("Run the optimizer first.")
    else:
        st.subheader("1. Constraint satisfaction (backtracking + MRV + forward checking)")
        s = result.csp_result.stats
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Variables (appliance runs)", len(result.csp.variables), border=True)
        a2.metric("Values tried", s.nodes, border=True)
        a3.metric("Backtracks", s.backtracks, border=True)
        a4.metric("Values pruned by forward checking", s.fc_prunes, border=True)
        dom = pd.DataFrame([{"Run": f"{v[0]}" + (f" #{v[1] + 1}" if result.household.appliance(v[0]).runs_per_day > 1 else ""),
                             "In window": result.csp.unary_counts[v]["window"],
                             "+ no outage": result.csp.unary_counts[v]["window+outage"],
                             "+ load limit (final domain)": result.csp.unary_counts[v]["window+outage+load"]}
                            for v in result.csp.variables])
        st.markdown("Domain size of every variable after the unary constraints (smaller = MRV picks it earlier):")
        st.dataframe(dom, hide_index=True, width="stretch")
        st.caption(f"Solved in {s.time_ms:.1f} ms." if result.csp_result.solved else
                   f"No solution: {result.csp_result.reason}")
        if result.csp_report is not None:
            st.markdown(f"First valid schedule found by the CSP: **{rs(result.csp_report.bill.total)}**.")

        if result.search is not None:
            st.subheader("2. Local search cost optimizer")
            ss = result.search
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Iterations", f"{ss.iterations:,}", help=f"{ss.restarts} restarts", border=True)
            b2.metric("Moves accepted", f"{ss.accepted:,}", help=f"{ss.uphill_accepted} uphill (SA)", border=True)
            b3.metric("New best found", ss.improvements, help=f"+{ss.polish_moves} polish moves", border=True)
            b4.metric("Run time", f"{ss.time_ms / 1000:.2f} s", border=True)
            show(charts.convergence_chart(ss))
            st.caption("Objective = projected bill + comfort penalty (Eco mode) + a tiny penalty for moving "
                       "appliances away from their usual time. Restarts show as jumps back up.")

        st.subheader("3. Bill calculation")
        rows = []
        for name, rep in [("Usual routine", result.baseline), ("WattWise plan", result.optimized)]:
            if rep is None:
                continue
            b = rep.bill
            rows.append({"Schedule": name, "Units": b.units, "Tariff": f"{b.category_label} / {b.slab_label}",
                         "Energy": b.rate_description, "Energy (Rs)": round(b.energy_charge, 2),
                         "Fixed (Rs)": round(b.fixed_charge, 2), "Tax (Rs)": round(b.tax, 2),
                         "Total (Rs)": round(b.total, 2), "Notes": "; ".join(b.notes)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ------------------------------------------------------------------ tariff tab
with tab_tariff:
    st.subheader("NEPRA residential tariff used by WattWise")
    st.caption(book.source)
    rows = []
    for key in ("lifeline", "protected", "unprotected"):
        t = book[key]
        assert isinstance(t, SlabTariff)
        for s_ in t.slabs:
            rows.append({"Category": t.label, "Slab": s_.label, "Rate (Rs/unit)": s_.rate,
                         "Fixed (Rs/kW/month)": s_.fixed_per_kw})
    tou = book["tou"]
    rows.append({"Category": tou.label, "Slab": "Peak", "Rate (Rs/unit)": tou.peak_rate,
                 "Fixed (Rs/kW/month)": tou.fixed_per_kw})
    rows.append({"Category": tou.label, "Slab": "Off-peak", "Rate (Rs/unit)": tou.offpeak_rate,
                 "Fixed (Rs/kW/month)": tou.fixed_per_kw})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=35 * len(rows) + 40)
    for rule in book.data.get("rules", []):
        st.markdown(f"- {rule}")
    st.markdown("**Peak hours by month** (NEPRA): " + "; ".join(
        f"{MONTHS[m - 1][:3]} {w[0]}-{w[1]}" for m, w in sorted(book.peak_windows.items())))

    st.subheader("Quick bill calculator")
    q1, q2, q3, q4 = st.columns(4)
    q_units = q1.number_input("Units", 0, 5000, 250)
    q_cat = q2.selectbox("Category", list(CATEGORY_LABELS), format_func=CATEGORY_LABELS.get, key="q_cat")
    q_kw = q3.number_input("Sanctioned kW", 0.5, 50.0, 3.0, 0.5, key="q_kw")
    q_peak = q4.number_input("Peak units (ToU only)", 0, int(q_units), min(int(q_units), int(q_units * 0.2)))
    qb = book.bill(units=q_units, sanctioned_kw=q_kw, category=q_cat, meter="tou" if q_kw >= 5 else "standard",
                   peak_units=q_peak, mdi_kw=None, tax_rate=0.18 if gst else 0.0)
    st.markdown(f"**{rs(qb.total)}** - {qb.category_label}, {qb.slab_label}: {qb.rate_description}; "
                f"fixed charge {rs(qb.fixed_charge)}" + (f"; tax {rs(qb.tax)}" if qb.tax else "")
                + (f". {' '.join(qb.notes)}" if qb.notes else ""))
