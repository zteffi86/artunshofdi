"""
lydfraedbylgja.py — Demographic wave engine for Ártúnshöfði
═══════════════════════════════════════════════════════════════

Core computation: given svæði definitions, school plan, and existing
schools, compute yearly demand curves (GS + LS), capacity curves
(new schools + declining-enrollment spare from existing schools),
deficit, and per-school catchment metrics.

GS = Grunnskóli, LS = Leikskóli.
"""

import numpy as np
from forsendur import (
    H_GS, H_LS, EQ_GS, EQ_LS, NOW,
    EXISTING_SCHOOLS, SCHOOL_SIZES, SVAEDI, PRESETS,
    h_val, compute_amplitude, existing_school_spare,
    school_build_cost, school_floor_area, school_ops_per_year,
    LEAD_TIME, FIXED_OVERHEAD_GS, FIXED_OVERHEAD_LS,
    BUILDING_OPS_GS, BUILDING_OPS_LS, EININGAHUS_COST_PER_CHILD_YR,
)

START_YR = 2020
END_YR = 2065


def compute_svaedi_demand(svaedi, start=START_YR, end=END_YR):
    """
    Compute per-svæði, per-year GS and LS demand.

    Each svæði's units are spread uniformly over build_years starting at yr.
    This convolves h(τ) with a rectangular delivery pulse, producing smooth
    demand curves (matching the Hallar engine approach) instead of raw
    impulse spikes from single-year delivery.

    Returns:
        dict[sv_id] -> {"gs": np.array, "ls": np.array, "A": float}
    """
    n = end - start + 1
    result = {}
    for sv in svaedi:
        gs = np.zeros(n)
        ls = np.zeros(n)
        A = compute_amplitude(sv["mix"] if "mix" in sv else PRESETS[sv["preset"]]["mix"])

        by = max(1, sv.get("build_years", 1))
        u = sv["units"] / by  # units delivered per year

        for i in range(n):
            yr = start + i
            gs_sum = 0.0
            ls_sum = 0.0
            # Sum contributions from each delivery year in [yr_start, yr_start + by)
            for j in range(by):
                delivery_yr = sv["yr"] + j
                tau = yr - delivery_yr
                gs_sum += u * A * h_val(tau, H_GS)
                ls_sum += u * A * h_val(tau, H_LS)
            gs[i] = gs_sum
            ls[i] = ls_sum

        result[sv["id"]] = {"gs": gs, "ls": ls, "A": A}
    return result


def compute_existing_spare(exist_schools=None, start=START_YR, end=END_YR):
    """
    Compute time-varying spare capacity from existing neighborhood schools.

    Returns:
        {"gs": np.array, "ls": np.array}
    """
    es = exist_schools or EXISTING_SCHOOLS
    n = end - start + 1
    gs_spare = np.zeros(n)
    ls_spare = np.zeros(n)
    for school in es:
        for i in range(n):
            yr = start + i
            spare = existing_school_spare(school, yr)
            if school["type"] == "gs":
                gs_spare[i] += spare
            else:
                ls_spare[i] += spare
    return {"gs": gs_spare, "ls": ls_spare}


def compute_new_school_capacity(schools, start=START_YR, end=END_YR):
    """
    Compute capacity from NEW planned schools.

    Returns:
        {"gs": np.array, "ls": np.array}
    """
    n = end - start + 1
    gs_cap = np.zeros(n)
    ls_cap = np.zeros(n)
    for s in schools:
        for i in range(n):
            yr = start + i
            if s.get("is_temp"):
                close_yr = s.get("close_yr", s["open_yr"] + 15)
                is_open = s["open_yr"] <= yr < close_yr
            else:
                is_open = yr >= s["open_yr"]
            if is_open:
                if s["type"] == "gs":
                    gs_cap[i] += s["cap"]
                else:
                    ls_cap[i] += s["cap"]
    return {"gs": gs_cap, "ls": ls_cap}


def compute_per_school_demand(schools, svaedi, sv_demand, start=START_YR, end=END_YR):
    """
    Compute demand and metrics for each school from its assigned catchment.
    """
    n = end - start + 1
    result = {}

    for s in schools:
        demand = np.zeros(n)
        cap = np.zeros(n)
        curve_key = "gs" if s["type"] == "gs" else "ls"

        for sv_id in s.get("catchment", []):
            if sv_id in sv_demand:
                demand += sv_demand[sv_id][curve_key]

        for i in range(n):
            yr = start + i
            if s.get("is_temp"):
                close_yr = s.get("close_yr", s["open_yr"] + 15)
                is_open = s["open_yr"] <= yr < close_yr
            else:
                is_open = yr >= s["open_yr"]
            cap[i] = s["cap"] if is_open else 0

        demand_int = np.round(demand).astype(int)
        deficit = demand_int - cap.astype(int)
        util = np.where(cap > 0, np.round(demand / np.maximum(cap, 1) * 100), 0).astype(int)

        peak_demand = int(demand_int.max())
        peak_yr = start + int(np.argmax(demand_int))
        equil_demand = int(demand_int[-6]) if n > 6 else 0
        max_deficit = int(deficit.max())
        max_deficit_yr = start + int(np.argmax(deficit))

        open_idx = max(0, s["open_yr"] - start)
        close_idx = min(n, open_idx + 30)
        util_window = util[open_idx:close_idx]
        mean_util = int(np.mean(util_window)) if len(util_window) > 0 else 0

        catchment_units = sum(
            sv["units"] for sv in svaedi
            if sv["id"] in s.get("catchment", [])
        )

        result[s["id"]] = {
            "demand": demand_int,
            "cap": cap.astype(int),
            "deficit": deficit,
            "util": util,
            "metrics": {
                "peak_demand": peak_demand,
                "peak_yr": peak_yr,
                "equil_demand": equil_demand,
                "max_deficit": max_deficit,
                "max_deficit_yr": max_deficit_yr,
                "mean_util": mean_util,
                "undersized": max_deficit > 50,
                "oversized": mean_util < 60,
                "catchment_units": catchment_units,
            },
        }

    return result


def compute_all(svaedi, schools, exist_schools=None, start=START_YR, end=END_YR):
    """
    Master computation — aggregate + per-school.

    Returns dict with:
        data:  list of per-year dicts (includes both GS and LS per svæði)
        per_school: per-school metrics
        summary: aggregate peak/deficit/deadline metrics
        budget: fjárfestingaráætlun timeline
    """
    n = end - start + 1
    years = np.arange(start, end + 1)

    sv_demand = compute_svaedi_demand(svaedi, start, end)
    exist_spare = compute_existing_spare(exist_schools, start, end)
    new_cap = compute_new_school_capacity(schools, start, end)

    # Aggregate
    gs_total = sum(sv_demand[sv["id"]]["gs"] for sv in svaedi)
    ls_total = sum(sv_demand[sv["id"]]["ls"] for sv in svaedi)
    gs_cap = exist_spare["gs"] + new_cap["gs"]
    ls_cap = exist_spare["ls"] + new_cap["ls"]
    gs_int = np.round(gs_total).astype(int)
    ls_int = np.round(ls_total).astype(int)
    gs_deficit = gs_int - gs_cap.astype(int)
    ls_deficit = ls_int - ls_cap.astype(int)

    # Per-year data — includes BOTH gs and ls per svæði for chart toggling
    data = []
    for i in range(n):
        row = {
            "year": int(years[i]),
            "gs": int(gs_int[i]),
            "ls": int(ls_int[i]),
            "gs_cap": int(gs_cap[i]),
            "ls_cap": int(ls_cap[i]),
            "new_gs_cap": int(new_cap["gs"][i]),
            "new_ls_cap": int(new_cap["ls"][i]),
            "exist_gs_spare": int(exist_spare["gs"][i]),
            "exist_ls_spare": int(exist_spare["ls"][i]),
            "gs_deficit": int(gs_deficit[i]),
            "ls_deficit": int(ls_deficit[i]),
        }
        # Per-svæði GS and LS demand for stacked area charts
        for sv in svaedi:
            row[f"{sv['id']}_gs"] = int(round(sv_demand[sv["id"]]["gs"][i]))
            row[f"{sv['id']}_ls"] = int(round(sv_demand[sv["id"]]["ls"][i]))
            # Legacy key for backward compat (defaults to GS)
            row[sv["id"]] = row[f"{sv['id']}_gs"]
        data.append(row)

    # Summary metrics
    peak_gs = int(gs_int.max())
    peak_gs_yr = int(years[np.argmax(gs_int)])
    peak_ls = int(ls_int.max())
    peak_ls_yr = int(years[np.argmax(ls_int)])
    equil_gs = int(gs_int[-6]) if n > 6 else 0
    equil_ls = int(ls_int[-6]) if n > 6 else 0
    max_gs_def = int(gs_deficit.max())
    max_gs_def_yr = int(years[np.argmax(gs_deficit)])
    max_ls_def = int(ls_deficit.max())
    max_ls_def_yr = int(years[np.argmax(ls_deficit)])
    total_units = sum(sv["units"] for sv in svaedi)

    # Bráðabirgðaúrræði cost per year (positive deficit * cost factor)
    gs_temp_cost = np.maximum(0, gs_deficit) * EININGAHUS_COST_PER_CHILD_YR
    ls_temp_cost = np.maximum(0, ls_deficit) * EININGAHUS_COST_PER_CHILD_YR
    total_temp_cost = round(float(gs_temp_cost.sum() + ls_temp_cost.sum()))
    for i in range(n):
        data[i]["gs_temp_cost"] = round(float(gs_temp_cost[i]), 1)
        data[i]["ls_temp_cost"] = round(float(ls_temp_cost[i]), 1)
        data[i]["total_temp_cost"] = round(float(gs_temp_cost[i] + ls_temp_cost[i]), 1)

    # Decision deadlines
    gs_deadline, ls_deadline = None, None
    first_gs_def, first_ls_def = None, None
    for d in data:
        if d["year"] >= NOW and d["gs_deficit"] > 0 and first_gs_def is None:
            first_gs_def = d["year"]
            gs_deadline = int(d["year"] - LEAD_TIME["gs"])
        if d["year"] >= NOW and d["ls_deficit"] > 0 and first_ls_def is None:
            first_ls_def = d["year"]
            ls_deadline = int(d["year"] - LEAD_TIME["ls"])

    def _status(deadline):
        if deadline is None:
            return "green"
        if deadline <= NOW:
            return "red"
        if deadline <= NOW + 2:
            return "yellow"
        return "green"

    gs_status = _status(gs_deadline)
    ls_status = _status(ls_deadline)
    overall = "red" if "red" in (gs_status, ls_status) else \
              "yellow" if "yellow" in (gs_status, ls_status) else "green"

    # Per-school
    per_school = compute_per_school_demand(schools, svaedi, sv_demand, start, end)

    # School costs
    school_costs = []
    for s in schools:
        if s.get("is_temp"):
            continue
        cost = school_build_cost(s["type"], s["cap"])
        sqm = school_floor_area(s["type"], s["cap"])
        ops = school_ops_per_year(s["type"], s["cap"])
        school_costs.append({
            **s,
            "build_cost": cost,
            "sqm": sqm,
            "ops_per_year": ops,
            "lead": LEAD_TIME[s["type"]],
        })

    total_build = sum(sc["build_cost"] for sc in school_costs)
    total_ops_yr = sum(sc["ops_per_year"] for sc in school_costs
                       if sc["open_yr"] <= end)

    # Budget timeline
    budget = {}
    for yr in range(NOW, 2046):
        budget[yr] = {"honnun": 0, "framkvaemd": 0, "bunadur": 0, "rekstur": 0, "bradabirgda": 0}
    for sc in school_costs:
        design_yr = round(sc["open_yr"] - sc["lead"])
        const_start = design_yr + 1
        const_end = sc["open_yr"]
        if design_yr in budget:
            budget[design_yr]["honnun"] += round(sc["build_cost"] * 0.08)
        span = max(1, const_end - const_start)
        for yr in range(const_start, const_end):
            if yr in budget:
                budget[yr]["framkvaemd"] += round(sc["build_cost"] * 0.85 / span)
        if sc["open_yr"] in budget:
            budget[sc["open_yr"]]["bunadur"] += round(sc["build_cost"] * 0.07)
        for yr in range(sc["open_yr"], 2046):
            if yr in budget:
                budget[yr]["rekstur"] += sc["ops_per_year"]

    # Add bráðabirgðaúrræði to budget
    for d in data:
        yr = d["year"]
        if yr in budget:
            budget[yr]["bradabirgda"] = round(d["total_temp_cost"])

    summary = {
        "total_units": total_units,
        "peak_gs": peak_gs, "peak_gs_yr": peak_gs_yr,
        "peak_ls": peak_ls, "peak_ls_yr": peak_ls_yr,
        "equil_gs": equil_gs, "equil_ls": equil_ls,
        "max_gs_deficit": max_gs_def, "max_gs_deficit_yr": max_gs_def_yr,
        "max_ls_deficit": max_ls_def, "max_ls_deficit_yr": max_ls_def_yr,
        "gs_deadline": gs_deadline, "ls_deadline": ls_deadline,
        "first_gs_deficit": first_gs_def, "first_ls_deficit": first_ls_def,
        "gs_status": gs_status, "ls_status": ls_status,
        "overall_status": overall,
        "total_build_cost": total_build, "total_ops_yr": total_ops_yr,
        "total_temp_cost": total_temp_cost,
    }

    return {
        "data": data,
        "sv_demand": sv_demand,
        "per_school": per_school,
        "school_costs": school_costs,
        "budget": budget,
        "summary": summary,
    }