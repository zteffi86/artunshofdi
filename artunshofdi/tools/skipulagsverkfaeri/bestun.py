"""
bestun.py — Optimization engines for Ártúnshöfði
═══════════════════════════════════════════════════

1. Sequencing optimizer: minimize bráðabirgðaúrræði (GS + LS).
2. School configuration optimizer: explore school count/size combos.
3. Pipeline computation: work backwards from delivery to procurement.
"""

import numpy as np
from forsendur import (
    H_GS, H_LS, NOW, EXISTING_SCHOOLS, PRESETS,
    PIPELINE, PIPELINE_KEYS, TOTAL_PIPELINE,
    EININGAHUS_COST_PER_CHILD_YR, SCHOOL_SIZES,
    DSK_RULES,
    h_val, compute_amplitude, existing_school_spare,
    school_build_cost, school_ops_per_year,
)


def compute_deficit_score(svaedi, schools, exist_schools=None, include_ls=True):
    """Total deficit-child-years 2020-2060 for GS and LS."""
    es = exist_schools or EXISTING_SCHOOLS
    years = np.arange(2020, 2061)
    n = len(years)

    exist_gs = np.zeros(n)
    exist_ls = np.zeros(n)
    for e in es:
        for i, yr in enumerate(years):
            spare = existing_school_spare(e, int(yr))
            if e["type"] == "gs":
                exist_gs[i] += spare
            else:
                exist_ls[i] += spare

    new_gs = np.zeros(n)
    new_ls = np.zeros(n)
    for s in schools:
        for i, yr in enumerate(years):
            if s.get("is_temp"):
                close_yr = s.get("close_yr", s["open_yr"] + 15)
                if s["open_yr"] <= yr < close_yr:
                    if s["type"] == "gs": new_gs[i] += s["cap"]
                    else: new_ls[i] += s["cap"]
            elif yr >= s["open_yr"]:
                if s["type"] == "gs": new_gs[i] += s["cap"]
                else: new_ls[i] += s["cap"]

    gs_cap = exist_gs + new_gs
    ls_cap = exist_ls + new_ls

    gs = np.zeros(n)
    ls = np.zeros(n)
    for sv in svaedi:
        mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
        A = compute_amplitude(mix)
        for i, yr in enumerate(years):
            tau = int(yr) - sv["yr"]
            if tau >= 0:
                gs[i] += sv["units"] * A * h_val(tau, H_GS)
                if include_ls:
                    ls[i] += sv["units"] * A * h_val(tau, H_LS)

    gs_deficit = np.maximum(0, np.round(gs) - gs_cap)
    ls_deficit = np.maximum(0, np.round(ls) - ls_cap) if include_ls else np.zeros(n)
    return int(gs_deficit.sum()), int(ls_deficit.sum())


def optimize_scenarios(svaedi, min_rate=200, max_rate=800, max_by=8):
    """
    Run three optimization scenarios for comparison.
    
    Scenarios:
      1. "Grunnspá"           — default forsendur, no optimization
      2. "Bestun innan DSK"   — jointly optimize timing + mix within DSK
      3. "Versta tilfelli"    — max-A mix (most children), best timing
    
    Also computes individual lever contributions for the Bestun expander:
      - timing_only_peak: what timing alone achieves
      - mix_only_peak: what mix alone achieves
    """
    years = np.arange(2020, 2066)
    
    # ── Baseline demand ──
    gs_orig = np.zeros(len(years))
    for sv in svaedi:
        mix = sv.get("mix") or PRESETS[sv.get("preset", "balanced")]["mix"]
        A = compute_amplitude(mix)
        gs_orig += _spread_demand(sv["units"], sv["yr"], sv.get("build_years", 1),
                                  A, H_GS, years)
    baseline_peak = int(np.round(gs_orig).max())
    
    # ── Scenario 1: Grunnspá (no optimization) ──
    s0 = {
        "optimized": [dict(sv) for sv in svaedi],
        "current_peak": baseline_peak,
        "best_peak": baseline_peak,
        "reduction": 0,
        "reduction_pct": 0.0,
        "changes": [],
        "production_schedule": _production_schedule(svaedi),
        "iterations": 0,
        "label": "Grunnspá",
        "description": "Forsendur úr deiliskipulagsuppdrætti, engin bestun.",
    }
    
    # ── Scenario 2: Bestun innan DSK (joint timing + mix) ──
    s1 = optimize_phasing(svaedi, min_rate=min_rate, max_rate=max_rate,
                          max_by=max_by, optimize_mix=True)
    
    # CRITICAL: if optimizer result is worse than true baseline 
    # (constraints may force worse configs), fall back to baseline
    if s1["best_peak"] >= baseline_peak:
        s1 = {
            "optimized": [dict(sv) for sv in svaedi],
            "current_peak": baseline_peak,
            "best_peak": baseline_peak,
            "reduction": 0,
            "reduction_pct": 0.0,
            "changes": [],
            "production_schedule": _production_schedule(svaedi),
            "iterations": 0,
        }
    else:
        # Rebase reduction against true baseline, not constrained baseline
        s1["current_peak"] = baseline_peak
        s1["reduction"] = baseline_peak - s1["best_peak"]
        s1["reduction_pct"] = round(100 * s1["reduction"] / baseline_peak, 1)
    
    s1["label"] = "Bestun innan DSK"
    if s1["reduction"] == 0 and s1.get("iterations", 0) == 0:
        s1["description"] = ("Skorður of þröngar til að bæta grunnspá. "
                             "Prófaðu hærra hámark bygg.ár eða lægra lágmark íb./ár.")
        s1["_fallback"] = True
    else:
        s1["description"] = ("Tímasetning og íbúðablanda sambestað innan DSK skorða. "
                             "Lægsta GS-eftirspurn sem er möguleg.")
        s1["_fallback"] = False
    
    # ── Scenario 3: Versta tilfelli (max-A mix, optimized timing) ──
    svaedi_maxA = []
    for sv in svaedi:
        if sv.get("locked"):
            svaedi_maxA.append(dict(sv))
        else:
            a_opts = _enumerate_A_values(sv)
            max_A, max_mix = a_opts[-1]
            svaedi_maxA.append({**sv, "mix": max_mix})
    
    s2 = optimize_phasing(svaedi_maxA, min_rate=min_rate, max_rate=max_rate,
                          max_by=max_by, optimize_mix=False)
    s2["current_peak"] = baseline_peak
    s2["reduction"] = baseline_peak - s2["best_peak"]
    s2["reduction_pct"] = round(100 * s2["reduction"] / baseline_peak, 1) if baseline_peak > 0 else 0
    s2["label"] = "Versta tilfelli (DSK)"
    s2["description"] = ("Hámarksfjölskylduíbúðir innan DSK, besta tímasetning. "
                         "Efri mörk eftirspurnar.")
    
    # Recompute changes for s2 relative to original svaedi
    moveable_orig = {sv["id"]: sv for sv in svaedi if not sv.get("locked")}
    changes_s2 = []
    for sv_opt in s2["optimized"]:
        if sv_opt["id"] in moveable_orig:
            sv_o = moveable_orig[sv_opt["id"]]
            old_A = round(compute_amplitude(sv_o.get("mix") or
                          PRESETS.get(sv_o.get("preset", "balanced"), {}).get("mix", {})), 2)
            new_A = round(compute_amplitude(sv_opt["mix"]), 2)
            yr_changed = sv_opt["yr"] != sv_o["yr"]
            by_changed = sv_opt.get("build_years", 1) != sv_o.get("build_years", 1)
            mix_changed = old_A != new_A
            if yr_changed or by_changed or mix_changed:
                changes_s2.append({
                    "id": sv_opt["id"], "name": sv_opt["name"],
                    "from_yr": sv_o["yr"], "to_yr": sv_opt["yr"],
                    "from_by": sv_o.get("build_years", 1), "to_by": sv_opt.get("build_years", 1),
                    "from_A": old_A, "to_A": new_A,
                    "from_mix": sv_o.get("mix", {}), "to_mix": sv_opt["mix"],
                    "units": sv_opt["units"],
                })
    s2["changes"] = changes_s2
    
    return [s0, s1, s2]


def optimize_sequence(svaedi, schools, exist_schools=None, max_combos=500_000):
    """Find delivery years that minimize total (GS+LS) deficit-child-years."""
    es = exist_schools or EXISTING_SCHOOLS
    locked = [sv for sv in svaedi if sv.get("locked")]
    moveable = [sv for sv in svaedi if not sv.get("locked")]

    if not moveable:
        gs_score, ls_score = compute_deficit_score(svaedi, schools, es)
        total = gs_score + ls_score
        return {
            "optimized": list(svaedi),
            "current_score": total, "current_gs": gs_score, "current_ls": ls_score,
            "best_score": total, "best_gs": gs_score, "best_ls": ls_score,
            "savings": 0, "savings_misk": 0, "changes": [],
        }

    years = np.arange(2020, 2061)
    n = len(years)

    # Pre-compute capacity
    exist_gs = np.zeros(n)
    exist_ls = np.zeros(n)
    for e in es:
        for i, yr in enumerate(years):
            spare = existing_school_spare(e, int(yr))
            if e["type"] == "gs": exist_gs[i] += spare
            else: exist_ls[i] += spare

    new_gs = np.zeros(n)
    new_ls = np.zeros(n)
    for s in schools:
        for i, yr in enumerate(years):
            if s.get("is_temp"):
                close_yr = s.get("close_yr", s["open_yr"] + 15)
                if s["open_yr"] <= yr < close_yr:
                    if s["type"] == "gs": new_gs[i] += s["cap"]
                    else: new_ls[i] += s["cap"]
            elif yr >= s["open_yr"]:
                if s["type"] == "gs": new_gs[i] += s["cap"]
                else: new_ls[i] += s["cap"]

    gs_cap = exist_gs + new_gs
    ls_cap = exist_ls + new_ls

    # Pre-compute locked demand
    locked_gs = np.zeros(n)
    locked_ls = np.zeros(n)
    for sv in locked:
        mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
        au = compute_amplitude(mix) * sv["units"]
        for i, yr in enumerate(years):
            tau = int(yr) - sv["yr"]
            if tau >= 0:
                locked_gs[i] += au * h_val(tau, H_GS)
                locked_ls[i] += au * h_val(tau, H_LS)

    # Pre-compute moveable demand arrays
    mv_gs = []
    mv_ls = []
    ranges = []
    for sv in moveable:
        lo, hi = sv.get("feasible", (sv["yr"], sv["yr"]))
        yr_range = list(range(lo, hi + 1))
        ranges.append(yr_range)
        mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
        au = compute_amplitude(mix) * sv["units"]
        gs_map = {}
        ls_map = {}
        for start_yr in yr_range:
            g = np.zeros(n)
            l = np.zeros(n)
            for k in range(n):
                tau = int(years[k]) - start_yr
                if tau >= 0:
                    g[k] = au * h_val(tau, H_GS)
                    l[k] = au * h_val(tau, H_LS)
            gs_map[start_yr] = g
            ls_map[start_yr] = l
        mv_gs.append(gs_map)
        mv_ls.append(ls_map)

    total_combos = 1
    for r_list in ranges:
        total_combos *= len(r_list)

    def _score(yr_list):
        gs = locked_gs.copy()
        ls = locked_ls.copy()
        for j, yr in enumerate(yr_list):
            gs += mv_gs[j][yr]
            ls += mv_ls[j][yr]
        gs_def = int(np.maximum(0, np.round(gs) - gs_cap).sum())
        ls_def = int(np.maximum(0, np.round(ls) - ls_cap).sum())
        return gs_def + ls_def, gs_def, ls_def

    current_years = [sv["yr"] for sv in moveable]
    current_total, current_gs, current_ls = _score(current_years)
    best_total = current_total
    best_gs = current_gs
    best_ls = current_ls
    best_years = list(current_years)

    if total_combos <= max_combos and len(moveable) <= 7:
        indices = [0] * len(moveable)
        for _ in range(total_combos):
            yr_list = [ranges[j][indices[j]] for j in range(len(moveable))]
            total, gs_s, ls_s = _score(yr_list)
            if total < best_total:
                best_total = total
                best_gs = gs_s
                best_ls = ls_s
                best_years = yr_list
            carry = True
            for j in range(len(moveable) - 1, -1, -1):
                if not carry: break
                indices[j] += 1
                if indices[j] < len(ranges[j]):
                    carry = False
                else:
                    indices[j] = 0
    else:
        placed_years = {sv["id"]: sv["yr"] for sv in moveable}
        sorted_mv = sorted(range(len(moveable)),
            key=lambda j: mv_gs[j][moveable[j]["yr"]].max() + mv_ls[j][moveable[j]["yr"]].max(),
            reverse=True)
        for j in sorted_mv:
            best_yr = placed_years[moveable[j]["id"]]
            best_local = float("inf")
            for yr in ranges[j]:
                yr_list = []
                for k in range(len(moveable)):
                    yr_list.append(yr if k == j else placed_years[moveable[k]["id"]])
                total, _, _ = _score(yr_list)
                if total < best_local:
                    best_local = total
                    best_yr = yr
            placed_years[moveable[j]["id"]] = best_yr
        best_years = [placed_years[sv["id"]] for sv in moveable]
        best_total, best_gs, best_ls = _score(best_years)

    optimized = []
    for sv in svaedi:
        mv_idx = next((i for i, m in enumerate(moveable) if m["id"] == sv["id"]), None)
        if mv_idx is not None:
            optimized.append({**sv, "yr": best_years[mv_idx]})
        else:
            optimized.append(dict(sv))

    savings = current_total - best_total
    changes = [
        {"id": mv["id"], "name": mv["name"],
         "from": mv["yr"], "to": best_years[i], "delta": best_years[i] - mv["yr"]}
        for i, mv in enumerate(moveable) if best_years[i] != mv["yr"]
    ]

    return {
        "optimized": optimized,
        "current_score": current_total, "current_gs": current_gs, "current_ls": current_ls,
        "best_score": best_total, "best_gs": best_gs, "best_ls": best_ls,
        "savings": savings,
        "savings_misk": round(savings * EININGAHUS_COST_PER_CHILD_YR),
        "changes": changes,
    }


def optimize_school_config(svaedi, exist_schools=None, max_configs=2000):
    """
    Explore school count, size, opening year combinations.
    Scores by: total_cost = build_cost + NPV(deficit * einingahus_rate).
    Returns top 10 sorted by total_cost.
    """
    es = exist_schools or EXISTING_SCHOOLS

    gs_options = [
        (1, ["L"], [2030]),
        (2, ["M", "M"], [2030, 2035]),
        (2, ["M", "L"], [2030, 2035]),
        (2, ["L", "M"], [2030, 2035]),
        (2, ["M", "M"], [2029, 2033]),
        (2, ["M", "M"], [2030, 2037]),
        (2, ["S", "M"], [2029, 2033]),
        (3, ["S", "M", "S"], [2029, 2033, 2038]),
    ]

    ls_options = [
        (1, ["L"], [2029]),
        (2, ["M", "M"], [2029, 2033]),
        (2, ["S", "M"], [2028, 2032]),
        (2, ["M", "L"], [2029, 2033]),
        (2, ["M", "M"], [2028, 2035]),
    ]

    results = []
    for gs_opt in gs_options:
        for ls_opt in ls_options:
            gs_count, gs_sizes, gs_years = gs_opt
            ls_count, ls_sizes, ls_years = ls_opt
            schools = []
            sid = 1
            all_sv_ids = [sv["id"] for sv in svaedi]

            for k in range(gs_count):
                cap = SCHOOL_SIZES["gs"][gs_sizes[k]]["cap"]
                schools.append({
                    "id": sid, "type": "gs", "size": gs_sizes[k],
                    "cap": cap, "open_yr": gs_years[k], "is_temp": False,
                    "name": f"GS-{sid}", "catchment": list(all_sv_ids),
                })
                sid += 1

            for k in range(ls_count):
                cap = SCHOOL_SIZES["ls"][ls_sizes[k]]["cap"]
                schools.append({
                    "id": sid, "type": "ls", "size": ls_sizes[k],
                    "cap": cap, "open_yr": ls_years[k], "is_temp": False,
                    "name": f"LS-{sid}", "catchment": list(all_sv_ids),
                })
                sid += 1

            gs_def, ls_def = compute_deficit_score(svaedi, schools, es)
            total_def = gs_def + ls_def
            deficit_cost = round(total_def * EININGAHUS_COST_PER_CHILD_YR)
            build = sum(school_build_cost(s["type"], s["cap"]) for s in schools)
            total_cost = build + deficit_cost

            gs_total_cap = sum(s["cap"] for s in schools if s["type"] == "gs")
            ls_total_cap = sum(s["cap"] for s in schools if s["type"] == "ls")
            ops_yr = sum(school_ops_per_year(s["type"], s["cap"]) for s in schools)
            ops_30yr = ops_yr * 30

            results.append({
                "schools": schools,
                "gs_count": gs_count, "ls_count": ls_count,
                "gs_cap": gs_total_cap, "ls_cap": ls_total_cap,
                "gs_label": f"{gs_count}× {' + '.join(str(SCHOOL_SIZES['gs'][sz]['cap']) for sz in gs_sizes)}",
                "ls_label": f"{ls_count}× {' + '.join(str(SCHOOL_SIZES['ls'][sz]['cap']) for sz in ls_sizes)}",
                "gs_years": gs_years, "ls_years": ls_years,
                "build_cost": build,
                "ops_30yr": ops_30yr,
                "temp_cost": deficit_cost,
                "total_cost": build + ops_30yr + deficit_cost,
                "gs_deficit_cy": gs_def, "ls_deficit_cy": ls_def,
            })

    results.sort(key=lambda r: r["total_cost"])
    return results[:10]


def compute_pipeline(svaedi):
    """Work backwards from delivery year to procurement start."""
    results = []
    for sv in svaedi:
        delivery = sv["yr"]
        steps = []
        cursor = float(delivery)
        for key in reversed(PIPELINE_KEYS):
            p = PIPELINE[key]
            start = cursor - p["dur"]
            steps.insert(0, {
                "key": key, "label": p["label"],
                "start": round(start * 4) / 4,
                "end": round(cursor * 4) / 4,
                "dur": p["dur"],
            })
            cursor = start

        procurement_start = steps[0]["start"]
        A = compute_amplitude(sv.get("mix") or PRESETS[sv["preset"]]["mix"])
        results.append({
            **sv,
            "delivery": delivery,
            "procurement_start": round(procurement_start * 4) / 4,
            "design_start": steps[1]["start"] if len(steps) > 1 else procurement_start,
            "steps": steps, "A": A,
            "overdue": procurement_start < NOW,
            "years_to_start": round((procurement_start - NOW) * 4) / 4,
        })
    return results


def priority_queue(svaedi):
    """Svæði sorted by procurement urgency."""
    pipeline = compute_pipeline(svaedi)
    active = [p for p in pipeline if not p.get("locked") or p["overdue"]]
    return sorted(active, key=lambda p: p["procurement_start"])


# ═══════════════════════════════════════════════════════════════
# PEAK-SHAVING OPTIMIZER
# ═══════════════════════════════════════════════════════════════
# Jointly optimizes start_yr + build_years per moveable svæði to
# minimize max GS demand, subject to minimum annual production rate
# and no idle gaps during the active construction window.

def _spread_demand(units, yr, build_years, A, curve, years_arr):
    """Compute demand array for one svæði using spread delivery."""
    n = len(years_arr)
    d = np.zeros(n)
    by = max(1, build_years)
    u = units / by
    for i in range(n):
        for j in range(by):
            tau = int(years_arr[i]) - (yr + j)
            if tau >= 0:
                d[i] += u * A * h_val(tau, curve)
    return d


def _production_schedule(svaedi):
    """Annual production (units/year) per calendar year."""
    prod = {}
    for sv in svaedi:
        by = max(1, sv.get("build_years", 1))
        u = sv["units"] / by
        for j in range(by):
            yr = sv["yr"] + j
            prod[yr] = prod.get(yr, 0) + u
    return prod


def _check_production_constraints(svaedi, min_rate=200, max_rate=800, max_gap=1):
    """
    Check if a configuration satisfies production constraints.
    
    Returns (ok, violation_reason).
    - min_rate: minimum annual production during active construction window
    - max_rate: maximum annual production (workforce capacity)
    - max_gap: maximum consecutive years with 0 production allowed
    """
    prod = _production_schedule(svaedi)
    if not prod:
        return True, ""
    
    moveable = [sv for sv in svaedi if not sv.get("locked")]
    if not moveable:
        return True, ""
    
    # Active construction window: first moveable start to last moveable end
    first_yr = min(sv["yr"] for sv in moveable)
    last_yr = max(sv["yr"] + sv.get("build_years", 1) - 1 for sv in moveable)
    
    gap_count = 0
    for yr in range(first_yr, last_yr + 1):
        annual = prod.get(yr, 0)
        
        # Max rate check
        if annual > max_rate:
            return False, f"Over max_rate at {yr}: {annual:.0f}"
        
        # Gap check
        if annual < 1:
            gap_count += 1
            if gap_count > max_gap:
                return False, f"Gap >{max_gap} yr at {yr}"
        else:
            gap_count = 0
        
        # Min rate check (skip first and last year — ramp up/down)
        if yr > first_yr and yr < last_yr and annual < min_rate:
            return False, f"Below min_rate at {yr}: {annual:.0f}"
    
    return True, ""


def _enumerate_A_values(sv, step=5):
    """
    Enumerate distinct achievable A values within DSK constraints for a svæði.
    
    Enforces BOTH per-type bounds (slider limits) AND composite DSK rules:
    - ≤2h combined (studio + 2bed): 15-35%
    - 3bed: 20-45%
    - 4bed (= 4h + 5h): 20-55%
    - 3bed + 4bed ≥ 50%
    
    Returns list of (A_rounded, mix_dict) sorted by A ascending.
    """
    APT_KEYS = ["studio", "2bed", "3bed", "4bed"]
    bounds = sv.get("bounds", {})
    rule_key = sv.get("dsk_rule", "default")
    rule = DSK_RULES.get(rule_key, DSK_RULES["default"])
    
    studio_max = rule.get("studio_max", bounds.get("studio", (0, 100))[1])
    
    a_to_mix = {}
    s_range = range(bounds.get("studio", (0, 100))[0],
                    min(bounds.get("studio", (0, 100))[1], studio_max) + 1, step)
    b2_range = range(bounds.get("2bed", (0, 100))[0],
                     bounds.get("2bed", (0, 100))[1] + 1, step)
    b3_range = range(bounds.get("3bed", (0, 100))[0],
                     bounds.get("3bed", (0, 100))[1] + 1, step)
    
    for s in s_range:
        for b2 in b2_range:
            # DSK composite: ≤2h combined check
            small = s + b2
            if small < rule["small_lo"] or small > rule["small_hi"]:
                continue
            for b3 in b3_range:
                # DSK per-category: 3h check
                if b3 < rule["3h_lo"] or b3 > rule["3h_hi"]:
                    continue
                b4 = 100 - s - b2 - b3
                # Per-type bounds check
                lo4, hi4 = bounds.get("4bed", (0, 100))
                if b4 < lo4 or b4 > hi4:
                    continue
                # DSK composite: 4+h check
                if b4 < rule["4plus_lo"] or b4 > rule["4plus_hi"]:
                    continue
                # DSK composite: 3+h check
                if b3 + b4 < rule["three_plus_min"]:
                    continue
                
                mix = {"studio": s, "2bed": b2, "3bed": b3, "4bed": b4}
                A = round(compute_amplitude(mix), 2)
                if A not in a_to_mix:
                    a_to_mix[A] = mix
    
    # Fallback: current mix if no valid combinations found
    if not a_to_mix:
        mix = sv.get("mix") or PRESETS.get(sv.get("preset", "balanced"), {}).get("mix",
              {"studio": 25, "2bed": 25, "3bed": 25, "4bed": 25})
        A = round(compute_amplitude(mix), 2)
        a_to_mix[A] = mix
    
    return sorted(a_to_mix.items(), key=lambda x: x[0])


def optimize_phasing(svaedi, min_rate=200, max_rate=800, max_by=8,
                     optimize_mix=True):
    """
    Peak-shaving optimizer: jointly optimize start_yr, build_years, and
    apartment mix (within DSK constraints) for all moveable svæði to minimize
    max GS demand.
    
    Uses iterative coordinate descent: for each svæði (largest first),
    try all feasible (yr, build_years, A) combos while keeping others fixed.
    Repeat until convergence.
    
    Args:
        svaedi: list of svæði dicts
        min_rate: minimum annual production (íbúðir/ár) during active window
        max_rate: maximum annual production (workforce capacity)
        max_by: maximum build_years allowed
        optimize_mix: if True, also optimize apartment mix within DSK constraints
    
    Returns:
        dict with optimized svaedi, before/after metrics, changes
    """
    years = np.arange(2020, 2066)
    n = len(years)
    
    locked = [sv for sv in svaedi if sv.get("locked")]
    moveable = [sv for sv in svaedi if not sv.get("locked")]
    
    if not moveable:
        gs = np.zeros(n)
        for sv in svaedi:
            mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
            A = compute_amplitude(mix)
            gs += _spread_demand(sv["units"], sv["yr"], sv.get("build_years", 1),
                                 A, H_GS, years)
        peak = int(np.round(gs).max())
        return {
            "optimized": list(svaedi),
            "current_peak": peak, "best_peak": peak,
            "reduction_pct": 0, "changes": [],
            "production_schedule": _production_schedule(svaedi),
        }
    
    # Pre-compute locked demand
    locked_gs = np.zeros(n)
    for sv in locked:
        mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
        A = compute_amplitude(mix)
        locked_gs += _spread_demand(sv["units"], sv["yr"],
                                    sv.get("build_years", 1), A, H_GS, years)
    
    # Pre-compute base demand curves (A=1.0) for each moveable svæði
    # at every feasible (yr, by) combination.
    # Actual demand = A * base_curve, so we avoid recomputing convolutions.
    base_curves = []  # base_curves[j][(yr, by)] = np.array
    a_options = []    # a_options[j] = [(A, mix), ...] sorted by A
    
    for j, sv in enumerate(moveable):
        lo, hi = sv.get("feasible", (sv["yr"], sv["yr"]))
        min_by = max(1, -(-sv["units"] // 350))
        actual_max_by = min(max_by, max(min_by + 1, hi - lo + 3))
        
        curves = {}
        for yr in range(lo, hi + 1):
            for by in range(min_by, actual_max_by + 1):
                curves[(yr, by)] = _spread_demand(
                    sv["units"], yr, by, 1.0, H_GS, years)
        base_curves.append(curves)
        
        if optimize_mix:
            a_opts = _enumerate_A_values(sv)
            if not a_opts:
                # Fallback: current mix only
                mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
                a_opts = [(round(compute_amplitude(mix), 2), mix)]
        else:
            mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
            a_opts = [(round(compute_amplitude(mix), 2), mix)]
        
        a_options.append(a_opts)
    
    # Current state: (yr, by, A_index)
    current_config = []
    for j, sv in enumerate(moveable):
        yr = sv["yr"]
        by = sv.get("build_years", 1)
        mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
        cur_A = round(compute_amplitude(mix), 2)
        # Find closest A in options
        a_idx = min(range(len(a_options[j])),
                    key=lambda i: abs(a_options[j][i][0] - cur_A))
        current_config.append((yr, by, a_idx))
    
    def _eval_config(config):
        """Evaluate peak GS demand for a configuration."""
        gs = locked_gs.copy()
        for j, (yr, by, a_idx) in enumerate(config):
            A = a_options[j][a_idx][0]
            key = (yr, by)
            if key in base_curves[j]:
                gs += A * base_curves[j][key]
            else:
                # Fallback (shouldn't happen)
                mix = a_options[j][a_idx][1]
                gs += _spread_demand(moveable[j]["units"], yr, by, A, H_GS, years)
        return int(np.round(gs).max())
    
    def _config_to_svaedi(config):
        """Convert config to svaedi list for constraint checking."""
        result = list(locked)
        for j, (yr, by, a_idx) in enumerate(config):
            result.append({**moveable[j], "yr": yr, "build_years": by,
                           "mix": a_options[j][a_idx][1]})
        return result
    
    current_peak = _eval_config(current_config)
    
    # Sort moveable by unit count descending (biggest impact first)
    order = sorted(range(len(moveable)),
                   key=lambda j: moveable[j]["units"], reverse=True)
    
    best_config = list(current_config)
    best_peak = current_peak
    
    # Iterative coordinate descent
    for iteration in range(5):
        improved = False
        for j in order:
            sv = moveable[j]
            lo, hi = sv.get("feasible", (sv["yr"], sv["yr"]))
            min_by = max(1, -(-sv["units"] // 350))
            actual_max_by = min(max_by, max(min_by + 1, hi - lo + 3))
            
            best_local = (best_config[j], best_peak)
            
            for yr in range(lo, hi + 1):
                for by in range(min_by, actual_max_by + 1):
                    if (yr, by) not in base_curves[j]:
                        continue
                    for a_idx in range(len(a_options[j])):
                        trial = list(best_config)
                        trial[j] = (yr, by, a_idx)
                        
                        # Production constraint check
                        trial_svaedi = _config_to_svaedi(trial)
                        ok, _ = _check_production_constraints(
                            trial_svaedi, min_rate=min_rate,
                            max_rate=max_rate, max_gap=1)
                        if not ok:
                            continue
                        
                        peak = _eval_config(trial)
                        if peak < best_local[1]:
                            best_local = ((yr, by, a_idx), peak)
            
            if best_local[1] < best_peak:
                best_config[j] = best_local[0]
                best_peak = best_local[1]
                improved = True
        
        if not improved:
            break
    
    # Build result
    optimized = []
    changes = []
    for sv in svaedi:
        mv_idx = next((i for i, m in enumerate(moveable) if m["id"] == sv["id"]), None)
        if mv_idx is not None:
            new_yr, new_by, new_a_idx = best_config[mv_idx]
            new_A, new_mix = a_options[mv_idx][new_a_idx]
            old_mix = sv.get("mix") or PRESETS[sv["preset"]]["mix"]
            old_A = round(compute_amplitude(old_mix), 2)
            opt_sv = {**sv, "yr": new_yr, "build_years": new_by, "mix": new_mix}
            optimized.append(opt_sv)
            
            yr_changed = new_yr != sv["yr"]
            by_changed = new_by != sv.get("build_years", 1)
            mix_changed = new_A != old_A
            
            if yr_changed or by_changed or mix_changed:
                changes.append({
                    "id": sv["id"], "name": sv["name"],
                    "from_yr": sv["yr"], "to_yr": new_yr,
                    "from_by": sv.get("build_years", 1), "to_by": new_by,
                    "from_A": old_A, "to_A": new_A,
                    "from_mix": old_mix, "to_mix": new_mix,
                    "units": sv["units"],
                })
        else:
            optimized.append(dict(sv))
    
    reduction = current_peak - best_peak
    reduction_pct = round(100 * reduction / current_peak, 1) if current_peak > 0 else 0
    
    return {
        "optimized": optimized,
        "current_peak": current_peak,
        "best_peak": best_peak,
        "reduction": reduction,
        "reduction_pct": reduction_pct,
        "changes": changes,
        "production_schedule": _production_schedule(optimized),
        "iterations": iteration + 1,
    }