"""
forsendur.py — Ártúnshöfði Skipulagsverkfæri constants
═══════════════════════════════════════════════════════════

Single source of truth for all parameters.

Price level: January 2026 (ISK).
Demographics: h(τ) PNR 113, TFR 1.79 (Hagstofa miðgildi 2027–2045).
Apartment stuðlar: Filter-calibrated R²=0.755 from hallar_engine.py.

NAMING:
    GS = Grunnskóli (compulsory school, ages 6–15)
    LS = Leikskóli  (preschool, ages 1–5)
"""

import numpy as np
from math import radians, sin, cos, sqrt, atan2

# ═══════════════════════════════════════════════════════════════
# 1. h(τ) IMPULSE RESPONSE — from cohort_model.py (TFR-adjusted)
# ═══════════════════════════════════════════════════════════════
# Calibrated PNR 113 Úlfarsárdalur, cross-validated PNR 108/112.
# GS: 1.6% mean error. LS: 3.4% mean error.
# TFR adjusted from embedded 1.96 → Hagstofa miðgildi 1.79.

H_GS = np.array([
    0.0000, 0.1940, 0.2521, 0.2805, 0.3277, 0.3727, 0.3374, 0.3146,
    0.3553, 0.4130, 0.4471, 0.4540, 0.4238, 0.4240, 0.4422, 0.4409,
    0.4400, 0.4385, 0.4387, 0.3977, 0.3724, 0.3548, 0.3283, 0.2966,
    0.2597, 0.2217, 0.2223, 0.2230, 0.2235, 0.2241, 0.2246,
])

H_LS = np.array([
    0.0000, 0.1098, 0.2739, 0.3504, 0.3064, 0.2091, 0.2481, 0.2887,
    0.2986, 0.2305, 0.2580, 0.2030, 0.2219, 0.1835, 0.1829, 0.1558,
    0.0980, 0.1022, 0.1058, 0.1088, 0.1116, 0.1139, 0.1160, 0.1178,
    0.1193, 0.1207, 0.1219, 0.1229, 0.1238, 0.1246, 0.1252,
])

EQ_GS = 0.2217
EQ_LS = 0.1207
EQ_TOT = EQ_GS + EQ_LS  # 0.3424
AGE_CORR = 15.0 / 17.0  # h(τ) covers ages 1-15, rates cover 0-16

PEAK_GS = float(H_GS.max())  # 0.4540 at τ=11
PEAK_LS = float(H_LS.max())  # 0.3504 at τ=3

# MC uncertainty (from cross-neighborhood variance)
FJOL_MULT_SD = 0.11
FJOL_MULT_LO = 0.70
FJOL_MULT_HI = 1.35


# ═══════════════════════════════════════════════════════════════
# 2. APARTMENT TYPES — filter-calibrated (hallar_engine.py R²=0.755)
# ═══════════════════════════════════════════════════════════════
# Ártúnshöfði is entirely fjölbýli — no raðhús/sérbýli.
# "rate" = children per dwelling unit (ages 0–16).

APT_TYPES = {
    "studio": {"label": "Stúdíó / 1 herb.",  "sqm": 50,  "rate": 0.075},
    "2bed":   {"label": "2 herbergi",         "sqm": 70,  "rate": 0.199},
    "3bed":   {"label": "3 herbergi",         "sqm": 90,  "rate": 0.399},
    "4bed":   {"label": "4+ herbergi",        "sqm": 115, "rate": 0.548},
}

# Mix presets (starting points — user can adjust with sliders)
PRESETS = {
    "studio_heavy": {"label": "Stúdíó-þungt",       "mix": {"studio": 40, "2bed": 30, "3bed": 20, "4bed": 10}},
    "mixed":        {"label": "Blönduð borgarbyggð",  "mix": {"studio": 15, "2bed": 25, "3bed": 35, "4bed": 25}},
    "family":       {"label": "Fjölskylduvænt",       "mix": {"studio": 0,  "2bed": 20, "3bed": 40, "4bed": 40}},
    "balanced":     {"label": "Jafnvægi",             "mix": {"studio": 10, "2bed": 30, "3bed": 35, "4bed": 25}},
    "custom":       {"label": "Sérsniðið",             "mix": {"studio": 25, "2bed": 25, "3bed": 25, "4bed": 25}},
}


# ═══════════════════════════════════════════════════════════════
# 3. DSK APARTMENT MIX RULES (composite constraints)
# ═══════════════════════════════════════════════════════════════
# The deiliskipulag defines mix in composite categories:
#   "≤2h" (studio + 2bed combined), "3h", "4h", "5+h"
# Our model maps: studio, 2bed → "≤2h";  3bed → "3h";  4bed → "4h + 5+h"
#
# Sources:
#   Svæði 1: ASK Arkitektar §7 (approved 21.12.2021)
#   Svæði 7A: THG Arkitektar (approved 18.06.2025)
#   Others: Rammaskipulag Elliðaárvogs-Ártúnshöfða (2017) standard policy

DSK_RULES = {
    # Svæði 1 (approved): ≤2h 15-35%, 3h 20-45%, 4h 15-35%, 5+h 10-20%, 3+h≥50%
    "s1": {
        "small_lo": 15, "small_hi": 35,    # ≤2h combined (studio + 2bed)
        "3h_lo": 20, "3h_hi": 45,          # 3-herbergja
        "4plus_lo": 25, "4plus_hi": 55,    # 4h+5h combined (15-35 + 10-20)
        "three_plus_min": 50,
    },
    # Svæði 7A (approved): same but no studios, 5+h 5-20%
    "s7a": {
        "small_lo": 15, "small_hi": 35,
        "3h_lo": 20, "3h_hi": 45,
        "4plus_lo": 20, "4plus_hi": 55,    # 4h+5h (15-35 + 5-20)
        "three_plus_min": 50,
        "studio_max": 0,
    },
    # Rammaskipulag standard (unapproved svæði): same as s1 but slightly looser 5+h
    "default": {
        "small_lo": 15, "small_hi": 35,
        "3h_lo": 20, "3h_hi": 45,
        "4plus_lo": 20, "4plus_hi": 55,    # 4h+5h (15-35 + 5-20)
        "three_plus_min": 50,
    },
}


# ═══════════════════════════════════════════════════════════════
# 4. SVÆÐI DEFINITIONS
# ═══════════════════════════════════════════════════════════════
# Per-type bounds are set tight enough to be useful for slider limits
# but COMPOSITE constraints (DSK_RULES) are enforced separately in
# the optimizer and validation. "dsk_rule" key links to DSK_RULES.

SVAEDI = [
    {
        "id": "s1", "name": "Svæði 1", "sub": "Samgöngu- og þróunarás",
        "units": 1400, "yr": 2021, "build_years": 5,
        # DSK (ASK §7): ≤2h 15-35%, 3h 20-45%, 4h 15-35%, 5+h 10-20%, 3+h ≥50%
        "mix": {"studio": 5, "2bed": 20, "3bed": 35, "4bed": 40},
        "status": "built", "ibRange": (1317, 1455),
        "bounds": {"studio": (0, 15), "2bed": (5, 30), "3bed": (20, 45), "4bed": (25, 55)},
        "dsk_rule": "s1",
        "locked": True, "feasible": (2021, 2021),
        "coords": (64.1340, -21.8520),
    },
    {
        "id": "s2", "name": "Svæði 2", "sub": "Íbúðabyggð við Elliðaár",
        "units": 950, "yr": 2028, "build_years": 4,
        # No approved DSK yet — rammaskipulag standard applies
        "mix": {"studio": 0, "2bed": 20, "3bed": 40, "4bed": 40},
        "status": "planning", "ibRange": (906, 1002),
        "bounds": {"studio": (0, 20), "2bed": (5, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "default",
        "locked": False, "feasible": (2028, 2036),
        "coords": (64.1310, -21.8480),
    },
    {
        "id": "s3", "name": "Svæði 3", "sub": "Bryggjuhverfi vestur",
        "units": 860, "yr": 2030, "build_years": 3,
        "mix": {"studio": 10, "2bed": 20, "3bed": 35, "4bed": 35},
        "status": "planning", "ibRange": (818, 905),
        "bounds": {"studio": (0, 20), "2bed": (5, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "default",
        "locked": False, "feasible": (2029, 2037),
        "coords": (64.1360, -21.8440),
    },
    {
        "id": "s4", "name": "Svæði 4", "sub": "Bryggjuhverfi austur",
        "units": 790, "yr": 2031, "build_years": 3,
        "mix": {"studio": 10, "2bed": 20, "3bed": 35, "4bed": 35},
        "status": "approved", "ibRange": (748, 827),
        "bounds": {"studio": (0, 20), "2bed": (5, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "default",
        "locked": False, "feasible": (2030, 2035),
        "coords": (64.1375, -21.8410),
    },
    {
        "id": "s5", "name": "Svæði 5", "sub": "Höfðinn",
        "units": 870, "yr": 2032, "build_years": 3,
        "mix": {"studio": 10, "2bed": 20, "3bed": 35, "4bed": 35},
        "status": "planning", "ibRange": (825, 912),
        "bounds": {"studio": (0, 20), "2bed": (5, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "default",
        "locked": False, "feasible": (2030, 2038),
        "coords": (64.1390, -21.8380),
    },
    {
        "id": "s6", "name": "Svæði 6", "sub": "Fornalundur / BM Vallá",
        "units": 500, "yr": 2033, "build_years": 2,
        "mix": {"studio": 10, "2bed": 20, "3bed": 35, "4bed": 35},
        "status": "planning", "ibRange": (483, 534),
        "bounds": {"studio": (0, 20), "2bed": (5, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "default",
        "locked": False, "feasible": (2031, 2039),
        "coords": (64.1350, -21.8460),
    },
    {
        "id": "s7a", "name": "Svæði 7A", "sub": "Deiliskipulag BM Vallá / THG",
        "units": 180, "yr": 2029, "build_years": 2,
        # THG DSK: no studios, ≤2h 15-35%, 4+h ≥30%, 3+h ≥50%
        "mix": {"studio": 0, "2bed": 20, "3bed": 40, "4bed": 40},
        "status": "deiliskipulag", "ibRange": (180, 180),
        "bounds": {"studio": (0, 0), "2bed": (15, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "s7a",
        "locked": True, "feasible": (2029, 2029),
        "coords": (64.1330, -21.8500),
    },
    {
        "id": "s7bcd", "name": "Svæði 7B–D", "sub": "Framtíðaráfangar",
        "units": 300, "yr": 2035, "build_years": 2,
        "mix": {"studio": 10, "2bed": 20, "3bed": 35, "4bed": 35},
        "status": "future", "ibRange": (0, 500),
        "bounds": {"studio": (0, 20), "2bed": (5, 35), "3bed": (20, 45), "4bed": (20, 55)},
        "dsk_rule": "default",
        "locked": False, "feasible": (2033, 2042),
        "coords": (64.1345, -21.8470),
    },
]


# ═══════════════════════════════════════════════════════════════
# 4. EXISTING NEIGHBORHOOD SCHOOLS
# ═══════════════════════════════════════════════════════════════
# NOTE: Nearby school data (enrollment, capacity, projections) has moved
# to naerumhverfi.py backed by Hagstofa MAN03200 census data.
# This list is kept empty — the legacy exponential decline model
# (existing_school_spare) is no longer used for capacity planning.
# Nearby absorption is shown in the Nærumhverfi tab, separate from
# the Ártúnshöfði demand/supply calculation.

EXISTING_SCHOOLS = []


# ═══════════════════════════════════════════════════════════════
# 5. CANDIDATE SCHOOL SITES (from rammaskipulag)
# ═══════════════════════════════════════════════════════════════

SCHOOL_SITES = [
    {"id": "site_south",   "name": "Lóð suður (við Elliðaár)",  "coords": (64.1320, -21.8500)},
    {"id": "site_central", "name": "Lóð miðja (Bryggjuhverfi)",  "coords": (64.1355, -21.8440)},
    {"id": "site_north",   "name": "Lóð norður (Höfðinn)",       "coords": (64.1385, -21.8390)},
]

MAX_WALK_GS = 1.5
MAX_WALK_LS = 1.0


# ═══════════════════════════════════════════════════════════════
# 6. DEFAULT SCHOOL PLAN
# ═══════════════════════════════════════════════════════════════

DEFAULT_SCHOOLS = [
    {"id": 1, "type": "gs", "size": "M", "cap": 500, "open_yr": 2030,
     "is_temp": False, "name": "Grunnskóli 1 (suður)",
     "catchment": ["s1", "s2", "s7a"], "site": "site_south"},
    {"id": 2, "type": "gs", "size": "M", "cap": 500, "open_yr": 2035,
     "is_temp": False, "name": "Grunnskóli 2 (norður)",
     "catchment": ["s3", "s4", "s5", "s6", "s7bcd"], "site": "site_central"},
    {"id": 3, "type": "ls", "size": "M", "cap": 120, "open_yr": 2029,
     "is_temp": False, "name": "Leikskóli 1 (suður)",
     "catchment": ["s1", "s2", "s7a"], "site": "site_south"},
    {"id": 4, "type": "ls", "size": "M", "cap": 120, "open_yr": 2033,
     "is_temp": False, "name": "Leikskóli 2 (norður)",
     "catchment": ["s3", "s4", "s5", "s6", "s7bcd"], "site": "site_central"},
]


# ═══════════════════════════════════════════════════════════════
# 7. COST PARAMETERS — EFLA 103209-MIN-004-V03 (03.02.2026)
# ═══════════════════════════════════════════════════════════════

GS_SQM_PER_CHILD = 12.0
GS_COST_PER_SQM = 1_310
GS_OUTDOOR_SQM = 30.0

LS_SQM_PER_CHILD = 10.5
LS_COST_PER_SQM = 1_540
LS_OUTDOOR_SQM = 15.0

BUILDING_OPS_GS = 7_000
BUILDING_OPS_LS = 15_000

FIXED_OVERHEAD_GS = 74.0
FIXED_OVERHEAD_LS = 35.0

EININGAHUS_BUILD_MULT = 1.30
EININGAHUS_LIFETIME = 15
EININGAHUS_RESIDUAL = 0.20
EININGAHUS_OPS_MULT = 1.30
EININGAHUS_COST_PER_CHILD_YR = 0.45  # M ISK/barn/ár

DISCOUNT_RATE = 0.035
LEAD_TIME = {"gs": 2.5, "ls": 1.5}

SCHOOL_SIZES = {
    "gs": {
        "S": {"label": "1-parallelur",  "cap": 250},
        "M": {"label": "2-parallelur",  "cap": 500},
        "L": {"label": "3-parallelur",  "cap": 750},
    },
    "ls": {
        "S": {"label": "Lítill (4 deildir)",  "cap": 60},
        "M": {"label": "Meðal (8 deildir)",   "cap": 120},
        "L": {"label": "Stór (12 deildir)",   "cap": 180},
    },
}


# ═══════════════════════════════════════════════════════════════
# 8. DEILISKIPULAG PIPELINE DURATIONS (years)
# ═══════════════════════════════════════════════════════════════

PIPELINE = {
    "utbod":      {"label": "Útboð hönnuðar",        "dur": 0.75},
    "honnun":     {"label": "Hönnun deiliskipulags",  "dur": 1.25},
    "kynning":    {"label": "Kynning og umsagnir",    "dur": 0.50},
    "samthykkt":  {"label": "Samþykkt",               "dur": 0.75},
    "byggingarl": {"label": "Byggingarleyfi",          "dur": 0.50},
    "framkvaemd": {"label": "Framkvæmdir",             "dur": 2.00},
}
PIPELINE_KEYS = list(PIPELINE.keys())
TOTAL_PIPELINE = sum(p["dur"] for p in PIPELINE.values())

NOW = 2026


# ═══════════════════════════════════════════════════════════════
# 9. HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def haversine_km(coord_a, coord_b):
    """Distance in km between two (lat, lng) tuples."""
    lat1, lon1 = radians(coord_a[0]), radians(coord_a[1])
    lat2, lon2 = radians(coord_b[0]), radians(coord_b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371.0 * 2 * atan2(sqrt(a), sqrt(1 - a))


def compute_distance_matrix():
    """Pre-compute distances from all svæði to all school sites + existing schools."""
    matrix = {}
    all_targets = [(s["id"], s["coords"]) for s in SCHOOL_SITES] + \
                  [(s["id"], s["coords"]) for s in EXISTING_SCHOOLS]
    for sv in SVAEDI:
        matrix[sv["id"]] = {}
        for tid, tcoord in all_targets:
            matrix[sv["id"]][tid] = haversine_km(sv["coords"], tcoord)
    return matrix


DIST_MATRIX = compute_distance_matrix()


def h_val(tau, curve):
    """Interpolate h(τ) value, clamping to edges."""
    if tau < 0:
        return 0.0
    if tau >= len(curve):
        return float(curve[-1])
    return float(curve[int(tau)])


def compute_amplitude(mix):
    """Compute amplitude A from apartment mix dict {type: pct}.

    A = (weighted child rate × AGE_CORR) / EQ_TOT
    This converts 'children per dwelling' into 'school-age children
    relative to equilibrium per dwelling' which is what h(τ) expects.
    """
    ch = sum((pct / 100.0) * APT_TYPES[k]["rate"]
             for k, pct in mix.items() if k in APT_TYPES)
    total = sum(pct for k, pct in mix.items() if k in APT_TYPES)
    if 0 < total < 100:
        ch *= 100.0 / total
    return ch * AGE_CORR / EQ_TOT


def school_build_cost(school_type, capacity):
    """Build cost in M ISK."""
    if school_type == "ls":
        sqm = capacity * LS_SQM_PER_CHILD
        return round(sqm * LS_COST_PER_SQM / 1000)
    sqm = capacity * GS_SQM_PER_CHILD
    return round(sqm * GS_COST_PER_SQM / 1000)


def school_floor_area(school_type, capacity):
    """Floor area in m²."""
    if school_type == "ls":
        return capacity * LS_SQM_PER_CHILD
    return capacity * GS_SQM_PER_CHILD


def school_ops_per_year(school_type, capacity):
    """Annual operational cost in M ISK."""
    sqm = school_floor_area(school_type, capacity)
    ops_rate = BUILDING_OPS_LS if school_type == "ls" else BUILDING_OPS_GS
    overhead = FIXED_OVERHEAD_LS if school_type == "ls" else FIXED_OVERHEAD_GS
    return round(sqm * ops_rate / 1_000_000 + overhead)


def existing_school_spare(school, year):
    """Spare capacity at an existing school in a given year."""
    years_out = year - 2025
    if years_out < 0:
        return 0
    projected = max(
        school["min_enrollment"],
        round(school["enrollment_2025"] * (1 - school["decline_rate"]) ** years_out),
    )
    return max(0, school["capacity"] - projected)


def get_mix_for_preset(preset_key):
    """Return a copy of a preset apartment mix."""
    return dict(PRESETS.get(preset_key, PRESETS["mixed"])["mix"])


def clamp_mix_to_bounds(mix, bounds):
    """Clamp apartment mix percentages to zoning bounds and normalize to 100%."""
    clamped = {}
    for k in APT_TYPES:
        lo, hi = bounds.get(k, (0, 100))
        clamped[k] = max(lo, min(hi, mix.get(k, 0)))
    total = sum(clamped.values())
    if total > 0 and total != 100:
        for k in clamped:
            clamped[k] = round(clamped[k] / total * 100)
        diff = 100 - sum(clamped.values())
        if diff != 0:
            biggest = max(clamped, key=lambda k: clamped[k])
            clamped[biggest] += diff