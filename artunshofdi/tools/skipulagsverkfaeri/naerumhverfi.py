"""
naerumhverfi.py — Nearby Neighborhood Demographic Wave Analysis
═══════════════════════════════════════════════════════════════════

Models surrounding neighborhoods' positions on their own lýðfræðibylgja
to predict future spare school capacity available for Ártúnshöfði overflow.

Core insight: every neighborhood is on its own h(τ) curve. An aging
neighborhood's declining enrollment creates surplus seats that can
absorb demand from a new development during the gap between construction
and new school delivery. This module quantifies that temporal buffer.

Method:
  1. For each nearby school, estimate τ_now from the neighborhood's
     construction midpoint year.
  2. Back-calculate A_calibrated from observed enrollment to anchor
     projections to reality (rather than assuming generic amplitude).
  3. Project enrollment forward using h(τ_now + Δ).
  4. Compute spare = physical_capacity − projected_enrollment per year.
  5. Aggregate across schools within configurable radius.

Data sources:
  - Borgarvefsjá layer 98: skólahverfi demographics (dwellings, child ratios)
  - School websites / starfsáætlanir 2025–2026: current enrollment
  - Hagstofa SKO02102: historical peak enrollment (capacity proxy)
  - Efla 103209-MIN-004-V03: m² → capacity formula as cross-check

IMPORTANT: capacity_est values are conservative first-pass estimates.
Replace with confirmed hámarksfjöldi from SFS/Fræðsluskrifstofan
before using for binding municipal decisions.

GS = Grunnskóli, LS = Leikskóli.
"""

import numpy as np
from forsendur import (
    H_GS, H_LS, EQ_GS, EQ_LS, NOW,
    h_val, haversine_km,
)

# ═══════════════════════════════════════════════════════════════
# ÁRTÚNSHÖFÐI CENTROID (for distance calculations)
# ═══════════════════════════════════════════════════════════════

ARTUNSHOFDI_CENTROID = (64.1340, -21.8460)

# Default search radii (km) — adjustable via UI slider
DEFAULT_RADIUS_GS = 3.0
DEFAULT_RADIUS_LS = 2.0


# ═══════════════════════════════════════════════════════════════
# NEARBY SCHOOLS — Grunnskólar
# ═══════════════════════════════════════════════════════════════
#
# Construction era: midpoint of primary buildout of the catchment
# neighborhood. This determines τ_now = 2025 − build_midpoint.
#
# capacity_est: conservative estimate of physical building capacity.
#   Based on peak historical enrollment where known, or reasonable
#   estimates from building age/size. These are approximate — flag
#   to municipal audience as "bráðabirgðamat, staðfesting SFS vantar."
#
# enrollment_2025: from starfsáætlanir 2025–2026 or borgarvefsjá.
# dwellings: from borgarvefsjá layer 98 (skólahverfi catchment).
# avg_sqm: average dwelling size in catchment (borgarvefsjá).
# gs_per_dw / ls_per_dw: observed ratios (borgarvefsjá).

NEARBY_GS = [
    {
        "id": "artunsskoli",
        "name": "Ártúnsskóli",
        "bekk": "1.–7. bekkur (samrekinn)",
        "coords": (64.1201, -21.8217),
        "build_era": (1955, 1975),
        "enrollment_2025": 155,
        "capacity_est": 225,
        "capacity_note": "Lítill samrekinn skóli, áætluð rúmgeta",
        "dwellings": 500,
        "avg_sqm": 162.4,
        "gs_per_dw": 0.451,
        "ls_per_dw": 0.199,
        "peak_historical": None,
        "serves_bekk": "1-7",
        "unglinga_to": "Árbæjarskóli",
    },
    {
        "id": "arbajarskoli",
        "name": "Árbæjarskóli",
        "bekk": "8.–10. bekkur (safnskóli)",
        "coords": (64.1265, -21.8360),
        "build_era": (1970, 1985),
        "enrollment_2025": 745,
        "capacity_est": 850,
        "capacity_note": "Stór skóli, áætluð rúmgeta frá stærð húsnæðis",
        "dwellings": 2100,
        "avg_sqm": 113.2,
        "gs_per_dw": 0.374,
        "ls_per_dw": 0.159,
        "peak_historical": 796,
        "serves_bekk": "8-10",
        "receives_from": ["Ártúnsskóli", "Selásskóli"],
    },
    {
        "id": "hamraskoli",
        "name": "Hamraskóli",
        "bekk": "1.–7. bekkur",
        "coords": (64.1285, -21.8150),
        "build_era": (1970, 1985),
        "enrollment_2025": 230,
        "capacity_est": 300,
        "capacity_note": "Áætluð rúmgeta frá stærð húsnæðis",
        "dwellings": 1100,
        "avg_sqm": 107.6,
        "gs_per_dw": 0.209,
        "ls_per_dw": 0.148,
        "peak_historical": None,
        "serves_bekk": "1-7",
        "unglinga_to": "Árbæjarskóli",
    },
    {
        "id": "foldaskoli",
        "name": "Foldaskóli",
        "bekk": "1.–10. bekkur",
        "coords": (64.1420, -21.8150),
        "build_era": (1985, 1995),
        "enrollment_2025": 462,
        "capacity_est": 800,
        "capacity_note": "Hámark ~1990: ~1.200 nemendur. Húsnæðið rúmar vel 800+.",
        "dwellings": 1300,
        "avg_sqm": 146.1,
        "gs_per_dw": 0.350,
        "ls_per_dw": 0.142,
        "peak_historical": 1200,
        "serves_bekk": "1-10",
    },
    {
        "id": "selasskoli",
        "name": "Selásskóli",
        "bekk": "1.–7. bekkur",
        "coords": (64.1230, -21.8290),
        "build_era": (1975, 1990),
        "enrollment_2025": 178,
        "capacity_est": 280,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 810,
        "avg_sqm": 128.3,
        "gs_per_dw": 0.338,
        "ls_per_dw": 0.175,
        "peak_historical": None,
        "serves_bekk": "1-7",
        "unglinga_to": "Árbæjarskóli",
    },
    {
        "id": "rettarholtsskoli",
        "name": "Réttarholtsskóli",
        "bekk": "1.–10. bekkur",
        "coords": (64.1265, -21.8590),
        "build_era": (1975, 1985),
        "enrollment_2025": 380,
        "capacity_est": 450,
        "capacity_note": "Í forsendum sem núverandi skóli",
        "dwellings": 1050,
        "avg_sqm": 120.0,
        "gs_per_dw": 0.320,
        "ls_per_dw": 0.155,
        "peak_historical": None,
        "serves_bekk": "1-10",
    },
    {
        "id": "langholtsskoli",
        "name": "Langholtsskóli",
        "bekk": "1.–10. bekkur",
        "coords": (64.1320, -21.8680),
        "build_era": (1960, 1975),
        "enrollment_2025": 460,
        "capacity_est": 520,
        "capacity_note": "Í forsendum sem núverandi skóli",
        "dwellings": 1400,
        "avg_sqm": 110.0,
        "gs_per_dw": 0.290,
        "ls_per_dw": 0.150,
        "peak_historical": None,
        "serves_bekk": "1-10",
    },
]


NEARBY_LS = [
    {
        "id": "ls_artuns",
        "name": "Leikskóli Ártúns",
        "coords": (64.1206, -21.8214),
        "build_era": (1955, 1975),
        "enrollment_2025": 65,
        "capacity_est": 80,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 500,
        "ls_per_dw": 0.199,
    },
    {
        "id": "ls_regnboginn",
        "name": "Regnboginn",
        "coords": (64.1220, -21.8217),
        "build_era": (1970, 1985),
        "enrollment_2025": 75,
        "capacity_est": 90,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 800,
        "ls_per_dw": 0.160,
    },
    {
        "id": "ls_arborg",
        "name": "Árborg",
        "coords": (64.1250, -21.8310),
        "build_era": (1970, 1985),
        "enrollment_2025": 85,
        "capacity_est": 100,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 900,
        "ls_per_dw": 0.165,
    },
    {
        "id": "ls_jadar",
        "name": "Jaðar",
        "coords": (64.1275, -21.8180),
        "build_era": (1975, 1990),
        "enrollment_2025": 72,
        "capacity_est": 85,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 750,
        "ls_per_dw": 0.155,
    },
    {
        "id": "ls_bakkatjorn",
        "name": "Bakkatjörn",
        "coords": (64.1310, -21.8200),
        "build_era": (1980, 1995),
        "enrollment_2025": 90,
        "capacity_est": 110,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 850,
        "ls_per_dw": 0.150,
    },
    {
        "id": "ls_seljaborg",
        "name": "Seljaborg",
        "coords": (64.1235, -21.8270),
        "build_era": (1975, 1990),
        "enrollment_2025": 74,
        "capacity_est": 90,
        "capacity_note": "Áætluð rúmgeta",
        "dwellings": 700,
        "ls_per_dw": 0.160,
    },
]


# ═══════════════════════════════════════════════════════════════
# CORE PROJECTION ENGINE
# ═══════════════════════════════════════════════════════════════

def estimate_tau_now(school, reference_year=2025):
    """
    Estimate current τ for a neighborhood from its construction era.

    τ_now = reference_year − midpoint(build_era)

    This places the neighborhood on the h(τ) curve. A neighborhood
    built 1975–1985 has midpoint 1980, so τ_now = 2025 − 1980 = 45.
    Since h(τ) is defined for τ=0..30 and clamps beyond, τ > 30 means
    the neighborhood is at or past demographic equilibrium.
    """
    lo, hi = school["build_era"]
    midpoint = (lo + hi) / 2.0
    return reference_year - midpoint


def calibrate_amplitude(school, school_type="gs"):
    """
    Back-calculate amplitude A from observed enrollment.

    Instead of assuming a generic amplitude from apartment mix,
    we solve for A that makes h(τ) match observed reality:

        enrollment_observed = dwellings × A × h(τ_now)
        ⟹  A = enrollment_observed / (dwellings × h(τ_now))

    This anchors the projection to the actual neighborhood.
    If h(τ_now) is at equilibrium (τ > 25), this simplifies to
    A = enrollment / (dwellings × EQ).

    Returns (A, tau_now, h_at_tau) or (None, tau_now, 0) if h(τ)=0.
    """
    tau_now = estimate_tau_now(school)
    tau_int = max(0, int(round(tau_now)))

    curve = H_GS if school_type == "gs" else H_LS
    h_now = h_val(tau_int, curve)

    if h_now < 0.001 or school["dwellings"] < 1:
        return None, tau_now, h_now

    enrollment = school["enrollment_2025"]
    A = enrollment / (school["dwellings"] * h_now)
    return A, tau_now, h_now


# ═══════════════════════════════════════════════════════════════
# HAGSTOFA CENSUS PROJECTIONS — MAN03200 (all 3 PNRs)
# ═══════════════════════════════════════════════════════════════
#
# Population by single year of age (0-16) for PNRs 108, 110, 112.
# 28 years of census history (1998-2025) enable proper cohort aging.
#
# Method: take 2025 single-age snapshot, age everyone forward one
# year at a time. New births = average of 2019-2025 age-0 counts.
# Ignores migration (conservative — net immigration adds children).
#
# KEY FINDINGS:
#   PNR 110 (Árbær): At ALL-TIME HIGH 1,883 in 2025. About to turn.
#     Second construction wave (2004-2008) pushed GS up +400 since 2004.
#     Pipeline thinning: 170 entering/yr vs 208 leaving/yr.
#     Projection: 1,883 → 1,707 (2030) → 1,560 (equil). ΔGS = −323.
#
#   PNR 112 (Grafarvogur): Wave ALREADY PASSED. Peaked at 3,537 (2002).
#     Declined 45% to 1,943 (2025). Nearly at equilibrium now.
#     Projection: 1,943 → 1,850 (2030) → 1,930 (equil). ΔGS = −13.
#     MASSIVE spare capacity already exists (Foldaskóli: 1,200 → 462).
#
#   PNR 108 (Háaleiti): Essentially FLAT. Peak 1,684 (2024).
#     Very mild decline. Projection: 1,683 → 1,650 (equil). ΔGS = −33.
#     Langholtsskóli spare capacity stable, not growing.

# ── PNR 110 — Árbær ──
# Source: Hagstofa MAN03200, PNR 110, 1998-2025
# Birth assumption: 156/yr (avg 2019-2025)
PNR_110_GS_PROJECTION = {
    2025: 1883, 2026: 1834, 2027: 1768, 2028: 1768, 2029: 1764,
    2030: 1707, 2031: 1679, 2032: 1645, 2033: 1660, 2034: 1627,
    2035: 1630, 2036: 1627, 2037: 1631, 2038: 1581, 2039: 1570,
    2040: 1575, 2041: 1560, 2042: 1560, 2043: 1560, 2044: 1560,
    2045: 1560, 2046: 1560, 2047: 1560, 2048: 1560, 2049: 1560,
    2050: 1560, 2051: 1560, 2052: 1560, 2053: 1560, 2054: 1560,
    2055: 1560, 2056: 1560, 2057: 1560, 2058: 1560, 2059: 1560,
    2060: 1560,
}
PNR_110_LS_PROJECTION = {
    2025: 835, 2026: 847, 2027: 851, 2028: 801, 2029: 790,
    2030: 795, 2031: 780, 2032: 780, 2033: 780, 2034: 780,
    2035: 780, 2036: 780, 2037: 780, 2038: 780, 2039: 780,
    2040: 780, 2041: 780, 2042: 780, 2043: 780, 2044: 780,
    2045: 780, 2046: 780, 2047: 780, 2048: 780, 2049: 780,
    2050: 780, 2051: 780, 2052: 780, 2053: 780, 2054: 780,
    2055: 780, 2056: 780, 2057: 780, 2058: 780, 2059: 780,
    2060: 780,
}
PNR_110_GS_HISTORICAL = {
    1998: 1505, 1999: 1498, 2000: 1488, 2001: 1493, 2002: 1490,
    2003: 1498, 2004: 1440, 2005: 1456, 2006: 1432, 2007: 1450,
    2008: 1508, 2009: 1534, 2010: 1495, 2011: 1469, 2012: 1470,
    2013: 1512, 2014: 1586, 2015: 1632, 2016: 1658, 2017: 1722,
    2018: 1754, 2019: 1715, 2020: 1753, 2021: 1758, 2022: 1798,
    2023: 1824, 2024: 1863, 2025: 1883,
}
PNR_110_LS_HISTORICAL = {
    1998: 778, 1999: 721, 2000: 680, 2001: 649, 2002: 662,
    2003: 634, 2004: 679, 2005: 649, 2006: 652, 2007: 703,
    2008: 787, 2009: 807, 2010: 829, 2011: 859, 2012: 889,
    2013: 898, 2014: 920, 2015: 905, 2016: 882, 2017: 890,
    2018: 823, 2019: 821, 2020: 772, 2021: 755, 2022: 743,
    2023: 838, 2024: 820, 2025: 835,
}

# ── PNR 108 — Háaleiti / Ártún ──
# Source: Hagstofa MAN03200, PNR 108, 1998-2025
# Birth assumption: 165/yr (avg 2019-2025)
PNR_108_GS_PROJECTION = {
    2025: 1683, 2026: 1663, 2027: 1668, 2028: 1667, 2029: 1657,
    2030: 1648, 2031: 1620, 2032: 1617, 2033: 1634, 2034: 1650,
    2035: 1642, 2036: 1635, 2037: 1627, 2038: 1612, 2039: 1617,
    2040: 1628, 2041: 1650, 2042: 1650, 2043: 1650, 2044: 1650,
    2045: 1650, 2046: 1650, 2047: 1650, 2048: 1650, 2049: 1650,
    2050: 1650, 2051: 1650, 2052: 1650, 2053: 1650, 2054: 1650,
    2055: 1650, 2056: 1650, 2057: 1650, 2058: 1650, 2059: 1650,
    2060: 1650,
}
PNR_108_LS_PROJECTION = {
    2025: 839, 2026: 810, 2027: 802, 2028: 787, 2029: 792,
    2030: 803, 2031: 825, 2032: 825, 2033: 825, 2034: 825,
    2035: 825, 2036: 825, 2037: 825, 2038: 825, 2039: 825,
    2040: 825, 2041: 825, 2042: 825, 2043: 825, 2044: 825,
    2045: 825, 2046: 825, 2047: 825, 2048: 825, 2049: 825,
    2050: 825, 2051: 825, 2052: 825, 2053: 825, 2054: 825,
    2055: 825, 2056: 825, 2057: 825, 2058: 825, 2059: 825,
    2060: 825,
}
PNR_108_GS_HISTORICAL = {
    1998: 1480, 1999: 1519, 2000: 1524, 2001: 1544, 2002: 1555,
    2003: 1586, 2004: 1576, 2005: 1613, 2006: 1616, 2007: 1579,
    2008: 1568, 2009: 1515, 2010: 1488, 2011: 1446, 2012: 1451,
    2013: 1436, 2014: 1503, 2015: 1478, 2016: 1522, 2017: 1545,
    2018: 1583, 2019: 1607, 2020: 1634, 2021: 1676, 2022: 1653,
    2023: 1680, 2024: 1684, 2025: 1683,
}

# ── PNR 112 — Grafarvogur ──
# Source: Hagstofa MAN03200, PNR 112, 1998-2025
# Birth assumption: 193/yr (avg 2019-2025)
PNR_112_GS_PROJECTION = {
    2025: 1943, 2026: 1904, 2027: 1901, 2028: 1893, 2029: 1853,
    2030: 1850, 2031: 1838, 2032: 1850, 2033: 1867, 2034: 1887,
    2035: 1907, 2036: 1892, 2037: 1896, 2038: 1892, 2039: 1918,
    2040: 1913, 2041: 1930, 2042: 1930, 2043: 1930, 2044: 1930,
    2045: 1930, 2046: 1930, 2047: 1930, 2048: 1930, 2049: 1930,
    2050: 1930, 2051: 1930, 2052: 1930, 2053: 1930, 2054: 1930,
    2055: 1930, 2056: 1930, 2057: 1930, 2058: 1930, 2059: 1930,
    2060: 1930,
}
PNR_112_LS_PROJECTION = {
    2025: 959, 2026: 927, 2027: 931, 2028: 927, 2029: 953,
    2030: 948, 2031: 965, 2032: 965, 2033: 965, 2034: 965,
    2035: 965, 2036: 965, 2037: 965, 2038: 965, 2039: 965,
    2040: 965, 2041: 965, 2042: 965, 2043: 965, 2044: 965,
    2045: 965, 2046: 965, 2047: 965, 2048: 965, 2049: 965,
    2050: 965, 2051: 965, 2052: 965, 2053: 965, 2054: 965,
    2055: 965, 2056: 965, 2057: 965, 2058: 965, 2059: 965,
    2060: 965,
}
PNR_112_GS_HISTORICAL = {
    1998: 2928, 1999: 3057, 2000: 3285, 2001: 3433, 2002: 3537,
    2003: 3516, 2004: 3425, 2005: 3333, 2006: 3199, 2007: 3092,
    2008: 2984, 2009: 2837, 2010: 2734, 2011: 2656, 2012: 2547,
    2013: 2421, 2014: 2380, 2015: 2358, 2016: 2340, 2017: 2256,
    2018: 2177, 2019: 2168, 2020: 2172, 2021: 2095, 2022: 2022,
    2023: 1995, 2024: 1978, 2025: 1943,
}

# PNR-level projection lookup
PNR_PROJECTIONS = {
    108: {"gs": PNR_108_GS_PROJECTION, "ls": PNR_108_LS_PROJECTION,
          "gs_hist": PNR_108_GS_HISTORICAL},
    110: {"gs": PNR_110_GS_PROJECTION, "ls": PNR_110_LS_PROJECTION,
          "gs_hist": PNR_110_GS_HISTORICAL},
    112: {"gs": PNR_112_GS_PROJECTION, "ls": PNR_112_LS_PROJECTION,
          "gs_hist": PNR_112_GS_HISTORICAL},
}

# Map each school to its PNR
SCHOOL_PNR = {
    "artunsskoli": 110, "arbajarskoli": 110, "hamraskoli": 110,
    "selasskoli": 110, "rettarholtsskoli": 110,
    "foldaskoli": 112,
    "langholtsskoli": 108,
    "ls_artuns": 110, "ls_regnboginn": 110, "ls_arborg": 110,
    "ls_jadar": 110, "ls_bakkatjorn": 112, "ls_seljaborg": 110,
}


def project_enrollment(school, school_type="gs",
                       start_yr=2025, end_yr=2060):
    """
    Project a neighborhood school's enrollment.

    All schools now use Hagstofa MAN03200 cohort aging projections
    (PNRs 108, 110, 112 all have full 1998-2025 census data).

    Each school gets its proportional share of PNR-level population
    based on enrollment_2025 / PNR_total_2025. This assumes uniform
    decline across schools within a PNR — the main simplification.
    Real school-level enrollment histories from Skólasvið would
    replace this assumption.

    Fallback: h(τ) for schools not mapped to a PNR.

    Returns:
        dict with keys: years, enrollment, spare, tau_now, A,
        phase, h_now, capacity, method.
    """
    A, tau_now, h_now = calibrate_amplitude(school, school_type)
    tau_int_now = max(0, int(round(tau_now)))

    n = end_yr - start_yr + 1
    years = np.arange(start_yr, end_yr + 1)
    enrollment = np.zeros(n)

    curve = H_GS if school_type == "gs" else H_LS
    capacity = school["capacity_est"]
    method = "h_tau"

    pnr = SCHOOL_PNR.get(school["id"])

    if pnr in PNR_PROJECTIONS:
        method = "hagstofa"
        pnr_data = PNR_PROJECTIONS[pnr]
        proj = pnr_data["gs"] if school_type == "gs" else pnr_data["ls"]

        # School's proportional share of PNR population
        pnr_2025 = proj.get(2025, 1)
        share = school["enrollment_2025"] / pnr_2025 if pnr_2025 > 0 else 0

        last_proj_yr = max(proj.keys())
        for i in range(n):
            yr = start_yr + i
            pnr_val = proj.get(yr, proj[last_proj_yr])
            enrollment[i] = pnr_val * share

        enrollment = np.round(enrollment).astype(float)
        min_enrollment = max(20, int(school["enrollment_2025"] * 0.35))
        enrollment = np.maximum(enrollment, min_enrollment)

        # Phase: compare 5-year trajectory
        pnr_now = proj.get(2025, 0)
        pnr_5yr = proj.get(2030, pnr_now)
        delta_pct = (pnr_5yr - pnr_now) / pnr_now if pnr_now > 0 else 0
        if delta_pct < -0.05:
            phase = "rýrnun"
        elif delta_pct < -0.01:
            phase = "hæg rýrnun"
        elif delta_pct > 0.03:
            phase = "vöxtur"
        else:
            phase = "jafnvægi"  # ±1% is effectively flat

    elif A is not None:
        # h(τ) fallback for unmapped schools
        for i in range(n):
            delta = (start_yr + i) - 2025
            tau_future = tau_int_now + delta
            h_future = h_val(max(0, tau_future), curve)
            enrollment[i] = school["dwellings"] * A * h_future

        enrollment = np.round(enrollment).astype(float)
        min_enrollment = max(20, int(school["enrollment_2025"] * 0.25))
        enrollment = np.maximum(enrollment, min_enrollment)

        if tau_now < 5: phase = "uppbygging"
        elif tau_now < 15: phase = "hámark"
        elif tau_now < 25: phase = "rýrnun"
        else: phase = "jafnvægi"
    else:
        enrollment[:] = school["enrollment_2025"]
        phase = "óþekkt"

    enrollment = np.round(enrollment).astype(int)
    spare = capacity - enrollment

    return {
        "years": years,
        "enrollment": enrollment,
        "spare": spare,
        "tau_now": tau_now,
        "A": A,
        "phase": phase,
        "h_now": h_now,
        "capacity": capacity,
        "method": method,
    }


def validate_calibration(school, school_type="gs"):
    """
    Cross-check: does the model-implied child ratio match borgarvefsjá?

    Computes the enrollment/dwelling ratio from the model and compares
    to the observed ratio from borgarvefsjá. Large discrepancies indicate
    either data issues or neighborhoods that deviate from the standard
    h(τ) curve (immigration waves, renovation-driven repopulation, etc.).

    Returns dict with model_ratio, observed_ratio, error_pct.
    """
    A, tau_now, h_now = calibrate_amplitude(school, school_type)

    if school_type == "gs":
        observed = school.get("gs_per_dw", 0)
    else:
        observed = school.get("ls_per_dw", 0)

    if A is None or school["dwellings"] < 1:
        return {"model_ratio": 0, "observed_ratio": observed,
                "error_pct": None, "tau_now": tau_now}

    model_ratio = school["enrollment_2025"] / school["dwellings"]
    error_pct = None
    if observed > 0:
        error_pct = round((model_ratio - observed) / observed * 100, 1)

    return {
        "model_ratio": round(model_ratio, 4),
        "observed_ratio": observed,
        "error_pct": error_pct,
        "tau_now": round(tau_now, 1),
        "A": round(A, 4) if A else None,
    }


# ═══════════════════════════════════════════════════════════════
# DISTANCE FILTERING
# ═══════════════════════════════════════════════════════════════

def filter_by_distance(schools, centroid=None, max_km=None):
    """
    Filter schools by haversine distance from centroid.

    Returns list of (school, distance_km) tuples, sorted by distance.
    """
    centroid = centroid or ARTUNSHOFDI_CENTROID
    results = []
    for s in schools:
        d = haversine_km(centroid, s["coords"])
        if max_km is None or d <= max_km:
            results.append((s, round(d, 2)))
    return sorted(results, key=lambda x: x[1])


# ═══════════════════════════════════════════════════════════════
# AGGREGATE ANALYSIS
# ═══════════════════════════════════════════════════════════════

def compute_nearby_buffer(max_radius_gs=DEFAULT_RADIUS_GS,
                          max_radius_ls=DEFAULT_RADIUS_LS,
                          start_yr=2025, end_yr=2060,
                          exclude_gs_ids=None,
                          exclude_ls_ids=None):
    """
    Compute total spare capacity from nearby schools over time.

    This is the key output: time series of available seats in surrounding
    neighborhoods that Ártúnshöfði children could potentially use during
    the gap before new schools are built.

    exclude_gs_ids / exclude_ls_ids: set of school id strings to skip.
        Use this to avoid double-counting schools already in forsendur.py
        EXISTING_SCHOOLS (Réttarholtsskóli, Langholtsskóli, Leikskóli Árbæjar).
        Excluded schools still appear in per-school lists (marked "already_counted")
        but are NOT included in the aggregate totals.

    Returns:
        dict with:
          gs_schools: list of per-school projection dicts (+ school, distance_km)
          ls_schools: list of per-school projection dicts
          gs_total_spare: np.array aggregate GS spare by year (excludes double-counted)
          ls_total_spare: np.array aggregate LS spare by year (excludes double-counted)
          years: np.array
          gs_total_enrollment: np.array
          ls_total_enrollment: np.array
          gs_total_capacity: int (sum of GS capacity_est, excludes double-counted)
          ls_total_capacity: int (sum of LS capacity_est, excludes double-counted)
    """
    exclude_gs = set(exclude_gs_ids or [])
    exclude_ls = set(exclude_ls_ids or [])

    n = end_yr - start_yr + 1
    years = np.arange(start_yr, end_yr + 1)

    # GS
    gs_nearby = filter_by_distance(NEARBY_GS, max_km=max_radius_gs)
    gs_schools = []
    gs_total_spare = np.zeros(n)
    gs_total_enrollment = np.zeros(n)
    gs_total_capacity = 0

    for school, dist_km in gs_nearby:
        proj = project_enrollment(school, "gs", start_yr, end_yr)
        proj["school"] = school
        proj["distance_km"] = dist_km
        already = school["id"] in exclude_gs
        proj["already_counted"] = already
        gs_schools.append(proj)
        if not already:
            gs_total_spare += proj["spare"]
            gs_total_enrollment += proj["enrollment"]
            gs_total_capacity += school["capacity_est"]

    # LS
    ls_nearby = filter_by_distance(NEARBY_LS, max_km=max_radius_ls)
    ls_schools = []
    ls_total_spare = np.zeros(n)
    ls_total_enrollment = np.zeros(n)
    ls_total_capacity = 0

    for school, dist_km in ls_nearby:
        proj = project_enrollment(school, "ls", start_yr, end_yr)
        proj["school"] = school
        proj["distance_km"] = dist_km
        already = school["id"] in exclude_ls
        proj["already_counted"] = already
        ls_schools.append(proj)
        if not already:
            ls_total_spare += proj["spare"]
            ls_total_enrollment += proj["enrollment"]
            ls_total_capacity += school["capacity_est"]

    return {
        "gs_schools": gs_schools,
        "ls_schools": ls_schools,
        "gs_total_spare": gs_total_spare.astype(int),
        "ls_total_spare": ls_total_spare.astype(int),
        "gs_total_enrollment": gs_total_enrollment.astype(int),
        "ls_total_enrollment": ls_total_enrollment.astype(int),
        "gs_total_capacity": gs_total_capacity,
        "ls_total_capacity": ls_total_capacity,
        "years": years,
    }


# Nearby schools no longer in forsendur.py EXISTING_SCHOOLS.
# All nearby school capacity is handled here in naerumhverfi.py.
# No exclusions needed — nothing to double-count.
ALREADY_IN_FORSENDUR_GS = set()
ALREADY_IN_FORSENDUR_LS = set()


def compute_deficit_with_buffer(artunshofdi_data, nearby_buffer):
    """
    Overlay Ártúnshöfði demand with nearby spare capacity.

    artunshofdi_data: list of per-year dicts from compute_all()["data"]
        Each row has "year", "gs", "ls", "gs_cap", "ls_cap".

    Returns list of per-year dicts with:
        gs_demand, gs_own_cap, gs_own_deficit, gs_nearby_spare, gs_net,
        ls_demand, ls_own_cap, ls_own_deficit, ls_nearby_spare, ls_net,
        gs_covered (bool), ls_covered (bool).

    gs_net > 0 means the nearby buffer fully absorbs the deficit.
    gs_net < 0 means there's a true unresolvable gap.
    """
    results = []
    buf_years = list(nearby_buffer["years"])

    for row in artunshofdi_data:
        yr = row["year"]
        if yr not in buf_years:
            continue
        idx = buf_years.index(yr)

        gs_demand = row["gs"]
        gs_own_cap = row["gs_cap"]
        gs_nearby = int(nearby_buffer["gs_total_spare"][idx])
        gs_own_deficit = max(0, gs_demand - gs_own_cap)
        gs_net = gs_nearby - gs_own_deficit

        ls_demand = row["ls"]
        ls_own_cap = row["ls_cap"]
        ls_nearby = int(nearby_buffer["ls_total_spare"][idx])
        ls_own_deficit = max(0, ls_demand - ls_own_cap)
        ls_net = ls_nearby - ls_own_deficit

        results.append({
            "year": yr,
            "gs_demand": gs_demand,
            "gs_own_cap": gs_own_cap,
            "gs_own_deficit": gs_own_deficit,
            "gs_nearby_spare": gs_nearby,
            "gs_net": gs_net,
            "gs_covered": gs_own_deficit <= max(0, gs_nearby),
            "ls_demand": ls_demand,
            "ls_own_cap": ls_own_cap,
            "ls_own_deficit": ls_own_deficit,
            "ls_nearby_spare": ls_nearby,
            "ls_net": ls_net,
            "ls_covered": ls_own_deficit <= max(0, ls_nearby),
        })

    return results


def summary_table(nearby_buffer):
    """
    Build a summary table for display: one row per school.

    Returns list of dicts suitable for pd.DataFrame.
    """
    rows = []
    for proj in nearby_buffer["gs_schools"]:
        s = proj["school"]
        n = len(proj["spare"])
        name = s["name"]
        if proj.get("already_counted"):
            name += " ⚠️"  # flag in forsendur already
        rows.append({
            "Skóli": name,
            "Tegund": "GS",
            "Í forsendum": "Já" if proj.get("already_counted") else "Nei",
            "Fjarlægð (km)": proj["distance_km"],
            "Nemendur 2025": s["enrollment_2025"],
            "Rúmgeta (ág.)": s["capacity_est"],
            "Laus pláss 2025": int(proj["spare"][0]),
            "Laus pláss 2030": int(proj["spare"][min(5, n - 1)]),
            "Laus pláss 2035": int(proj["spare"][min(10, n - 1)]),
            "Laus pláss 2040": int(proj["spare"][min(15, n - 1)]),
            "Hámark laus": int(proj["spare"].max()),
            "Hámarksár": int(proj["years"][np.argmax(proj["spare"])]),
            "τ (ár)": round(proj["tau_now"]),
            "Fasi": proj["phase"],
        })

    for proj in nearby_buffer["ls_schools"]:
        s = proj["school"]
        n = len(proj["spare"])
        name = s["name"]
        if proj.get("already_counted"):
            name += " ⚠️"
        rows.append({
            "Skóli": name,
            "Tegund": "LS",
            "Í forsendum": "Já" if proj.get("already_counted") else "Nei",
            "Fjarlægð (km)": proj["distance_km"],
            "Nemendur 2025": s["enrollment_2025"],
            "Rúmgeta (ág.)": s["capacity_est"],
            "Laus pláss 2025": int(proj["spare"][0]),
            "Laus pláss 2030": int(proj["spare"][min(5, n - 1)]),
            "Laus pláss 2035": int(proj["spare"][min(10, n - 1)]),
            "Laus pláss 2040": int(proj["spare"][min(15, n - 1)]) if n > 15 else "—",
            "Hámark laus": int(proj["spare"].max()),
            "Hámarksár": int(proj["years"][np.argmax(proj["spare"])]),
            "τ (ár)": round(proj["tau_now"]),
            "Fasi": proj["phase"],
        })

    return rows


# ═══════════════════════════════════════════════════════════════
# PHASE LABELS (Icelandic, for UI display)
# ═══════════════════════════════════════════════════════════════

PHASE_LABELS = {
    "uppbygging": "Uppbygging — enn í vexti",
    "vöxtur": "Vöxtur — fjölgar enn",
    "hámark": "Við hámark — snýr við",
    "rýrnun": "Rýrnun — börnum fækkar",
    "hæg rýrnun": "Hæg rýrnun — smávægileg fækkun",
    "jafnvægi": "Jafnvægi — stöðugt",
    "óþekkt": "Óþekkt",
}

PHASE_COLORS = {
    "uppbygging": "#ef4444",   # red — no spare capacity
    "vöxtur": "#f97316",       # orange — still growing
    "hámark": "#f59e0b",       # amber — at peak
    "rýrnun": "#10b981",       # green — freeing up seats
    "hæg rýrnun": "#6ee7b7",   # light green — slowly freeing
    "jafnvægi": "#3b82f6",     # blue — stable spare
    "óþekkt": "#9ca3af",       # gray
}


# ═══════════════════════════════════════════════════════════════
# SELF-TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("NAERUMHVERFI — Nærliggjandi skólahverfi")
    print("=" * 65)

    # Raw view (all schools)
    buf_raw = compute_nearby_buffer()

    print(f"\nGrunnskólar innan {DEFAULT_RADIUS_GS} km (öll):")
    print(f"  {'Skóli':<22} {'Fj.':<6} {'Rúm.':<6} {'Laus':<6} "
          f"{'τ':<5} {'Fasi':<12} {'km':<5}")
    print("  " + "-" * 62)
    for proj in buf_raw["gs_schools"]:
        s = proj["school"]
        spare_now = int(proj["spare"][0])
        print(f"  {s['name']:<22} {s['enrollment_2025']:<6} "
              f"{s['capacity_est']:<6} {spare_now:<6} "
              f"{proj['tau_now']:<5.0f} {proj['phase']:<12} "
              f"{proj['distance_km']:<5}")

    print(f"\n  Samtals GS rúmgeta (öll):     {buf_raw['gs_total_capacity']}")
    print(f"  Samtals laus GS pláss (öll):  {int(buf_raw['gs_total_spare'][0])}")

    # Corrected view (excluding forsendur schools)
    buf = compute_nearby_buffer(
        exclude_gs_ids=ALREADY_IN_FORSENDUR_GS,
        exclude_ls_ids=ALREADY_IN_FORSENDUR_LS,
    )

    print(f"\n  -- Að frádregnum forsenduskólum "
          f"(Réttarholtsskóli, Langholtsskóli) --")
    print(f"  Viðbótar GS rúmgeta:          {buf['gs_total_capacity']}")
    print(f"  Viðbótar laus GS pláss 2025:  {int(buf['gs_total_spare'][0])}")
    print(f"  Viðbótar laus GS pláss 2030:  {int(buf['gs_total_spare'][5])}")
    print(f"  Viðbótar laus GS pláss 2035:  {int(buf['gs_total_spare'][10])}")

    print(f"\nLeikskólar innan {DEFAULT_RADIUS_LS} km:")
    for proj in buf["ls_schools"]:
        s = proj["school"]
        spare_now = int(proj["spare"][0])
        print(f"  {s['name']:<22} {s['enrollment_2025']:<6} "
              f"{s['capacity_est']:<6} {spare_now:<6} "
              f"{proj['distance_km']:<5}")
    print(f"  Samtals LS laus pláss 2025:   {int(buf['ls_total_spare'][0])}")

    print("\n\nCalibration cross-check (GS):")
    print(f"  {'Skóli':<22} {'Borgarvefsjá':<12} {'Skráning/íb':<12} "
          f"{'Munur':<8} {'τ':<6}")
    print("  " + "-" * 55)
    for s in NEARBY_GS:
        v = validate_calibration(s, "gs")
        err = f"{v['error_pct']}%" if v["error_pct"] is not None else "—"
        print(f"  {s['name']:<22} {v['observed_ratio']:<12.4f} "
              f"{v['model_ratio']:<12.4f} {err:<8} τ={v['tau_now']}")
    print("\n  ATH: Borgarvefsjá mælir börn í svæði (búseta),")
    print("       skráning/íb mælir nemendur í skóla (skólasókn).")
    print("       Munur stafar af svæðaskipting og skólavalsvenjum.")