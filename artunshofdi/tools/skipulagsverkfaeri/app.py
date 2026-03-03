"""
app.py — Ártúnshöfði Skipulagsverkfæri v3
═══════════════════════════════════════════

Restructured tab architecture:
  1. Eftirspurn  — the wave (demand only, sliders, map)
  2. Nærumhverfi — nearby schools, lýðfræðibylgja, spare capacity
  3. Skólalausnir — school planning, optimization, deficit analysis
  4. Verkáætlun  — timeline, pipeline, sequence optimization
  5. Fjármál     — cost breakdown, budget

Streamlit application. Run with:
    streamlit run app.py
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import copy

from forsendur import (
    SVAEDI, DEFAULT_SCHOOLS, EXISTING_SCHOOLS,
    APT_TYPES, SCHOOL_SIZES, PIPELINE, PIPELINE_KEYS,
    TOTAL_PIPELINE, NOW, EININGAHUS_COST_PER_CHILD_YR,
    DIST_MATRIX, MAX_WALK_GS, MAX_WALK_LS, DSK_RULES,
    compute_amplitude, h_val,
    school_build_cost,
    H_GS, H_LS, EQ_GS, clamp_mix_to_bounds,
)
from lydfraedbylgja import compute_all, compute_svaedi_demand, START_YR, END_YR
from bestun import optimize_sequence, optimize_school_config, compute_pipeline, priority_queue, optimize_scenarios
from naerumhverfi import (
    NEARBY_GS, NEARBY_LS, PHASE_LABELS, PHASE_COLORS,
    ALREADY_IN_FORSENDUR_GS,
    PNR_PROJECTIONS, PNR_110_GS_HISTORICAL, PNR_112_GS_HISTORICAL, PNR_108_GS_HISTORICAL,
    PNR_110_LS_HISTORICAL, SCHOOL_PNR,
    filter_by_distance, compute_nearby_buffer, project_enrollment,
    summary_table,
)

st.set_page_config(
    page_title="Ártúnshöfði — Skipulagsverkfæri",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Wider sidebar
st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap&subset=latin-ext');
    [data-testid="stSidebar"] { min-width: 300px; max-width: 340px; }
    [data-testid="stSidebar"] .stSlider { padding-top: 0; padding-bottom: 0; }
    [data-testid="stSidebar"] .stExpander { margin-bottom: -8px; }
    [data-testid="stSidebar"] details summary span[data-testid="stMarkdownContainer"] {
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    }
    .block-container { padding-top: 1rem; }
    h1, h2, h3, h4, h5, h6, p, span, div, td, th, label {
        font-family: 'DM Sans', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    }
</style>""", unsafe_allow_html=True)

SV_COLORS = [
    "#3b82f6", "#10b981", "#f59e0b", "#ef4444",
    "#a855f7", "#06b6d4", "#ec4899", "#84cc16",
]

def hex_to_rgba(hex_color, alpha=0.4):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

STATUS_COLORS = {"red": "#ef4444", "yellow": "#f59e0b", "green": "#10b981"}
CHART_LAYOUT = dict(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.8)",
)

# ═══════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════
_DATA_VERSION = 10  # Increment when SVAEDI/DEFAULT_SCHOOLS defaults change

if st.session_state.get("_data_version") != _DATA_VERSION:
    st.session_state.svaedi = copy.deepcopy(SVAEDI)
    st.session_state.schools = copy.deepcopy(DEFAULT_SCHOOLS)
    st.session_state.saved_scenarios = []
    st.session_state.next_school_id = 10
    st.session_state._data_version = _DATA_VERSION

if "svaedi" not in st.session_state:
    st.session_state.svaedi = copy.deepcopy(SVAEDI)
if "schools" not in st.session_state:
    st.session_state.schools = copy.deepcopy(DEFAULT_SCHOOLS)
if "saved_scenarios" not in st.session_state:
    st.session_state.saved_scenarios = []
if "next_school_id" not in st.session_state:
    st.session_state.next_school_id = 10

def wk(name):
    """Versioned widget key. When _DATA_VERSION bumps, all keys change,
    orphaning browser-cached stale values so widgets start fresh."""
    return f"v{_DATA_VERSION}_{name}"

# ═══════════════════════════════════════════════════════════════
# LINKED SLIDER CALLBACK — keeps sum=100%, enforces 3+h≥50%
# ═══════════════════════════════════════════════════════════════

APT_KEYS = list(APT_TYPES.keys())  # ["studio", "2bed", "3bed", "4bed"]
APT_KEYS_INFO = list(APT_TYPES.items())  # [(key, {label, rate}), ...]

def _rebalance_mix(sv_idx, changed_k):
    """When one apartment slider moves, adjust others to keep sum=100%."""
    sv = st.session_state.svaedi[sv_idx]
    sv_id = sv["id"]
    bounds = sv.get("bounds", {})
    mix = dict(sv["mix"])

    # Read the new value the user just set
    new_val = st.session_state[wk(f"mix_{sv_id}_{changed_k}")]
    old_val = mix[changed_k]
    delta = new_val - old_val

    if delta == 0:
        return

    mix[changed_k] = new_val

    # Distribute -delta among others, proportionally to their current values
    others = [k for k in APT_KEYS if k != changed_k]
    other_sum = sum(mix[k] for k in others)

    if other_sum > 0:
        for k in others:
            share = mix[k] / other_sum
            adj = round(delta * share)
            lo, hi = bounds.get(k, (0, 100))
            mix[k] = max(lo, min(hi, mix[k] - adj))
    else:
        per = round(delta / len(others))
        for k in others:
            lo, hi = bounds.get(k, (0, 100))
            mix[k] = max(lo, min(hi, mix[k] - per))

    # Fix rounding to hit exactly 100
    total = sum(mix.values())
    if total != 100:
        remainder = 100 - total
        for k in sorted(others, key=lambda kk: mix[kk], reverse=True):
            lo, hi = bounds.get(k, (0, 100))
            new_v = mix[k] + remainder
            if lo <= new_v <= hi:
                mix[k] = new_v
                break
        else:
            mix[changed_k] += (100 - sum(mix.values()))

    # Enforce 3+h ≥ 50%
    three_plus = mix.get("3bed", 0) + mix.get("4bed", 0)
    if three_plus < 50:
        deficit = 50 - three_plus
        for small_k in ["studio", "2bed"]:
            take = min(deficit, mix.get(small_k, 0) - bounds.get(small_k, (0, 100))[0])
            if take > 0:
                mix[small_k] -= take
                mix["3bed"] += take
                deficit -= take
            if deficit <= 0:
                break

    # Write adjusted values back to versioned session state keys
    # Clamp to bounds to prevent StreamlitValueAboveMaxError
    for k in APT_KEYS:
        lo, hi = bounds.get(k, (0, 100))
        if hi <= lo:
            hi = max(lo + 5, 5)
        mix[k] = max(lo, min(hi, mix[k]))
        st.session_state[wk(f"mix_{sv_id}_{k}")] = mix[k]

    # Update the canonical mix
    st.session_state.svaedi[sv_idx]["mix"] = mix


def _accept_scenario(scn_idx):
    """Callback for Samþykkja button. Runs BEFORE widgets render on next run,
    so we can safely delete and recreate widget keys."""
    scenarios = st.session_state.get("_scenarios_result")
    if not scenarios or scn_idx >= len(scenarios):
        return
    scn = scenarios[scn_idx]
    st.session_state.svaedi = scn["optimized"]
    # Delete widget keys so pre-seed creates fresh ones from new svaedi data
    for sv in scn["optimized"]:
        for k in ["studio", "2bed", "3bed", "4bed"]:
            st.session_state.pop(wk(f"mix_{sv['id']}_{k}"), None)
        st.session_state.pop(wk(f"units_{sv['id']}"), None)
        st.session_state.pop(wk(f"yr_{sv['id']}"), None)
        st.session_state.pop(wk(f"by_{sv['id']}"), None)
    # Mark which scenario was accepted (don't clear results)
    st.session_state["_accepted_scn"] = scn_idx


@st.cache_data
def get_results_cached(svaedi_key, schools_key):
    return compute_all(
        st.session_state.svaedi,
        st.session_state.schools,
    )

def get_results():
    sk = str([(s["id"], s["units"], s["yr"], s.get("build_years", 1), str(s.get("mix", {}))) for s in st.session_state.svaedi])
    schk = str([(s["id"], s["type"], s["cap"], s["open_yr"], str(s.get("catchment", []))) for s in st.session_state.schools])
    return get_results_cached(sk, schk)


# ═══════════════════════════════════════════════════════════════
# SIDEBAR: SVÆÐI EDITORS — linked sliders, always sum=100%
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("#### 📊 Forsendur")
    st.caption("Íbúðablöndu og fjöldi. Áhrif á alla flipa.")
    for si, sv in enumerate(st.session_state.svaedi):
        mix = sv["mix"]
        A = compute_amplitude(mix)
        three_plus = mix.get("3bed", 0) + mix.get("4bed", 0)
        units = sv["units"]
        peak_gs = round(units * A * max(h_val(t, H_GS) for t in range(50)))

        with st.expander(f"{sv['name']} · {units} íb. · {sv['yr']}", expanded=(si == 0)):
            c1, c2, c3 = st.columns(3)
            new_units = c1.number_input("Íbúðir", value=units, min_value=0,
                                        step=50, key=wk(f"units_{sv['id']}"))
            new_yr = c2.slider("Ár", value=sv["yr"],
                               min_value=2020, max_value=2045, step=1,
                               key=wk(f"yr_{sv['id']}"))
            new_by = c3.slider("Bygg.ár", value=sv.get("build_years", 1),
                               min_value=1, max_value=10, step=1,
                               key=wk(f"by_{sv['id']}"))
            st.session_state.svaedi[si]["units"] = new_units
            st.session_state.svaedi[si]["yr"] = new_yr
            st.session_state.svaedi[si]["build_years"] = new_by

            bounds = sv.get("bounds", {})

            # Pre-seed versioned keys with correct defaults if they don't exist yet
            for k in APT_KEYS:
                vk = wk(f"mix_{sv['id']}_{k}")
                lo, hi = bounds.get(k, (0, 100))
                if hi <= lo:
                    hi = max(lo + 5, 5)
                if vk not in st.session_state:
                    st.session_state[vk] = max(lo, min(hi, mix[k]))
                else:
                    # Clamp existing value to bounds (rebalance may have pushed it out)
                    st.session_state[vk] = max(lo, min(hi, st.session_state[vk]))

            # Render linked sliders — on_change callback keeps sum=100%
            c_s, c_2 = st.columns(2)
            c_3, c_4 = st.columns(2)
            cols = [c_s, c_2, c_3, c_4]
            for ki, (k, info) in enumerate(APT_KEYS_INFO):
                lo, hi = bounds.get(k, (0, 100))
                if hi <= lo:
                    hi = max(lo + 5, 5)
                cols[ki].slider(
                    info["label"][:6], min_value=lo, max_value=hi,
                    step=5, key=wk(f"mix_{sv['id']}_{k}"),
                    on_change=_rebalance_mix, args=(si, k))

            # Read back (callback may have adjusted)
            current_mix = {}
            for k in APT_KEYS:
                current_mix[k] = st.session_state.get(wk(f"mix_{sv['id']}_{k}"), mix[k])
            st.session_state.svaedi[si]["mix"] = current_mix

            total = sum(current_mix.values())
            three_plus = current_mix.get("3bed", 0) + current_mix.get("4bed", 0)
            small = current_mix.get("studio", 0) + current_mix.get("2bed", 0)
            A = compute_amplitude(current_mix)
            peak_gs = round(new_units * A * max(h_val(t, H_GS) for t in range(50)))

            # DSK composite constraint check
            rule = DSK_RULES.get(sv.get("dsk_rule", "default"), DSK_RULES["default"])
            dsk_ok = (total == 100
                      and rule["small_lo"] <= small <= rule["small_hi"]
                      and rule["3h_lo"] <= current_mix.get("3bed", 0) <= rule["3h_hi"]
                      and rule["4plus_lo"] <= current_mix.get("4bed", 0) <= rule["4plus_hi"]
                      and three_plus >= rule["three_plus_min"])
            color = "#10b981" if dsk_ok else "#ef4444"
            st.markdown(f'<span style="color:{color};font-size:0.8em">'
                        f'≤2h={small}% · 3+h={three_plus}% · A={A:.2f} · GS≈{peak_gs}'
                        f'</span>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════
r = get_results()
s = r["summary"]
overall_color = STATUS_COLORS[s["overall_status"]]

st.markdown(f"""<div style="margin-bottom:-10px">
<h2 style="margin-bottom:0">Ártúnshöfði</h2>
<span style="background:#1e293b;padding:2px 10px;border-radius:10px;font-size:0.75em;color:#94a3b8">
Skipulagsverkfæri v3</span>
<span style="display:inline-block;width:12px;height:12px;border-radius:50%;
background:{overall_color};vertical-align:middle;margin-left:6px"></span>
<span style="color:#64748b;font-size:0.75em;margin-left:8px">
Bylgja DSS · h(τ) · EFLA V03 · {s['total_units']:,} íbúðir · {len(st.session_state.schools)} skólar</span>
</div>""", unsafe_allow_html=True)

tab_eftirspurn, tab_bestun, tab_naerumhverfi, tab_skolalausnir, tab_verkaetlun, tab_fjarmal = st.tabs([
    "📊 Eftirspurn", "⚡ Bestun", "🏘️ Nærumhverfi", "🏗️ Skólalausnir", "📅 Verkáætlun", "💰 Fjármál"
])


# ═══════════════════════════════════════════════════════════════
# TAB 1: EFTIRSPURN — the wave
# ═══════════════════════════════════════════════════════════════

with tab_eftirspurn:
    r = get_results()
    s = r["summary"]
    df = pd.DataFrame(r["data"])
    df_plot = df[(df.year >= 2024) & (df.year <= 2060)]

    # Metrics and toggle on same row
    m1, m2, m3, m4, m5 = st.columns([1.2, 1, 1, 1, 0.8])
    m1.metric("Heildaríbúðir", f"{s['total_units']:,}")
    m2.metric(f"GS hámark ({s['peak_gs_yr']})", f"{s['peak_gs']:,}")
    m3.metric(f"LS hámark ({s['peak_ls_yr']})", f"{s['peak_ls']:,}")
    true_eq_gs = int(round(sum(sv["units"] * compute_amplitude(sv["mix"]) * EQ_GS
                                for sv in st.session_state.svaedi)))
    m4.metric("GS jafnvægi", f"{true_eq_gs:,}")
    with m5:
        st.write("")
        chart_type = st.radio("Tegund", ["GS", "LS"],
                              horizontal=True, key=wk("eftirspurn_type"))
    st_key = "gs" if chart_type == "GS" else "ls"
    type_label = chart_type
    y_label = "Nemendur" if st_key == "gs" else "Börn"
    suffix = f"_{st_key}"

    fig_demand = go.Figure()
    for i, sv in enumerate(st.session_state.svaedi):
        col_key = f"{sv['id']}{suffix}"
        if col_key in df_plot.columns:
            fig_demand.add_trace(go.Scatter(
                x=df_plot.year, y=df_plot[col_key],
                mode="lines", stackgroup=st_key, name=sv["name"],
                line=dict(width=0), fillcolor=hex_to_rgba(SV_COLORS[i % 8]),
            ))
    fig_demand.update_layout(
        title=f"Eftirspurn — {type_label} nemendur eftir svæðum",
        height=500, margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", y=-0.12),
        xaxis_title="Ár", yaxis_title=y_label,
        **CHART_LAYOUT,
    )

    # Reference lines
    if st_key == "gs":
        # Planned GS capacity
        cap_gs = sum(sc["cap"] for sc in st.session_state.schools if sc["type"] == "gs")
        if cap_gs > 0:
            fig_demand.add_hline(y=cap_gs, line_dash="dot",
                                 line_color="#ef4444", line_width=2,
                                 annotation_text=f"Áætluð GS rýmd ({cap_gs:,})",
                                 annotation_position="bottom right",
                                 annotation_font=dict(color="#ef4444", size=11))
        # Equilibrium
        fig_demand.add_hline(y=true_eq_gs, line_dash="dash",
                             line_color="#64748b", line_width=1,
                             annotation_text=f"Jafnvægi ({true_eq_gs:,})",
                             annotation_position="top right",
                             annotation_font=dict(color="#94a3b8", size=11))
    else:
        # Planned KS capacity
        cap_ks = sum(sc["cap"] for sc in st.session_state.schools if sc["type"] == "ls")
        if cap_ks > 0:
            fig_demand.add_hline(y=cap_ks, line_dash="dot",
                                 line_color="#ef4444", line_width=2,
                                 annotation_text=f"Áætluð LS rýmd ({cap_ks:,})",
                                 annotation_position="bottom right",
                                 annotation_font=dict(color="#ef4444", size=11))

    st.plotly_chart(fig_demand, use_container_width=True, key=wk("pc_demand"))


# ═══════════════════════════════════════════════════════════════
# TAB 2: BESTUN — scenario optimization
# ═══════════════════════════════════════════════════════════════

with tab_bestun:
    st.markdown("##### Bestun — sviðsmyndir innan DSK skorða")
    st.caption("Þrjár sviðsmyndir innan DSK skilmála: grunnspá (óbreytt), bestun (lægst) og versta tilfelli (hæst).")

    oc1, oc2, oc3 = st.columns(3)
    opt_min_rate = oc1.slider("Lágmark íb./ár", min_value=100, max_value=500,
                              value=200, step=50, key=wk("opt_min_rate"),
                              help="Lágmarksfjöldi íbúða á ári á meðan framkvæmdum stendur")
    opt_max_rate = oc2.slider("Hámark íb./ár", min_value=400, max_value=1200,
                              value=800, step=100, key=wk("opt_max_rate"),
                              help="Hámarksafkastageta á ári (vinnuafl)")
    opt_max_by = oc3.slider("Hámark bygg.ár", min_value=3, max_value=12,
                            value=8, step=1, key=wk("opt_max_by"),
                            help="Lengsti leyfilegur byggingartími einstaks svæðis")

    run_scn = st.button("⚡ Keyra sviðsmyndir", key=wk("run_scenarios"),
                        type="primary")

    if run_scn:
        with st.spinner("Keyri 3 sviðsmyndir..."):
            scenarios = optimize_scenarios(
                st.session_state.svaedi,
                min_rate=opt_min_rate,
                max_rate=opt_max_rate,
                max_by=opt_max_by,
            )
        st.session_state["_scenarios_result"] = scenarios
        st.session_state["_accepted_scn"] = None

    scenarios = st.session_state.get("_scenarios_result")
    if scenarios:
        # ── Header metrics ──
        scn_colors = ["#94a3b8", "#10b981", "#f59e0b"]
        scn_cols = st.columns(3)
        for i, (scn, col, clr) in enumerate(zip(scenarios, scn_cols, scn_colors)):
            with col:
                st.markdown(f'<div style="border-left:4px solid {clr};padding-left:12px">'
                            f'<strong>{scn["label"]}</strong><br/>'
                            f'<span style="font-size:0.85em;color:#64748b">{scn["description"]}</span>'
                            f'</div>', unsafe_allow_html=True)
                if scn["reduction"] > 0:
                    # Better than baseline → green down arrow
                    st.metric("GS hámark", f"{scn['best_peak']:,}",
                              delta=f"-{scn['reduction']:,}",
                              delta_color="inverse")
                elif scn["reduction"] < 0:
                    # Worse than baseline → red up arrow
                    st.metric("GS hámark", f"{scn['best_peak']:,}",
                              delta=f"+{abs(scn['reduction']):,}",
                              delta_color="inverse")
                else:
                    # Baseline
                    st.metric("GS hámark", f"{scn['best_peak']:,}")

        # ── Demand curves: GS + KS ──
        years_range = np.arange(START_YR, END_YR + 1)
        mask = (years_range >= 2024) & (years_range <= 2060)

        fig_scn = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=("Grunnskóli (GS)", "Leikskóli (KS)"),
            vertical_spacing=0.10,
        )

        for idx, (scn, clr) in enumerate(zip(scenarios, scn_colors)):
            sv_demand_opt = compute_svaedi_demand(scn["optimized"])
            gs_opt = sum(sv_demand_opt[sv["id"]]["gs"]
                         for sv in scn["optimized"])
            ls_opt = sum(sv_demand_opt[sv["id"]]["ls"]
                         for sv in scn["optimized"])
            # First scenario (Grunnspá) always dotted, rest solid
            dash = "dot" if idx == 0 else None
            width = 2 if idx == 0 else 2.5
            fig_scn.add_trace(go.Scatter(
                x=years_range[mask], y=np.round(gs_opt[mask]),
                mode="lines", name=scn["label"],
                line=dict(color=clr, width=width, dash=dash),
                legendgroup=scn["label"], showlegend=True,
            ), row=1, col=1)
            fig_scn.add_trace(go.Scatter(
                x=years_range[mask], y=np.round(ls_opt[mask]),
                mode="lines", name=scn["label"],
                line=dict(color=clr, width=width, dash=dash),
                legendgroup=scn["label"], showlegend=False,
            ), row=2, col=1)

        fig_scn.update_layout(
            height=600, margin=dict(l=40, r=20, t=40, b=30),
            legend=dict(orientation="h", y=-0.08),
            **CHART_LAYOUT,
        )
        fig_scn.update_yaxes(title_text="GS nemendur", row=1, col=1)
        fig_scn.update_yaxes(title_text="KS börn", row=2, col=1)
        fig_scn.update_xaxes(title_text="Ár", row=2, col=1)

        # Equilibrium band on GS chart
        equil_vals = [sum(sv["units"] * compute_amplitude(sv["mix"]) * EQ_GS
                         for sv in scn["optimized"]) for scn in scenarios]
        eq_lo, eq_hi = min(equil_vals), max(equil_vals)
        fig_scn.add_hrect(y0=eq_lo, y1=eq_hi, fillcolor="#e2e8f0", opacity=0.3,
                          line_width=0, row=1, col=1)
        fig_scn.add_hline(y=round((eq_lo + eq_hi) / 2), line_dash="dash",
                          line_color="#64748b", line_width=1, row=1, col=1,
                          annotation_text="Jafnvægi",
                          annotation_position="top right")

        # Planned school capacity line on GS chart
        planned_cap_gs = sum(s["cap"] for s in st.session_state.schools
                             if s["type"] == "gs")
        fig_scn.add_hline(y=planned_cap_gs, line_dash="dot",
                          line_color="#ef4444", line_width=2, row=1, col=1,
                          annotation_text=f"Áætluð rýmd ({planned_cap_gs:,})",
                          annotation_position="bottom right",
                          annotation_font=dict(color="#ef4444", size=11))

        # Planned KS capacity line
        planned_cap_ks = sum(s["cap"] for s in st.session_state.schools
                             if s["type"] == "ls")
        if planned_cap_ks > 0:
            fig_scn.add_hline(y=planned_cap_ks, line_dash="dot",
                              line_color="#ef4444", line_width=2, row=2, col=1,
                              annotation_text=f"Áætluð rýmd ({planned_cap_ks:,})",
                              annotation_position="bottom right",
                              annotation_font=dict(color="#ef4444", size=11))

        st.plotly_chart(fig_scn, use_container_width=True, key=wk("scn_cmp"))

        # ── Decision table ──
        st.markdown("##### Hvað þýðir þetta?")
        st.caption("Hver sviðsmynd metin út frá skólaþörf, tímasetningu og kostnaði.")

        decision_rows = []
        planned_gs_cap = sum(s["cap"] for s in st.session_state.schools
                             if s["type"] == "gs")
        planned_gs_n = sum(1 for s in st.session_state.schools
                           if s["type"] == "gs")

        for scn in scenarios:
            sv_d = compute_svaedi_demand(scn["optimized"])
            gs_scn = sum(sv_d[sv["id"]]["gs"] for sv in scn["optimized"])
            ls_scn = sum(sv_d[sv["id"]]["ls"] for sv in scn["optimized"])
            gs_peak = int(np.round(gs_scn).max())
            gs_peak_yr = int(years_range[np.argmax(gs_scn)])
            ks_peak = int(np.round(ls_scn).max())
            ks_peak_yr = int(years_range[np.argmax(ls_scn)])

            true_eq = sum(sv["units"] * compute_amplitude(sv["mix"]) * EQ_GS
                          for sv in scn["optimized"])
            true_eq_int = int(round(true_eq))

            extra_cap_needed = max(0, true_eq_int - planned_gs_cap)
            extra_schools = []
            remaining = extra_cap_needed
            while remaining > 0:
                if remaining > 500:
                    extra_schools.append(("L", 750))
                    remaining -= 750
                elif remaining > 250:
                    extra_schools.append(("M", 500))
                    remaining -= 500
                else:
                    extra_schools.append(("S", 250))
                    remaining -= 250

            total_n = planned_gs_n + len(extra_schools)
            total_cap = planned_gs_cap + sum(c for _, c in extra_schools)
            extra_build_cost = sum(school_build_cost("gs", c) for _, c in extra_schools)

            if extra_schools:
                extra_str = " + ".join(f"1×{sz}" for sz, _ in extra_schools)
                school_str = f"{total_n} ({total_cap:,} nem.) +{extra_str}"
            else:
                school_str = f"{total_n} ({total_cap:,} nem.)"

            gs_rounded = np.round(gs_scn)
            bulge = np.maximum(0, gs_rounded - true_eq)
            bulge_child_yrs = int(bulge.sum())
            bulge_peak = int(bulge.max())
            bulge_years = int((bulge > 0).sum())
            bulge_cost = round(bulge_child_yrs * EININGAHUS_COST_PER_CHILD_YR)

            total_cost = extra_build_cost + bulge_cost

            decision_rows.append({
                "Sviðsmynd": scn["label"],
                "GS hámark": f"{gs_peak:,} ({gs_peak_yr})",
                "GS jafnvægi": f"{true_eq_int:,}",
                "KS hámark": f"{ks_peak:,} ({ks_peak_yr})",
                "Varanlegir skólar": school_str,
                "Byggingarkostn.": f"{extra_build_cost:,} M kr",
                "Bylgjutopp": f"{bulge_peak:,} nem. ({bulge_years} ár)",
                "Bráðab. kostn.": f"{bulge_cost:,} M kr",
                "Samtals": f"{total_cost:,} M kr",
            })

        st.dataframe(decision_rows, use_container_width=True, hide_index=True)
        st.caption(
            f"**{planned_gs_n} GS skólar ({planned_gs_cap:,} nem.) eru þegar í áætlun.** "
            f"GS jafnvægi = langtímaeftirspurn (einingafjöldi × A × {EQ_GS}). "
            "**Byggingarkostn.** = stofnkostnaður viðbótarskóla (án rekstrar). "
            "**Bylgjutopp** = hámarksfjöldi nemenda umfram jafnvægi á einu ári (lengd bylgju í sviga). "
            f"**Bráðab. kostn.** = heildarfjöldi barn-ára × {EININGAHUS_COST_PER_CHILD_YR} M kr/barn/ár. "
            "**Samtals** = byggingarkostnaður + bráðabirgðakostnaður."
        )

        # ── Warning if optimizer couldn't improve ──
        bestun_scn = scenarios[1]
        if bestun_scn.get("_fallback"):
            st.warning("⚠️ Bestun gat ekki bætt grunnspá með núverandi skorðum. "
                       "Prófaðu hærra **hámark bygg.ár** eða lægra **lágmark íb./ár** "
                       "til að gefa bestun meira svigrúm.")

        # ── Optimal mix detail (collapsible) ──
        if bestun_scn["reduction"] > 0:
            with st.expander(f"📋 Bestun innan DSK — breytingar ({bestun_scn['reduction_pct']}% lækkun)", expanded=False):
                detail_rows = []
                orig_map = {sv["id"]: sv for sv in st.session_state.svaedi}
                for sv_opt in bestun_scn["optimized"]:
                    sv_orig = orig_map.get(sv_opt["id"])
                    if not sv_orig:
                        continue
                    mix_o = sv_orig.get("mix", {})
                    mix_n = sv_opt.get("mix", {})
                    A_o = compute_amplitude(mix_o)
                    A_n = compute_amplitude(mix_n)
                    yr_o = sv_orig["yr"]
                    yr_n = sv_opt["yr"]
                    by_o = sv_orig.get("build_years", 1)
                    by_n = sv_opt.get("build_years", 1)
                    changed = (yr_o != yr_n or by_o != by_n
                               or abs(A_o - A_n) > 0.005)
                    row = {
                        "Svæði": sv_opt["name"],
                        "Ár": f"{yr_o}→{yr_n}" if yr_o != yr_n else str(yr_o),
                        "Bygg.ár": f"{by_o}→{by_n}" if by_o != by_n else str(by_o),
                        "Íb/ár": f"{sv_opt['units']//by_n:,}",
                        "A": f"{A_o:.2f}→{A_n:.2f}" if abs(A_o - A_n) > 0.005 else f"{A_o:.2f}",
                        "≤2h": f"{mix_n.get('studio',0)+mix_n.get('2bed',0)}%",
                        "3+h": f"{mix_n.get('3bed',0)+mix_n.get('4bed',0)}%",
                    }
                    if changed:
                        row["Svæði"] = f"**{sv_opt['name']}**"
                    detail_rows.append(row)
                st.dataframe(detail_rows, use_container_width=True, hide_index=True)

        # ── Accept buttons ──
        accepted = st.session_state.get("_accepted_scn")
        if accepted is not None and accepted < len(scenarios):
            scn_name = scenarios[accepted]["label"]
            st.success(f"✅ **{scn_name}** samþykkt — forsendur uppfærðar í öllum flipum.")
        acc_cols = st.columns(len(scenarios))
        for i, (scn, col) in enumerate(zip(scenarios, acc_cols)):
            with col:
                if scn["reduction"] > 0:
                    already = (accepted == i)
                    label = f"{'✅ Virkt: ' if already else '✅ Samþykkja: '}{scn['label']}"
                    st.button(label, key=wk(f"accept_scn_{i}"),
                              type="secondary", use_container_width=True,
                              on_click=_accept_scenario, args=(i,),
                              disabled=already)


# ═══════════════════════════════════════════════════════════════
# TAB 3: NÆRUMHVERFI — nearby school analysis
# ═══════════════════════════════════════════════════════════════

with tab_naerumhverfi:

    # ── Controls: GS/LS toggle + radius ──
    ctrl1, ctrl2 = st.columns([1, 1])
    with ctrl1:
        naer_type = st.radio("Skólastig", ["Grunnskóli (GS)", "Leikskóli (LS)"],
                             horizontal=True, key=wk("naer_type"))
        is_gs = "GS" in naer_type
    with ctrl2:
        if is_gs:
            naer_radius = st.slider("Radíus (km)", min_value=0.5, max_value=2.5,
                                    value=2.0, step=0.5, key=wk("naer_radius_gs"))
        else:
            naer_radius = st.slider("Radíus (km)", min_value=0.5, max_value=3.0,
                                    value=2.0, step=0.5, key=wk("naer_radius_ls"))

    # ── Compute buffer ──
    if is_gs:
        buf = compute_nearby_buffer(
            max_radius_gs=naer_radius, max_radius_ls=2.0,
            exclude_gs_ids=ALREADY_IN_FORSENDUR_GS)
        schools_list = buf["gs_schools"]
        total_spare = buf["gs_total_spare"]
        type_label, child_label = "GS", "Nemendur"
        spare_color = "#10b981"
    else:
        buf = compute_nearby_buffer(
            max_radius_gs=3.0, max_radius_ls=naer_radius,
            exclude_gs_ids=ALREADY_IN_FORSENDUR_GS)
        schools_list = buf.get("ls_schools", [])
        total_spare = buf.get("ls_total_spare", [])
        type_label, child_label = "LS", "Börn"
        spare_color = "#f59e0b"

    # ── Compute demand series (needed for punchline) ──
    r_now = get_results()
    demand_key = "gs" if is_gs else "ls"
    years_buf = list(range(2025, 2025 + len(total_spare)))
    demand_series = []
    for yr in years_buf:
        for d in r_now["data"]:
            if d["year"] == yr:
                demand_series.append(d[demand_key])
                break
        else:
            demand_series.append(0)
    deficit_series = [max(0, d - s) for d, s in zip(demand_series, total_spare)]
    peak_deficit_idx = deficit_series.index(max(deficit_series)) if deficit_series else 0
    peak_deficit_yr = years_buf[peak_deficit_idx] if years_buf else 2040

    # ════════════════════════════════════════
    # PUNCHLINE: Demand vs Available Spare
    # ════════════════════════════════════════

    st.markdown(f"##### Eftirspurn Ártúnshöfði vs laus {type_label} pláss í nærumhverfi")

    naer_year = st.slider("Ár", min_value=2025, max_value=2055, value=2035,
                          step=1, key=wk("naer_year"))
    yr_idx = min(naer_year - 2025, len(total_spare) - 1) if len(total_spare) > 0 else 0

    allocated_spare = int(total_spare[yr_idx]) if yr_idx < len(total_spare) else 0
    demand_at_yr = 0
    for d in r_now["data"]:
        if d["year"] == naer_year:
            demand_at_yr = d[demand_key]
            break
    net_deficit = max(0, demand_at_yr - allocated_spare)

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric(f"Laus {type_label} pláss", f"{allocated_spare:,}")
    mc2.metric(f"Eftirspurn ({naer_year})", f"{demand_at_yr:,}")
    mc3.metric("Nettóhalli", f"{net_deficit:,}" if net_deficit > 0 else "Enginn")
    mc4.metric("Þarf að byggja fyrir",
               f"{net_deficit:,} {child_label.lower()}" if net_deficit > 0 else "—")

    fig_overlay = go.Figure()
    fig_overlay.add_trace(go.Scatter(
        x=years_buf, y=list(total_spare),
        mode="lines", fill="tozeroy", name=f"Laus {type_label} pláss (nærumhverfi)",
        line=dict(color=spare_color, width=3),
        fillcolor=f"rgba({','.join(str(int(spare_color.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.2)",
    ))
    fig_overlay.add_trace(go.Scatter(
        x=years_buf, y=demand_series,
        mode="lines", name="Ártúnshöfði eftirspurn",
        line=dict(color="#ef4444", width=3),
    ))

    # Deficit shading
    if max(deficit_series) > 0:
        fig_overlay.add_trace(go.Scatter(
            x=years_buf, y=deficit_series,
            mode="lines", fill="tozeroy", name="Nettóhalli",
            line=dict(color="#ef4444", width=1, dash="dot"),
            fillcolor="rgba(239,68,68,0.15)",
        ))

    # Year marker
    deficit_at_yr = max(0, demand_at_yr - allocated_spare)
    annotation_text = f"Halli: {deficit_at_yr:,}" if deficit_at_yr > 0 else "Enginn halli"
    fig_overlay.add_vline(x=naer_year, line_color="#fbbf24", line_dash="dash", line_width=2,
                          annotation_text=annotation_text, annotation_position="top",
                          annotation_font=dict(color="#fbbf24", size=13))

    fig_overlay.update_layout(
        height=420, margin=dict(l=40, r=20, t=20, b=30),
        legend=dict(orientation="h", y=-0.12),
        xaxis_title="Ár", yaxis_title=child_label, **CHART_LAYOUT,
    )
    st.plotly_chart(fig_overlay, use_container_width=True, key=wk("pc_overlay"))

    st.caption(
        f"Laus pláss = samtala umframrýmdar í {len(schools_list)} skólum innan {naer_radius} km. "
        "Rúmgeta er áætluð — staðfesting frá skólasviði yfirvofandi.")

    # ════════════════════════════════════════
    # DETAIL: School utilization + table (expander)
    # ════════════════════════════════════════

    with st.expander(f"📊 Nýtingarhlutfall — {len(schools_list)} {'grunnskólar' if is_gs else 'leikskólar'} innan {naer_radius} km", expanded=False):

        school_view = st.radio("Sýna", ["Nýting %", "Nemendafjöldi"], horizontal=True,
                               key=wk("school_view_mode"))

        school_colors = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#a855f7", "#06b6d4", "#ec4899"]
        fig_schools = go.Figure()

        for si, proj in enumerate(schools_list):
            sc = proj["school"]
            e = proj["enrollment"]
            cap = sc["capacity_est"]
            yrs = list(range(2025, 2025 + len(e)))
            color = school_colors[si % len(school_colors)]

            if school_view == "Nýting %":
                y_vals = [round(ev / max(cap, 1) * 100) for ev in e]
                fig_schools.add_trace(go.Scatter(
                    x=yrs, y=y_vals, mode="lines", name=sc["name"],
                    line=dict(color=color, width=2),
                    hovertemplate=f"<b>{sc['name']}</b><br>%{{x}}: %{{y}}% nýting<extra></extra>",
                ))
            else:
                fig_schools.add_trace(go.Scatter(
                    x=yrs, y=list(e), mode="lines", name=sc["name"],
                    line=dict(color=color, width=2),
                ))
                fig_schools.add_trace(go.Scatter(
                    x=yrs, y=[cap] * len(yrs), mode="lines", name=f"{sc['name']} rúmgeta",
                    line=dict(color=color, width=1, dash="dash"), showlegend=False,
                ))

        if school_view == "Nýting %":
            fig_schools.add_hline(y=100, line_color="#ef4444", line_dash="dash", line_width=1,
                                  annotation_text="Full nýting", annotation_position="top left",
                                  annotation_font=dict(color="#ef4444", size=10))
            fig_schools.add_hline(y=80, line_color="#f59e0b", line_dash="dot", line_width=1)
            y_title = "Nýting (%)"
        else:
            y_title = child_label

        fig_schools.add_vline(x=peak_deficit_yr, line_color="#fbbf24", line_dash="dash", line_width=1,
                              annotation_text=f"Hámarkshalli {peak_deficit_yr}",
                              annotation_position="top right",
                              annotation_font=dict(color="#fbbf24", size=10))

        fig_schools.update_layout(
            height=380, margin=dict(l=40, r=20, t=20, b=30),
            legend=dict(orientation="h", y=-0.18),
            xaxis_title="Ár", yaxis_title=y_title,
            xaxis=dict(range=[2025, 2055]), **CHART_LAYOUT,
        )
        st.plotly_chart(fig_schools, use_container_width=True, key=wk("pc_schools_combined"))

        st.markdown(
            '<div style="padding:8px;border-radius:6px;border:1px solid #334155;background:#0f172a;margin-bottom:12px">'
            '<strong style="color:#94a3b8;font-size:0.85em">'
            f'⚠️ Bráðabirgðagreining — hámarksfjöldi og nemendaskráning eru áætluð gildi. '
            f'Gögn frá skólasviði staðfesta.</strong></div>',
            unsafe_allow_html=True)

        if schools_list:
            tbl_rows = []
            for proj in schools_list:
                sc = proj["school"]
                sp = proj["spare"]
                spare_25 = max(0, int(sp[0]))
                spare_35 = max(0, int(sp[min(10, len(sp)-1)]))
                tbl_rows.append({
                    "Skóli": sc["name"],
                    "Rúmgeta": sc["capacity_est"],
                    "Nemendur 2025": sc["enrollment_2025"],
                    f"Laus 2025": spare_25,
                    f"Laus 2035": spare_35,
                    "km": f"{proj.get('distance_km', 0):.1f}",
                })
            st.dataframe(pd.DataFrame(tbl_rows), hide_index=True, use_container_width=True)

    # ════════════════════════════════════════
    # DETAIL: PNR Context (expander)
    # ════════════════════════════════════════

    with st.expander("📈 Lýðfræðibylgjan — söguleg þróun í nærliggjandi póstnúmerum", expanded=False):
        if is_gs:
            fig_pnr = go.Figure()
            pnr_configs = [
                (PNR_112_GS_HISTORICAL, PNR_PROJECTIONS[112]["gs"], "PNR 112 — Grafarvogur", "#a855f7"),
                (PNR_110_GS_HISTORICAL, PNR_PROJECTIONS[110]["gs"], "PNR 110 — Árbær", "#3b82f6"),
                (PNR_108_GS_HISTORICAL, PNR_PROJECTIONS[108]["gs"], "PNR 108 — Háaleiti", "#10b981"),
            ]
            for hist, proj, label, color in pnr_configs:
                h_yrs = sorted(hist.keys())
                fig_pnr.add_trace(go.Scatter(
                    x=h_yrs, y=[hist[y] for y in h_yrs], mode="lines", name=f"{label} (raun)",
                    line=dict(color=color, width=3),
                ))
                p_yrs = sorted([y for y in proj if y >= 2025])
                fig_pnr.add_trace(go.Scatter(
                    x=p_yrs, y=[proj[y] for y in p_yrs], mode="lines", name=f"{label} (spá)",
                    line=dict(color=color, width=2, dash="dash"), showlegend=False,
                ))
            fig_pnr.add_vline(x=2025, line_color="#475569", line_dash="dot",
                               annotation_text="Nú", annotation_position="top")
            fig_pnr.add_annotation(x=2002, y=3537, text="PNR 112 hámark: 3.537",
                showarrow=True, arrowhead=2, arrowcolor="#a855f7",
                font=dict(color="#a855f7", size=11), ax=40, ay=-30)
            fig_pnr.update_layout(
                height=350, margin=dict(l=40, r=20, t=20, b=30),
                legend=dict(orientation="h", y=-0.18),
                xaxis_title="Ár", yaxis_title="Börn 6–15 ára",
                xaxis=dict(range=[1998, 2045]), **CHART_LAYOUT,
            )
            st.plotly_chart(fig_pnr, use_container_width=True, key=wk("pc_pnr"))
        else:
            fig_pnr_ls = go.Figure()
            h_yrs = sorted(PNR_110_LS_HISTORICAL.keys())
            fig_pnr_ls.add_trace(go.Scatter(
                x=h_yrs, y=[PNR_110_LS_HISTORICAL[y] for y in h_yrs],
                mode="lines", name="PNR 110 — Árbær (raun)",
                line=dict(color="#3b82f6", width=3),
            ))
            ls_proj = PNR_PROJECTIONS[110]["ls"]
            p_yrs = sorted([y for y in ls_proj if y >= 2025])
            fig_pnr_ls.add_trace(go.Scatter(
                x=p_yrs, y=[ls_proj[y] for y in p_yrs],
                mode="lines", name="PNR 110 — Árbær (spá)",
                line=dict(color="#3b82f6", width=2, dash="dash"), showlegend=False,
            ))
            fig_pnr_ls.add_vline(x=2025, line_color="#475569", line_dash="dot",
                                  annotation_text="Nú", annotation_position="top")
            fig_pnr_ls.update_layout(
                height=350, margin=dict(l=40, r=20, t=20, b=30),
                legend=dict(orientation="h", y=-0.18),
                xaxis_title="Ár", yaxis_title="Börn 0–5 ára",
                xaxis=dict(range=[1998, 2045]), **CHART_LAYOUT,
            )
            st.plotly_chart(fig_pnr_ls, use_container_width=True, key=wk("pc_pnr_ls"))
            st.caption("Söguleg gögn eingöngu tiltæk fyrir PNR 110 (Árbær).")


# ═══════════════════════════════════════════════════════════════
# TAB 4: SKÓLALAUSNIR — school planning + optimization
# ═══════════════════════════════════════════════════════════════

with tab_skolalausnir:
    st.markdown("##### Skólalausnir — eftirspurn vs rými")

    r = get_results()
    s = r["summary"]
    df = pd.DataFrame(r["data"])
    df_plot = df[(df.year >= 2024) & (df.year <= 2060)]

    # ── Status metrics FIRST ──
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("GS halli",
                f"+{s['max_gs_deficit']}" if s["max_gs_deficit"] > 0 else "Enginn",
                f"{s['max_gs_deficit_yr']}" if s["max_gs_deficit"] > 0 else None,
                delta_color="inverse")
    mc2.metric("LS halli",
                f"+{s['max_ls_deficit']}" if s["max_ls_deficit"] > 0 else "Enginn",
                f"{s['max_ls_deficit_yr']}" if s["max_ls_deficit"] > 0 else None,
                delta_color="inverse")
    mc3.metric("Byggingarkostn.", f"{s['total_build_cost']:,} M")
    mc4.metric("Bráðabirgðakostn.", f"{s.get('total_temp_cost', 0):,} M")
    mc5.metric("Nýir skólar", f"{len(st.session_state.schools)}")

    # Decision deadlines
    col_gs, col_ls = st.columns(2)
    with col_gs:
        color = STATUS_COLORS[s["gs_status"]]
        if s["max_gs_deficit"] > 0:
            st.markdown(f'<div style="padding:10px;border-radius:8px;border:2px solid {color};background:{color}11">'
                f'<strong style="color:{color}">GS — {"Aðgerða þörf" if s["gs_status"]=="red" else "Áætlun í gangi"}</strong><br>'
                f'<span style="color:#94a3b8">Halli: {s["max_gs_deficit"]} nem. ({s["max_gs_deficit_yr"]}) · Ákvörðun fyrir {s["gs_deadline"] or "—"}</span>'
                f'</div>', unsafe_allow_html=True)
        else:
            st.success("GS — Rými nægir á tímabilinu")
    with col_ls:
        color = STATUS_COLORS[s["ls_status"]]
        if s["max_ls_deficit"] > 0:
            st.markdown(f'<div style="padding:10px;border-radius:8px;border:2px solid {color};background:{color}11">'
                f'<strong style="color:{color}">LS — {"Aðgerða þörf" if s["ls_status"]=="red" else "Áætlun í gangi"}</strong><br>'
                f'<span style="color:#94a3b8">Halli: {s["max_ls_deficit"]} börn ({s["max_ls_deficit_yr"]}) · Ákvörðun fyrir {s["ls_deadline"] or "—"}</span>'
                f'</div>', unsafe_allow_html=True)
        else:
            st.success("LS — Rými nægir á tímabilinu")

    st.caption("⚠️ Halli er reiknaður eingöngu út frá nýjum skólum — laus pláss í nærumhverfum "
               "(sjá flipa 2) geta dregið úr halla á fyrstu árum.")

    # ── Chart IMMEDIATELY ──
    plan_mode = st.radio("Sýna", ["Heildaryfirlit", "Eftir skóla"],
                         horizontal=True, key=wk("plan_mode"))
    plan_type = st.radio("Tegund", ["GS", "LS"], horizontal=True, key=wk("plan_type"))
    st_key = "gs" if plan_type == "GS" else "ls"

    if plan_mode == "Heildaryfirlit":
        suffix = f"_{st_key}"
        cap_key = f"{st_key}_cap"
        type_label = plan_type

        fig_cap = go.Figure()
        for i, sv in enumerate(st.session_state.svaedi):
            col_key = f"{sv['id']}{suffix}"
            if col_key in df_plot.columns:
                fig_cap.add_trace(go.Scatter(
                    x=df_plot.year, y=df_plot[col_key],
                    mode="lines", stackgroup=st_key, name=sv["name"],
                    line=dict(width=0), fillcolor=hex_to_rgba(SV_COLORS[i % 8]),
                ))
        fig_cap.add_trace(go.Scatter(
            x=df_plot.year, y=df_plot[cap_key],
            mode="lines", name=f"{type_label} rými (heildar)",
            line=dict(color="#fbbf24", width=3, dash="dash"),
        ))
        fig_cap.update_layout(
            title=f"Eftirspurn vs skólarými — {type_label}",
            height=420, margin=dict(l=40, r=20, t=40, b=30),
            legend=dict(orientation="h", y=-0.15),
            xaxis_title="Ár", yaxis_title="Nemendur" if st_key == "gs" else "Börn",
            **CHART_LAYOUT,
        )
        st.plotly_chart(fig_cap, use_container_width=True, key=wk("pc_cap_overview"))

        # Deficit bars
        def_key = f"{st_key}_deficit"
        df_def = df_plot[df_plot.year >= NOW]
        fig_def = go.Figure()
        fig_def.add_trace(go.Bar(
            x=df_def.year, y=df_def[def_key], name="Halli",
            marker_color=["#ef4444" if v > 0 else "#059669" for v in df_def[def_key]],
            opacity=0.7,
        ))
        fig_def.add_hline(y=0, line_color="#475569")
        fig_def.update_layout(
            title=f"{type_label} halli (jákvætt = vantar pláss)",
            height=200, margin=dict(l=40, r=20, t=40, b=20), **CHART_LAYOUT,
        )
        st.plotly_chart(fig_def, use_container_width=True, key=wk("pc_deficit"))
    else:
        # Per-school view
        for sc in st.session_state.schools:
            sc_type = "gs" if sc["type"] == "gs" else "ls"
            if sc_type != st_key:
                continue
            ps = r["per_school"].get(sc["id"])
            if not ps:
                continue
            m = ps["metrics"]
            cat_names = [sv["name"] for sv in st.session_state.svaedi
                         if sv["id"] in sc.get("catchment", [])]
            st.markdown(f"**{sc['name']}** — {sc['cap']} pláss · Opnar {sc['open_yr']}")
            st.caption(f"Upptak: {', '.join(cat_names) or 'Ekkert'} · "
                       f"Hámark: {m['peak_demand']} ({m['peak_yr']}) · "
                       f"Nýting 30 ára: {m['mean_util']}%")

            years = list(range(2020, 2020 + len(ps["demand"])))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=years, y=[int(d) for d in ps["demand"]],
                mode="lines", name="Eftirspurn", fill="tozeroy",
                line=dict(color="#3b82f6", width=2), fillcolor="rgba(59,130,246,0.2)"))
            fig.add_trace(go.Scatter(x=years, y=[int(c) for c in ps["cap"]],
                mode="lines", name="Rými",
                line=dict(color="#fbbf24", width=2, dash="dash")))
            fig.update_layout(
                height=200, margin=dict(l=40, r=20, t=10, b=20),
                showlegend=True, legend=dict(orientation="h", y=-0.3), **CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True, key=wk(f"pc_school_{sc['id']}"))

    # ── School editors BELOW charts ──
    st.markdown("---")
    st.markdown("**Nýir skólar — stillingar**")
    for si, sc in enumerate(st.session_state.schools):
        tl = "GS" if sc["type"] == "gs" else "LS"
        with st.expander(f"{sc['name']} — {tl} {sc['cap']} pláss · {sc['open_yr']}"):
            c1, c2 = st.columns(2)
            new_cap = c1.number_input("Pláss", value=sc["cap"], min_value=50,
                                      step=50, key=wk(f"cap_{sc['id']}"))
            new_yr = c2.number_input("Opnar", value=sc["open_yr"],
                                     min_value=2025, max_value=2050,
                                     key=wk(f"open_{sc['id']}"))
            all_sv = [sv["id"] for sv in st.session_state.svaedi]
            current_catch = sc.get("catchment", all_sv)
            new_catch = st.multiselect(
                "Upptak", all_sv, default=current_catch,
                key=wk(f"catch_{sc['id']}"))

            st.session_state.schools[si]["cap"] = new_cap
            st.session_state.schools[si]["open_yr"] = new_yr
            st.session_state.schools[si]["catchment"] = new_catch

    if st.button("➕ Bæta við skóla"):
        sid = st.session_state.next_school_id
        st.session_state.next_school_id += 1
        all_sv = [sv["id"] for sv in st.session_state.svaedi]
        st.session_state.schools.append({
            "id": sid, "name": f"Nýr skóli {sid}", "type": "gs",
            "cap": 400, "open_yr": 2033, "catchment": all_sv,
        })
        st.rerun()

    # ── School size optimizer ──
    with st.expander("⚖️ Samanburður — skólastærð-bestun", expanded=False):
        if st.button("Keyra bestun", key=wk("run_config_opt")):
            configs = optimize_school_config(st.session_state.svaedi)
            if configs:
                config_rows = []
                for c in configs:
                    config_rows.append({
                        "GS": c["gs_label"], "LS": c["ls_label"],
                        "Bygging (M)": c["build_cost"],
                        "Rekstur 30á (M)": c["ops_30yr"],
                        "Bráðab. (M)": c["temp_cost"],
                        "Heild (M)": c["total_cost"],
                        "GS halli": c["gs_deficit_cy"], "LS halli": c["ls_deficit_cy"],
                    })
                st.dataframe(pd.DataFrame(config_rows), hide_index=True)
                st.caption("Raðað eftir heildarkostnaði (bygging + rekstur + bráðabirgðaúrræði).")


# ═══════════════════════════════════════════════════════════════
# TAB 5: VERKÁÆTLUN — timeline + sequence optimization
# ═══════════════════════════════════════════════════════════════

with tab_verkaetlun:
    st.markdown("##### Framkvæmdaáætlun")

    # ── Gantt chart ──
    pipeline = compute_pipeline(st.session_state.svaedi)

    fig_gantt = go.Figure()
    pipe_colors = {"land": "#6366f1", "honnun": "#3b82f6",
                   "utbod": "#06b6d4", "framkvaemd": "#10b981", "afhending": "#f59e0b"}
    for pi, p in enumerate(pipeline):
        for step in p["steps"]:
            fig_gantt.add_trace(go.Bar(
                name=step["label"] if pi == 0 else None,
                x=[step["dur"]], y=[p["name"]], orientation="h",
                base=step["start"],
                marker_color=pipe_colors.get(step["key"], "#475569"),
                showlegend=(pi == 0),
                hovertemplate=f"<b>{p['name']}</b><br>{step['label']}: "
                              f"{step['start']:.1f}—{step['end']:.1f}<extra></extra>",
            ))
    fig_gantt.add_vline(x=NOW, line_color="#ef4444", line_dash="dash",
                        annotation_text="Nú")
    fig_gantt.update_layout(
        barmode="stack", height=max(250, 40 * len(pipeline)),
        margin=dict(l=120, r=20, t=20, b=30),
        legend=dict(orientation="h", y=-0.15), **CHART_LAYOUT,
    )
    st.plotly_chart(fig_gantt, use_container_width=True, key=wk("pc_gantt"))

    # ── Priority queue ──
    pq = priority_queue(st.session_state.svaedi)
    if pq:
        st.markdown("##### Forgangslisti")
        for p in pq:
            status = "🔴 Útrunnið" if p["overdue"] else (
                "🟡 Brátt" if p["years_to_start"] < 1 else "🟢")
            st.markdown(f"- {status} **{p['name']}**: "
                        f"Innkaup hefjast {p['procurement_start']:.1f} "
                        f"({p['years_to_start']:+.1f} ár)")

    # ── Röðunarbestun ──
    st.divider()
    st.markdown("##### Röðunarbestun — lágmarka bráðabirgðakostnað")
    st.caption("Finnur bestu röðun svæða til að lágmarka heildarfjölda barn-ára "
               "í bráðabirgðahúsnæði, miðað við núverandi forsendur.")
    if st.button("Keyra röðunarbestun", key=wk("run_seq_opt")):
        opt = optimize_sequence(st.session_state.svaedi, st.session_state.schools)
        if opt["savings"] > 0:
            st.success(f"Sparnaður: {opt['savings']:,} barnár "
                       f"({opt['savings_misk']:,} M ISK)")
            for ch in opt["changes"]:
                arrow = "→" if ch["delta"] > 0 else "←"
                st.markdown(f"- **{ch['name']}**: {ch['from']} {arrow} {ch['to']} "
                            f"({ch['delta']:+d} ár)")
            if st.button("✅ Samþykkja", key=wk("accept_opt")):
                st.session_state.svaedi = opt["optimized"]
                st.rerun()
        else:
            st.info("Núverandi röðun er þegar ákjósanleg.")

# ═══════════════════════════════════════════════════════════════
# TAB 6: FJÁRMÁL
# ═══════════════════════════════════════════════════════════════

with tab_fjarmal:
    st.markdown("##### Fjárfestingaráætlun — skólamannvirki")

    r = get_results()
    s = r["summary"]

    if r["school_costs"]:
        cost_data = []
        for sc in r["school_costs"]:
            tl = "GS" if sc["type"] == "gs" else "LS"
            cost_data.append({
                "Skóli": sc["name"], "Tegund": tl, "Pláss": sc["cap"],
                "m²": sc["sqm"], "Opnar": sc["open_yr"],
                "Byggingarkostn. (M)": sc["build_cost"],
                "Rekstur/ár (M)": sc["ops_per_year"],
            })
        st.dataframe(pd.DataFrame(cost_data), hide_index=True)

    st.markdown(
        f"**Heildar byggingarkostnaður: {s['total_build_cost']:,} M ISK** · "
        f"Heildar rekstur/ár: {s['total_ops_yr']:,} M ISK · "
        f"Bráðabirgðaúrræði (heild): {s.get('total_temp_cost', 0):,} M ISK")

    st.markdown("##### 5+10 ára fjárhagsáætlun (M ISK)")
    budget = r["budget"]
    budget_rows = []
    for yr in sorted(budget.keys()):
        b = budget[yr]
        total = b["honnun"] + b["framkvaemd"] + b["bunadur"] + b["rekstur"] + b["bradabirgda"]
        if total > 0:
            budget_rows.append({
                "Ár": yr, "Hönnun (8%)": b["honnun"],
                "Framkvæmdir (85%)": b["framkvaemd"],
                "Búnaður (7%)": b["bunadur"], "Rekstur": b["rekstur"],
                "Bráðabirgða": b["bradabirgda"], "Samtals": total,
            })

    if budget_rows:
        budget_df = pd.DataFrame(budget_rows)
        st.dataframe(budget_df, hide_index=True)

        fig_budget = go.Figure()
        fig_budget.add_trace(go.Bar(x=budget_df["Ár"], y=budget_df["Hönnun (8%)"],
                                     name="Hönnun", marker_color="#6366f1"))
        fig_budget.add_trace(go.Bar(x=budget_df["Ár"], y=budget_df["Framkvæmdir (85%)"],
                                     name="Framkvæmdir", marker_color="#3b82f6"))
        fig_budget.add_trace(go.Bar(x=budget_df["Ár"], y=budget_df["Búnaður (7%)"],
                                     name="Búnaður", marker_color="#06b6d4"))
        fig_budget.add_trace(go.Bar(x=budget_df["Ár"], y=budget_df["Rekstur"],
                                     name="Rekstur", marker_color="#10b981"))
        fig_budget.add_trace(go.Bar(x=budget_df["Ár"], y=budget_df["Bráðabirgða"],
                                     name="Bráðabirgðaúrræði", marker_color="#ef4444"))
        fig_budget.update_layout(
            barmode="stack", height=300, margin=dict(l=40, r=20, t=20, b=30),
            legend=dict(orientation="h", y=-0.2), **CHART_LAYOUT)
        st.plotly_chart(fig_budget, use_container_width=True, key=wk("pc_budget"))

    st.caption(
        "Verðlag: EFLA 103209-MIN-004-V03 (03.02.2026), janúar 2026, "
        "incl. VSK + 25% ófyrirséð. GS: 12 m²/nem × 1.310 þ.kr/m². "
        "LS: 10,5 m²/barn × 1.540 þ.kr/m². Rekstur: GS 7.000 kr/m²/ár + "
        f"74 M fast, LS 15.000 kr/m²/ár + 35 M fast. Bráðabirgðaúrræði: "
        f"{EININGAHUS_COST_PER_CHILD_YR} M/barn/ár. Afvöxtunarhlutfall: 3,5%.")


# ═══════════════════════════════════════════════════════════════
# METHODOLOGY FOOTER
# ═══════════════════════════════════════════════════════════════

with st.expander("📖 Aðferðafræði og gagnaheimildir"):
    st.markdown("""
**Lýðfræðilíkan:** Impulse response h(τ) kvarðað á PNR 113 (Úlfarsárdalur),
krossstaðfest á PNR 108/112. GS: 1,6% meðalvilla, LS: 3,4% meðalvilla.
TFR leiðrétt úr 1,96 → 1,79 (Hagstofa miðgildi 2027–2045).

**Barnastuðlar:** Filter-kvarðaðir (R²=0,755):
Stúdíó/1 herb.: 0,075 · 2 herb.: 0,199 · 3 herb.: 0,399 · 4+ herb.: 0,548 börn/íb.

**Nærumhverfi:** Hagstofa MAN03200 (mannfjöldi eftir eins árs aldri, PNR 108/110/112,
1998–2025). Cohort aging spá — hvert aldursár hliðrast um eitt ár á ári.
Fæðingaáætlun: meðaltal 2019–2025. Rúmgeta áætluð — bíður staðfestingar.

**Kostnaðarforsendur:** EFLA 103209-MIN-004-V03 (03.02.2026).

**Bestun:** Brute-force/greedy leit yfir allar mögulegar tímasetningar
svæða innan deiliskipulagsramma. Lágmarkar GS + LS halla-barnár.

**Takmarkanir:** Íbúðablöndur eru áætlanir — uppfæra þegar deiliskipulag
liggur fyrir. Nemendafjöldi núverandi skóla er áætlaður — uppfæra með
Mentor-gögnum frá skólasviði.
""")