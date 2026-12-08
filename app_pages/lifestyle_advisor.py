"""EV Lifestyle, Month-1 EMI & DISCOM Slab Advisor page."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.etl.pipeline import (
    get_lifestyle_scenario,
    list_lifestyle_scenarios,
    save_lifestyle_scenario,
)
from src.lifestyle.advisor import (
    HOUSING_TYPES,
    USAGE_PROFILES,
    LifestyleProfile,
    recommend_ev_lifestyle,
)
from src.ui_helpers import fmt_inr, get_datasets

data = get_datasets()
states_df = data["states"]
cities_df = data["cities"]
models_df = data["models"]
brands_df = data["brands"]

st.caption(
    "Solves real Indian EV decisions: Month-1 EMI cashflow vs petrol, DISCOM telescopic slab jumps, dedicated EV meters, BaaS swapping, and summer/monsoon range."
)

# Support loading saved scenario via URL query parameter
shared_id = st.query_params.get("scenario_id")
if shared_id and st.session_state.get("_loaded_scenario_id") != shared_id:
    saved_obj = get_lifestyle_scenario(shared_id)
    if saved_obj and "profile" in saved_obj:
        p = saved_obj["profile"]
        st.session_state["la_state"] = p.get("state", "Maharashtra")
        st.session_state["la_housing"] = p.get("housing_type", HOUSING_TYPES[0])
        st.session_state["la_usage"] = p.get("usage_profile", USAGE_PROFILES[0])
        st.session_state["la_km"] = int(p.get("daily_km", 32))
        st.session_state["la_solar"] = bool(p.get("has_rooftop_solar", False))
        st.session_state["la_ev_meter"] = bool(p.get("use_dedicated_ev_meter", False))
        st.session_state["la_baas"] = bool(p.get("use_baas_or_swap", False))
        st.session_state["_loaded_scenario_id"] = shared_id
        st.toast(f"Loaded saved scenario {shared_id}", icon=":material/check_circle:")

with st.container(border=True):
    st.subheader("1. Your Indian commute, housing & city profile", icon=":material/tune:")
    r1c1, r1c2, r1c3, r1c4 = st.columns([1.0, 1.0, 1.2, 1.2])
    state_names = sorted(states_df["State"].tolist())
    default_state_idx = state_names.index("Maharashtra") if "Maharashtra" in state_names else 0
    sel_state = r1c1.selectbox("State / UT", state_names, index=default_state_idx, key="la_state")

    city_choices = ["Statewide Average"] + sorted(
        cities_df[cities_df["State"] == sel_state]["City"].tolist()
    )
    sel_city = r1c2.selectbox("City / RTO Hub", city_choices, key="la_city")
    sel_housing = r1c3.selectbox("Housing & parking reality", HOUSING_TYPES, key="la_housing")
    sel_usage = r1c4.selectbox("Primary lifestyle use case", USAGE_PROFILES, key="la_usage")

    r2c1, r2c2, r2c3 = st.columns(3)
    daily_km = r2c1.slider("Daily commute (km/day)", min_value=5, max_value=180, value=32, step=5, key="la_km")
    intercity_trips = r2c2.slider("Highway trips / month", min_value=0, max_value=8, value=1, key="la_trips")

    seg_code = "4W" if "4W" in sel_usage else ("3W" if "3W" in sel_usage else "2W")
    default_budget = 15.0 if seg_code == "4W" else (3.8 if seg_code == "3W" else 1.5)
    max_budget = 35.0 if seg_code == "4W" else (5.0 if seg_code == "3W" else 2.5)
    min_budget = 5.0 if seg_code == "4W" else (1.2 if seg_code == "3W" else 0.6)
    budget_lakhs = r2c3.slider(
        "Vehicle budget (₹ Lakhs)",
        min_value=min_budget,
        max_value=max_budget,
        value=min(max_budget, max(min_budget, default_budget)),
        step=0.1 if max_budget <= 5.0 else 0.5,
        key=f"la_budget_{seg_code}",
    )

with st.container(border=True):
    st.subheader("2. DISCOM tariff, BaaS swapping & auto loan options", icon=":material/payments:")
    e1, e2, e3, e4 = st.columns([1.2, 1.0, 1.0, 1.0], vertical_alignment="bottom")
    base_kwh = e1.slider("Current home electricity bill (kWh/mo)", min_value=50, max_value=700, value=220, step=25, key="la_base_kwh")
    use_ev_meter = e2.toggle("Dedicated EV meter", value=False, key="la_ev_meter", help="Separate DISCOM LT EV meter (₹4.10–₹7.10/kWh) to avoid domestic slab jumps.")
    has_solar = e3.toggle("PM Surya Ghar Solar", value=False, key="la_solar", help="Rooftop solar drops charging cost to ~₹1.50/kWh.")
    use_baas = e4.toggle("BaaS / Battery Swap", value=False, key="la_baas", help="Lower upfront cost via monthly battery/swap plan.")

    f1, f2, f3, f4 = st.columns([0.9, 1.0, 1.0, 1.0], vertical_alignment="bottom")
    finance_loan = f1.toggle("Finance with Loan", value=True, key="la_loan")
    dp_pct = f2.slider("Down payment (%)", min_value=10, max_value=60, value=20, step=5, disabled=not finance_loan, key="la_dp")
    interest_pct = f3.slider("Interest rate (% p.a.)", min_value=7.5, max_value=14.0, value=9.5, step=0.5, disabled=not finance_loan, key="la_rate")
    tenure_mo = f4.segmented_control("Loan tenure (mo)", [36, 48, 60], default=48, disabled=not finance_loan, key="la_tenure")

profile = LifestyleProfile(
    state=sel_state,
    city="" if sel_city == "Statewide Average" else sel_city,
    housing_type=sel_housing,
    usage_profile=sel_usage,
    daily_km=float(daily_km),
    intercity_trips_per_month=int(intercity_trips),
    budget_lakhs=float(budget_lakhs),
    has_rooftop_solar=bool(has_solar),
    household_baseline_kwh=float(base_kwh),
    use_dedicated_ev_meter=bool(use_ev_meter),
    use_baas_or_swap=bool(use_baas),
    finance_with_loan=bool(finance_loan),
    down_payment_pct=float(dp_pct),
    loan_interest_pct=float(interest_pct),
    loan_tenure_months=int(tenure_mo or 48),
)
advice = recommend_ev_lifestyle(profile, states_df, models_df, brands_df, city_hubs_df=cities_df)
fin = advice["financials"]
ctx = advice["state_context"]
slab = advice["slab_analysis"]
top_pick = advice["top_pick"]

# Verdict & Slab Alert
with st.container(border=True):
    v_left, v_right = st.columns([2.1, 1.0], vertical_alignment="center")
    score = advice["readiness_score"]
    v_left.subheader(advice["verdict"], icon=":material/check_circle:")
    v_left.caption(
        f"Top match: **{top_pick['Model']}** ({top_pick['Brand']}) • "
        f"Summer/Monsoon real range: **{top_pick['Summer_Monsoon_Range_KM']} km** • "
        f"DISCOM: **{ctx['discom']}** (Eff. rate **₹{fin['effective_kwh_rate_inr']:.2f}/kWh**)"
    )
    v_right.metric(
        label="India EV lifestyle score",
        value=f"{score:.0f} / 100",
        delta=f"{top_pick['State_Brand_Share_Pct']}% brand share in {ctx['state']}",
        delta_color="off",
    )

if slab["slab_breached"] and not profile.use_dedicated_ev_meter and not profile.has_rooftop_solar:
    st.warning(slab["tariff_note"], title="DISCOM telescopic slab jump detected", icon=":material/warning:")

# Top 5 Financial & Cashflow KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    label="Month-1 cashflow vs ICE (EMI + Fuel)",
    value=f"{fmt_inr(fin['month1_cashflow_delta_inr'])}/mo",
    delta=f"EV ₹{fin['month1_ev_outflow_inr']:,}/mo vs ICE ₹{fin['month1_ice_outflow_inr']:,}/mo",
    delta_color="normal" if fin["month1_cashflow_delta_inr"] >= 0 else "inverse",
    border=True,
    height="stretch",
)
k2.metric(
    label="5-year net TCO savings (incl. resale)",
    value=fmt_inr(fin["net_5yr_savings_inr"]),
    delta=f"Payback: {fin['payback_months']:.0f} mo" if fin["payback_months"] > 0 else "Instant upfront parity",
    border=True,
    height="stretch",
)
k3.metric(
    label="Tax waiver + EV subsidy",
    value=fmt_inr(fin["road_tax_saved_inr"] + fin["pm_edrive_subsidy_inr"] + fin["state_subsidy_inr"]),
    delta=f"Net on-road: {fmt_inr(fin['ev_onroad_inr'])}",
    delta_color="off",
    border=True,
    height="stretch",
)
k4.metric(
    label="5-year CO₂ avoided",
    value=f"{fin['co2_saved_5yr_kg']:,} kg",
    delta=f"{fin['ev_monthly_kwh']} kWh/mo • {int(fin['public_reliance_pct'])}% public",
    delta_color="off",
    border=True,
    height="stretch",
)

# Charts: Month-1 Cashflow vs 5-Year Net TCO
ch1, ch2 = st.columns(2)

with ch1.container(border=True, height="stretch"):
    st.subheader("Month-1 monthly outflow (EMI + energy + maint)", icon=":material/payments:")
    m_df = pd.DataFrame(
        [
            {"Powertrain": "Recommended EV", "Item": "Loan EMI", "INR": fin["ev_emi_inr"]},
            {"Powertrain": "Recommended EV", "Item": "Electricity / BaaS", "INR": max(0, fin["month1_ev_outflow_inr"] - fin["ev_emi_inr"] - 300)},
            {"Powertrain": "Recommended EV", "Item": "Maintenance", "INR": 300},
            {"Powertrain": "Petrol / CNG ICE", "Item": "Loan EMI", "INR": fin["ice_emi_inr"]},
            {"Powertrain": "Petrol / CNG ICE", "Item": "Petrol / CNG Fuel", "INR": max(0, fin["month1_ice_outflow_inr"] - fin["ice_emi_inr"] - 700)},
            {"Powertrain": "Petrol / CNG ICE", "Item": "Maintenance", "INR": 700},
        ]
    )
    st.altair_chart(
        alt.Chart(m_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Powertrain:N", title=None),
            y=alt.Y("INR:Q", title="Monthly Outflow (₹)"),
            color=alt.Color("Item:N", title="Component"),
            tooltip=["Powertrain:N", "Item:N", alt.Tooltip("INR:Q", format=",")],
        )
        .properties(height=300),
        alt="Stacked bar chart comparing Month-1 EMI, energy/fuel, and maintenance outflow between EV and ICE",
    )

with ch2.container(border=True, height="stretch"):
    st.subheader("5-year TCO components (₹ Lakhs)", icon=":material/savings:")
    tco_long = advice["tco_breakdown"].melt(
        id_vars="Component", var_name="Powertrain", value_name="Cost_INR"
    )
    tco_long["Lakhs"] = (tco_long["Cost_INR"] / 100_000.0).round(2)
    st.altair_chart(
        alt.Chart(tco_long)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Powertrain:N", title=None),
            y=alt.Y("Lakhs:Q", title="5-Year Cost / Resale Credit (₹ Lakhs)"),
            color=alt.Color("Component:N", title="Cost Component"),
            tooltip=["Powertrain:N", "Component:N", alt.Tooltip("Cost_INR:Q", title="INR", format=",")],
        )
        .properties(height=300),
        alt="Bar chart comparing 5-year TCO cost components and resale credit between EV and ICE",
    )

# Action Playbook + SQLite Scenario Persistence
play_col, save_col = st.columns([1.3, 1.0])

with play_col.container(border=True, height="stretch"):
    st.subheader("Tailored Indian lifestyle playbook", icon=":material/lightbulb:")
    for step in advice["action_steps"]:
        st.markdown(f"- {step}")
    st.caption(
        f"**Active city networks ({ctx['city']}):** CPOs: {ctx['cpo_networks']} | Swap: {ctx['swap_networks']}"
    )

with save_col.container(border=True, height="stretch"):
    st.subheader("Save, share or export scenario", icon=":material/download:")
    scenario_label = st.text_input(
        "Scenario name",
        value=f"{ctx['state']} • {top_pick['Model']}",
        key="la_save_label",
    )
    b_save, b_dl = st.columns(2)
    if b_save.button("Save to SQLite", icon=":material/database:", type="primary", width="stretch"):
        sid = save_lifestyle_scenario(
            scenario_label,
            {
                "state": sel_state,
                "city": profile.city,
                "housing_type": sel_housing,
                "usage_profile": sel_usage,
                "daily_km": daily_km,
                "budget_lakhs": budget_lakhs,
                "has_rooftop_solar": has_solar,
                "use_dedicated_ev_meter": use_ev_meter,
                "use_baas_or_swap": use_baas,
            },
            advice,
        )
        st.query_params["scenario_id"] = sid
        st.toast(f"Saved scenario '{sid}'! URL updated for sharing.", icon=":material/check_circle:")

    report_md = (
        f"# BharatEV Pulse — Personal Lifestyle & EMI Report\n\n"
        f"- **Location:** {ctx['city']}, {ctx['state']} ({ctx['discom']})\n"
        f"- **Housing:** {profile.housing_type}\n"
        f"- **Top Pick:** {top_pick['Model']} ({top_pick['Battery_Chemistry']}, {top_pick['Summer_Monsoon_Range_KM']} km summer/monsoon range)\n"
        f"- **Month-1 Cashflow Delta:** {fmt_inr(fin['month1_cashflow_delta_inr'])}/mo\n"
        f"- **5-Year Net TCO Savings:** {fmt_inr(fin['net_5yr_savings_inr'])}\n\n"
        f"## Action Plan\n" + "\n".join(f"- {s}" for s in advice["action_steps"])
    )
    b_dl.download_button(
        "Download brief (.md)",
        data=report_md,
        file_name=f"ev_lifestyle_plan_{ctx['state'].lower().replace(' ', '_')}.md",
        mime="text/markdown",
        icon=":material/download:",
        width="stretch",
    )

    saved_df = list_lifestyle_scenarios(limit=5)
    if not saved_df.empty:
        st.caption("Recently saved scenarios in SQLite:")
        st.dataframe(
            saved_df[["scenario_id", "label", "month1_cashflow_delta_inr", "net_5yr_savings_inr"]],
            hide_index=True,
            column_config={
                "scenario_id": "ID",
                "label": "Scenario",
                "month1_cashflow_delta_inr": st.column_config.NumberColumn("Mo-1 Δ", format="₹%d"),
                "net_5yr_savings_inr": st.column_config.NumberColumn("5-Yr Net", format="₹%d"),
            },
            alt="Recently saved EV lifestyle scenarios stored in SQLite",
        )

# Ranked Model Shortlist Table
with st.container(border=True):
    st.subheader(f"Top {advice['segment']} EV matches in {ctx['state']}", icon=":material/table_view:")
    rec_df = advice["recommendations"][
        [
            "Model",
            "Brand",
            "Effective_Upfront_Lakhs",
            "BaaS_Monthly_INR",
            "Battery_Chemistry",
            "Battery_Warranty",
            "Summer_Monsoon_Range_KM",
            "Resale_5yr_Pct",
            "State_Brand_Share_Pct",
            "Lifestyle_Fit_Score",
        ]
    ]
    st.dataframe(
        rec_df,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model", pinned=True),
            "Effective_Upfront_Lakhs": st.column_config.NumberColumn("Upfront (₹L)", format="₹%.2fL"),
            "BaaS_Monthly_INR": st.column_config.NumberColumn("BaaS/mo", format="₹%d"),
            "Summer_Monsoon_Range_KM": st.column_config.NumberColumn("Summer/Rain Range", format="%d km"),
            "Resale_5yr_Pct": st.column_config.NumberColumn("5-Yr Resale", format="%.0f%%"),
            "State_Brand_Share_Pct": st.column_config.NumberColumn("State Share", format="%.1f%%"),
            "Lifestyle_Fit_Score": st.column_config.ProgressColumn(
                "Lifestyle Fit", min_value=0, max_value=100, format="%.1f"
            ),
        },
        alt="Ranked Indian EV models showing upfront or BaaS price, battery chemistry, warranty, summer/monsoon real range, resale, and lifestyle fit",
    )
