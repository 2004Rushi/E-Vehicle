"""Charging Coverage & Finder page: MoP/BEE 29,277 PCS, PIN/City Hub Finder & Corridors."""

from __future__ import annotations

import altair as alt
import numpy as np
import streamlit as st

from src.analytics.metrics import search_charging_hubs
from src.ui_helpers import get_datasets

data = get_datasets()
states_df = data["states"]
hubs_df = data["charging_hubs"]
corridors_df = data["corridors"]

st.caption(
    "Diagnose state charging deserts, look up public charging connectors & tariffs by city/PIN code, and size CPO expansion targets."
)

# Policy Deficit Simulator
with st.container(border=True):
    sim_l, sim_m, sim_r = st.columns([1.2, 1.0, 1.0], vertical_alignment="center")
    target_ratio = sim_l.slider(
        "Target benchmark: Active EVs per Public Charger",
        min_value=20,
        max_value=100,
        value=40,
        step=5,
        key="cg_target_ratio",
    )
    avg_capex_lakhs = sim_m.slider(
        "Avg blended PCS setup cost (₹ Lakhs)",
        min_value=5,
        max_value=35,
        value=14,
        step=1,
        key="cg_capex_lakhs",
    )
    active_stock = (states_df["Cumulative_EV_2020_2025"] * 0.88).round()
    sim_target_pcs = np.ceil(active_stock / target_ratio).astype(int)
    sim_deficit = np.maximum(0, sim_target_pcs - states_df["Public_Charging_Stations"]).astype(int)
    total_new_pcs = int(sim_deficit.sum())
    total_capex_cr = (total_new_pcs * avg_capex_lakhs) / 100.0
    sim_r.metric(
        label=f"National PCS needed (@ 1:{target_ratio})",
        value=f"{total_new_pcs:,} stations",
        delta=f"Est. ₹{total_capex_cr:,.0f} Cr capex",
        delta_color="off",
    )

sim_df = states_df.copy()
sim_df["Simulated_Deficit_PCS"] = sim_deficit
sim_df["Simulated_Capex_Cr"] = ((sim_deficit * avg_capex_lakhs) / 100.0).round(1)

q_col, desert_col = st.columns([1.2, 1.0])

with q_col.container(border=True, height="stretch"):
    st.subheader("Charging readiness quadrant (2025 EVs vs PCS)", icon=":material/analytics:")
    quad = (
        alt.Chart(sim_df)
        .mark_circle(opacity=0.85, stroke="#0F172A", strokeWidth=0.6)
        .encode(
            x=alt.X("Latest_Year_EV:Q", title="2025 annual EV registrations"),
            y=alt.Y("Public_Charging_Stations:Q", title="Public charging stations (MoP/BEE)"),
            size=alt.Size("EVs_Per_Charger:Q", title="EVs / Charger", scale=alt.Scale(range=[60, 900])),
            color=alt.Color("Readiness_Tier:N", title="Readiness tier"),
            tooltip=[
                alt.Tooltip("State:N"),
                alt.Tooltip("Latest_Year_EV:Q", title="2025 EVs", format=","),
                alt.Tooltip("Public_Charging_Stations:Q", title="Public PCS", format=","),
                alt.Tooltip("EVs_Per_Charger:Q", title="EVs / Charger"),
                alt.Tooltip("Charging_Gap_Score:Q", title="Gap Score /100"),
                alt.Tooltip("Readiness_Tier:N", title="Tier"),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(
        quad,
        alt="Bubble scatter plot classifying Indian states by 2025 EV volume versus public charging stations",
    )

with desert_col.container(border=True, height="stretch"):
    st.subheader("Top charging gap priority states", icon=":material/warning:")
    priority_deserts = (
        sim_df[sim_df["Latest_Year_EV"] >= 20_000]
        .sort_values("Charging_Gap_Score", ascending=False)
        .head(10)
    )
    gap_bar = (
        alt.Chart(priority_deserts)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("State:N", sort="-x", title=None),
            x=alt.X("Charging_Gap_Score:Q", title="Composite charging gap score (0–100)"),
            color=alt.Color("Charging_Gap_Score:Q", scale=alt.Scale(scheme="orangered"), legend=None),
            tooltip=[
                alt.Tooltip("State:N"),
                alt.Tooltip("Charging_Gap_Score:Q", title="Gap Score"),
                alt.Tooltip("EVs_Per_Charger:Q", title="EVs / Charger"),
                alt.Tooltip("Simulated_Deficit_PCS:Q", title="PCS Deficit", format=","),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(
        gap_bar,
        alt="Horizontal bar chart ranking major EV-adopting states with the worst charging infrastructure gaps",
    )

tab_finder, tab_corridors, tab_deficit = st.tabs(
    ["City & PIN charger finder", "Highway corridor readiness", "State CPO expansion targets"],
    on_change="rerun",
)

if tab_finder.open:
    with tab_finder:
        with st.container(border=True):
            st.subheader("Public charging hub, connector & tariff finder", icon=":material/search:")
            fc1, fc2, fc3, fc4 = st.columns([1.0, 1.0, 1.2, 0.9], vertical_alignment="bottom")
            st_opts = ["All India"] + sorted(hubs_df["State"].unique().tolist())
            sel_hub_state = fc1.selectbox("State", st_opts, key="cg_hub_state")
            city_pool = (
                hubs_df if sel_hub_state == "All India" else hubs_df[hubs_df["State"] == sel_hub_state]
            )
            sel_hub_city = fc2.selectbox(
                "City", ["All Cities"] + sorted(city_pool["City"].unique().tolist()), key="cg_hub_city"
            )
            pin_q = fc3.text_input(
                "Search PIN code, hub or CPO",
                type="search",
                placeholder="e.g. 560, 400051, Statiq, Tata Power",
                key="cg_pin_search",
            )
            min_kw = fc4.segmented_control(
                "Min power",
                [0, 30, 60],
                default=0,
                format_func=lambda v: "All" if v == 0 else f"{v}+ kW",
                key="cg_min_kw",
            )
            matched_hubs = search_charging_hubs(
                hubs_df,
                state=sel_hub_state,
                city=sel_hub_city,
                pin_query=pin_q,
                min_kw=float(min_kw or 0),
            )
            st.caption(f"Showing **{len(matched_hubs)}** matching charging hub clusters across major Indian cities.")
            st.dataframe(
                matched_hubs,
                hide_index=True,
                column_config={
                    "Hub_Name": st.column_config.TextColumn("Charging Hub", pinned=True),
                    "Max_Power_kW": st.column_config.NumberColumn("Peak Power", format="%.1f kW"),
                    "Charger_Guns": st.column_config.NumberColumn("Guns / Bays", format="%d"),
                    "Tariff_INR_kWh": st.column_config.NumberColumn("Tariff", format="₹%.2f/kWh"),
                },
                alt="Searchable table of Indian public charging hubs with PIN code, operator, connector standards, kW power, and tariff",
            )

if tab_corridors.open:
    with tab_corridors:
        with st.container(border=True):
            st.subheader("Major Indian intercity EV highway corridors", icon=":material/route:")
            c_df = corridors_df.copy()
            c_df["Shortfall_vs_25km"] = np.maximum(
                0, c_df["Recommended_Stations_25km"] - c_df["Active_Fast_Chargers"]
            )
            st.dataframe(
                c_df,
                hide_index=True,
                column_config={
                    "Corridor": st.column_config.TextColumn("Highway Corridor", pinned=True),
                    "Distance_KM": st.column_config.NumberColumn("Distance (km)", format="%d"),
                    "Active_Fast_Chargers": st.column_config.NumberColumn("Active DC Chargers", format="%d"),
                    "Recommended_Stations_25km": st.column_config.NumberColumn("25km Norm Target", format="%d"),
                    "Shortfall_vs_25km": st.column_config.NumberColumn("Shortfall", format="%d"),
                },
                alt="Table of Indian intercity highway corridors showing fast-charger coverage and shortfalls",
            )

if tab_deficit.open:
    with tab_deficit:
        with st.container(border=True):
            st.subheader(
                f"State-wise expansion targets to reach 1:{target_ratio} EV-to-charger ratio",
                icon=":material/ev_station:",
            )
            cols = [
                "State",
                "Region",
                "Public_Charging_Stations",
                "Fast_DC_Share_Pct",
                "EVs_Per_Charger",
                "Charging_Gap_Score",
                "Simulated_Deficit_PCS",
                "Simulated_Capex_Cr",
                "Readiness_Tier",
            ]
            st.dataframe(
                sim_df[cols].sort_values("Simulated_Deficit_PCS", ascending=False),
                hide_index=True,
                column_config={
                    "State": st.column_config.TextColumn("State / UT", pinned=True),
                    "Public_Charging_Stations": st.column_config.NumberColumn("Current PCS", format="%d"),
                    "Fast_DC_Share_Pct": st.column_config.NumberColumn("DC Fast %", format="%.1f%%"),
                    "EVs_Per_Charger": st.column_config.NumberColumn("EVs / PCS", format="%.1f"),
                    "Charging_Gap_Score": st.column_config.ProgressColumn(
                        "Gap Score", min_value=0, max_value=100, format="%.1f"
                    ),
                    "Simulated_Deficit_PCS": st.column_config.NumberColumn("New PCS Needed", format="%d"),
                    "Simulated_Capex_Cr": st.column_config.NumberColumn("Est. Capex (₹ Cr)", format="%.1f"),
                },
                alt="State-by-state target public charging station build-out and estimated capex table",
            )
