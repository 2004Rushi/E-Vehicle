"""Overview page: National EV Pulse, key insights, offline+3D India maps, and segment trajectory."""

from __future__ import annotations

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.analytics.metrics import compute_charging_gap_insights, compute_city_disparity_insights
from src.etl.india_geo import get_india_outline_geojson
from src.ui_helpers import fmt_indian_units, get_datasets, get_national_kpis

data = get_datasets()
monthly_df = data["monthly"]
states_df = data["states"]
cities_df = data["cities"]
hubs_df = data["charging_hubs"]

kpis = get_national_kpis()
gap_insights = compute_charging_gap_insights(states_df)
city_insights = compute_city_disparity_insights(cities_df, hubs_df)

st.caption(
    "Tracking India's transition past 2.27M annual EV registrations (2025), 29,277 public charging stations, and 30 city RTO hubs."
)

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    label=f"{kpis['latest_year']} EV registrations",
    value=fmt_indian_units(kpis["latest_year_ev_total"]),
    delta=f"+{kpis['yoy_growth_pct']}% YoY",
    chart_data=kpis["annual_sparkline"],
    chart_type="area",
    border=True,
    height="stretch",
)
c2.metric(
    label="Cumulative EVs (2020–2025)",
    value=fmt_indian_units(kpis["cumulative_ev_total"]),
    delta=f"{kpis['national_evs_per_pcs']} EVs per public charger",
    delta_color="inverse",
    border=True,
    height="stretch",
)
c3.metric(
    label="Public charging stations (MoP/BEE)",
    value=f"{kpis['total_pcs']:,}",
    delta=f"{kpis['top_infra_state']} leads ({kpis['top_infra_pcs']:,})",
    border=True,
    height="stretch",
)
c4.metric(
    label="Metro PCS concentration skew",
    value=f"{city_insights['avg_metro_pcs_skew']}x",
    delta=f"Peak gap: {kpis['highest_gap_major_state']} ({kpis['highest_gap_score']:.0f}/100)",
    delta_color="inverse",
    border=True,
    height="stretch",
)

# Key Executive Insights
st.subheader("Core insights at a glance", icon=":material/insights:")
ins1, ins2, ins3 = st.columns(3)

with ins1.container(border=True, height="stretch"):
    st.markdown("**1. Which states lead?**")
    st.badge("Volume vs Infra split", color="blue", icon=":material/map:")
    st.markdown(
        f"**{kpis['top_volume_state']}** leads annual EV volume ({fmt_indian_units(kpis['top_volume_state_units'])}, driven by e-3Ws), "
        f"followed by **Maharashtra** and **Karnataka**. Top 5 states hold **{gap_insights['top5_ev_share_pct']}%** of annual EV sales, "
        f"while **Karnataka ({kpis['top_infra_pcs']:,} PCS)** and **Delhi (~13.8% penetration)** lead charging readiness."
    )

with ins2.container(border=True, height="stretch"):
    st.markdown("**2. Which brands are winning?**")
    st.badge("2025 OEM realignment", color="green", icon=":material/leaderboard:")
    l2w = kpis["leaders_by_segment"]["2W"]
    l3w = kpis["leaders_by_segment"]["3W"]
    l4w = kpis["leaders_by_segment"]["4W"]
    st.markdown(
        f"- **2W:** **{l2w['brand']}** ({l2w['share_pct']}%) & Bajaj Chetak overtook Ola Electric in 2025.\n"
        f"- **3W:** **{l3w['brand']}** ({l3w['share_pct']}%) leads L5 passenger/cargo.\n"
        f"- **4W:** **{l4w['brand']}** ({l4w['share_pct']}%) leads, while MG Motor (+136%) & Mahindra (+369%) surged."
    )

with ins3.container(border=True, height="stretch"):
    st.markdown("**3. Where do charging gaps exist?**")
    st.badge("Charging deserts + urban skew", color="orange", icon=":material/warning:")
    st.markdown(
        f"**Bihar** (778 EVs/PCS), **Assam** (662 EVs/PCS), and **Uttar Pradesh** (558 EVs/PCS) face acute state deficits, "
        f"while metros skew chargers **{city_insights['avg_metro_pcs_skew']}x** faster than Tier-2/3 districts. "
        f"Solving this requires **dedicated EV meters, RWA smart sockets, PM Surya Ghar solar, and BaaS battery swapping**."
    )

# Interactive Map (with Offline India Geo Outline + 3D PyDeck switch) + Segment Trajectory
map_col, chart_col = st.columns([1.15, 1.0])

with map_col.container(border=True, height="stretch"):
    h_left, h_mid, h_right = st.columns([1.1, 1.1, 0.9], vertical_alignment="center")
    h_left.subheader("India EV footprint", icon=":material/public:")
    map_metric = h_mid.segmented_control(
        "Map layer",
        ["2025 EVs", "Public PCS", "Gap Score"],
        default="2025 EVs",
        label_visibility="collapsed",
        key="overview_map_layer",
    )
    map_engine = h_right.segmented_control(
        "Map engine",
        ["Geo Map", "3D PyDeck"],
        default="Geo Map",
        label_visibility="collapsed",
        key="overview_map_engine",
    )

    map_df = states_df[
        [
            "State",
            "State_Code",
            "Lat",
            "Lon",
            "Latest_Year_EV",
            "Public_Charging_Stations",
            "EVs_Per_Charger",
            "Charging_Gap_Score",
            "Readiness_Tier",
        ]
    ].copy()

    metric_col = {
        "2025 EVs": "Latest_Year_EV",
        "Public PCS": "Public_Charging_Stations",
        "Gap Score": "Charging_Gap_Score",
    }.get(map_metric or "2025 EVs", "Latest_Year_EV")

    if map_engine == "3D PyDeck":
        if map_metric == "Public PCS":
            map_df["elev"] = map_df["Public_Charging_Stations"] * 75
            map_df["r"], map_df["g"], map_df["b"] = 16, 185, 129
        elif map_metric == "Gap Score":
            map_df["elev"] = map_df["Charging_Gap_Score"] * 4500
            map_df["r"] = (map_df["Charging_Gap_Score"] * 2.4).clip(30, 235).astype(int)
            map_df["g"] = ((100 - map_df["Charging_Gap_Score"]) * 1.9).clip(40, 190).astype(int)
            map_df["b"] = 68
        else:
            map_df["elev"] = map_df["Latest_Year_EV"] * 1.35
            map_df["r"] = (map_df["Charging_Gap_Score"] * 2.2).clip(15, 230).astype(int)
            map_df["g"] = ((100 - map_df["Charging_Gap_Score"]) * 2.0).clip(60, 200).astype(int)
            map_df["b"] = 140

        layer = pdk.Layer(
            "ColumnLayer",
            data=map_df,
            get_position="[Lon, Lat]",
            get_elevation="elev",
            elevation_scale=1,
            radius=42000,
            get_fill_color="[r, g, b, 210]",
            pickable=True,
            auto_highlight=True,
        )
        view_state = pdk.ViewState(latitude=22.4, longitude=79.5, zoom=3.8, pitch=40)
        tooltip = {
            "html": "<b>{State}</b><br/>2025 EVs: {Latest_Year_EV}<br/>Public Chargers: {Public_Charging_Stations}<br/>EVs/Charger: {EVs_Per_Charger}<br/>Gap Score: {Charging_Gap_Score}/100",
            "style": {"backgroundColor": "#0f172a", "color": "#f8fafc", "fontSize": "12px"},
        }
        st.pydeck_chart(
            pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip, map_style=None),
            height=385,
            alt="3D PyDeck column map of Indian states comparing EV registrations, public chargers, and gap score",
        )
    else:
        india_geo = alt.Data(
            values=get_india_outline_geojson(),
            format=alt.DataFormat(property="features"),
        )
        outline = (
            alt.Chart(india_geo)
            .mark_geoshape(fill="#F1F5F9", stroke="#64748B", strokeWidth=1.2)
            .project(type="mercator")
        )
        points = (
            alt.Chart(map_df)
            .mark_circle(opacity=0.86, stroke="#0F172A", strokeWidth=0.7)
            .encode(
                longitude="Lon:Q",
                latitude="Lat:Q",
                size=alt.Size(
                    f"{metric_col}:Q",
                    title=map_metric,
                    scale=alt.Scale(range=[50, 950]),
                ),
                color=alt.Color("Readiness_Tier:N", title="Readiness tier"),
                tooltip=[
                    alt.Tooltip("State:N"),
                    alt.Tooltip("Latest_Year_EV:Q", title="2025 EVs", format=","),
                    alt.Tooltip("Public_Charging_Stations:Q", title="Public PCS", format=","),
                    alt.Tooltip("EVs_Per_Charger:Q", title="EVs / PCS"),
                    alt.Tooltip("Charging_Gap_Score:Q", title="Gap Score /100"),
                ],
            )
            .project(type="mercator")
        )
        labels = (
            alt.Chart(map_df[map_df["Latest_Year_EV"] >= 45_000])
            .mark_text(dy=-11, fontSize=10, fontWeight="bold")
            .encode(
                longitude="Lon:Q",
                latitude="Lat:Q",
                text="State_Code:N",
            )
            .project(type="mercator")
        )
        st.altair_chart(
            (outline + points + labels).properties(height=385),
            alt="Offline-safe geographic India map plotting state EV adoption, public chargers, and charging readiness tiers",
        )

with chart_col.container(border=True, height="stretch"):
    st.subheader("National EV growth by segment (2020–2025)", icon=":material/trending_up:")
    seg_annual = (
        monthly_df.groupby(["Year", "Vehicle_Category"], as_index=False)["EV_Sales_Quantity"]
        .sum()
    )
    seg_annual["Lakhs"] = (seg_annual["EV_Sales_Quantity"] / 100_000.0).round(2)

    bar_chart = (
        alt.Chart(seg_annual)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Year:O", title="Calendar year"),
            y=alt.Y("Lakhs:Q", title="Registrations (Lakhs)"),
            color=alt.Color("Vehicle_Category:N", title="Segment"),
            tooltip=[
                alt.Tooltip("Year:O", title="Year"),
                alt.Tooltip("Vehicle_Category:N", title="Segment"),
                alt.Tooltip("EV_Sales_Quantity:Q", title="Units", format=","),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(
        bar_chart,
        alt="Stacked bar chart of annual Indian EV registrations from 2020 to 2025 by 2W, 3W, 4W, and e-CV & Bus",
    )

# Bottom Row: Seasonality + Lifestyle Quick Actions
low_left, low_right = st.columns([1.3, 1.0])

with low_left.container(border=True, height="stretch"):
    st.subheader("Monthly festive & fiscal seasonality (2023–2025)", icon=":material/analytics:")
    recent_m = (
        monthly_df[monthly_df["Year"] >= 2023]
        .groupby(["Date", "Year"], as_index=False)["EV_Sales_Quantity"]
        .sum()
    )
    recent_m["Date"] = pd.to_datetime(recent_m["Date"])
    line_chart = (
        alt.Chart(recent_m)
        .mark_line(point=True)
        .encode(
            x=alt.X("Date:T", title="Month"),
            y=alt.Y("EV_Sales_Quantity:Q", title="Monthly EV registrations"),
            tooltip=[
                alt.Tooltip("Date:T", title="Month", format="%b %Y"),
                alt.Tooltip("EV_Sales_Quantity:Q", title="Registrations", format=","),
            ],
        )
        .properties(height=245)
    )
    st.altair_chart(
        line_chart,
        alt="Monthly EV registration trend from 2023 to 2025 showing festive and fiscal-close peaks",
    )

with low_right.container(border=True, height="stretch"):
    st.subheader("Indian lifestyle & cashflow solutions", icon=":material/solar_power:")
    st.markdown(
        "Connect state data to real-world Indian living: evaluate **Month-1 EMI vs petrol cashflow**, "
        "**DISCOM slab jumps vs dedicated EV meters**, **summer/monsoon range**, **BaaS battery swapping**, "
        "and **RWA apartment charging blueprints**."
    )
    st.space("small")
    b1, b2 = st.columns(2)
    if b1.button(
        "Open EV lifestyle & EMI advisor",
        icon=":material/electric_car:",
        type="primary",
        width="stretch",
    ):
        st.switch_page("app_pages/lifestyle_advisor.py")
    if b2.button(
        "Find city/PIN chargers",
        icon=":material/ev_station:",
        width="stretch",
    ):
        st.switch_page("app_pages/charging_gaps.py")
