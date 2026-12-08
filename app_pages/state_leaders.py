"""State & City Adoption page: 36 States/UTs rankings, City/RTO disparity & 2030 forecast."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.analytics.metrics import forecast_ev_adoption
from src.ui_helpers import fmt_indian_units, get_datasets

data = get_datasets()
monthly_df = data["monthly"]
states_df = data["states"]
cities_df = data["cities"]

st.caption(
    "Explore state VAHAN volumes, intra-state city/RTO concentration, head-to-head comparators, and 2026–2030 demand trajectories."
)

with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.2, 1.0, 1.2, 1.0], vertical_alignment="bottom")
    region_opts = ["All Regions"] + sorted(states_df["Region"].unique().tolist())
    sel_region = f1.selectbox("Region", region_opts, key="sl_region")
    sel_metric = f2.segmented_control(
        "Rank by",
        ["2025 Volume", "EV Penetration %", "CAGR (2021–25)"],
        default="2025 Volume",
        key="sl_rank_metric",
    )
    sel_seg = f3.segmented_control(
        "Segment filter",
        ["All Segments", "2W", "3W", "4W"],
        default="All Segments",
        key="sl_segment",
    )
    top_n = f4.slider("States shown", min_value=5, max_value=36, value=15, key="sl_topn")

m_filt = monthly_df.copy()
if sel_seg != "All Segments":
    m_filt = m_filt[m_filt["Vehicle_Category"] == sel_seg]

seg_annual = (
    m_filt.groupby(["State", "Year"], as_index=False)["EV_Sales_Quantity"]
    .sum()
    .pivot(index="State", columns="Year", values="EV_Sales_Quantity")
    .fillna(0)
    .astype(int)
)
seg_annual.columns = [f"EV_{c}" for c in seg_annual.columns]
seg_annual = seg_annual.reset_index()

base_cols = [
    "State",
    "State_Code",
    "Region",
    "EV_Penetration_Pct_2025",
    "Public_Charging_Stations",
    "EVs_Per_Charger",
    "Charging_Gap_Score",
    "Readiness_Tier",
    "DISCOM_Name",
    "Dedicated_EV_Tariff_INR",
    "Policy_Name",
]
view_df = states_df[base_cols].merge(seg_annual, on="State", how="left").fillna(0)
view_df["Selected_2025"] = view_df["EV_2025"].astype(int)
view_df["Selected_2021"] = view_df["EV_2021"].astype(int)
view_df["Selected_CAGR_Pct"] = (
    ((view_df["Selected_2025"] / view_df["Selected_2021"].replace(0, 1)) ** (1.0 / 4.0) - 1.0) * 100.0
).round(1)

if sel_region != "All Regions":
    view_df = view_df[view_df["Region"] == sel_region]

sort_col = {
    "2025 Volume": "Selected_2025",
    "EV Penetration %": "EV_Penetration_Pct_2025",
    "CAGR (2021–25)": "Selected_CAGR_Pct",
}.get(sel_metric or "2025 Volume", "Selected_2025")

ranked_df = view_df.sort_values(sort_col, ascending=False).head(top_n).copy()

left_c, right_c = st.columns([1.25, 1.0])

with left_c.container(border=True, height="stretch"):
    st.subheader(f"Top {len(ranked_df)} states by {sel_metric}", icon=":material/bar_chart:")
    bar = (
        alt.Chart(ranked_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("State:N", sort="-x", title=None),
            x=alt.X(f"{sort_col}:Q", title=sel_metric),
            color=alt.Color("Readiness_Tier:N", title="Charging tier"),
            tooltip=[
                alt.Tooltip("State:N"),
                alt.Tooltip("Selected_2025:Q", title="2025 EVs", format=","),
                alt.Tooltip("EV_Penetration_Pct_2025:Q", title="EV Penetration %"),
                alt.Tooltip("Selected_CAGR_Pct:Q", title="2021-25 CAGR %"),
                alt.Tooltip("Public_Charging_Stations:Q", title="Public Chargers", format=","),
            ],
        )
        .properties(height=410)
    )
    st.altair_chart(
        bar,
        alt="Horizontal bar chart ranking Indian states by selected EV adoption metric and colored by charging tier",
    )

with right_c.container(border=True, height="stretch"):
    st.subheader("2026–2030 adoption & PCS demand forecast", icon=":material/trending_up:")
    fc_state = st.selectbox(
        "Forecast geography",
        ["All India"] + sorted(states_df["State"].tolist()),
        key="sl_forecast_state",
    )
    pcs_today = (
        int(states_df["Public_Charging_Stations"].sum())
        if fc_state == "All India"
        else int(states_df.loc[states_df["State"] == fc_state, "Public_Charging_Stations"].iloc[0])
    )
    fc_df = forecast_ev_adoption(
        monthly_df,
        state=fc_state,
        segment=sel_seg or "All Segments",
        horizon_years=5,
        current_pcs=pcs_today,
    )
    fc_df["Lakhs"] = (fc_df["Registrations"] / 100_000.0).round(2)

    fc_chart = (
        alt.Chart(fc_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("Year:O", title="Year"),
            y=alt.Y("Lakhs:Q", title="Annual registrations (Lakhs)"),
            color=alt.Color("Scenario:N", title="Trajectory"),
            strokeDash=alt.condition(
                alt.datum.Scenario == "Historical (VAHAN)",
                alt.value([0]),
                alt.value([5, 3]),
            ),
            tooltip=[
                alt.Tooltip("Year:O"),
                alt.Tooltip("Scenario:N"),
                alt.Tooltip("Registrations:Q", title="Units", format=","),
                alt.Tooltip("Required_PCS_1_to_40:Q", title="PCS Needed (1:40)", format=","),
            ],
        )
        .properties(height=305)
    )
    st.altair_chart(
        fc_chart,
        alt="Line chart comparing historical VAHAN EV registrations and 2026-2030 forecast scenarios",
    )
    base_2030 = fc_df[
        (fc_df["Year"] == 2030) & (fc_df["Scenario"] == "Base (PM E-DRIVE Trajectory)")
    ]
    if not base_2030.empty:
        r30 = base_2030.iloc[0]
        st.caption(
            f"Base 2030 projection for {fc_state}: **{fmt_indian_units(r30['Registrations'])}** annual units; "
            f"requires **{int(r30['Required_PCS_1_to_40']):,} PCS** (vs {pcs_today:,} today)."
        )

# Lazy Tabs for City/RTO Intra-State Explorer, Comparator & Full Table
tab_city, tab_cmp, tab_table = st.tabs(
    ["City & RTO intra-state explorer", "Head-to-head state comparator", "All 36 States & UTs table"],
    on_change="rerun",
)

if tab_city.open:
    with tab_city:
        with st.container(border=True):
            st.subheader("City & RTO concentration inside Indian states", icon=":material/location_on:")
            c_left, c_right = st.columns([1.15, 1.0])
            city_state = st.selectbox(
                "Filter cities by state",
                ["All States"] + sorted(cities_df["State"].unique().tolist()),
                key="sl_city_state_filter",
            )
            c_sub = cities_df if city_state == "All States" else cities_df[cities_df["State"] == city_state]

            with c_left:
                city_chart = (
                    alt.Chart(c_sub.head(15))
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("City:N", sort="-x", title=None),
                        x=alt.X("Est_City_PCS:Q", title="Estimated public chargers in city"),
                        color=alt.Color("City_Tier:N", title="City tier"),
                        tooltip=[
                            "City:N",
                            "State:N",
                            alt.Tooltip("Est_City_EV_2025:Q", title="Est. 2025 EVs", format=","),
                            alt.Tooltip("Est_City_PCS:Q", title="Est. PCS", format=","),
                            alt.Tooltip("City_EVs_Per_PCS:Q", title="City EVs/PCS"),
                            alt.Tooltip("PCS_Concentration_Index:Q", title="Infra Skew (>1 = Metro-skewed)"),
                            alt.Tooltip("Dedicated_EV_Meter_INR:Q", title="EV Meter ₹/kWh"),
                        ],
                    )
                    .properties(height=360)
                )
                st.altair_chart(
                    city_chart,
                    alt="Bar chart showing public charger concentration across top Indian cities and RTO hubs",
                )
            with c_right:
                st.dataframe(
                    c_sub[
                        [
                            "City",
                            "State",
                            "City_Tier",
                            "Est_City_EV_2025",
                            "Est_City_PCS",
                            "PCS_Concentration_Index",
                            "Dedicated_EV_Meter_INR",
                            "Swap_Networks",
                        ]
                    ],
                    hide_index=True,
                    column_config={
                        "City": st.column_config.TextColumn("City / Hub", pinned=True),
                        "Est_City_EV_2025": st.column_config.NumberColumn("Est. 2025 EVs", format="%d"),
                        "Est_City_PCS": st.column_config.NumberColumn("Est. PCS", format="%d"),
                        "PCS_Concentration_Index": st.column_config.NumberColumn("Metro Skew", format="%.2fx"),
                        "Dedicated_EV_Meter_INR": st.column_config.NumberColumn("EV Meter", format="₹%.2f"),
                    },
                    alt="City and RTO hub table showing intra-state EV share, charger skew, EV meter tariffs, and swap networks",
                )

if tab_cmp.open:
    with tab_cmp:
        with st.container(border=True):
            st.subheader("Head-to-head state comparator", icon=":material/compare_arrows:")
            all_state_names = states_df["State"].tolist()
            cmp1, cmp2 = st.columns(2)
            state_a = cmp1.selectbox("State A", all_state_names, index=0, key="sl_cmp_a")
            state_b = cmp2.selectbox(
                "State B",
                all_state_names,
                index=min(2, len(all_state_names) - 1),
                key="sl_cmp_b",
            )
            pair_hist = (
                monthly_df[monthly_df["State"].isin([state_a, state_b])]
                .groupby(["State", "Year"], as_index=False)["EV_Sales_Quantity"]
                .sum()
            )
            pair_seg = (
                monthly_df[(monthly_df["State"].isin([state_a, state_b])) & (monthly_df["Year"] == 2025)]
                .groupby(["State", "Vehicle_Category"], as_index=False)["EV_Sales_Quantity"]
                .sum()
            )
            g1, g2 = st.columns(2)
            with g1:
                st.altair_chart(
                    alt.Chart(pair_hist)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("Year:O", title="Year"),
                        y=alt.Y("EV_Sales_Quantity:Q", title="Annual registrations"),
                        color="State:N",
                        tooltip=["State:N", "Year:O", alt.Tooltip("EV_Sales_Quantity:Q", format=",")],
                    )
                    .properties(height=250),
                    alt="Multi-year registration comparison between State A and State B",
                )
            with g2:
                st.altair_chart(
                    alt.Chart(pair_seg)
                    .mark_bar()
                    .encode(
                        x=alt.X("State:N", title=None),
                        y=alt.Y("EV_Sales_Quantity:Q", stack="normalize", title="2025 segment share"),
                        color=alt.Color("Vehicle_Category:N", title="Segment"),
                        tooltip=["State:N", "Vehicle_Category:N", alt.Tooltip("EV_Sales_Quantity:Q", format=",")],
                    )
                    .properties(height=250),
                    alt="100% stacked bar chart comparing 2025 EV segment composition between State A and State B",
                )

if tab_table.open:
    with tab_table:
        with st.container(border=True):
            st.subheader("All 36 States & Union Territories dataset", icon=":material/table_view:")
            st.dataframe(
                view_df.sort_values("Selected_2025", ascending=False),
                hide_index=True,
                column_config={
                    "State": st.column_config.TextColumn("State / UT", pinned=True),
                    "Selected_2025": st.column_config.NumberColumn("2025 Units", format="%d"),
                    "Selected_CAGR_Pct": st.column_config.NumberColumn("21–25 CAGR", format="%.1f%%"),
                    "EV_Penetration_Pct_2025": st.column_config.NumberColumn("Penetration", format="%.1f%%"),
                    "Public_Charging_Stations": st.column_config.NumberColumn("Public PCS", format="%d"),
                    "EVs_Per_Charger": st.column_config.NumberColumn("EVs / PCS", format="%.1f"),
                    "Dedicated_EV_Tariff_INR": st.column_config.NumberColumn("EV Meter Rate", format="₹%.2f"),
                    "Charging_Gap_Score": st.column_config.ProgressColumn(
                        "Charging Gap Score", min_value=0, max_value=100, format="%.1f"
                    ),
                },
                alt="Complete 36 Indian States and UTs table of EV registrations, CAGR, penetration, DISCOM EV meter tariffs, and charging gap metrics",
            )
