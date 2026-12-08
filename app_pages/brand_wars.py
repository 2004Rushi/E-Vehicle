"""Brand Wars & Market Share page: 2W, 3W, 4W & e-CV OEM rankings and shifts."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.analytics.metrics import compute_brand_leaderboard
from src.ui_helpers import fmt_indian_units, get_datasets

data = get_datasets()
brands_df = data["brands"]
states_df = data["states"]

st.caption(
    "Track OEM battles on VAHAN: TVS & Bajaj overtaking Ola in 2W, MG & Mahindra surging against Tata in 4W, and L5 vs L3 3W consolidation."
)

with st.container(border=True):
    c1, c2, c3 = st.columns([1.3, 1.0, 1.2], vertical_alignment="bottom")
    segment = c1.segmented_control(
        "Vehicle segment",
        ["2W", "4W", "3W", "e-CV & Bus"],
        default="2W",
        key="bw_segment",
    )
    year = c2.segmented_control(
        "Registration year",
        [2022, 2023, 2024, 2025],
        default=2025,
        key="bw_year",
    )
    state_choice = c3.selectbox(
        "State scope",
        ["All India"] + sorted(states_df["State"].tolist()),
        key="bw_state",
    )

seg_val = segment or "2W"
yr_val = int(year or 2025)
res = compute_brand_leaderboard(brands_df, segment=seg_val, year=yr_val, state=state_choice)
board = res["leaderboard"]

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    label=f"{seg_val} leader ({yr_val})",
    value=res["leader"],
    delta=f"{res['leader_share_pct']}% market share",
    border=True,
    height="stretch",
)
m2.metric(
    label=f"{seg_val} volume ({state_choice})",
    value=fmt_indian_units(res["total_units"]),
    delta=f"Year {yr_val}",
    delta_color="off",
    border=True,
    height="stretch",
)
m3.metric(
    label="Market concentration (HHI)",
    value=f"{int(res['hhi']):,}",
    delta=res["concentration_label"],
    delta_color="off",
    border=True,
    height="stretch",
)
fastest_row = (
    board[board["Prev_Units"] >= 1000].sort_values("YoY_Growth_Pct", ascending=False).head(1)
    if not board.empty
    else pd.DataFrame()
)
if not fastest_row.empty:
    fr = fastest_row.iloc[0]
    m4.metric(
        label="Fastest growing major OEM",
        value=str(fr["Brand"]),
        delta=f"{fr['YoY_Growth_Pct']:+.1f}% YoY",
        border=True,
        height="stretch",
    )
else:
    m4.metric(
        label="Brands tracked",
        value=str(len(board)),
        delta="Active OEMs",
        delta_color="off",
        border=True,
        height="stretch",
    )

col_left, col_right = st.columns([1.25, 1.0])

with col_left.container(border=True, height="stretch"):
    st.subheader(f"{seg_val} OEM trajectory (2021–2025)", icon=":material/trending_up:")
    trend_df = brands_df[brands_df["Segment"] == seg_val].copy()
    if state_choice != "All India":
        trend_df = trend_df[trend_df["State"] == state_choice]
    trend_yr = trend_df.groupby(["Year", "Brand"], as_index=False)["Units"].sum()
    yr_totals = trend_yr.groupby("Year")["Units"].transform("sum")
    trend_yr["Share_Pct"] = (trend_yr["Units"] / yr_totals.clip(lower=1) * 100.0).round(1)

    view_mode = st.segmented_control(
        "Y-axis metric",
        ["Market Share (%)", "Annual Units"],
        default="Market Share (%)",
        key="bw_trend_mode",
    )
    y_field = "Share_Pct:Q" if view_mode == "Market Share (%)" else "Units:Q"
    y_title = "Market share (%)" if view_mode == "Market Share (%)" else "Registered units"

    line = (
        alt.Chart(trend_yr)
        .mark_line(point=True)
        .encode(
            x=alt.X("Year:O", title="Calendar year"),
            y=alt.Y(y_field, title=y_title),
            color=alt.Color("Brand:N", title="OEM / Brand"),
            tooltip=[
                alt.Tooltip("Year:O"),
                alt.Tooltip("Brand:N"),
                alt.Tooltip("Units:Q", format=","),
                alt.Tooltip("Share_Pct:Q", title="Share %"),
            ],
        )
        .properties(height=340)
    )
    st.altair_chart(
        line,
        alt="Multi-year line chart showing OEM market share and unit shifts from 2021 to 2025",
    )

with col_right.container(border=True, height="stretch"):
    st.subheader(f"{yr_val} vs {yr_val - 1} share shift (pts)", icon=":material/compare_arrows:")
    if not board.empty:
        shift_chart = (
            alt.Chart(board)
            .mark_bar(cornerRadius=3)
            .encode(
                y=alt.Y("Brand:N", sort="-x", title=None),
                x=alt.X("Share_Shift_Pts:Q", title="Market share change (percentage points)"),
                color=alt.condition(
                    alt.datum.Share_Shift_Pts >= 0,
                    alt.value("#059669"),
                    alt.value("#DC2626"),
                ),
                tooltip=[
                    alt.Tooltip("Brand:N"),
                    alt.Tooltip("Market_Share_Pct:Q", title=f"{yr_val} Share %"),
                    alt.Tooltip("Prev_Share_Pct:Q", title=f"{yr_val - 1} Share %"),
                    alt.Tooltip("Share_Shift_Pts:Q", title="Shift (pts)"),
                    alt.Tooltip("YoY_Growth_Pct:Q", title="YoY Growth %"),
                ],
            )
            .properties(height=385)
        )
        st.altair_chart(
            shift_chart,
            alt="Diverging bar chart of brand market share gains and losses in percentage points",
        )

with st.container(border=True):
    st.subheader(f"Detailed {seg_val} OEM leaderboard — {state_choice} ({yr_val})", icon=":material/table_view:")
    st.dataframe(
        board,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("#", format="%d"),
            "Brand": st.column_config.TextColumn("OEM / Brand", pinned=True),
            "Units": st.column_config.NumberColumn(f"{yr_val} Units", format="%d"),
            "Prev_Units": st.column_config.NumberColumn(f"{yr_val - 1} Units", format="%d"),
            "Market_Share_Pct": st.column_config.ProgressColumn(
                "Market Share %", min_value=0, max_value=100, format="%.1f%%"
            ),
            "Share_Shift_Pts": st.column_config.NumberColumn("Share Shift (pts)", format="%+.2f"),
            "YoY_Growth_Pct": st.column_config.NumberColumn("YoY Growth", format="%+.1f%%"),
        },
        alt="Detailed OEM registration leaderboard with market share and year-over-year growth",
    )
