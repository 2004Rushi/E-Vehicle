"""BharatEV Pulse — India EV Adoption Analytics & Lifestyle Solution Platform."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import get_national_kpis, get_pipeline_meta

st.set_page_config(
    page_title="BharatEV Pulse — India EV Analytics & Lifestyle",
    page_icon=":material/electric_car:",
    layout="wide",
)

st.session_state.setdefault("selected_state", "Maharashtra")
st.session_state.setdefault("selected_year", 2025)
st.session_state.setdefault("selected_segment", "All Segments")

pages = {
    "Market Intelligence": [
        st.Page(
            "app_pages/overview.py",
            title="National EV pulse",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page(
            "app_pages/state_leaders.py",
            title="State & city adoption",
            icon=":material/map:",
        ),
        st.Page(
            "app_pages/brand_wars.py",
            title="Brand wars & market share",
            icon=":material/leaderboard:",
        ),
        st.Page(
            "app_pages/charging_gaps.py",
            title="Charging coverage & finder",
            icon=":material/ev_station:",
        ),
    ],
    "Indian Lifestyle Solutions": [
        st.Page(
            "app_pages/lifestyle_advisor.py",
            title="EV lifestyle, EMI & TCO",
            icon=":material/electric_car:",
        ),
        st.Page(
            "app_pages/rwa_and_data.py",
            title="RWA charging & live data",
            icon=":material/apartment:",
        ),
    ],
}

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown("**BharatEV Pulse**")
    st.caption(
        "India EV adoption intelligence, intra-state charging diagnostics & lifestyle decision platform."
    )
    meta = get_pipeline_meta()
    kpis = get_national_kpis()
    st.badge(
        f"{meta['states_covered']} States • {meta['cities_covered']} Cities • {kpis['total_pcs']:,} PCS",
        icon=":material/check_circle:",
        color="green",
    )
    st.caption(
        "Sources: MoRTH VAHAN 4.0, MoP / BEE (PIB), Kaggle India EV Schema, DISCOM EV Tariffs & Battery Swap Networks."
    )

st.title(page.title, icon=page.icon)
page.run()
