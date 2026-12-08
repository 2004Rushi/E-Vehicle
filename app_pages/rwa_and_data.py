"""RWA Society Charging Blueprint & Automated Kaggle / OGD / VAHAN Data Pipeline page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.etl.connectors import download_kaggle_dataset, fetch_ogd_india_resource
from src.etl.pipeline import (
    RAW_DIR,
    list_rwa_proposals,
    run_etl_pipeline,
    save_rwa_proposal,
)
from src.etl.schema import normalize_kaggle_ev_dataframe, normalize_vahan_state_dataframe
from src.lifestyle.advisor import compute_rwa_charging_plan
from src.ui_helpers import fmt_inr, get_datasets, get_pipeline_meta

data = get_datasets()
states_df = data["states"]
meta = get_pipeline_meta()

st.caption(
    "Generate RWA apartment EV charging proposals with dedicated DISCOM EV meters, and sync fresh Kaggle, VAHAN, or OGD India datasets."
)

tab_rwa, tab_etl = st.tabs(
    ["Apartment / RWA charging blueprint", "Kaggle, VAHAN & OGD live sync"],
    on_change="rerun",
)

if tab_rwa.open:
    with tab_rwa:
        with st.container(border=True):
            st.subheader("Size an apartment society / office EV charging setup", icon=":material/apartment:")
            c1, c2, c3 = st.columns(3)
            sorted_states = sorted(states_df["State"].tolist())
            rwa_state = c1.selectbox(
                "State / DISCOM tariff context",
                sorted_states,
                index=sorted_states.index("Maharashtra"),
                key="rwa_state",
            )
            apartments = c2.number_input(
                "Total apartments / parking bays",
                min_value=10,
                max_value=3000,
                value=180,
                step=10,
                key="rwa_apts",
            )
            ev_pct = c3.slider(
                "Expected EV ownership (% of flats)",
                min_value=5,
                max_value=60,
                value=15,
                step=5,
                key="rwa_ev_pct",
            )

            c4, c5, c6 = st.columns([1.2, 1.0, 0.9], vertical_alignment="bottom")
            charger_choice = c4.selectbox(
                "Charger architecture",
                [
                    "15A Smart Metered Socket (3.3 kW)",
                    "Bharat AC-001 (10 kW, 3x3.3 kW guns)",
                    "Type-2 Smart Wallbox (7.4 kW)",
                    "Shared DC Fast Hub (30 kW CCS2)",
                ],
                key="rwa_charger",
            )
            spare_kw = c5.slider(
                "Spare society transformer headroom (kW)",
                min_value=5,
                max_value=250,
                value=35,
                step=5,
                key="rwa_kw",
            )
            use_ded_meter = c6.toggle(
                "Use dedicated LT EV meter",
                value=True,
                key="rwa_ded_meter",
                help="Applies state DISCOM LT EV meter tariff instead of higher residential slab.",
            )

        st_row = states_df.loc[states_df["State"] == rwa_state].iloc[0]
        tariff = (
            float(st_row["Dedicated_EV_Tariff_INR"])
            if use_ded_meter
            else float(st_row["Avg_Residential_Tariff_INR"])
        )
        plan = compute_rwa_charging_plan(
            total_apartments=int(apartments),
            expected_ev_pct=float(ev_pct),
            charger_type=charger_choice,
            spare_transformer_kw=float(spare_kw),
            state_tariff_inr=tariff,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            label="Shared points recommended",
            value=f"{plan['recommended_charging_points']} points",
            delta=f"Serves ~{plan['expected_evs']} resident EVs",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m2.metric(
            label="Coincident peak demand",
            value=f"{plan['peak_demand_kw']} kW",
            delta="Transformer OK" if plan["headroom_sufficient"] else f"Need +{plan['additional_load_kw']} kW sanction",
            delta_color="normal" if plan["headroom_sufficient"] else "inverse",
            border=True,
            height="stretch",
        )
        m3.metric(
            label="Total RWA setup capex",
            value=fmt_inr(plan["total_capex_inr"]),
            delta=f"{fmt_inr(plan['capex_per_apartment_inr'])} per apartment",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m4.metric(
            label="Recommended billing rate",
            value=f"₹{plan['recommended_resident_tariff_inr']:.2f}/kWh",
            delta=f"Self-pays in ~{plan['payback_months']:.0f} mo ({st_row['DISCOM_Name']})",
            border=True,
            height="stretch",
        )

        with st.container(border=True):
            st.subheader("MoP Right-to-Charge compliance & proposal export", icon=":material/checklist:")
            for item in plan["checklist"]:
                st.markdown(f"- {item}")

            soc_name = st.text_input(
                "Housing society / apartment name",
                value=f"Greenview Residency ({rwa_state})",
                key="rwa_society_name",
            )
            rwa_doc = (
                f"# RWA EV Charging Proposal — {soc_name}\n\n"
                f"- **State & DISCOM:** {rwa_state} ({st_row['DISCOM_Name']})\n"
                f"- **Society Size:** {apartments} flats ({plan['expected_evs']} projected EVs)\n"
                f"- **Hardware:** {plan['hardware_units_needed']}x {charger_choice} ({plan['recommended_charging_points']} bays)\n"
                f"- **Coincident Load:** {plan['peak_demand_kw']} kW (Spare headroom: {spare_kw} kW)\n"
                f"- **Estimated Capex:** {fmt_inr(plan['total_capex_inr'])} ({fmt_inr(plan['capex_per_apartment_inr'])}/flat)\n"
                f"- **Resident Tariff:** ₹{plan['recommended_resident_tariff_inr']:.2f}/kWh via UPI/OCPP sub-meter\n\n"
                f"## Compliance & Rollout Checklist\n" + "\n".join(f"- {c}" for c in plan["checklist"])
            )
            c_save, c_dl = st.columns(2)
            if c_save.button("Save RWA proposal to SQLite", icon=":material/database:", type="primary", width="stretch"):
                pid = save_rwa_proposal(soc_name, rwa_state, int(apartments), plan)
                st.toast(f"Saved RWA proposal {pid}!", icon=":material/check_circle:")
            c_dl.download_button(
                "Download RWA committee proposal (.md)",
                data=rwa_doc,
                file_name=f"rwa_ev_proposal_{rwa_state.lower().replace(' ', '_')}.md",
                mime="text/markdown",
                icon=":material/download:",
                width="stretch",
            )

            saved_rwa = list_rwa_proposals(limit=5)
            if not saved_rwa.empty:
                st.dataframe(
                    saved_rwa,
                    hide_index=True,
                    column_config={
                        "total_capex_inr": st.column_config.NumberColumn("Total Capex", format="₹%d"),
                        "resident_tariff_inr": st.column_config.NumberColumn("Tariff", format="₹%.2f"),
                    },
                    alt="Saved RWA society charging proposals in SQLite",
                )

if tab_etl.open:
    with tab_etl:
        with st.container(border=True):
            st.subheader("Warehouse & ETL provenance", icon=":material/database:")
            st.table(
                {
                    "Pipeline run (UTC)": str(meta["pipeline_run_utc"]),
                    "Monthly registration rows": f"{meta['total_monthly_records']:,}",
                    "OEM brand rows": f"{meta['total_brand_records']:,}",
                    "States & UTs / Cities": f"{meta['states_covered']} States & UTs • {meta.get('cities_covered', 30)} Cities",
                    "Public Charging Stations": f"{meta['total_pcs_india']:,}",
                    "Latest year EV volume": f"{meta['latest_year_ev_total']:,}",
                },
                border="horizontal",
                width="content",
            )

        col_csv, col_api = st.columns(2)

        with col_csv.container(border=True, height="stretch"):
            st.subheader("Upload Kaggle / VAHAN CSV", icon=":material/upload_file:")
            st.caption(
                "Accepts Kaggle `EV_Dataset.csv` (`Year, Month_Name, Date, State, Vehicle_Class, Vehicle_Category, EV_Sales_Quantity`) or VAHAN exports."
            )
            uploaded = st.file_uploader("Upload CSV dataset", type=["csv"], key="etl_csv_upload")
            if uploaded is not None:
                raw_up = pd.read_csv(uploaded)
                try:
                    try:
                        norm_df = normalize_kaggle_ev_dataframe(raw_up)
                        detected_fmt = "Kaggle EV Sales Schema"
                    except ValueError:
                        norm_df = normalize_vahan_state_dataframe(raw_up)
                        detected_fmt = "VAHAN State/Maker Export"
                    st.success(f"Validated {len(norm_df):,} rows ({detected_fmt}).", icon=":material/check_circle:")
                    st.dataframe(norm_df.head(8), hide_index=True, alt="Normalized CSV preview")
                    if st.button("Merge into SQLite/Parquet & refresh", type="primary", icon=":material/refresh:"):
                        ext_path = RAW_DIR / "uploaded_custom_ev.csv"
                        raw_up.to_csv(ext_path, index=False)
                        run_etl_pipeline(extra_kaggle_csv=ext_path)
                        st.cache_data.clear()
                        st.toast("Warehouse updated!", icon=":material/check_circle:")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Schema validation error: {exc}", icon=":material/error:")

            if st.button("Rebuild baseline warehouse", icon=":material/build:"):
                run_etl_pipeline(extra_kaggle_csv=None)
                st.cache_data.clear()
                st.toast("Warehouse rebuilt cleanly.", icon=":material/check_circle:")
                st.rerun()

        with col_api.container(border=True, height="stretch"):
            st.subheader("Automated Kaggle & OGD India sync", icon=":material/cloud_download:")
            st.caption("Optional: sync directly via REST API using your Kaggle or data.gov.in credentials.")
            k_slug = st.text_input("Kaggle dataset slug", placeholder="owner/indian-ev-sales-dataset", key="etl_k_slug")
            k_user = st.text_input("KAGGLE_USERNAME (optional if env set)", key="etl_k_user")
            k_key = st.text_input("KAGGLE_KEY (optional if env set)", type="password", key="etl_k_key")
            if st.button("Pull Kaggle dataset & merge", icon=":material/cloud_download:", key="etl_k_btn"):
                try:
                    csvs = download_kaggle_dataset(k_slug, RAW_DIR, username=k_user or None, api_key=k_key or None)
                    run_etl_pipeline(extra_kaggle_csv=csvs[0])
                    st.cache_data.clear()
                    st.success(f"Synced {csvs[0].name} into warehouse!", icon=":material/check_circle:")
                except Exception as exc:
                    st.warning(f"Kaggle sync skipped/failed: {exc}", icon=":material/warning:")

            ogd_id = st.text_input("data.gov.in resource ID", placeholder="e.g. state-wise EV resource UUID", key="etl_ogd_id")
            ogd_key = st.text_input("DATA_GOV_IN_API_KEY", type="password", key="etl_ogd_key")
            if st.button("Fetch OGD India API preview", icon=":material/download:", key="etl_ogd_btn"):
                try:
                    ogd_df, ogd_meta = fetch_ogd_india_resource(ogd_id, api_key=ogd_key or None, limit=100)
                    st.success(f"Fetched {ogd_meta['count']} records from '{ogd_meta['title']}'.", icon=":material/check_circle:")
                    st.dataframe(ogd_df.head(8), hide_index=True, alt="Fetched OGD India API records preview")
                except Exception as exc:
                    st.warning(f"OGD sync skipped/failed: {exc}", icon=":material/warning:")
