"""Unit tests for India EV Lifestyle v2: Month-1 EMI, DISCOM slab jump, BaaS, Solar & RWA."""

from __future__ import annotations

from src.etl.pipeline import load_processed_tables
from src.lifestyle.advisor import (
    USAGE_PROFILES,
    LifestyleProfile,
    compute_rwa_charging_plan,
    recommend_ev_lifestyle,
)


def test_discom_slab_jump_and_dedicated_ev_meter_savings() -> None:
    tables = load_processed_tables()
    # In Delhi, baseline 180 kWh + 4W charging pushes past 200 free units
    std_profile = LifestyleProfile(
        state="Delhi",
        city="Delhi (NCT)",
        housing_type="Independent House / Villa",
        usage_profile=USAGE_PROFILES[1],  # 4W
        daily_km=40.0,
        intercity_trips_per_month=1,
        budget_lakhs=15.0,
        household_baseline_kwh=180.0,
        use_dedicated_ev_meter=False,
    )
    meter_profile = LifestyleProfile(
        state="Delhi",
        city="Delhi (NCT)",
        housing_type="Independent House / Villa",
        usage_profile=USAGE_PROFILES[1],
        daily_km=40.0,
        intercity_trips_per_month=1,
        budget_lakhs=15.0,
        household_baseline_kwh=180.0,
        use_dedicated_ev_meter=True,
    )
    res_std = recommend_ev_lifestyle(
        std_profile, tables["states"], tables["models"], tables["brands"], tables["cities"]
    )
    res_meter = recommend_ev_lifestyle(
        meter_profile, tables["states"], tables["models"], tables["brands"], tables["cities"]
    )

    assert res_std["slab_analysis"]["slab_breached"] is True
    assert res_std["slab_analysis"]["meter_savings_monthly_inr"] > 0
    assert res_meter["financials"]["effective_kwh_rate_inr"] < res_std["financials"]["effective_kwh_rate_inr"]


def test_month1_emi_cashflow_and_solar_boost() -> None:
    tables = load_processed_tables()
    grid_p = LifestyleProfile(
        state="Maharashtra",
        city="Pune",
        housing_type="Independent House / Villa",
        usage_profile=USAGE_PROFILES[1],
        daily_km=45.0,
        intercity_trips_per_month=1,
        budget_lakhs=15.5,
        has_rooftop_solar=False,
        finance_with_loan=True,
    )
    solar_p = LifestyleProfile(
        state="Maharashtra",
        city="Pune",
        housing_type="Independent House / Villa",
        usage_profile=USAGE_PROFILES[1],
        daily_km=45.0,
        intercity_trips_per_month=1,
        budget_lakhs=15.5,
        has_rooftop_solar=True,
        finance_with_loan=True,
    )
    res_grid = recommend_ev_lifestyle(
        grid_p, tables["states"], tables["models"], tables["brands"], tables["cities"]
    )
    res_solar = recommend_ev_lifestyle(
        solar_p, tables["states"], tables["models"], tables["brands"], tables["cities"]
    )

    assert res_grid["financials"]["ev_emi_inr"] > 0
    assert res_grid["financials"]["ice_emi_inr"] > 0
    assert res_solar["financials"]["net_5yr_savings_inr"] > res_grid["financials"]["net_5yr_savings_inr"]
    assert res_solar["financials"]["month1_cashflow_delta_inr"] > res_grid["financials"]["month1_cashflow_delta_inr"]


def test_gig_rider_baas_swapping_selection() -> None:
    tables = load_processed_tables()
    gig_p = LifestyleProfile(
        state="Uttar Pradesh",
        city="Noida / Ghaziabad",
        housing_type="Rented Flat / PG (No Fixed Socket)",
        usage_profile=USAGE_PROFILES[2],  # Gig Delivery Rider
        daily_km=85.0,
        intercity_trips_per_month=0,
        budget_lakhs=1.0,
        use_baas_or_swap=True,
    )
    res = recommend_ev_lifestyle(
        gig_p, tables["states"], tables["models"], tables["brands"], tables["cities"]
    )
    assert res["segment"] == "2W"
    assert res["top_pick"]["Removable_Or_Swappable"] is True
    assert res["top_pick"]["Summer_Monsoon_Range_KM"] > 0


def test_rwa_charging_plan_transformer_headroom() -> None:
    low_cap = compute_rwa_charging_plan(
        total_apartments=200,
        expected_ev_pct=20.0,
        charger_type="Type-2 Smart Wallbox (7.4 kW)",
        spare_transformer_kw=15.0,
        state_tariff_inr=8.0,
    )
    assert low_cap["headroom_sufficient"] is False
    assert low_cap["additional_load_kw"] > 0

    high_cap = compute_rwa_charging_plan(
        total_apartments=120,
        expected_ev_pct=15.0,
        charger_type="15A Smart Metered Socket (3.3 kW)",
        spare_transformer_kw=40.0,
        state_tariff_inr=4.5,
    )
    assert high_cap["headroom_sufficient"] is True
    assert high_cap["payback_months"] > 0
