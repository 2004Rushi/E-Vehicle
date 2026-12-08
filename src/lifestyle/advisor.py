"""Upgraded Indian EV lifestyle suitability: Month-1 EMI cashflow, DISCOM slabs, BaaS & RWA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

HOUSING_TYPES: list[str] = [
    "Independent House / Villa",
    "Apartment / RWA (Dedicated Parking)",
    "Apartment / RWA (No Charging Permission Yet)",
    "Rented Flat / PG (No Fixed Socket)",
]

USAGE_PROFILES: list[str] = [
    "Daily City Office / College Commute (2W)",
    "Family All-Rounder + Weekend Highway (4W)",
    "Gig / Last-Mile Delivery Rider (2W)",
    "Passenger Auto / Commercial Fleet (3W)",
]

ICE_BENCHMARKS: dict[str, dict[str, float]] = {
    "2W": {
        "mileage_km_per_l": 46.0,
        "annual_maint_ice_inr": 4_200.0,
        "annual_maint_ev_inr": 1_650.0,
        "road_tax_base_pct": 8.0,
        "co2_g_per_km_ice": 42.0,
        "wh_per_km_ev": 32.0,
        "ice_resale_5yr_pct": 48.0,
    },
    "3W": {
        "mileage_km_per_l": 28.0,
        "annual_maint_ice_inr": 12_500.0,
        "annual_maint_ev_inr": 5_200.0,
        "road_tax_base_pct": 7.0,
        "co2_g_per_km_ice": 95.0,
        "wh_per_km_ev": 72.0,
        "ice_resale_5yr_pct": 40.0,
    },
    "4W": {
        "mileage_km_per_l": 15.5,
        "annual_maint_ice_inr": 14_500.0,
        "annual_maint_ev_inr": 6_200.0,
        "road_tax_base_pct": 10.5,
        "co2_g_per_km_ice": 148.0,
        "wh_per_km_ev": 140.0,
        "ice_resale_5yr_pct": 52.0,
    },
}


@dataclass(frozen=True)
class LifestyleProfile:
    state: str
    housing_type: str
    usage_profile: str
    daily_km: float
    intercity_trips_per_month: int
    budget_lakhs: float
    has_rooftop_solar: bool = False
    city: str = ""
    household_baseline_kwh: float = 220.0
    use_dedicated_ev_meter: bool = False
    use_baas_or_swap: bool = False
    finance_with_loan: bool = True
    down_payment_pct: float = 20.0
    loan_interest_pct: float = 9.5
    loan_tenure_months: int = 48


def _target_segment(usage_profile: str) -> str:
    if "4W" in usage_profile:
        return "4W"
    if "3W" in usage_profile:
        return "3W"
    return "2W"


def _monthly_emi(principal_inr: float, annual_rate_pct: float, tenure_months: int) -> float:
    if principal_inr <= 0 or tenure_months <= 0:
        return 0.0
    r = (annual_rate_pct / 100.0) / 12.0
    if r <= 0:
        return principal_inr / tenure_months
    factor = (1.0 + r) ** tenure_months
    return principal_inr * r * factor / (factor - 1.0)


def _compute_home_tariff_and_slab_alert(
    profile: LifestyleProfile,
    state_row: pd.Series,
    city_row: pd.Series | None,
    ev_monthly_kwh: float,
) -> dict[str, Any]:
    """Model Indian DISCOM telescopic slab jump vs Dedicated EV Meter vs PM Surya Ghar Solar."""
    base_res = float(state_row["Avg_Residential_Tariff_INR"])
    top_slab = float(state_row["Domestic_Top_Slab_INR"])
    free_cap = int(state_row["Free_Domestic_Units"])
    ded_ev = (
        float(city_row["Dedicated_EV_Meter_INR"])
        if city_row is not None
        else float(state_row["Dedicated_EV_Tariff_INR"])
    )
    discom = (
        str(city_row["Local_DISCOM"])
        if city_row is not None
        else str(state_row["DISCOM_Name"])
    )

    if profile.has_rooftop_solar:
        return {
            "home_rate_inr": 1.50,
            "ded_ev_tariff_inr": ded_ev,
            "discom": discom,
            "slab_breached": False,
            "meter_savings_monthly_inr": 0,
            "tariff_note": "PM Surya Ghar Rooftop Solar (~₹1.50/kWh amortized) insulates you from DISCOM slab jumps.",
        }

    total_kwh = profile.household_baseline_kwh + ev_monthly_kwh
    # Check if adding EV charging breaches state free-unit scheme or high consumption slab
    crosses_free_cap = free_cap > 0 and profile.household_baseline_kwh <= free_cap < total_kwh
    high_slab_risk = total_kwh > 350 and (top_slab - base_res) >= 1.5

    if crosses_free_cap or high_slab_risk:
        effective_marginal_domestic = round(0.4 * base_res + 0.6 * top_slab, 2)
    else:
        effective_marginal_domestic = base_res

    if profile.use_dedicated_ev_meter:
        chosen_home_rate = ded_ev
        meter_savings = max(0.0, (effective_marginal_domestic - ded_ev) * ev_monthly_kwh)
        note = f"Using {discom} dedicated EV sub-meter at ₹{ded_ev:.2f}/kWh (avoids ₹{effective_marginal_domestic:.2f}/kWh domestic slab)."
    else:
        chosen_home_rate = effective_marginal_domestic
        meter_savings = max(0.0, (effective_marginal_domestic - ded_ev) * ev_monthly_kwh)
        if crosses_free_cap:
            note = (
                f"Slab alert ({discom}): Adding ~{ev_monthly_kwh:.0f} kWh/mo pushes your bill past {free_cap} free units; "
                f"a dedicated EV meter (₹{ded_ev:.2f}/kWh) saves ~₹{meter_savings:,.0f}/month."
            )
        elif high_slab_risk:
            note = (
                f"Slab alert ({discom}): Combined {total_kwh:.0f} kWh/mo hits top domestic slab (~₹{top_slab:.2f}/kWh); "
                f"switching to a dedicated EV meter (₹{ded_ev:.2f}/kWh) saves ~₹{meter_savings:,.0f}/month."
            )
        else:
            note = f"Standard {discom} domestic billing (~₹{chosen_home_rate:.2f}/kWh); dedicated EV meter option is ₹{ded_ev:.2f}/kWh."

    return {
        "home_rate_inr": round(chosen_home_rate, 2),
        "ded_ev_tariff_inr": ded_ev,
        "discom": discom,
        "slab_breached": bool(crosses_free_cap or high_slab_risk),
        "meter_savings_monthly_inr": int(round(meter_savings)),
        "tariff_note": note,
    }


def _effective_charging_rate_inr(
    profile: LifestyleProfile,
    home_rate: float,
    public_tariff: float,
) -> tuple[float, float]:
    if profile.housing_type == "Independent House / Villa":
        home_share = 0.90 if profile.intercity_trips_per_month <= 2 else 0.78
    elif profile.housing_type == "Apartment / RWA (Dedicated Parking)":
        home_share = 0.85 if profile.intercity_trips_per_month <= 2 else 0.75
        if not profile.use_dedicated_ev_meter and not profile.has_rooftop_solar:
            home_rate = home_rate + 0.75  # society sub-meter admin fee
    elif profile.housing_type == "Apartment / RWA (No Charging Permission Yet)":
        home_share = 0.25
    else:
        home_share = 0.20

    eff_rate = home_share * home_rate + (1.0 - home_share) * public_tariff
    return round(eff_rate, 2), round((1.0 - home_share) * 100.0, 0)


def recommend_ev_lifestyle(
    profile: LifestyleProfile,
    state_summary_df: pd.DataFrame,
    models_df: pd.DataFrame,
    brand_df: pd.DataFrame,
    city_hubs_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate personalized Indian EV lifestyle advice: Month-1 EMI, DISCOM slab, BaaS & 5-yr TCO."""
    state_rows = state_summary_df[state_summary_df["State"] == profile.state]
    state_row = state_rows.iloc[0] if not state_rows.empty else state_summary_df.iloc[0]

    city_row = None
    if city_hubs_df is not None and profile.city:
        c_match = city_hubs_df[
            (city_hubs_df["State"] == profile.state) & (city_hubs_df["City"] == profile.city)
        ]
        if not c_match.empty:
            city_row = c_match.iloc[0]

    seg = _target_segment(profile.usage_profile)
    bench = ICE_BENCHMARKS[seg]

    annual_km = profile.daily_km * 310.0 + profile.intercity_trips_per_month * 12.0 * 180.0
    five_yr_km = annual_km * 5.0
    ev_monthly_kwh = (annual_km / 12.0) * (bench["wh_per_km_ev"] / 1000.0) * 1.12

    pub_tariff = float(state_row["EV_Public_Tariff_INR"])
    petrol_inr = float(state_row["Petrol_Price_INR"])
    gap_score = float(state_row["Charging_Gap_Score"])
    pcs_count = int(state_row["Public_Charging_Stations"])
    evs_per_pcs = float(state_row["EVs_Per_Charger"])

    slab_info = _compute_home_tariff_and_slab_alert(
        profile, state_row, city_row, ev_monthly_kwh
    )
    eff_kwh_rate, public_reliance_pct = _effective_charging_rate_inr(
        profile, slab_info["home_rate_inr"], pub_tariff
    )

    no_home_socket = profile.housing_type in {
        "Apartment / RWA (No Charging Permission Yet)",
        "Rented Flat / PG (No Fixed Socket)",
    }
    is_gig = "Gig" in profile.usage_profile

    seg_models = models_df[models_df["Segment"] == seg].copy()
    latest_brand_yr = int(brand_df["Year"].max())
    state_brand_share = (
        brand_df[
            (brand_df["State"] == profile.state)
            & (brand_df["Segment"] == seg)
            & (brand_df["Year"] == latest_brand_yr)
        ]
        .groupby("Brand", as_index=False)["Units"]
        .sum()
    )
    total_seg_state = max(1, int(state_brand_share["Units"].sum()))
    brand_share_map = {
        r["Brand"]: r["Units"] / total_seg_state * 100.0
        for _, r in state_brand_share.iterrows()
    }

    # Evaluate against realistic summer AC / monsoon range (not optimistic brochure range)
    min_req_range = max(
        profile.daily_km * 1.65,
        215.0 if (seg == "4W" and profile.intercity_trips_per_month >= 2) else 70.0,
    )

    scored_rows: list[dict[str, Any]] = []
    for _, m in seg_models.iterrows():
        use_baas_price = (
            (profile.use_baas_or_swap or is_gig) and float(m["BaaS_Monthly_INR"]) > 0
        )
        effective_ex_l = float(m["BaaS_Upfront_Lakhs"]) if use_baas_price else float(m["Ex_Showroom_Lakhs"])
        baas_monthly = float(m["BaaS_Monthly_INR"]) if use_baas_price else 0.0
        summer_rng = float(m["Summer_Monsoon_Range_KM"])
        swappable = bool(m["Removable_Or_Swappable"])
        dc_fast = bool(m["DC_Fast_Charge"])
        rel = float(m["Service_Reliability_Score"])
        state_mkt_pct = brand_share_map.get(str(m["Brand"]), 6.0)

        score = 60.0
        if effective_ex_l <= profile.budget_lakhs:
            score += 14.0
        elif effective_ex_l <= profile.budget_lakhs * 1.15:
            score += 4.0
        else:
            score -= min(28.0, (effective_ex_l - profile.budget_lakhs) * 4.5)

        if summer_rng >= min_req_range:
            score += 11.0
        else:
            score -= min(18.0, (min_req_range - summer_rng) * 0.16)

        if no_home_socket or is_gig:
            if seg == "2W" and swappable:
                score += 19.0
            elif seg == "4W" and dc_fast:
                score += 6.0 if gap_score < 50 else -8.0
            elif seg == "2W" and not swappable:
                score -= 10.0

        if profile.use_baas_or_swap and baas_monthly > 0:
            score += 8.0

        if profile.intercity_trips_per_month >= 2 and seg == "4W":
            score += 8.0 if (dc_fast and summer_rng >= 240) else -10.0

        score += min(7.0, state_mkt_pct * 0.25)
        score += (rel - 7.5) * 3.0
        score = float(np.clip(round(score, 1), 15.0, 99.0))

        scored_rows.append(
            {
                "Brand": m["Brand"],
                "Model": m["Model"],
                "Best_For": m["Best_For"],
                "Ex_Showroom_Lakhs": float(m["Ex_Showroom_Lakhs"]),
                "Effective_Upfront_Lakhs": effective_ex_l,
                "BaaS_Monthly_INR": int(baas_monthly),
                "Battery_kWh": float(m["Battery_kWh"]),
                "Battery_Chemistry": m["Battery_Chemistry"],
                "Battery_Warranty": m["Battery_Warranty"],
                "Real_Range_KM": int(m["Real_Range_KM"]),
                "Summer_Monsoon_Range_KM": int(summer_rng),
                "DC_Fast_Charge": dc_fast,
                "Removable_Or_Swappable": swappable,
                "ICE_Equivalent_Lakhs": float(m["ICE_Equivalent_Lakhs"]),
                "Resale_5yr_Pct": float(m["Resale_5yr_Pct"]),
                "State_Brand_Share_Pct": round(state_mkt_pct, 1),
                "Lifestyle_Fit_Score": score,
                "India_Lifestyle_Fit": m["India_Lifestyle_Fit"],
            }
        )

    rec_df = pd.DataFrame(scored_rows).sort_values(
        "Lifestyle_Fit_Score", ascending=False
    ).reset_index(drop=True)
    top_pick = rec_df.iloc[0]

    ev_ex_showroom_inr = float(top_pick["Effective_Upfront_Lakhs"]) * 100_000.0
    ice_ex_showroom_inr = float(top_pick["ICE_Equivalent_Lakhs"]) * 100_000.0
    baas_monthly_inr = float(top_pick["BaaS_Monthly_INR"])

    if seg == "2W":
        pm_edrive = 5_000.0 if float(top_pick["Ex_Showroom_Lakhs"]) <= 1.50 else 0.0
        state_sub = float(state_row["State_Incentive_2W_Max_INR"])
        tax_waiver = float(state_row["Road_Tax_Waiver_2W_Pct"]) / 100.0
    elif seg == "3W":
        pm_edrive = 12_500.0
        state_sub = float(state_row["State_Incentive_2W_Max_INR"])
        tax_waiver = float(state_row["Road_Tax_Waiver_2W_Pct"]) / 100.0
    else:
        pm_edrive = 0.0
        state_sub = float(state_row["State_Incentive_4W_Max_INR"])
        tax_waiver = float(state_row["Road_Tax_Waiver_4W_Pct"]) / 100.0

    ice_road_tax = ice_ex_showroom_inr * (bench["road_tax_base_pct"] / 100.0)
    ev_road_tax = ev_ex_showroom_inr * (bench["road_tax_base_pct"] / 100.0) * (1.0 - tax_waiver)

    ev_onroad_net = max(10_000.0, ev_ex_showroom_inr + ev_road_tax - pm_edrive - state_sub)
    ice_onroad = ice_ex_showroom_inr + ice_road_tax

    # Energy / Swap cost vs Petrol
    if baas_monthly_inr > 0 and bool(top_pick["Removable_Or_Swappable"]) and seg == "2W":
        # Swapping subscription already includes energy/swaps (~₹1.25/km effective)
        ev_monthly_energy_inr = baas_monthly_inr
        ev_cost_per_km = (baas_monthly_inr * 12.0) / max(1.0, annual_km)
    else:
        ev_cost_per_km = (bench["wh_per_km_ev"] / 1000.0) * 1.12 * eff_kwh_rate
        ev_monthly_energy_inr = (annual_km / 12.0) * ev_cost_per_km + baas_monthly_inr

    ev_5yr_energy = ev_monthly_energy_inr * 60.0
    ice_cost_per_km = petrol_inr / bench["mileage_km_per_l"]
    ice_monthly_fuel_inr = (annual_km / 12.0) * ice_cost_per_km
    ice_5yr_fuel = five_yr_km * ice_cost_per_km

    ev_5yr_maint = bench["annual_maint_ev_inr"] * 5.0
    ice_5yr_maint = bench["annual_maint_ice_inr"] * 5.0

    # Financing / Month-1 EMI Cashflow comparison
    dp_frac = float(np.clip(profile.down_payment_pct, 0.0, 90.0)) / 100.0
    ev_loan_principal = ev_onroad_net * (1.0 - dp_frac) if profile.finance_with_loan else 0.0
    ice_loan_principal = ice_onroad * (1.0 - dp_frac) if profile.finance_with_loan else 0.0
    ev_emi = _monthly_emi(ev_loan_principal, profile.loan_interest_pct, profile.loan_tenure_months)
    ice_emi = _monthly_emi(ice_loan_principal, profile.loan_interest_pct, profile.loan_tenure_months)

    ev_total_interest = max(0.0, ev_emi * profile.loan_tenure_months - ev_loan_principal)
    ice_total_interest = max(0.0, ice_emi * profile.loan_tenure_months - ice_loan_principal)

    month1_ev_outflow = ev_emi + ev_monthly_energy_inr + (bench["annual_maint_ev_inr"] / 12.0)
    month1_ice_outflow = ice_emi + ice_monthly_fuel_inr + (bench["annual_maint_ice_inr"] / 12.0)
    month1_cashflow_delta = month1_ice_outflow - month1_ev_outflow

    # 5-Year Resale Value (percentage of ex-showroom)
    ev_resale_5yr = ev_ex_showroom_inr * (float(top_pick["Resale_5yr_Pct"]) / 100.0)
    ice_resale_5yr = ice_ex_showroom_inr * (bench["ice_resale_5yr_pct"] / 100.0)

    ev_5yr_gross_tco = ev_onroad_net + ev_total_interest + ev_5yr_energy + ev_5yr_maint
    ice_5yr_gross_tco = ice_onroad + ice_total_interest + ice_5yr_fuel + ice_5yr_maint
    ev_5yr_net_tco = ev_5yr_gross_tco - ev_resale_5yr
    ice_5yr_net_tco = ice_5yr_gross_tco - ice_resale_5yr
    net_5yr_savings = ice_5yr_net_tco - ev_5yr_net_tco

    monthly_running_savings = (
        ice_monthly_fuel_inr
        - ev_monthly_energy_inr
        + (bench["annual_maint_ice_inr"] - bench["annual_maint_ev_inr"]) / 12.0
    )
    upfront_premium = max(0.0, ev_onroad_net - ice_onroad)
    payback_months = (
        round(upfront_premium / monthly_running_savings, 1)
        if monthly_running_savings > 0 and upfront_premium > 0
        else (0.0 if upfront_premium <= 0 else 999.0)
    )

    grid_ef = 0.08 if profile.has_rooftop_solar else 0.68
    ev_co2_kg = five_yr_km * (bench["wh_per_km_ev"] / 1000.0) * 1.12 * grid_ef
    ice_co2_kg = five_yr_km * (bench["co2_g_per_km_ice"] / 1000.0)
    co2_saved_5yr_kg = max(0.0, ice_co2_kg - ev_co2_kg)

    readiness_score = 76.0
    if net_5yr_savings > 0:
        readiness_score += 9.0
    if month1_cashflow_delta > 0:
        readiness_score += 6.0
    if no_home_socket and seg == "4W" and gap_score > 55:
        readiness_score -= 26.0
    elif (no_home_socket or is_gig) and seg == "2W" and not bool(top_pick["Removable_Or_Swappable"]):
        readiness_score -= 16.0
    if profile.intercity_trips_per_month >= 3 and seg == "4W" and gap_score > 65:
        readiness_score -= 14.0
    if profile.has_rooftop_solar or profile.use_dedicated_ev_meter:
        readiness_score += 7.0
    readiness_score = float(np.clip(round(readiness_score, 1), 25.0, 99.0))

    if readiness_score >= 78:
        verdict = "High EV Readiness — Positive Lifestyle & Cashflow Fit"
    elif readiness_score >= 58:
        verdict = "Conditional EV Fit — Optimize with Dedicated Meter, BaaS or RWA Plan"
    else:
        verdict = "High Charging Friction — Resolve Home/RWA Socket or Swap Access First"

    action_steps: list[str] = []
    action_steps.append(slab_info["tariff_note"])

    if (no_home_socket or is_gig) and seg == "2W":
        swap_nets = (
            str(city_row["Swap_Networks"])
            if city_row is not None
            else str(state_row["Swap_Coverage_Tier"])
        )
        action_steps.append(
            f"Removable/Swappable priority: Choose portable batteries or BaaS swap networks ({swap_nets}) to charge inside your flat or swap in 2 minutes without RWA approval."
        )
    elif no_home_socket and seg == "4W":
        action_steps.append(
            f"{profile.state} has {pcs_count:,} public chargers ({evs_per_pcs:.0f} EVs/charger). Submit a Ministry of Power 'Right-to-Charge' sub-meter request to your RWA before purchase."
        )

    if profile.finance_with_loan:
        if month1_cashflow_delta >= 0:
            action_steps.append(
                f"Month-1 cashflow winner: EV EMI + energy (₹{month1_ev_outflow:,.0f}/mo) beats ICE EMI + petrol (₹{month1_ice_outflow:,.0f}/mo) by ₹{month1_cashflow_delta:,.0f}/month immediately."
            )
        else:
            action_steps.append(
                f"EMI gap note: EV monthly outflow is ₹{abs(month1_cashflow_delta):,.0f}/mo higher during the {profile.loan_tenure_months}-mo loan, then drops to ~₹{ev_monthly_energy_inr:,.0f}/mo post-loan."
            )

    action_steps.append(
        f"Summer/Monsoon buffer: Plan trips around {top_pick['Summer_Monsoon_Range_KM']} km real-world AC/wet range ({top_pick['Battery_Chemistry']}, {top_pick['Battery_Warranty']} warranty)."
    )
    action_steps.append(f"Policy ({state_row['Policy_Name']}): {state_row['Policy_Notes']}")

    tco_breakdown = pd.DataFrame(
        [
            {
                "Component": "Net Upfront (incl. Road Tax & Subsidies)",
                "Recommended EV (INR)": round(ev_onroad_net),
                "Petrol/CNG Equivalent (INR)": round(ice_onroad),
            },
            {
                "Component": "Loan Interest Paid",
                "Recommended EV (INR)": round(ev_total_interest),
                "Petrol/CNG Equivalent (INR)": round(ice_total_interest),
            },
            {
                "Component": "5-Year Energy / BaaS / Fuel Cost",
                "Recommended EV (INR)": round(ev_5yr_energy),
                "Petrol/CNG Equivalent (INR)": round(ice_5yr_fuel),
            },
            {
                "Component": "5-Year Scheduled Maintenance",
                "Recommended EV (INR)": round(ev_5yr_maint),
                "Petrol/CNG Equivalent (INR)": round(ice_5yr_maint),
            },
            {
                "Component": "Less: 5-Year Resale Value Credit",
                "Recommended EV (INR)": -round(ev_resale_5yr),
                "Petrol/CNG Equivalent (INR)": -round(ice_resale_5yr),
            },
        ]
    )

    return {
        "verdict": verdict,
        "readiness_score": readiness_score,
        "segment": seg,
        "top_pick": top_pick.to_dict(),
        "recommendations": rec_df.head(6),
        "tco_breakdown": tco_breakdown,
        "slab_analysis": slab_info,
        "financials": {
            "ev_onroad_inr": round(ev_onroad_net),
            "ice_onroad_inr": round(ice_onroad),
            "pm_edrive_subsidy_inr": round(pm_edrive),
            "state_subsidy_inr": round(state_sub),
            "road_tax_saved_inr": round(
                ev_ex_showroom_inr * (bench["road_tax_base_pct"] / 100.0) * tax_waiver
            ),
            "ev_emi_inr": round(ev_emi),
            "ice_emi_inr": round(ice_emi),
            "month1_ev_outflow_inr": round(month1_ev_outflow),
            "month1_ice_outflow_inr": round(month1_ice_outflow),
            "month1_cashflow_delta_inr": round(month1_cashflow_delta),
            "ev_cost_per_km_inr": round(ev_cost_per_km, 2),
            "ice_cost_per_km_inr": round(ice_cost_per_km, 2),
            "ev_5yr_tco_inr": round(ev_5yr_net_tco),
            "ice_5yr_tco_inr": round(ice_5yr_net_tco),
            "ev_resale_5yr_inr": round(ev_resale_5yr),
            "ice_resale_5yr_inr": round(ice_resale_5yr),
            "net_5yr_savings_inr": round(net_5yr_savings),
            "monthly_running_savings_inr": round(monthly_running_savings),
            "payback_months": payback_months,
            "annual_km": round(annual_km),
            "ev_monthly_kwh": round(ev_monthly_kwh, 1),
            "co2_saved_5yr_kg": round(co2_saved_5yr_kg),
            "effective_kwh_rate_inr": eff_kwh_rate,
            "public_reliance_pct": public_reliance_pct,
        },
        "state_context": {
            "state": profile.state,
            "city": profile.city or "Statewide Average",
            "pcs_count": pcs_count,
            "evs_per_charger": evs_per_pcs,
            "charging_gap_score": gap_score,
            "readiness_tier": str(state_row["Readiness_Tier"]),
            "petrol_price_inr": petrol_inr,
            "res_tariff_inr": float(state_row["Avg_Residential_Tariff_INR"]),
            "dedicated_ev_tariff_inr": slab_info["ded_ev_tariff_inr"],
            "discom": slab_info["discom"],
            "policy_name": str(state_row["Policy_Name"]),
            "swap_networks": str(city_row["Swap_Networks"]) if city_row is not None else str(state_row["Swap_Coverage_Tier"]),
            "cpo_networks": str(city_row["Active_CPO_Networks"]) if city_row is not None else "Statewide CPOs",
        },
        "action_steps": action_steps,
    }


def compute_rwa_charging_plan(
    total_apartments: int,
    expected_ev_pct: float,
    charger_type: str,
    spare_transformer_kw: float,
    state_tariff_inr: float,
) -> dict[str, Any]:
    """Size an apartment/RWA or workplace community EV charging installation in India."""
    charger_specs = {
        "15A Smart Metered Socket (3.3 kW)": {"kw": 3.3, "capex_inr": 8_500, "slots_per_unit": 1},
        "Bharat AC-001 (10 kW, 3x3.3 kW guns)": {"kw": 10.0, "capex_inr": 62_000, "slots_per_unit": 3},
        "Type-2 Smart Wallbox (7.4 kW)": {"kw": 7.4, "capex_inr": 48_000, "slots_per_unit": 1},
        "Shared DC Fast Hub (30 kW CCS2)": {"kw": 30.0, "capex_inr": 6_50_000, "slots_per_unit": 1},
    }
    spec = charger_specs.get(charger_type, charger_specs["15A Smart Metered Socket (3.3 kW)"])

    expected_evs = max(2, int(round(total_apartments * (expected_ev_pct / 100.0))))
    recommended_points = max(1, int(np.ceil(expected_evs / 3.0)))
    units_needed = max(1, int(np.ceil(recommended_points / spec["slots_per_unit"])))

    peak_demand_kw = round(units_needed * spec["kw"] * 0.55, 1)
    headroom_sufficient = peak_demand_kw <= spare_transformer_kw
    additional_load_kw = round(max(0.0, peak_demand_kw - spare_transformer_kw), 1)

    equipment_capex = units_needed * spec["capex_inr"]
    cabling_panel_capex = recommended_points * 6_500
    total_capex_inr = equipment_capex + cabling_panel_capex
    capex_per_apartment = round(total_capex_inr / max(1, total_apartments))

    monthly_kwh = expected_evs * 120.0
    recommended_resident_tariff = round(state_tariff_inr + 1.50, 2)
    monthly_margin_inr = monthly_kwh * 1.50
    payback_months = round(total_capex_inr / max(1.0, monthly_margin_inr), 1)

    checklist = [
        "Invoke Ministry of Power (MoP) Guidelines allowing residents to install EV charging points in allotted parking with DISCOM/RWA sub-metering.",
        "Apply for a dedicated LT EV meter with the local DISCOM to insulate society common-area electricity from telescopic top slabs.",
        "Enable OCPP 1.6J / UPI QR smart metering so residents pay per-kWh automatically without manual RWA billing friction.",
        "Configure Dynamic Load Management (DLM) to stagger overnight charging between 11 PM and 6 AM off-peak slots.",
        "Install Type-A RCCB + earthing protection for monsoon basement safety and clear fire-marshal aisle access.",
    ]

    return {
        "expected_evs": expected_evs,
        "recommended_charging_points": recommended_points,
        "hardware_units_needed": units_needed,
        "peak_demand_kw": peak_demand_kw,
        "headroom_sufficient": headroom_sufficient,
        "additional_load_kw": additional_load_kw,
        "total_capex_inr": int(total_capex_inr),
        "capex_per_apartment_inr": int(capex_per_apartment),
        "recommended_resident_tariff_inr": recommended_resident_tariff,
        "monthly_kwh_throughput": int(monthly_kwh),
        "payback_months": payback_months,
        "checklist": checklist,
    }
