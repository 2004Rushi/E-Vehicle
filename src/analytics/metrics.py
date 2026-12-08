"""Core EV analytics, market concentration (HHI), city disparity, charging gap & forecast engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_national_kpis(
    monthly_df: pd.DataFrame,
    state_summary_df: pd.DataFrame,
    brand_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute top-level national EV adoption, brand, and charging infrastructure KPIs."""
    annual = (
        monthly_df.groupby("Year", as_index=False)["EV_Sales_Quantity"]
        .sum()
        .sort_values("Year")
    )
    latest_year = int(annual["Year"].max())
    prev_year = latest_year - 1

    latest_total = int(annual.loc[annual["Year"] == latest_year, "EV_Sales_Quantity"].iloc[0])
    prev_rows = annual.loc[annual["Year"] == prev_year, "EV_Sales_Quantity"]
    prev_total = int(prev_rows.iloc[0]) if not prev_rows.empty else latest_total
    yoy_pct = ((latest_total - prev_total) / prev_total * 100.0) if prev_total > 0 else 0.0

    cumulative_total = int(monthly_df["EV_Sales_Quantity"].sum())
    total_pcs = int(state_summary_df["Public_Charging_Stations"].sum())
    national_ev_per_pcs = round(cumulative_total / max(1, total_pcs), 1)

    top_state_row = state_summary_df.sort_values("Latest_Year_EV", ascending=False).iloc[0]
    top_infra_row = state_summary_df.sort_values("Public_Charging_Stations", ascending=False).iloc[0]
    top_gap_row = (
        state_summary_df[state_summary_df["Latest_Year_EV"] >= 25_000]
        .sort_values("Charging_Gap_Score", ascending=False)
        .iloc[0]
    )

    seg_latest = (
        monthly_df[monthly_df["Year"] == latest_year]
        .groupby("Vehicle_Category", as_index=False)["EV_Sales_Quantity"]
        .sum()
    )
    seg_shares = {
        row["Vehicle_Category"]: round(row["EV_Sales_Quantity"] / max(1, latest_total) * 100.0, 1)
        for _, row in seg_latest.iterrows()
    }

    latest_brands = brand_df[brand_df["Year"] == int(brand_df["Year"].max())]
    leaders_by_segment: dict[str, dict[str, Any]] = {}
    for seg in ("2W", "3W", "4W"):
        sub = (
            latest_brands[latest_brands["Segment"] == seg]
            .groupby("Brand", as_index=False)["Units"]
            .sum()
            .sort_values("Units", ascending=False)
        )
        if not sub.empty:
            seg_sum = int(sub["Units"].sum())
            top = sub.iloc[0]
            leaders_by_segment[seg] = {
                "brand": str(top["Brand"]),
                "units": int(top["Units"]),
                "share_pct": round(int(top["Units"]) / max(1, seg_sum) * 100.0, 1),
            }

    return {
        "latest_year": latest_year,
        "latest_year_ev_total": latest_total,
        "yoy_growth_pct": round(yoy_pct, 1),
        "cumulative_ev_total": cumulative_total,
        "total_pcs": total_pcs,
        "national_evs_per_pcs": national_ev_per_pcs,
        "annual_sparkline": annual["EV_Sales_Quantity"].astype(int).tolist(),
        "years": annual["Year"].astype(int).tolist(),
        "top_volume_state": str(top_state_row["State"]),
        "top_volume_state_units": int(top_state_row["Latest_Year_EV"]),
        "top_infra_state": str(top_infra_row["State"]),
        "top_infra_pcs": int(top_infra_row["Public_Charging_Stations"]),
        "highest_gap_major_state": str(top_gap_row["State"]),
        "highest_gap_score": float(top_gap_row["Charging_Gap_Score"]),
        "segment_shares_pct": seg_shares,
        "leaders_by_segment": leaders_by_segment,
        "additional_pcs_needed_india": int(state_summary_df["Additional_PCS_Needed"].sum()),
    }


def compute_brand_leaderboard(
    brand_df: pd.DataFrame,
    segment: str = "2W",
    year: int = 2025,
    state: str = "All India",
) -> dict[str, Any]:
    """Return brand rankings, market share, YoY growth, and HHI concentration index."""
    df = brand_df.copy()
    if segment != "All Segments":
        df = df[df["Segment"] == segment]
    if state != "All India":
        df = df[df["State"] == state]

    curr = (
        df[df["Year"] == year]
        .groupby("Brand", as_index=False)["Units"]
        .sum()
        .sort_values("Units", ascending=False)
        .reset_index(drop=True)
    )
    prev = (
        df[df["Year"] == year - 1]
        .groupby("Brand", as_index=False)["Units"]
        .sum()
        .rename(columns={"Units": "Prev_Units"})
    )
    board = curr.merge(prev, on="Brand", how="left")
    board["Prev_Units"] = board["Prev_Units"].fillna(0).astype(int)

    total_units = int(board["Units"].sum())
    prev_total = int(board["Prev_Units"].sum())
    board["Market_Share_Pct"] = ((board["Units"] / max(1, total_units)) * 100.0).round(2)
    board["Prev_Share_Pct"] = ((board["Prev_Units"] / max(1, prev_total)) * 100.0).round(2)
    board["Share_Shift_Pts"] = (board["Market_Share_Pct"] - board["Prev_Share_Pct"]).round(2)
    board["YoY_Growth_Pct"] = np.where(
        board["Prev_Units"] > 0,
        ((board["Units"] - board["Prev_Units"]) / board["Prev_Units"]) * 100.0,
        0.0,
    ).round(1)
    board.insert(0, "Rank", range(1, len(board) + 1))

    hhi = float((board["Market_Share_Pct"] ** 2).sum()) if not board.empty else 0.0
    if hhi < 1500:
        concentration_label = "Highly Competitive"
    elif hhi < 2500:
        concentration_label = "Moderately Concentrated"
    else:
        concentration_label = "Concentrated Market"

    return {
        "leaderboard": board,
        "total_units": total_units,
        "hhi": round(hhi, 0),
        "concentration_label": concentration_label,
        "leader": str(board.iloc[0]["Brand"]) if not board.empty else "N/A",
        "leader_share_pct": float(board.iloc[0]["Market_Share_Pct"]) if not board.empty else 0.0,
    }


def forecast_ev_adoption(
    monthly_df: pd.DataFrame,
    state: str = "All India",
    segment: str = "All Segments",
    horizon_years: int = 5,
    current_pcs: int | None = None,
) -> pd.DataFrame:
    """Project annual EV registrations using a damped-growth logistic trajectory."""
    df = monthly_df.copy()
    if state != "All India":
        df = df[df["State"] == state]
    if segment != "All Segments":
        df = df[df["Vehicle_Category"] == segment]

    hist = (
        df.groupby("Year", as_index=False)["EV_Sales_Quantity"]
        .sum()
        .sort_values("Year")
        .reset_index(drop=True)
    )
    if hist.empty:
        return pd.DataFrame(columns=["Year", "Registrations", "Scenario", "Required_PCS_1_to_40"])

    last_year = int(hist["Year"].max())
    last_val = float(hist.loc[hist["Year"] == last_year, "EV_Sales_Quantity"].iloc[0])

    yoy_rates = hist["EV_Sales_Quantity"].pct_change().dropna().tail(2).tolist()
    if yoy_rates:
        recent_rate = float(np.average(yoy_rates, weights=range(1, len(yoy_rates) + 1)))
    else:
        recent_rate = 0.20
    base_initial_g = float(np.clip(recent_rate, 0.12, 0.35))

    rows: list[dict[str, Any]] = []
    for _, r in hist.iterrows():
        rows.append(
            {
                "Year": int(r["Year"]),
                "Registrations": int(r["EV_Sales_Quantity"]),
                "Scenario": "Historical (VAHAN)",
                "Cumulative_Stock_Est": int(
                    hist.loc[hist["Year"] <= r["Year"], "EV_Sales_Quantity"].sum()
                ),
            }
        )

    scenarios = {
        "Conservative": (base_initial_g * 0.72, 0.84),
        "Base (PM E-DRIVE Trajectory)": (base_initial_g * 0.95, 0.87),
        "Accelerated (Policy + Battery Parity)": (min(0.42, base_initial_g * 1.25), 0.90),
    }

    hist_cum = int(hist["EV_Sales_Quantity"].sum())
    for scen_name, (g0, damping) in scenarios.items():
        val = last_val
        cum = hist_cum
        for step in range(1, horizon_years + 1):
            yr = last_year + step
            rate = max(0.08, g0 * (damping ** (step - 1)))
            val = val * (1.0 + rate)
            cum += int(round(val))
            rows.append(
                {
                    "Year": yr,
                    "Registrations": int(round(val)),
                    "Scenario": scen_name,
                    "Cumulative_Stock_Est": cum,
                }
            )

    out = pd.DataFrame(rows)
    out["Required_PCS_1_to_40"] = np.ceil(out["Cumulative_Stock_Est"] * 0.85 / 40.0).astype(int)
    if current_pcs is not None:
        out["Charger_Deficit_vs_Today"] = np.maximum(0, out["Required_PCS_1_to_40"] - current_pcs)
    return out


def compute_charging_gap_insights(state_summary_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize leading states, charging deserts, and tier distributions."""
    tier_counts = state_summary_df["Readiness_Tier"].value_counts().to_dict()
    top5_ev = state_summary_df.sort_values("Latest_Year_EV", ascending=False).head(5)
    top5_pcs = state_summary_df.sort_values("Public_Charging_Stations", ascending=False).head(5)
    worst_deserts = (
        state_summary_df[state_summary_df["Latest_Year_EV"] >= 20_000]
        .sort_values("Charging_Gap_Score", ascending=False)
        .head(6)
    )
    return {
        "tier_counts": tier_counts,
        "top5_ev_states": top5_ev["State"].tolist(),
        "top5_ev_share_pct": round(float(top5_ev["Share_of_India_EV_Pct"].sum()), 1),
        "top5_pcs_states": top5_pcs["State"].tolist(),
        "top5_pcs_share_pct": round(float(top5_pcs["Share_of_India_PCS_Pct"].sum()), 1),
        "priority_charging_deserts": worst_deserts[
            [
                "State",
                "Latest_Year_EV",
                "Public_Charging_Stations",
                "EVs_Per_Charger",
                "Charging_Gap_Score",
                "Additional_PCS_Needed",
            ]
        ].to_dict(orient="records"),
    }


def compute_city_disparity_insights(
    city_hubs_df: pd.DataFrame,
    charging_hubs_df: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze intra-state metro vs non-metro charging skew and connector distribution."""
    metro_cities = city_hubs_df[city_hubs_df["City_Tier"] == "Metro"]
    avg_metro_skew = round(float(metro_cities["PCS_Concentration_Index"].mean()), 2) if not metro_cities.empty else 1.0
    top_hub_cities = city_hubs_df.sort_values("Est_City_PCS", ascending=False).head(5)

    fast_hubs = charging_hubs_df[charging_hubs_df["Max_Power_kW"] >= 30.0]
    fast_hub_share_pct = round(len(fast_hubs) / max(1, len(charging_hubs_df)) * 100.0, 1)
    avg_public_tariff = round(float(charging_hubs_df["Tariff_INR_kWh"].mean()), 2)

    return {
        "cities_tracked": int(len(city_hubs_df)),
        "avg_metro_pcs_skew": avg_metro_skew,
        "top_pcs_cities": top_hub_cities["City"].tolist(),
        "fast_hub_share_pct": fast_hub_share_pct,
        "avg_hub_tariff_inr": avg_public_tariff,
    }


def search_charging_hubs(
    charging_hubs_df: pd.DataFrame,
    state: str = "All India",
    city: str = "All Cities",
    pin_query: str = "",
    min_kw: float = 0.0,
) -> pd.DataFrame:
    """Filter curated charging hubs by state, city, PIN prefix/substring, and kW power."""
    df = charging_hubs_df.copy()
    if state and state != "All India":
        df = df[df["State"] == state]
    if city and city != "All Cities":
        df = df[df["City"] == city]
    if pin_query and pin_query.strip():
        q = pin_query.strip().lower()
        df = df[
            df["PIN_Code"].astype(str).str.lower().str.contains(q, na=False)
            | df["Hub_Name"].str.lower().str.contains(q, na=False)
            | df["City"].str.lower().str.contains(q, na=False)
            | df["Operator"].str.lower().str.contains(q, na=False)
        ]
    if min_kw > 0:
        df = df[df["Max_Power_kW"] >= min_kw]
    return df.sort_values(["Max_Power_kW", "Charger_Guns"], ascending=False).reset_index(drop=True)
