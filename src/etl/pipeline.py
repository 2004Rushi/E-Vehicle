"""End-to-end ETL pipeline: Kaggle/VAHAN/MoP ingestion -> Parquet + SQLite warehouse + saved user plans."""

from __future__ import annotations

import argparse
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.etl.connectors import download_kaggle_dataset
from src.etl.schema import (
    canonicalize_state,
    normalize_kaggle_ev_dataframe,
    normalize_vahan_state_dataframe,
)
from src.etl.seed_data import generate_raw_seed_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "ev_india.db"


def _ensure_seed_files(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    expected = {
        "ev_sales_monthly": raw_dir / "kaggle_vahan_ev_sales_india.csv",
        "brand_sales": raw_dir / "vahan_ev_brand_sales_india.csv",
        "state_policies": raw_dir / "india_state_ev_policies_pcs.csv",
        "city_hubs": raw_dir / "india_city_ev_hubs.csv",
        "charging_hubs": raw_dir / "india_charging_hubs_directory.csv",
        "ev_models": raw_dir / "india_ev_models_catalog.csv",
        "corridors": raw_dir / "india_ev_highway_corridors.csv",
    }
    if not all(p.exists() for p in expected.values()):
        return generate_raw_seed_datasets(raw_dir)
    return expected


def compute_state_summary(
    monthly_df: pd.DataFrame,
    policies_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate monthly registrations and join with MoP/BEE charging stations & state policies."""
    annual = (
        monthly_df.groupby(["State", "Year"], as_index=False)["EV_Sales_Quantity"]
        .sum()
        .pivot(index="State", columns="Year", values="EV_Sales_Quantity")
        .fillna(0)
        .astype(int)
    )
    annual.columns = [f"EV_{col}" for col in annual.columns]
    annual = annual.reset_index()

    cumulative = (
        monthly_df.groupby("State", as_index=False)["EV_Sales_Quantity"]
        .sum()
        .rename(columns={"EV_Sales_Quantity": "Cumulative_EV_2020_2025"})
    )

    latest_year = int(monthly_df["Year"].max())
    seg_2025 = (
        monthly_df[monthly_df["Year"] == latest_year]
        .pivot_table(
            index="State",
            columns="Vehicle_Category",
            values="EV_Sales_Quantity",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ("2W", "3W", "4W", "e-CV & Bus"):
        if col not in seg_2025.columns:
            seg_2025[col] = 0
    seg_2025 = seg_2025.rename(
        columns={
            "2W": "Latest_2W",
            "3W": "Latest_3W",
            "4W": "Latest_4W",
            "e-CV & Bus": "Latest_eCV_Bus",
        }
    )

    merged = (
        policies_df.merge(cumulative, on="State", how="left")
        .merge(annual, on="State", how="left")
        .merge(seg_2025, on="State", how="left")
    )

    prev_year = latest_year - 1 if f"EV_{latest_year - 1}" in merged.columns else latest_year
    merged["Latest_Year_EV"] = merged[f"EV_{latest_year}"].fillna(0).astype(int)
    merged["Prev_Year_EV"] = merged[f"EV_{prev_year}"].fillna(0).astype(int)
    merged["YoY_Growth_Pct"] = np.where(
        merged["Prev_Year_EV"] > 0,
        ((merged["Latest_Year_EV"] - merged["Prev_Year_EV"]) / merged["Prev_Year_EV"]) * 100.0,
        0.0,
    ).round(1)

    if "EV_2021" in merged.columns and latest_year > 2021:
        span = latest_year - 2021
        merged["CAGR_2021_Latest_Pct"] = np.where(
            merged["EV_2021"] > 0,
            ((merged["Latest_Year_EV"] / merged["EV_2021"]) ** (1.0 / span) - 1.0) * 100.0,
            0.0,
        ).round(1)
    else:
        merged["CAGR_2021_Latest_Pct"] = merged["YoY_Growth_Pct"]

    pcs = merged["Public_Charging_Stations"].replace(0, np.nan)
    merged["EVs_Per_Charger"] = (merged["Cumulative_EV_2020_2025"] / pcs).fillna(0).round(1)
    merged["Chargers_Per_1000_EVs"] = (
        (merged["Public_Charging_Stations"] / merged["Cumulative_EV_2020_2025"].replace(0, np.nan)) * 1000.0
    ).fillna(0).round(2)
    merged["Chargers_Per_100km_Highway"] = (
        (merged["Public_Charging_Stations"] / merged["Highway_Corridor_KM"].replace(0, np.nan)) * 100.0
    ).fillna(0).round(1)

    strain_norm = np.clip(merged["EVs_Per_Charger"] / 500.0, 0.0, 1.0)
    hw_norm = 1.0 - np.clip(merged["Chargers_Per_100km_Highway"] / 200.0, 0.0, 1.0)
    dc_norm = 1.0 - np.clip(merged["Fast_DC_Share_Pct"] / 45.0, 0.0, 1.0)
    merged["Charging_Gap_Score"] = ((0.55 * strain_norm + 0.25 * hw_norm + 0.20 * dc_norm) * 100.0).round(1)

    merged["Target_PCS_1_to_40"] = np.ceil(merged["Cumulative_EV_2020_2025"] / 40.0).astype(int)
    merged["Additional_PCS_Needed"] = np.maximum(
        0, merged["Target_PCS_1_to_40"] - merged["Public_Charging_Stations"]
    ).astype(int)

    def _classify_quadrant(row: pd.Series) -> str:
        high_ev = row["Latest_Year_EV"] >= 75_000
        low_gap = row["Charging_Gap_Score"] <= 45.0
        if high_ev and low_gap:
            return "EV Leader (Strong Infra)"
        if high_ev and not low_gap:
            return "High-Adoption Charging Gap"
        if not high_ev and row["Charging_Gap_Score"] <= 52.0:
            return "Infra-Ready Emerging"
        return "Under-Served Growth Zone"

    merged["Readiness_Tier"] = merged.apply(_classify_quadrant, axis=1)
    merged["Share_of_India_EV_Pct"] = (
        merged["Latest_Year_EV"] / max(1, merged["Latest_Year_EV"].sum()) * 100.0
    ).round(2)
    merged["Share_of_India_PCS_Pct"] = (
        merged["Public_Charging_Stations"] / max(1, merged["Public_Charging_Stations"].sum()) * 100.0
    ).round(2)

    return merged.sort_values("Latest_Year_EV", ascending=False).reset_index(drop=True)


def enrich_city_hubs(cities_df: pd.DataFrame, state_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Join city RTO hubs with parent state EV volume and PCS totals."""
    st_sub = state_summary_df[
        [
            "State",
            "Region",
            "Latest_Year_EV",
            "Cumulative_EV_2020_2025",
            "Public_Charging_Stations",
            "Fast_DC_Share_Pct",
            "Charging_Gap_Score",
        ]
    ].rename(
        columns={
            "Latest_Year_EV": "State_EV_2025",
            "Public_Charging_Stations": "State_PCS",
        }
    )
    out = cities_df.merge(st_sub, on="State", how="left")
    out["Est_City_EV_2025"] = (out["State_EV_2025"] * out["Share_of_State_EVs"]).round().astype(int)
    out["Est_City_PCS"] = np.maximum(1, (out["State_PCS"] * out["Share_of_State_PCS"]).round().astype(int))
    out["Est_City_Cum_EV"] = (out["Cumulative_EV_2020_2025"] * out["Share_of_State_EVs"]).round().astype(int)
    out["City_EVs_Per_PCS"] = (out["Est_City_Cum_EV"] / out["Est_City_PCS"].replace(0, 1)).round(1)
    out["PCS_Concentration_Index"] = (
        out["Share_of_State_PCS"] / out["Share_of_State_EVs"].replace(0, 0.01)
    ).round(2)
    return out.sort_values("Est_City_EV_2025", ascending=False).reset_index(drop=True)


def _ensure_user_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS saved_lifestyle_scenarios (
            scenario_id TEXT PRIMARY KEY,
            created_utc TEXT NOT NULL,
            label TEXT NOT NULL,
            state TEXT NOT NULL,
            city TEXT,
            housing_type TEXT NOT NULL,
            usage_profile TEXT NOT NULL,
            daily_km REAL NOT NULL,
            budget_lakhs REAL NOT NULL,
            has_solar INTEGER NOT NULL,
            top_model TEXT NOT NULL,
            readiness_score REAL NOT NULL,
            net_5yr_savings_inr INTEGER NOT NULL,
            month1_cashflow_delta_inr INTEGER NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS saved_rwa_proposals (
            proposal_id TEXT PRIMARY KEY,
            created_utc TEXT NOT NULL,
            society_name TEXT NOT NULL,
            state TEXT NOT NULL,
            total_apartments INTEGER NOT NULL,
            recommended_points INTEGER NOT NULL,
            total_capex_inr INTEGER NOT NULL,
            resident_tariff_inr REAL NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )


def save_lifestyle_scenario(
    label: str,
    profile_dict: dict[str, Any],
    advice_dict: dict[str, Any],
    db_path: Path = DB_PATH,
) -> str:
    """Persist a personalized Indian EV lifestyle calculation in SQLite and return its ID."""
    scenario_id = uuid.uuid4().hex[:8]
    created_utc = datetime.now(timezone.utc).isoformat()
    fin = advice_dict["financials"]
    top_pick = advice_dict["top_pick"]
    payload = {"profile": profile_dict, "summary": {"verdict": advice_dict["verdict"], "financials": fin, "top_pick": top_pick}}

    with sqlite3.connect(db_path) as conn:
        _ensure_user_tables(conn)
        conn.execute(
            """
            INSERT INTO saved_lifestyle_scenarios (
                scenario_id, created_utc, label, state, city, housing_type, usage_profile,
                daily_km, budget_lakhs, has_solar, top_model, readiness_score,
                net_5yr_savings_inr, month1_cashflow_delta_inr, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_id,
                created_utc,
                label.strip() or f"{profile_dict['state']} EV Plan",
                profile_dict["state"],
                profile_dict.get("city", ""),
                profile_dict["housing_type"],
                profile_dict["usage_profile"],
                float(profile_dict["daily_km"]),
                float(profile_dict["budget_lakhs"]),
                1 if profile_dict.get("has_rooftop_solar") else 0,
                str(top_pick["Model"]),
                float(advice_dict["readiness_score"]),
                int(fin["net_5yr_savings_inr"]),
                int(fin["month1_cashflow_delta_inr"]),
                json.dumps(payload),
            ),
        )
    return scenario_id


def list_lifestyle_scenarios(limit: int = 25, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return recently saved EV lifestyle scenarios from SQLite."""
    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        _ensure_user_tables(conn)
        return pd.read_sql_query(
            """
            SELECT scenario_id, created_utc, label, state, city, housing_type, usage_profile,
                   daily_km, budget_lakhs, top_model, readiness_score,
                   net_5yr_savings_inr, month1_cashflow_delta_inr, payload_json
            FROM saved_lifestyle_scenarios
            ORDER BY created_utc DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )


def get_lifestyle_scenario(scenario_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Look up a single saved lifestyle scenario by its short ID."""
    if not db_path.exists() or not scenario_id:
        return None
    with sqlite3.connect(db_path) as conn:
        _ensure_user_tables(conn)
        row = conn.execute(
            "SELECT payload_json FROM saved_lifestyle_scenarios WHERE scenario_id = ?",
            (scenario_id.strip(),),
        ).fetchone()
    if not row:
        return None
    return json.loads(row[0])


def save_rwa_proposal(
    society_name: str,
    state: str,
    total_apartments: int,
    plan: dict[str, Any],
    db_path: Path = DB_PATH,
) -> str:
    """Persist an apartment RWA charging blueprint in SQLite."""
    proposal_id = uuid.uuid4().hex[:8]
    created_utc = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        _ensure_user_tables(conn)
        conn.execute(
            """
            INSERT INTO saved_rwa_proposals (
                proposal_id, created_utc, society_name, state, total_apartments,
                recommended_points, total_capex_inr, resident_tariff_inr, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proposal_id,
                created_utc,
                society_name.strip() or f"{state} RWA Society",
                state,
                int(total_apartments),
                int(plan["recommended_charging_points"]),
                int(plan["total_capex_inr"]),
                float(plan["recommended_resident_tariff_inr"]),
                json.dumps(plan),
            ),
        )
    return proposal_id


def list_rwa_proposals(limit: int = 20, db_path: Path = DB_PATH) -> pd.DataFrame:
    """List saved RWA society charging proposals."""
    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        _ensure_user_tables(conn)
        return pd.read_sql_query(
            """
            SELECT proposal_id, created_utc, society_name, state, total_apartments,
                   recommended_points, total_capex_inr, resident_tariff_inr
            FROM saved_rwa_proposals
            ORDER BY created_utc DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )


def run_etl_pipeline(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    db_path: Path = DB_PATH,
    extra_kaggle_csv: Path | None = None,
) -> dict[str, Any]:
    """Run the full ingestion, normalization, enrichment, and SQLite load pipeline."""
    raw_paths = _ensure_seed_files(raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    raw_monthly = pd.read_csv(raw_paths["ev_sales_monthly"])
    monthly_df = normalize_kaggle_ev_dataframe(raw_monthly)
    policies_df = pd.read_csv(raw_paths["state_policies"])
    policies_df["State"] = policies_df["State"].map(canonicalize_state)

    if extra_kaggle_csv and extra_kaggle_csv.exists():
        ext_raw = pd.read_csv(extra_kaggle_csv)
        try:
            ext_norm = normalize_kaggle_ev_dataframe(ext_raw)
        except ValueError:
            ext_norm = normalize_vahan_state_dataframe(ext_raw)
            ext_norm["month"] = 1
            ext_norm["month_name"] = "Jan"
            ext_norm["vehicle_class"] = "Imported"
            ext_norm["date"] = pd.to_datetime(
                dict(year=ext_norm["year"], month=1, day=1)
            ).dt.strftime("%Y-%m-%d")
        imported_years = set(ext_norm["year"].unique())
        monthly_df = pd.concat(
            [monthly_df[~monthly_df["year"].isin(imported_years)], ext_norm],
            ignore_index=True,
        )

    state_meta = policies_df[["State", "State_Code", "Region"]].drop_duplicates()
    monthly_df = monthly_df.merge(
        state_meta.rename(columns={"State": "state"}),
        on="state",
        how="left",
    )
    monthly_df["State_Code"] = monthly_df["State_Code"].fillna("IN")
    monthly_df["Region"] = monthly_df["Region"].fillna("Other")
    monthly_df = monthly_df.rename(
        columns={
            "year": "Year",
            "month": "Month",
            "month_name": "Month_Name",
            "date": "Date",
            "state": "State",
            "segment": "Vehicle_Category",
            "vehicle_class": "Vehicle_Class",
            "ev_registrations": "EV_Sales_Quantity",
        }
    )

    brand_df = pd.read_csv(raw_paths["brand_sales"])
    brand_df["State"] = brand_df["State"].map(canonicalize_state)
    cities_raw_df = pd.read_csv(raw_paths["city_hubs"])
    cities_raw_df["State"] = cities_raw_df["State"].map(canonicalize_state)
    charging_hubs_df = pd.read_csv(raw_paths["charging_hubs"])
    charging_hubs_df["State"] = charging_hubs_df["State"].map(canonicalize_state)
    models_df = pd.read_csv(raw_paths["ev_models"])
    corridors_df = pd.read_csv(raw_paths["corridors"])

    state_summary_df = compute_state_summary(monthly_df, policies_df)
    city_hubs_df = enrich_city_hubs(cities_raw_df, state_summary_df)

    # Save Parquet & CSV warehouse exports
    monthly_df.to_parquet(processed_dir / "ev_sales_monthly.parquet", index=False)
    brand_df.to_parquet(processed_dir / "brand_sales.parquet", index=False)
    state_summary_df.to_parquet(processed_dir / "state_summary.parquet", index=False)
    city_hubs_df.to_parquet(processed_dir / "city_hubs.parquet", index=False)
    charging_hubs_df.to_parquet(processed_dir / "charging_hubs.parquet", index=False)
    models_df.to_parquet(processed_dir / "ev_models.parquet", index=False)
    corridors_df.to_parquet(processed_dir / "corridors.parquet", index=False)
    state_summary_df.to_csv(processed_dir / "state_summary.csv", index=False)

    with sqlite3.connect(db_path) as conn:
        monthly_df.to_sql("ev_registrations_monthly", conn, if_exists="replace", index=False)
        brand_df.to_sql("ev_brand_sales", conn, if_exists="replace", index=False)
        state_summary_df.to_sql("state_ev_summary", conn, if_exists="replace", index=False)
        city_hubs_df.to_sql("city_ev_hubs", conn, if_exists="replace", index=False)
        charging_hubs_df.to_sql("charging_hubs_directory", conn, if_exists="replace", index=False)
        models_df.to_sql("ev_models_catalog", conn, if_exists="replace", index=False)
        corridors_df.to_sql("ev_highway_corridors", conn, if_exists="replace", index=False)
        _ensure_user_tables(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reg_state_year ON ev_registrations_monthly(State, Year)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_brand_seg_year ON ev_brand_sales(Segment, Year)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_city_state ON city_ev_hubs(State)")

    metadata = {
        "pipeline_run_utc": datetime.now(timezone.utc).isoformat(),
        "total_monthly_records": int(len(monthly_df)),
        "total_brand_records": int(len(brand_df)),
        "states_covered": int(state_summary_df["State"].nunique()),
        "cities_covered": int(city_hubs_df["City"].nunique()),
        "charging_hubs_listed": int(len(charging_hubs_df)),
        "years_covered": sorted(int(y) for y in monthly_df["Year"].unique()),
        "total_pcs_india": int(state_summary_df["Public_Charging_Stations"].sum()),
        "latest_year_ev_total": int(state_summary_df["Latest_Year_EV"].sum()),
        "sources": [
            "MoRTH VAHAN 4.0 Dashboard (2020-2025 EV Registrations by State, Segment & OEM)",
            "Ministry of Power / BEE / PIB State-wise Public Charging Stations (29,277 PCS)",
            "Kaggle 'Electric Vehicle Sales by State in India' Canonical Schema",
            "DISCOM EV Meter Tariffs (BSES/BESCOM/MSEDCL/TANGEDCO/GUJ), PM E-DRIVE & Battery Swap Networks",
        ],
    }
    (processed_dir / "pipeline_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def load_processed_tables(processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load processed parquet tables, automatically running the ETL pipeline if absent."""
    required = [
        processed_dir / "ev_sales_monthly.parquet",
        processed_dir / "brand_sales.parquet",
        processed_dir / "state_summary.parquet",
        processed_dir / "city_hubs.parquet",
        processed_dir / "charging_hubs.parquet",
        processed_dir / "ev_models.parquet",
        processed_dir / "corridors.parquet",
    ]
    if not all(p.exists() for p in required):
        run_etl_pipeline(processed_dir=processed_dir)

    return {
        "monthly": pd.read_parquet(processed_dir / "ev_sales_monthly.parquet"),
        "brands": pd.read_parquet(processed_dir / "brand_sales.parquet"),
        "states": pd.read_parquet(processed_dir / "state_summary.parquet"),
        "cities": pd.read_parquet(processed_dir / "city_hubs.parquet"),
        "charging_hubs": pd.read_parquet(processed_dir / "charging_hubs.parquet"),
        "models": pd.read_parquet(processed_dir / "ev_models.parquet"),
        "corridors": pd.read_parquet(processed_dir / "corridors.parquet"),
    }


def load_metadata(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Load pipeline run metadata JSON."""
    meta_path = processed_dir / "pipeline_metadata.json"
    if not meta_path.exists():
        return run_etl_pipeline(processed_dir=processed_dir)
    return json.loads(meta_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BharatEV Pulse ETL Pipeline.")
    parser.add_argument(
        "--kaggle-csv",
        type=Path,
        default=None,
        help="Optional path to an external Kaggle or VAHAN CSV export to merge.",
    )
    parser.add_argument(
        "--kaggle-slug",
        type=str,
        default=None,
        help="Optional Kaggle dataset slug (<owner>/<dataset>) requiring KAGGLE_USERNAME & KAGGLE_KEY.",
    )
    args = parser.parse_args()

    extra_csv = args.kaggle_csv
    if args.kaggle_slug and extra_csv is None:
        files = download_kaggle_dataset(args.kaggle_slug, RAW_DIR)
        extra_csv = files[0]

    meta = run_etl_pipeline(extra_kaggle_csv=extra_csv)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
