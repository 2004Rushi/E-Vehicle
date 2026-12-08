"""Unit tests for ETL, connectors, SQLite persistence, city disparity & analytics."""

from __future__ import annotations

import io
import sqlite3
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.analytics.metrics import (
    compute_brand_leaderboard,
    compute_charging_gap_insights,
    compute_city_disparity_insights,
    compute_national_kpis,
    forecast_ev_adoption,
    search_charging_hubs,
)
from src.etl.connectors import download_kaggle_dataset, fetch_ogd_india_resource
from src.etl.pipeline import (
    DB_PATH,
    get_lifestyle_scenario,
    list_lifestyle_scenarios,
    list_rwa_proposals,
    load_processed_tables,
    run_etl_pipeline,
    save_lifestyle_scenario,
    save_rwa_proposal,
)
from src.etl.schema import canonicalize_state, normalize_kaggle_ev_dataframe


def test_canonicalize_state_aliases() -> None:
    assert canonicalize_state("NCT of Delhi") == "Delhi"
    assert canonicalize_state("orissa") == "Odisha"
    assert canonicalize_state("Jammu & Kashmir") == "Jammu and Kashmir"
    assert canonicalize_state("uttaranchal") == "Uttarakhand"


def test_normalize_kaggle_ev_dataframe() -> None:
    sample = pd.DataFrame(
        [
            {
                "Year": 2024,
                "Month_Name": "oct",
                "Date": "10/01/2024",
                "State": "Orissa",
                "Vehicle_Class": "Motor Car",
                "Vehicle_Category": "4-Wheelers",
                "Vehicle_Type": "Electric",
                "EV_Sales_Quantity": 450,
            },
            {
                "Year": 2024,
                "Month_Name": "nov",
                "Date": "11/01/2024",
                "State": "NCT of Delhi",
                "Vehicle_Class": "M-Cycle/Scooter",
                "Vehicle_Category": "2-Wheelers",
                "Vehicle_Type": "Electric",
                "EV_Sales_Quantity": 3200,
            },
        ]
    )
    norm = normalize_kaggle_ev_dataframe(sample)
    assert list(norm["state"]) == ["Odisha", "Delhi"]
    assert list(norm["segment"]) == ["4W", "2W"]
    assert list(norm["month"]) == [10, 11]
    assert int(norm["ev_registrations"].sum()) == 3650


def test_etl_reconciled_totals_and_sqlite_tables(tmp_path: Path) -> None:
    meta = run_etl_pipeline(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        db_path=tmp_path / "ev.db",
    )
    assert meta["states_covered"] == 36
    assert meta["cities_covered"] == 30
    assert meta["total_pcs_india"] == 29277
    assert meta["latest_year_ev_total"] == 2_270_425

    with sqlite3.connect(tmp_path / "ev.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM state_ev_summary").fetchone()[0] == 36
        assert conn.execute("SELECT COUNT(*) FROM city_ev_hubs").fetchone()[0] == 30
        assert conn.execute("SELECT COUNT(*) FROM charging_hubs_directory").fetchone()[0] >= 35


def test_sqlite_scenario_and_rwa_persistence(tmp_path: Path) -> None:
    db = tmp_path / "persist.db"
    sid = save_lifestyle_scenario(
        "Test Pune 4W",
        {"state": "Maharashtra", "city": "Pune", "housing_type": "Independent House / Villa", "usage_profile": "4W", "daily_km": 35, "budget_lakhs": 15.0},
        {"verdict": "High", "readiness_score": 88.0, "top_pick": {"Model": "Tata Punch.ev LR (35 kWh)"}, "financials": {"net_5yr_savings_inr": 250000, "month1_cashflow_delta_inr": 1500}},
        db_path=db,
    )
    assert len(sid) == 8
    df_s = list_lifestyle_scenarios(limit=5, db_path=db)
    assert len(df_s) == 1
    assert get_lifestyle_scenario(sid, db_path=db)["profile"]["city"] == "Pune"

    pid = save_rwa_proposal(
        "Greenview RWA",
        "Karnataka",
        150,
        {"recommended_charging_points": 8, "total_capex_inr": 120000, "recommended_resident_tariff_inr": 6.0},
        db_path=db,
    )
    assert len(pid) == 8
    assert len(list_rwa_proposals(limit=5, db_path=db)) == 1


def test_connectors_validation_and_mocked_download(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        download_kaggle_dataset("owner/ds", tmp_path, username="", api_key="")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("EV_Dataset.csv", "Year,State,EV_Sales_Quantity\n2025,Delhi,100\n")
    mock_resp = MagicMock()
    mock_resp.content = buf.getvalue()
    mock_resp.raise_for_status = MagicMock()

    with patch("src.etl.connectors.requests.get", return_value=mock_resp):
        files = download_kaggle_dataset("owner/ds", tmp_path, username="u", api_key="k")
        assert len(files) == 1
        assert files[0].exists()

    ogd_resp = MagicMock()
    ogd_resp.json.return_value = {"title": "VAHAN Test", "total": 1, "records": [{"state": "Delhi", "count": 42}]}
    ogd_resp.raise_for_status = MagicMock()
    with patch("src.etl.connectors.requests.get", return_value=ogd_resp):
        df, meta = fetch_ogd_india_resource("abc-123", api_key="key-123")
        assert len(df) == 1
        assert meta["title"] == "VAHAN Test"


def test_analytics_kpis_brands_city_and_hub_search() -> None:
    if not DB_PATH.exists():
        run_etl_pipeline()
    tables = load_processed_tables()

    kpis = compute_national_kpis(tables["monthly"], tables["states"], tables["brands"])
    assert kpis["latest_year"] == 2025
    assert kpis["latest_year_ev_total"] == 2_270_425
    assert kpis["total_pcs"] == 29_277
    assert kpis["top_volume_state"] == "Uttar Pradesh"
    assert kpis["top_infra_state"] == "Karnataka"

    b2w = compute_brand_leaderboard(tables["brands"], segment="2W", year=2025)
    assert b2w["leader"] == "TVS Motor (iQube)"
    assert 0 < b2w["hhi"] <= 10_000

    fc = forecast_ev_adoption(tables["monthly"], state="All India", horizon_years=5)
    assert set(range(2026, 2031)).issubset(set(fc["Year"].unique()))

    gaps = compute_charging_gap_insights(tables["states"])
    assert len(gaps["priority_charging_deserts"]) > 0

    city_ins = compute_city_disparity_insights(tables["cities"], tables["charging_hubs"])
    assert city_ins["cities_tracked"] == 30
    assert city_ins["avg_metro_pcs_skew"] > 1.0

    blr_hubs = search_charging_hubs(tables["charging_hubs"], state="Karnataka", pin_query="560")
    assert len(blr_hubs) >= 3
