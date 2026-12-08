"""Headless Streamlit AppTest (all 6 pages) and Starlette ASGI REST API v2 tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from starlette.requests import Request
from streamlit.testing.v1 import AppTest

import asgi_app

ENTRYPOINT = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_streamlit_all_pages_render_without_exceptions() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) >= 4

    for page_path in (
        "app_pages/state_leaders.py",
        "app_pages/brand_wars.py",
        "app_pages/charging_gaps.py",
        "app_pages/lifestyle_advisor.py",
        "app_pages/rwa_and_data.py",
    ):
        at.switch_page(page_path).run(timeout=20)
        assert not at.exception, f"Page {page_path} raised exception: {at.exception}"


def test_overview_map_switch_and_brand_wars_interaction() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=20).run()
    at.get_by_key("overview_map_engine").set_value("3D PyDeck").run(timeout=20)
    assert not at.exception

    at.switch_page("app_pages/brand_wars.py").run(timeout=20)
    at.get_by_key("bw_segment").set_value("4W").run(timeout=20)
    assert not at.exception
    assert at.metric[0].value == "Tata Motors"


def test_lifestyle_advisor_interactive_meter_and_solar() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=20).run()
    at.switch_page("app_pages/lifestyle_advisor.py").run(timeout=20)
    assert not at.exception

    at.get_by_key("la_state").select("Karnataka").run(timeout=20)
    at.get_by_key("la_ev_meter").set_value(True).run(timeout=20)
    at.get_by_key("la_solar").set_value(True).run(timeout=20)
    assert not at.exception
    assert len(at.metric) >= 5


def test_rwa_page_renders_metrics() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=20).run()
    at.switch_page("app_pages/rwa_and_data.py").run(timeout=20)
    assert not at.exception
    assert len(at.metric) >= 4


def _make_request(method: str = "GET", query_string: bytes = b"", body: bytes = b"") -> Request:
    scope = {
        "type": "http",
        "method": method,
        "path": "/",
        "query_string": query_string,
        "headers": [(b"content-type", b"application/json")],
        "app": asgi_app.app,
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def test_asgi_rest_api_v2_endpoints() -> None:
    health_resp = asyncio.run(asgi_app.api_health(_make_request()))
    assert health_resp.status_code == 200
    health_data = json.loads(health_resp.body)
    assert health_data["status"] == "ok"
    assert health_data["total_pcs_india"] == 29277
    assert health_data["cities_covered"] == 30

    kpis_resp = asyncio.run(asgi_app.api_kpis(_make_request()))
    assert kpis_resp.status_code == 200
    assert json.loads(kpis_resp.body)["latest_year_ev_total"] == 2_270_425

    cities_resp = asyncio.run(asgi_app.api_cities(_make_request(query_string=b"state=Karnataka")))
    assert json.loads(cities_resp.body)["count"] == 2

    hubs_resp = asyncio.run(asgi_app.api_charging_hubs(_make_request(query_string=b"pin=560")))
    assert json.loads(hubs_resp.body)["count"] >= 3

    brands_resp = asyncio.run(asgi_app.api_brands(_make_request(query_string=b"segment=4W&year=2025")))
    assert json.loads(brands_resp.body)["leader"] == "Tata Motors"

    rec_payload = json.dumps(
        {
            "state": "Delhi",
            "city": "Delhi (NCT)",
            "housing_type": "Independent House / Villa",
            "usage_profile": "Family All-Rounder + Weekend Highway (4W)",
            "daily_km": 40,
            "intercity_trips_per_month": 1,
            "budget_lakhs": 15.0,
            "household_baseline_kwh": 190,
            "use_dedicated_ev_meter": True,
            "finance_with_loan": True,
        }
    ).encode("utf-8")
    rec_resp = asyncio.run(asgi_app.api_lifestyle_recommend(_make_request("POST", body=rec_payload)))
    assert rec_resp.status_code == 200
    rec_data = json.loads(rec_resp.body)
    assert rec_data["segment"] == "4W"
    assert rec_data["financials"]["ev_emi_inr"] > 0

    post_scen = asyncio.run(asgi_app.api_scenarios(_make_request("POST", body=rec_payload)))
    assert post_scen.status_code == 201
    get_scen = asyncio.run(asgi_app.api_scenarios(_make_request("GET")))
    assert json.loads(get_scen.body)["count"] >= 1
