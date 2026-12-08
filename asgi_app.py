"""Production ASGI entry point combining Streamlit UI with Starlette REST API v2 endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import streamlit as st
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.analytics.metrics import (
    compute_brand_leaderboard,
    compute_national_kpis,
    forecast_ev_adoption,
    search_charging_hubs,
)
from src.etl.pipeline import (
    list_lifestyle_scenarios,
    load_metadata,
    load_processed_tables,
    save_lifestyle_scenario,
)
from src.lifestyle.advisor import (
    HOUSING_TYPES,
    USAGE_PROFILES,
    LifestyleProfile,
    recommend_ev_lifestyle,
)

APP_SCRIPT = str(Path(__file__).resolve().parent / "streamlit_app.py")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add baseline HTTP security headers across UI and API responses."""

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response


@asynccontextmanager
async def lifespan(app):
    """Ensure processed datasets and SQLite warehouse are ready on server startup."""
    tables = load_processed_tables()
    yield {"tables": tables, "ready": True}


def _get_tables(request):
    state = getattr(request.app, "state", None)
    if isinstance(state, dict) and "tables" in state:
        return state["tables"]
    if state is not None and hasattr(state, "tables"):
        return state.tables
    return load_processed_tables()


async def api_health(request):
    meta = load_metadata()
    return JSONResponse(
        {
            "status": "ok",
            "service": "bharat-ev-pulse",
            "states_covered": meta["states_covered"],
            "cities_covered": meta.get("cities_covered", 30),
            "total_pcs_india": meta["total_pcs_india"],
            "latest_year_ev_total": meta["latest_year_ev_total"],
        }
    )


async def api_kpis(request):
    tables = _get_tables(request)
    kpis = compute_national_kpis(tables["monthly"], tables["states"], tables["brands"])
    return JSONResponse(kpis)


async def api_states(request):
    tables = _get_tables(request)
    df = tables["states"].copy()
    region = request.query_params.get("region")
    tier = request.query_params.get("tier")
    if region:
        df = df[df["Region"].str.lower() == region.lower()]
    if tier:
        df = df[df["Readiness_Tier"].str.lower() == tier.lower()]
    return JSONResponse({"count": len(df), "states": df.to_dict(orient="records")})


async def api_cities(request):
    tables = _get_tables(request)
    df = tables["cities"].copy()
    state = request.query_params.get("state")
    if state:
        df = df[df["State"].str.lower() == state.lower()]
    return JSONResponse({"count": len(df), "cities": df.to_dict(orient="records")})


async def api_charging_hubs(request):
    tables = _get_tables(request)
    state = request.query_params.get("state", "All India")
    city = request.query_params.get("city", "All Cities")
    pin_query = request.query_params.get("pin", "")
    min_kw = float(request.query_params.get("min_kw", "0"))
    df = search_charging_hubs(
        tables["charging_hubs"],
        state=state,
        city=city,
        pin_query=pin_query,
        min_kw=min_kw,
    )
    return JSONResponse({"count": len(df), "hubs": df.to_dict(orient="records")})


async def api_brands(request):
    tables = _get_tables(request)
    segment = request.query_params.get("segment", "2W")
    year = int(request.query_params.get("year", "2025"))
    state = request.query_params.get("state", "All India")
    res = compute_brand_leaderboard(tables["brands"], segment=segment, year=year, state=state)
    return JSONResponse(
        {
            "segment": segment,
            "year": year,
            "state": state,
            "total_units": res["total_units"],
            "hhi": res["hhi"],
            "concentration_label": res["concentration_label"],
            "leader": res["leader"],
            "leader_share_pct": res["leader_share_pct"],
            "leaderboard": res["leaderboard"].to_dict(orient="records"),
        }
    )


async def api_forecast(request):
    tables = _get_tables(request)
    state = request.query_params.get("state", "All India")
    segment = request.query_params.get("segment", "All Segments")
    horizon = int(request.query_params.get("horizon", "5"))
    fc = forecast_ev_adoption(
        tables["monthly"], state=state, segment=segment, horizon_years=horizon
    )
    return JSONResponse({"state": state, "segment": segment, "forecast": fc.to_dict(orient="records")})


def _profile_from_payload(payload: dict) -> LifestyleProfile:
    return LifestyleProfile(
        state=payload.get("state", "Maharashtra"),
        city=payload.get("city", ""),
        housing_type=payload.get("housing_type", HOUSING_TYPES[0]),
        usage_profile=payload.get("usage_profile", USAGE_PROFILES[0]),
        daily_km=float(payload.get("daily_km", 30.0)),
        intercity_trips_per_month=int(payload.get("intercity_trips_per_month", 1)),
        budget_lakhs=float(payload.get("budget_lakhs", 1.5)),
        has_rooftop_solar=bool(payload.get("has_rooftop_solar", False)),
        household_baseline_kwh=float(payload.get("household_baseline_kwh", 220.0)),
        use_dedicated_ev_meter=bool(payload.get("use_dedicated_ev_meter", False)),
        use_baas_or_swap=bool(payload.get("use_baas_or_swap", False)),
        finance_with_loan=bool(payload.get("finance_with_loan", True)),
        down_payment_pct=float(payload.get("down_payment_pct", 20.0)),
        loan_interest_pct=float(payload.get("loan_interest_pct", 9.5)),
        loan_tenure_months=int(payload.get("loan_tenure_months", 48)),
    )


async def api_lifestyle_recommend(request):
    tables = _get_tables(request)
    payload = await request.json()
    profile = _profile_from_payload(payload)
    advice = recommend_ev_lifestyle(
        profile, tables["states"], tables["models"], tables["brands"], city_hubs_df=tables["cities"]
    )
    return JSONResponse(
        {
            "verdict": advice["verdict"],
            "readiness_score": advice["readiness_score"],
            "segment": advice["segment"],
            "top_pick": advice["top_pick"],
            "slab_analysis": advice["slab_analysis"],
            "financials": advice["financials"],
            "state_context": advice["state_context"],
            "action_steps": advice["action_steps"],
            "recommendations": advice["recommendations"].to_dict(orient="records"),
        }
    )


async def api_scenarios(request):
    tables = _get_tables(request)
    if request.method == "GET":
        df = list_lifestyle_scenarios(limit=25)
        rows = df.drop(columns=["payload_json"], errors="ignore").to_dict(orient="records") if not df.empty else []
        return JSONResponse({"count": len(rows), "scenarios": rows})

    payload = await request.json()
    profile = _profile_from_payload(payload)
    advice = recommend_ev_lifestyle(
        profile, tables["states"], tables["models"], tables["brands"], city_hubs_df=tables["cities"]
    )
    sid = save_lifestyle_scenario(
        payload.get("label", f"{profile.state} EV Scenario"),
        payload,
        advice,
    )
    return JSONResponse({"scenario_id": sid, "top_model": advice["top_pick"]["Model"]}, status_code=201)


api_routes = [
    Route("/api/v1/health", api_health, methods=["GET"]),
    Route("/api/v1/kpis", api_kpis, methods=["GET"]),
    Route("/api/v1/states", api_states, methods=["GET"]),
    Route("/api/v1/cities", api_cities, methods=["GET"]),
    Route("/api/v1/charging-hubs", api_charging_hubs, methods=["GET"]),
    Route("/api/v1/brands", api_brands, methods=["GET"]),
    Route("/api/v1/forecast", api_forecast, methods=["GET"]),
    Route("/api/v1/lifestyle/recommend", api_lifestyle_recommend, methods=["POST"]),
    Route("/api/v1/scenarios", api_scenarios, methods=["GET", "POST"]),
]

app = st.App(
    APP_SCRIPT,
    routes=api_routes,
    middleware=[Middleware(SecurityHeadersMiddleware)],
    lifespan=lifespan,
)

if __name__ == "__main__":
    app.run(config={"server.port": 8501, "server.address": "0.0.0.0"})
