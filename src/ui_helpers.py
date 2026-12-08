"""Shared Streamlit cached loaders and Indian number formatting utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.analytics.metrics import compute_national_kpis
from src.etl.pipeline import load_metadata, load_processed_tables


@st.cache_data(ttl="30m", max_entries=10)
def get_datasets() -> dict[str, pd.DataFrame]:
    """Load processed EV datasets from Parquet/ETL pipeline."""
    return load_processed_tables()


@st.cache_data(ttl="30m", max_entries=10)
def get_pipeline_meta() -> dict[str, Any]:
    """Load ETL run metadata."""
    return load_metadata()


@st.cache_data(ttl="30m", max_entries=10)
def get_national_kpis() -> dict[str, Any]:
    """Compute cached top-level national EV KPIs."""
    data = get_datasets()
    return compute_national_kpis(data["monthly"], data["states"], data["brands"])


def fmt_indian_units(value: float | int) -> str:
    """Format vehicle counts using Indian Lakh/Crore shorthand where helpful."""
    num = float(value)
    if abs(num) >= 10_000_000:
        return f"{num / 10_000_000:.2f} Cr"
    if abs(num) >= 100_000:
        return f"{num / 100_000:.2f} L"
    if abs(num) >= 1_000:
        return f"{num:,.0f}"
    return f"{int(round(num))}"


def fmt_inr(value: float | int) -> str:
    """Format INR currency with Indian comma grouping (e.g. ₹1,45,000)."""
    neg = value < 0
    n = int(round(abs(float(value))))
    s = str(n)
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    return f"-₹{formatted}" if neg else f"₹{formatted}"
