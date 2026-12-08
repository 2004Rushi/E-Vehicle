"""Schema contracts and normalization helpers for Kaggle, VAHAN, and OGD EV datasets."""

from __future__ import annotations

import re
from typing import Final

import pandas as pd

# Canonical names for all 28 States and 8 Union Territories of India
CANONICAL_STATES: Final[dict[str, str]] = {
    "andaman and nicobar": "Andaman and Nicobar Islands",
    "andaman & nicobar": "Andaman and Nicobar Islands",
    "andaman and nicobar islands": "Andaman and Nicobar Islands",
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chandigarh": "Chandigarh",
    "chhattisgarh": "Chhattisgarh",
    "chattisgarh": "Chhattisgarh",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra & nagar haveli and daman & diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dnh & dd": "Dadra and Nagar Haveli and Daman and Diu",
    "delhi": "Delhi",
    "nct of delhi": "Delhi",
    "new delhi": "Delhi",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "jammu & kashmir": "Jammu and Kashmir",
    "jammu and kashmir": "Jammu and Kashmir",
    "j&k": "Jammu and Kashmir",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "ladakh": "Ladakh",
    "lakshadweep": "Lakshadweep",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "orissa": "Odisha",
    "puducherry": "Puducherry",
    "pondicherry": "Puducherry",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "tamilnadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "uttaranchal": "Uttarakhand",
    "west bengal": "West Bengal",
}

VEHICLE_CATEGORY_MAP: Final[dict[str, str]] = {
    "2-wheelers": "2W",
    "2w": "2W",
    "two-wheeler": "2W",
    "two wheeler": "2W",
    "two-wheelers": "2W",
    "m-cycle/scooter": "2W",
    "moped": "2W",
    "3-wheelers": "3W",
    "3w": "3W",
    "three-wheeler": "3W",
    "three wheeler": "3W",
    "three-wheelers": "3W",
    "e-rickshaw": "3W",
    "e-rickshaw(p)": "3W",
    "e-rickshaw with cart (g)": "3W",
    "4-wheelers": "4W",
    "4w": "4W",
    "four-wheeler": "4W",
    "four wheeler": "4W",
    "motor car": "4W",
    "motor cab": "4W",
    "maxi cab": "4W",
    "bus": "e-CV & Bus",
    "buses": "e-CV & Bus",
    "goods carrier": "e-CV & Bus",
    "e-cv & bus": "e-CV & Bus",
    "others": "e-CV & Bus",
}

MONTH_MAP: Final[dict[str, int]] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def canonicalize_state(raw_state: str) -> str:
    """Normalize Kaggle/VAHAN state names into canonical Indian State/UT names."""
    if raw_state is None or (isinstance(raw_state, float) and pd.isna(raw_state)):
        return "Unknown"
    cleaned = re.sub(r"\s+", " ", str(raw_state).strip().lower())
    cleaned = cleaned.replace("state of ", "").strip()
    return CANONICAL_STATES.get(cleaned, str(raw_state).strip().title())


def map_vehicle_segment(raw_cat: str, raw_class: str = "") -> str:
    """Map Kaggle/VAHAN Vehicle_Category or Vehicle_Class to standard 4 segments."""
    for candidate in (raw_cat, raw_class):
        if candidate is None or (isinstance(candidate, float) and pd.isna(candidate)):
            continue
        key = str(candidate).strip().lower()
        if key in VEHICLE_CATEGORY_MAP:
            return VEHICLE_CATEGORY_MAP[key]
        if "two" in key or "2w" in key or "scooter" in key or "cycle" in key:
            return "2W"
        if "three" in key or "3w" in key or "rickshaw" in key:
            return "3W"
        if "car" in key or "4w" in key or "cab" in key or "four" in key or "suv" in key:
            return "4W"
        if "bus" in key or "goods" in key or "cv" in key or "truck" in key:
            return "e-CV & Bus"
    return "e-CV & Bus"


def normalize_kaggle_ev_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a Kaggle 'Electric Vehicle Sales by State in India' CSV."""
    col_lookup = {c.strip().lower(): c for c in df.columns}
    required_aliases = {
        "year": ["year"],
        "state": ["state", "state_name", "st_name"],
        "qty": ["ev_sales_quantity", "ev_sales", "sales", "registrations", "count", "quantity"],
    }

    resolved: dict[str, str] = {}
    for target, candidates in required_aliases.items():
        match = next((col_lookup[c] for c in candidates if c in col_lookup), None)
        if not match:
            raise ValueError(
                f"Missing required column for '{target}'. Expected one of {candidates}, got {list(df.columns)}."
            )
        resolved[target] = match

    out = pd.DataFrame()
    out["year"] = pd.to_numeric(df[resolved["year"]], errors="coerce").astype("Int64")
    out["state"] = df[resolved["state"]].map(canonicalize_state)
    out["ev_registrations"] = (
        pd.to_numeric(df[resolved["qty"]], errors="coerce").fillna(0).clip(lower=0).astype(int)
    )

    month_col = col_lookup.get("month_name") or col_lookup.get("month")
    date_col = col_lookup.get("date")
    if month_col:
        out["month"] = (
            df[month_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(lambda m: MONTH_MAP.get(m, pd.to_numeric(m, errors="coerce")))
        )
    elif date_col:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        out["month"] = parsed.dt.month
    else:
        out["month"] = 1

    out["month"] = pd.to_numeric(out["month"], errors="coerce").fillna(1).astype(int).clip(1, 12)
    out["month_name"] = out["month"].map(
        {
            1: "Jan",
            2: "Feb",
            3: "Mar",
            4: "Apr",
            5: "May",
            6: "Jun",
            7: "Jul",
            8: "Aug",
            9: "Sep",
            10: "Oct",
            11: "Nov",
            12: "Dec",
        }
    )

    cat_col = col_lookup.get("vehicle_category") or col_lookup.get("category") or col_lookup.get("segment")
    cls_col = col_lookup.get("vehicle_class") or col_lookup.get("class")
    cat_series = df[cat_col] if cat_col else pd.Series([""] * len(df))
    cls_series = df[cls_col] if cls_col else pd.Series([""] * len(df))
    out["segment"] = [map_vehicle_segment(c, vc) for c, vc in zip(cat_series, cls_series)]
    out["vehicle_class"] = cls_series.fillna("Unspecified").astype(str).str.strip()
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    out["date"] = pd.to_datetime(
        dict(year=out["year"], month=out["month"], day=1)
    ).dt.strftime("%Y-%m-%d")
    return out


def normalize_vahan_state_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a VAHAN portal state-or-maker export CSV into standard columns."""
    col_lookup = {c.strip().lower(): c for c in df.columns}
    state_col = next(
        (col_lookup[c] for c in ("state", "state_name", "rto_state", "state_ut") if c in col_lookup),
        None,
    )
    qty_col = next(
        (
            col_lookup[c]
            for c in ("registrations", "ev_registrations", "total", "units", "count", "ev_sales_quantity")
            if c in col_lookup
        ),
        None,
    )
    if not state_col or not qty_col:
        raise ValueError("VAHAN export must contain state and registration quantity columns.")

    out = pd.DataFrame()
    out["state"] = df[state_col].map(canonicalize_state)
    out["ev_registrations"] = (
        pd.to_numeric(df[qty_col], errors="coerce").fillna(0).clip(lower=0).astype(int)
    )
    year_col = col_lookup.get("year")
    out["year"] = (
        pd.to_numeric(df[year_col], errors="coerce").fillna(2025).astype(int) if year_col else 2025
    )
    maker_col = col_lookup.get("maker") or col_lookup.get("brand") or col_lookup.get("oem")
    if maker_col:
        out["brand"] = df[maker_col].astype(str).str.strip()
    cat_col = col_lookup.get("segment") or col_lookup.get("vehicle_category") or col_lookup.get("category")
    out["segment"] = df[cat_col].astype(str).map(map_vehicle_segment) if cat_col else "2W"
    return out
