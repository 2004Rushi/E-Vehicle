"""India EV Lifestyle Advisor, EMI Cashflow, DISCOM Slab, BaaS & RWA Blueprint Engine."""

from src.lifestyle.advisor import (
    HOUSING_TYPES,
    USAGE_PROFILES,
    LifestyleProfile,
    compute_rwa_charging_plan,
    recommend_ev_lifestyle,
)

__all__ = [
    "HOUSING_TYPES",
    "USAGE_PROFILES",
    "LifestyleProfile",
    "compute_rwa_charging_plan",
    "recommend_ev_lifestyle",
]
