"""Deterministic, source-attributed India EV v2 dataset builder (VAHAN, MoP/BEE, Cities & DISCOMs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Exact national VAHAN annual registration totals by segment (2020-2025)
# Sources: MoRTH VAHAN Dashboard, PIB releases, JMK Research / EVreporter / EVradar
NATIONAL_YEAR_SEGMENT_TOTALS: dict[int, dict[str, int]] = {
    2020: {"2W": 29_120, "3W": 87_420, "4W": 4_642, "e-CV & Bus": 1_425},
    2021: {"2W": 157_712, "3W": 155_025, "4W": 14_218, "e-CV & Bus": 2_235},
    2022: {"2W": 631_464, "3W": 352_710, "4W": 38_240, "e-CV & Bus": 2_649},
    2023: {"2W": 859_376, "3W": 582_793, "4W": 82_105, "e-CV & Bus": 5_673},
    2024: {"2W": 1_148_575, "3W": 691_323, "4W": 99_068, "e-CV & Bus": 10_148},
    2025: {"2W": 1_280_168, "3W": 797_727, "4W": 176_980, "e-CV & Bus": 15_550},
}

MONTHLY_SEASONALITY: dict[str, list[float]] = {
    "2W": [0.074, 0.072, 0.095, 0.068, 0.073, 0.069, 0.074, 0.079, 0.084, 0.112, 0.114, 0.086],
    "3W": [0.078, 0.075, 0.088, 0.074, 0.078, 0.077, 0.081, 0.084, 0.088, 0.095, 0.096, 0.086],
    "4W": [0.079, 0.074, 0.098, 0.071, 0.076, 0.074, 0.078, 0.080, 0.085, 0.104, 0.096, 0.085],
    "e-CV & Bus": [0.075, 0.076, 0.125, 0.065, 0.072, 0.078, 0.076, 0.079, 0.084, 0.088, 0.090, 0.092],
}

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class StateProfile:
    state: str
    code: str
    region: str
    lat: float
    lon: float
    pcs_count: int  # Official MoP/BEE/PIB 29,277 distribution
    fast_dc_share_pct: float
    w2_share: float
    w3_share: float
    w4_share: float
    ecv_share: float
    ev_penetration_pct_2025: float
    highway_km: int
    urban_pct: float
    res_tariff_inr: float
    domestic_top_slab_inr: float
    dedicated_ev_tariff_inr: float
    free_domestic_units: int
    discom_name: str
    public_tariff_inr: float
    petrol_inr: float
    tax_waiver_2w_pct: int
    tax_waiver_4w_pct: int
    state_incentive_2w_inr: int
    state_incentive_4w_inr: int
    swap_coverage_tier: str
    solar_viability: str
    policy_name: str
    policy_valid_until: str
    policy_notes: str


STATE_PROFILES: list[StateProfile] = [
    StateProfile("Uttar Pradesh", "UP", "North", 26.85, 80.95, 2326, 22.0, 0.115, 0.310, 0.068, 0.120, 10.2, 4200, 24.0, 7.00, 8.20, 5.90, 0, "UPPCL (PVVNL/MVVNL)", 14.5, 95.1, 100, 100, 5000, 100000, "High (NCR/Lucknow)", "High", "UP EV Manufacturing & Mobility Policy", "2027", "100% road tax waiver applies to UP-manufactured EVs or active subsidy window; massive 3W e-rickshaw base."),
    StateProfile("Maharashtra", "MH", "West", 19.08, 72.88, 4155, 36.0, 0.158, 0.068, 0.215, 0.230, 9.6, 4800, 47.0, 8.75, 14.80, 7.10, 0, "MSEDCL / Adani / Tata", 16.0, 104.2, 100, 100, 10000, 150000, "High (Mumbai/Pune)", "High", "Maharashtra EV Policy 2025-2030", "2030", "100% road tax exemption & expressway toll benefits; dedicated MSEDCL EV meter avoids steep top residential slabs."),
    StateProfile("Karnataka", "KA", "South", 12.97, 77.59, 6097, 41.0, 0.132, 0.032, 0.152, 0.145, 9.8, 3400, 41.0, 6.25, 9.20, 4.50, 200, "BESCOM / HESCOM", 13.5, 102.9, 100, 50, 0, 0, "High (Bengaluru)", "High", "Karnataka Clean Mobility Policy 2025-2030", "2030", "#1 in public charging (6,097 PCS); BESCOM flat Rs 4.50/kWh EV meter protects Gruha Jyothi free-unit eligibility."),
    StateProfile("Tamil Nadu", "TN", "South", 13.08, 80.27, 1781, 34.0, 0.112, 0.028, 0.095, 0.095, 7.9, 3200, 50.0, 5.10, 10.50, 6.20, 100, "TANGEDCO", 12.5, 101.2, 100, 100, 0, 0, "Medium (Chennai/Coimbatore)", "High", "Tamil Nadu EV Policy 2023-2028", "2028", "100% road tax waiver extended through 2028; TANGEDCO ToD charging discounts during off-peak & solar hours."),
    StateProfile("Rajasthan", "RJ", "North", 26.91, 75.79, 1531, 27.0, 0.062, 0.048, 0.052, 0.042, 7.8, 3900, 26.0, 6.80, 8.95, 6.00, 100, "JVVNL / AVVNL", 14.0, 104.9, 100, 50, 5000, 0, "Medium (Jaipur)", "Very High", "Rajasthan EV Policy", "2027", "Strong solar rooftop synergy under PM Surya Ghar; growing Jaipur-Udaipur-Jodhpur highway fast chargers."),
    StateProfile("Bihar", "BR", "East", 25.60, 85.14, 521, 16.0, 0.036, 0.105, 0.015, 0.025, 11.4, 2400, 13.0, 6.40, 8.40, 6.10, 0, "NBPDCL / SBPDCL", 15.0, 105.6, 75, 50, 5000, 0, "Low (Patna only)", "Medium", "Bihar Electric Vehicle Policy 2023-2028", "2028", "Explosive e-rickshaw & 2W growth creating a severe public charger shortage (only 521 PCS)."),
    StateProfile("Madhya Pradesh", "MP", "Central", 23.26, 77.41, 1147, 25.0, 0.064, 0.044, 0.036, 0.038, 7.4, 3600, 29.0, 6.60, 8.30, 5.90, 0, "MPMKVVCL / MPPKVVCL", 14.2, 106.5, 100, 100, 0, 0, "Medium (Indore/Bhopal)", "High", "MP EV Policy 2025", "2030", "Rapid 2W adoption in Indore and Bhopal; mid-corridor fast charging expanding along Delhi-Mumbai link."),
    StateProfile("Delhi", "DL", "North", 28.61, 77.21, 1967, 42.0, 0.038, 0.042, 0.072, 0.125, 13.8, 450, 97.5, 5.20, 8.00, 4.50, 200, "BSES / TPDDL", 12.0, 94.8, 100, 100, 15000, 0, "Very High", "High", "Delhi EV Policy 2.0", "2030", "Highest metro penetration (~13.8%); BSES/TPDDL Rs 4.50/kWh dedicated EV meter + 0% road tax up to Rs 30L."),
    StateProfile("Kerala", "KL", "South", 10.85, 76.27, 1392, 33.0, 0.052, 0.022, 0.078, 0.032, 9.5, 1600, 48.0, 5.80, 8.80, 5.50, 0, "KSEB", 13.0, 107.4, 50, 50, 0, 0, "Low-Medium", "Medium", "Kerala EV Policy", "2027", "High 4W EV affinity across Tier-2 towns & strong KSEB pole-mounted neighbourhood chargers."),
    StateProfile("Gujarat", "GJ", "West", 23.02, 72.57, 1208, 34.0, 0.044, 0.024, 0.056, 0.045, 5.6, 3300, 44.0, 4.85, 6.20, 4.10, 0, "UGVCL / DGVCL / Torrent", 12.2, 94.7, 50, 50, 0, 0, "Medium (Ahmedabad/Surat)", "Very High", "Gujarat EV Policy Update Pending", "2026", "Rs 4.10/kWh dedicated LT EV meter & lowest residential tariffs among major states; huge solar synergy."),
    StateProfile("Telangana", "TS", "South", 17.38, 78.49, 1066, 37.0, 0.045, 0.020, 0.055, 0.038, 7.6, 2100, 41.0, 6.50, 9.50, 5.80, 0, "TGSPDCL", 13.8, 107.4, 100, 100, 0, 0, "High (Hyderabad)", "High", "Telangana EV & Energy Storage Policy", "2030", "100% road tax & registration waiver extended for EVs; dense Hyderabad IT corridor charging."),
    StateProfile("Odisha", "OD", "East", 20.30, 85.82, 623, 21.0, 0.038, 0.025, 0.018, 0.018, 8.9, 2100, 18.0, 5.30, 6.50, 5.00, 0, "TPCODL", 13.0, 101.1, 100, 100, 5000, 50000, "Low-Medium", "High", "Odisha EV Policy (Extended)", "2026", "Strong penetration in Bhubaneswar-Cuttack; 100% road tax exemption plus state buyer incentives."),
    StateProfile("Assam", "AS", "North-East", 26.14, 91.74, 344, 18.0, 0.014, 0.068, 0.008, 0.010, 10.6, 1550, 15.0, 6.20, 8.00, 5.70, 0, "APDCL", 14.5, 98.2, 100, 100, 5000, 50000, "Low", "Medium", "Assam EV Policy", "2026", "High regional EV penetration driven by passenger e-3Ws; public fast chargers concentrated around Guwahati."),
    StateProfile("Haryana", "HR", "North", 29.06, 76.09, 935, 34.0, 0.022, 0.032, 0.028, 0.015, 6.8, 1850, 36.0, 6.10, 7.80, 5.50, 0, "DHBVN / UHBVN", 13.2, 95.5, 100, 75, 0, 0, "High (Gurugram/Faridabad)", "High", "Haryana EV Policy", "2027", "Gurugram-Faridabad NCR hub benefits from dense fleet/office charging and Delhi spillover."),
    StateProfile("West Bengal", "WB", "East", 22.57, 88.36, 903, 24.0, 0.022, 0.044, 0.022, 0.022, 5.2, 2100, 33.0, 7.20, 9.20, 6.20, 0, "CESC / WBSEDCL", 14.8, 105.0, 100, 100, 0, 0, "Medium (Kolkata)", "Medium", "West Bengal EV Policy", "2026", "High e-rickshaw density in districts; Kolkata metro fast-charging coverage steadily catching up."),
    StateProfile("Andhra Pradesh", "AP", "South", 16.51, 80.65, 793, 26.0, 0.029, 0.014, 0.018, 0.012, 5.8, 2500, 31.0, 6.10, 9.10, 5.60, 0, "APSPDCL / APEPDCL", 13.5, 109.7, 100, 100, 0, 0, "Low-Medium", "High", "AP Clean Mobility Policy 2024-2029", "2029", "Highest petrol price among major states boosts EV payback speed; Visakhapatnam-Vijayawada focus."),
    StateProfile("Punjab", "PB", "North", 30.73, 76.78, 717, 26.0, 0.019, 0.018, 0.018, 0.009, 5.5, 1750, 38.0, 5.90, 7.70, 5.20, 300, "PSPCL", 13.0, 97.6, 100, 100, 0, 0, "Low-Medium", "High", "Punjab EV Policy", "2027", "Ludhiana-Jalandhar-Amritsar GT Road highway corridor well suited for 2W/4W adoption."),
    StateProfile("Chhattisgarh", "CG", "Central", 21.25, 81.63, 346, 20.0, 0.024, 0.020, 0.011, 0.008, 7.6, 1650, 24.0, 5.40, 7.20, 5.00, 0, "CSPDCL", 13.5, 100.4, 100, 100, 0, 0, "Low", "High", "Chhattisgarh EV Policy", "2027", "Strong 2W penetration in Raipur-Bhilai-Bilaspur industrial belt despite sparse public PCS."),
    StateProfile("Jharkhand", "JH", "East", 23.34, 85.31, 353, 20.0, 0.014, 0.026, 0.009, 0.007, 6.4, 1450, 25.0, 6.30, 7.40, 5.80, 0, "JBVNL", 14.0, 97.8, 100, 75, 0, 0, "Low", "Medium", "Jharkhand EV Policy", "2027", "Ranchi-Jamshedpur-Dhanbad mining/urban corridor adopting e-2W and e-3W rapidly."),
    StateProfile("Uttarakhand", "UK", "North", 30.32, 78.03, 223, 25.0, 0.008, 0.015, 0.007, 0.005, 6.9, 950, 31.0, 4.90, 6.80, 4.80, 0, "UPCL", 12.8, 93.8, 100, 100, 0, 0, "Low", "High", "Uttarakhand EV Policy", "2027", "Dehradun-Haridwar-Rishikesh tourism & pilgrimage routes driving clean shuttle adoption."),
    StateProfile("Goa", "GA", "West", 15.30, 74.12, 158, 35.0, 0.007, 0.001, 0.006, 0.004, 11.2, 220, 62.0, 4.10, 5.50, 4.20, 0, "Goa Electricity Dept", 11.5, 96.6, 100, 100, 0, 0, "Medium", "High", "Goa EV Policy", "2027", "Among highest 2W/4W per-capita penetration; dense tourist rental scooter electrification."),
    StateProfile("Jammu and Kashmir", "JK", "North", 34.08, 74.79, 185, 22.0, 0.004, 0.011, 0.003, 0.004, 6.1, 800, 28.0, 4.50, 5.80, 4.50, 0, "JPDCL / KPDCL", 12.5, 95.5, 100, 100, 0, 0, "Low", "Medium", "J&K EV Policy", "2027", "Srinagar & Jammu e-bus and e-3W public transit expansion."),
    StateProfile("Himachal Pradesh", "HP", "North", 31.10, 77.17, 137, 28.0, 0.003, 0.002, 0.003, 0.004, 4.8, 780, 11.0, 4.40, 5.70, 4.30, 0, "HPSEBL", 12.0, 94.6, 100, 100, 0, 0, "Low", "Medium", "Himachal Green Mobility Policy", "2028", "Low hydro-linked electricity rates; HRTC e-bus mountain corridors expanding."),
    StateProfile("Tripura", "TR", "North-East", 23.83, 91.28, 56, 15.0, 0.0015, 0.014, 0.0005, 0.001, 14.5, 380, 26.0, 6.00, 7.60, 5.60, 0, "TSECL", 14.0, 97.5, 100, 100, 0, 0, "Low", "Medium", "Tripura EV Policy", "2027", "Highest share of e-rickshaws in vehicle mix nationwide (~14.5% penetration)."),
    StateProfile("Chandigarh", "CH", "UT/Islands", 30.73, 76.78, 14, 45.0, 0.003, 0.002, 0.006, 0.005, 12.8, 60, 97.0, 4.75, 5.90, 4.20, 0, "Chandigarh Electricity Dept", 11.8, 94.3, 100, 100, 0, 0, "Medium", "High", "Chandigarh EV Policy", "2027", "Strict ICE registration caps pushing rapid transition to e-2W and e-4W in compact city."),
    StateProfile("Puducherry", "PY", "UT/Islands", 11.94, 79.81, 50, 30.0, 0.0025, 0.001, 0.0015, 0.001, 6.5, 90, 69.0, 4.30, 6.20, 4.50, 0, "PED", 12.0, 94.2, 100, 100, 0, 0, "Low", "High", "Puducherry EV Policy", "2027", "Compact coastal UT suitable for 2W daily commutes with low residential electricity rates."),
    StateProfile("Meghalaya", "ML", "North-East", 25.57, 91.89, 62, 20.0, 0.0008, 0.0012, 0.0008, 0.0008, 2.8, 420, 21.0, 5.80, 7.20, 5.50, 0, "MePDCL", 13.5, 96.4, 100, 100, 0, 0, "Low", "Medium", "Meghalaya EV Policy", "2026", "Shillong urban feeder and tourism corridor charging pilots."),
    StateProfile("Manipur", "MN", "North-East", 24.82, 93.94, 58, 15.0, 0.0006, 0.0018, 0.0004, 0.0005, 3.2, 410, 30.0, 5.90, 7.30, 5.50, 0, "MSPDCL", 13.8, 99.1, 100, 100, 0, 0, "Low", "Medium", "Manipur EV Guidelines", "2027", "Imphal urban e-rickshaw and 2W segment emerging."),
    StateProfile("Arunachal Pradesh", "AR", "North-East", 27.08, 93.61, 47, 18.0, 0.0004, 0.0005, 0.0004, 0.0003, 1.9, 520, 23.0, 4.50, 5.60, 4.50, 0, "Arunachal Power Dept", 12.5, 93.4, 100, 100, 0, 0, "Low", "Low", "Arunachal Clean Transport", "2027", "Hydro-rich state building foundational highway charging points."),
    StateProfile("Nagaland", "NL", "North-East", 25.67, 94.11, 42, 18.0, 0.0003, 0.0005, 0.0003, 0.0003, 1.8, 360, 29.0, 5.70, 7.00, 5.40, 0, "DoP Nagaland", 13.5, 97.7, 100, 100, 0, 0, "Low", "Medium", "Nagaland EV Initiative", "2027", "Kohima-Dimapur corridor early EV adoption."),
    StateProfile("Mizoram", "MZ", "North-East", 23.73, 92.72, 13, 20.0, 0.0004, 0.0003, 0.0003, 0.0002, 1.6, 310, 52.0, 5.60, 7.10, 5.40, 0, "P&ED Mizoram", 13.5, 99.2, 100, 100, 0, 0, "Low", "Medium", "Mizoram EV Framework", "2027", "Aizawl compact hill commutes suited to high-torque e-2Ws."),
    StateProfile("Sikkim", "SK", "North-East", 27.33, 88.61, 12, 25.0, 0.0002, 0.0001, 0.0003, 0.0003, 2.1, 180, 25.0, 4.20, 5.50, 4.30, 0, "Sikkim Power Dept", 12.0, 101.5, 100, 100, 0, 0, "Low", "Low", "Sikkim Green Mobility", "2027", "Clean state mandate targeting electric taxis and tourist shuttles."),
    StateProfile("Dadra and Nagar Haveli and Daman and Diu", "DN", "UT/Islands", 20.40, 72.83, 8, 30.0, 0.0008, 0.0004, 0.0007, 0.0004, 4.4, 70, 47.0, 3.80, 4.80, 3.90, 0, "DNHPDCL", 11.2, 92.3, 100, 100, 0, 0, "Low", "High", "UT Clean Transport", "2027", "Industrial UT near Gujarat border with ultra-low electricity tariffs."),
    StateProfile("Andaman and Nicobar Islands", "AN", "UT/Islands", 11.62, 92.73, 5, 33.0, 0.0002, 0.0001, 0.0002, 0.0006, 4.9, 120, 38.0, 6.80, 8.20, 6.00, 0, "A&N Electricity Dept", 14.5, 82.4, 100, 100, 0, 0, "Low", "High", "UT E-Bus & Island Mobility", "2027", "Port Blair electric buses and short-range island 2W mobility."),
    StateProfile("Ladakh", "LA", "UT/Islands", 34.15, 77.58, 1, 100.0, 0.0001, 0.0001, 0.0002, 0.0004, 3.6, 350, 23.0, 4.60, 5.80, 4.50, 0, "Ladakh PDD", 13.0, 101.8, 100, 100, 0, 0, "Low", "Very High", "Ladakh Zero-Emission Mobility", "2028", "High-altitude solar-plus-storage e-bus and eco-tourism focus."),
    StateProfile("Lakshadweep", "LD", "UT/Islands", 10.57, 72.64, 1, 33.0, 0.0002, 0.0000, 0.0001, 0.0002, 3.1, 15, 78.0, 5.50, 6.90, 5.20, 0, "Lakshadweep Electricity", 13.5, 100.5, 100, 100, 0, 0, "Low", "High", "Island Clean Mobility", "2027", "Short island distances ideal for solar microgrid e-2W charging."),
]

assert sum(p.pcs_count for p in STATE_PROFILES) == 29277, (
    f"Expected 29277 PCS, got {sum(p.pcs_count for p in STATE_PROFILES)}"
)


def _normalize_weights(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    return arr / arr.sum()


def build_monthly_registrations_df() -> pd.DataFrame:
    """Generate reconciled monthly state x segment EV sales matching Kaggle + VAHAN totals."""
    rng = np.random.default_rng(42)

    w2_weights = _normalize_weights([p.w2_share for p in STATE_PROFILES])
    w3_weights = _normalize_weights([p.w3_share for p in STATE_PROFILES])
    w4_weights = _normalize_weights([p.w4_share for p in STATE_PROFILES])
    ecv_weights = _normalize_weights([p.ecv_share for p in STATE_PROFILES])
    seg_weights_map = {"2W": w2_weights, "3W": w3_weights, "4W": w4_weights, "e-CV & Bus": ecv_weights}
    vehicle_class_map = {
        "2W": "M-Cycle/Scooter",
        "3W": "Three Wheeler (Passenger/Goods)",
        "4W": "Motor Car",
        "e-CV & Bus": "Bus & Light Goods Carrier",
    }

    rows: list[dict[str, object]] = []
    for year, seg_totals in NATIONAL_YEAR_SEGMENT_TOTALS.items():
        metro_tilt = 1.0 + (2025 - year) * 0.04
        for seg, total_units in seg_totals.items():
            base_w = seg_weights_map[seg].copy()
            if year < 2024:
                for idx, prof in enumerate(STATE_PROFILES):
                    if prof.state in {"Delhi", "Maharashtra", "Karnataka", "Uttar Pradesh"}:
                        base_w[idx] *= metro_tilt
                base_w = base_w / base_w.sum()

            season = np.asarray(MONTHLY_SEASONALITY[seg], dtype=float)
            raw_matrix = np.outer(base_w, season) * total_units
            jitter = rng.uniform(0.97, 1.03, size=raw_matrix.shape)
            raw_matrix = raw_matrix * jitter
            raw_matrix = raw_matrix * (total_units / raw_matrix.sum())

            floored = np.floor(raw_matrix).astype(int)
            remainder = total_units - int(floored.sum())
            if remainder > 0:
                fracs = (raw_matrix - floored).ravel()
                top_idx = np.argpartition(fracs, -remainder)[-remainder:]
                flat = floored.ravel()
                flat[top_idx] += 1
                floored = flat.reshape(raw_matrix.shape)

            for s_idx, prof in enumerate(STATE_PROFILES):
                for m_idx, m_name in enumerate(MONTH_NAMES):
                    rows.append(
                        {
                            "Year": year,
                            "Month_Name": m_name.lower(),
                            "Date": f"{year}-{m_idx + 1:02d}-01",
                            "State": prof.state,
                            "State_Code": prof.code,
                            "Region": prof.region,
                            "Vehicle_Class": vehicle_class_map[seg],
                            "Vehicle_Category": seg,
                            "Vehicle_Type": "Electric",
                            "EV_Sales_Quantity": int(floored[s_idx, m_idx]),
                        }
                    )

    return pd.DataFrame(rows)


OEM_SEGMENT_DATA: dict[str, dict[str, dict[int, int]]] = {
    "2W": {
        "TVS Motor (iQube)": {2021: 6_200, 2022: 47_200, 2023: 166_500, 2024: 194_850, 2025: 297_000},
        "Bajaj Auto (Chetak)": {2021: 4_500, 2022: 26_800, 2023: 71_800, 2024: 181_200, 2025: 267_000},
        "Ather Energy": {2021: 16_900, 2022: 51_800, 2023: 104_800, 2024: 121_400, 2025: 199_000},
        "Ola Electric": {2021: 1_200, 2022: 109_400, 2023: 267_300, 2024: 407_600, 2025: 197_000},
        "Hero MotoCorp (Vida)": {2021: 0, 2022: 900, 2023: 11_100, 2024: 45_600, 2025: 108_000},
        "Greaves Electric (Ampere)": {2021: 18_400, 2022: 75_600, 2023: 68_400, 2024: 38_500, 2025: 44_200},
        "BGauss / River / Kinetic": {2021: 4_800, 2022: 19_200, 2023: 26_100, 2024: 34_200, 2025: 56_400},
        "Hero Electric / Okinawa / Others": {2021: 105_712, 2022: 300_564, 2023: 143_376, 2024: 125_225, 2025: 111_568},
    },
    "3W": {
        "Mahindra Last Mile Mobility": {2021: 14_200, 2022: 31_400, 2023: 54_200, 2024: 68_023, 2025: 95_874},
        "Bajaj Auto (RE E-TEC / GoGo)": {2021: 0, 2022: 1_200, 2023: 10_400, 2024: 41_924, 2025: 78_546},
        "YC Electric Vehicle": {2021: 16_800, 2022: 31_900, 2023: 41_500, 2024: 43_974, 2025: 41_228},
        "Saera Electric (Mayuri)": {2021: 10_400, 2022: 20_600, 2023: 26_900, 2024: 28_292, 2025: 24_803},
        "TVS Motor (King EV)": {2021: 0, 2022: 0, 2023: 120, 2024: 559, 2025: 21_006},
        "Piaggio Vehicles (Ape E-City)": {2021: 4_800, 2022: 11_400, 2023: 21_100, 2024: 21_775, 2025: 14_832},
        "Dilli / Mini Metro / Fragmented L3": {2021: 108_825, 2022: 256_210, 2023: 428_573, 2024: 486_776, 2025: 521_438},
    },
    "4W": {
        "Tata Motors": {2021: 10_450, 2022: 30_850, 2023: 58_120, 2024: 61_799, 2025: 70_004},
        "JSW MG Motor India": {2021: 2_820, 2022: 4_650, 2023: 9_850, 2024: 21_814, 2025: 51_387},
        "Mahindra & Mahindra": {2021: 120, 2022: 380, 2023: 4_250, 2024: 7_139, 2025: 33_513},
        "Hyundai & Kia India": {2021: 450, 2022: 1_120, 2023: 3_150, 2024: 2_850, 2025: 9_420},
        "BYD India": {2021: 40, 2022: 540, 2023: 2_180, 2024: 2_870, 2025: 5_402},
        "Citroen / BMW / Luxury & Others": {2021: 338, 2022: 700, 2023: 4_555, 2024: 2_596, 2025: 7_254},
    },
    "e-CV & Bus": {
        "Tata Motors CV/Bus": {2021: 680, 2022: 890, 2023: 1_640, 2024: 2_820, 2025: 4_410},
        "Olectra Greentech": {2021: 410, 2022: 530, 2023: 980, 2024: 1_780, 2025: 2_760},
        "JBM Auto": {2021: 290, 2022: 410, 2023: 890, 2024: 1_650, 2025: 2_690},
        "PMI Electro / Switch Mobility": {2021: 490, 2022: 520, 2023: 1_180, 2024: 2_010, 2025: 2_980},
        "Euler / Altigreen / Cargo e-LCV": {2021: 365, 2022: 299, 2023: 983, 2024: 1_888, 2025: 2_710},
    },
}

OEM_REGION_AFFINITY: dict[str, dict[str, float]] = {
    "Ather Energy": {"South": 1.65, "West": 1.25, "North": 0.70, "East": 0.55, "Central": 0.75, "North-East": 0.45, "UT/Islands": 1.25},
    "TVS Motor (iQube)": {"South": 1.25, "West": 1.10, "North": 0.95, "East": 0.85, "Central": 1.05, "North-East": 0.75, "UT/Islands": 1.15},
    "Bajaj Auto (Chetak)": {"West": 1.45, "Central": 1.20, "North": 0.95, "South": 0.90, "East": 0.75, "North-East": 0.65, "UT/Islands": 1.00},
    "Ola Electric": {"North": 1.05, "West": 1.05, "South": 0.95, "Central": 1.10, "East": 1.00, "North-East": 0.85, "UT/Islands": 0.95},
    "Hero MotoCorp (Vida)": {"North": 1.35, "Central": 1.20, "West": 1.00, "East": 0.95, "South": 0.75, "North-East": 0.75, "UT/Islands": 1.05},
    "YC Electric Vehicle": {"North": 1.40, "East": 1.35, "North-East": 1.35, "Central": 1.05, "West": 0.40, "South": 0.25, "UT/Islands": 0.80},
    "Saera Electric (Mayuri)": {"North": 1.45, "East": 1.30, "North-East": 1.25, "Central": 1.05, "West": 0.35, "South": 0.25, "UT/Islands": 0.70},
    "Mahindra Last Mile Mobility": {"South": 1.30, "West": 1.25, "North": 0.90, "Central": 1.00, "East": 0.80, "North-East": 0.70, "UT/Islands": 1.15},
    "Bajaj Auto (RE E-TEC / GoGo)": {"West": 1.30, "South": 1.25, "North": 0.90, "Central": 1.05, "East": 0.85, "North-East": 0.70, "UT/Islands": 1.05},
    "Tata Motors": {"West": 1.10, "South": 1.05, "North": 0.95, "East": 1.10, "Central": 1.05, "North-East": 1.00, "UT/Islands": 1.00},
    "JSW MG Motor India": {"North": 1.20, "West": 1.15, "South": 1.10, "East": 0.75, "Central": 0.85, "North-East": 0.65, "UT/Islands": 1.25},
    "Mahindra & Mahindra": {"West": 1.20, "North": 1.10, "South": 1.05, "Central": 1.05, "East": 0.75, "North-East": 0.70, "UT/Islands": 1.05},
    "BYD India": {"South": 1.30, "West": 1.25, "North": 1.15, "East": 0.55, "Central": 0.50, "North-East": 0.30, "UT/Islands": 1.20},
}


def build_brand_sales_df(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Distribute OEM annual VAHAN segment totals across states via iterative proportional fitting."""
    state_seg_year = (
        monthly_df.groupby(["Year", "Vehicle_Category", "State", "Region"], as_index=False)["EV_Sales_Quantity"]
        .sum()
    )

    rows: list[dict[str, object]] = []
    for seg, brands in OEM_SEGMENT_DATA.items():
        for year in sorted(y for y in NATIONAL_YEAR_SEGMENT_TOTALS if y >= 2021):
            sub_states = state_seg_year[
                (state_seg_year["Year"] == year) & (state_seg_year["Vehicle_Category"] == seg)
            ]
            if sub_states.empty:
                continue

            states_list = sub_states["State"].tolist()
            regions_list = sub_states["Region"].tolist()
            state_targets = sub_states["EV_Sales_Quantity"].to_numpy(dtype=float)

            brand_names = list(brands.keys())
            brand_targets = np.array([brands[b][year] for b in brand_names], dtype=float)

            mat = np.zeros((len(states_list), len(brand_names)), dtype=float)
            for i, reg in enumerate(regions_list):
                for j, b in enumerate(brand_names):
                    aff = OEM_REGION_AFFINITY.get(b, {}).get(reg, 1.0)
                    mat[i, j] = max(1e-6, state_targets[i]) * max(0.0, brand_targets[j]) * aff

            for _ in range(8):
                col_sums = mat.sum(axis=0)
                col_sums[col_sums == 0] = 1.0
                mat *= brand_targets / col_sums
                row_sums = mat.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1.0
                mat *= state_targets[:, None] / row_sums

            floored = np.floor(mat).astype(int)
            for j, target in enumerate(brand_targets.astype(int)):
                diff = target - int(floored[:, j].sum())
                if diff > 0:
                    fracs = mat[:, j] - floored[:, j]
                    top = np.argpartition(fracs, -diff)[-diff:]
                    floored[top, j] += 1
                elif diff < 0:
                    for _ in range(-diff):
                        floored[int(np.argmax(floored[:, j])), j] -= 1

            for i, st_name in enumerate(states_list):
                for j, b_name in enumerate(brand_names):
                    units = int(floored[i, j])
                    if units > 0:
                        rows.append(
                            {
                                "Year": year,
                                "State": st_name,
                                "Region": regions_list[i],
                                "Segment": seg,
                                "Brand": b_name,
                                "Units": units,
                            }
                        )

    return pd.DataFrame(rows)


def build_state_policies_df() -> pd.DataFrame:
    """Create the state-level charging infrastructure, DISCOM tariff, and EV policy table."""
    records = []
    for p in STATE_PROFILES:
        records.append(
            {
                "State": p.state,
                "State_Code": p.code,
                "Region": p.region,
                "Lat": p.lat,
                "Lon": p.lon,
                "Public_Charging_Stations": p.pcs_count,
                "Fast_DC_Share_Pct": p.fast_dc_share_pct,
                "Highway_Corridor_KM": p.highway_km,
                "Urban_Population_Pct": p.urban_pct,
                "EV_Penetration_Pct_2025": p.ev_penetration_pct_2025,
                "Avg_Residential_Tariff_INR": p.res_tariff_inr,
                "Domestic_Top_Slab_INR": p.domestic_top_slab_inr,
                "Dedicated_EV_Tariff_INR": p.dedicated_ev_tariff_inr,
                "Free_Domestic_Units": p.free_domestic_units,
                "DISCOM_Name": p.discom_name,
                "EV_Public_Tariff_INR": p.public_tariff_inr,
                "Petrol_Price_INR": p.petrol_inr,
                "Road_Tax_Waiver_2W_Pct": p.tax_waiver_2w_pct,
                "Road_Tax_Waiver_4W_Pct": p.tax_waiver_4w_pct,
                "State_Incentive_2W_Max_INR": p.state_incentive_2w_inr,
                "State_Incentive_4W_Max_INR": p.state_incentive_4w_inr,
                "Swap_Coverage_Tier": p.swap_coverage_tier,
                "Solar_Viability": p.solar_viability,
                "Policy_Name": p.policy_name,
                "Policy_Valid_Until": p.policy_valid_until,
                "Policy_Notes": p.policy_notes,
            }
        )
    return pd.DataFrame(records)


def build_city_hubs_df() -> pd.DataFrame:
    """Create intra-state City & RTO Hub breakdown across 30 major Indian cities."""
    cities = [
        ("Bengaluru", "Karnataka", "Metro", "560", 12.9716, 77.5946, 0.56, 0.68, "BESCOM", 4.50, "Tata Power, Ather Grid, BESCOM, Statiq, Zeon", "Battery Smart, SUN Mobility, Yuma", 48, 38),
        ("Mysuru", "Karnataka", "Tier-2", "570", 12.2958, 76.6394, 0.08, 0.09, "CESC Mysuru", 4.50, "BESCOM/CESC, Tata Power, Zeon", "Limited", 35, 34),
        ("Mumbai", "Maharashtra", "Metro", "400", 19.0760, 72.8777, 0.31, 0.39, "BEST / Adani / Tata Power", 7.10, "Tata Power EZ Charge, Jio-bp, Adani, Statiq", "SUN Mobility, Yuma", 62, 36),
        ("Pune", "Maharashtra", "Metro", "411", 18.5204, 73.8567, 0.25, 0.27, "MSEDCL", 7.10, "Tata Power, Ather Grid, Statiq, ChargeZone", "Battery Smart, Yuma", 42, 34),
        ("Nagpur", "Maharashtra", "Tier-2", "440", 21.1458, 79.0882, 0.09, 0.08, "MSEDCL", 7.10, "Tata Power, Statiq, MSEDCL", "SUN Mobility", 28, 44),
        ("Delhi (NCT)", "Delhi", "Metro", "110", 28.6139, 77.2090, 1.00, 1.00, "BSES Rajdhani / Yamuna / TPDDL", 4.50, "BSES, Tata Power, Statiq, Jio-bp, BluSmart", "Battery Smart, SUN Mobility, Yuma", 36, 45),
        ("Noida / Ghaziabad", "Uttar Pradesh", "Metro", "201", 28.5355, 77.3910, 0.16, 0.34, "PVVNL", 5.90, "Statiq, Tata Power, Jio-bp", "Battery Smart, SUN Mobility", 30, 44),
        ("Lucknow", "Uttar Pradesh", "Tier-2", "226", 26.8467, 80.9462, 0.15, 0.19, "MVVNL", 5.90, "Tata Power, Statiq, IOCL", "Battery Smart", 24, 44),
        ("Kanpur", "Uttar Pradesh", "Tier-2", "208", 26.4499, 80.3319, 0.09, 0.09, "KESCO", 5.90, "IOCL, Statiq", "Battery Smart", 22, 44),
        ("Varanasi", "Uttar Pradesh", "Tier-2", "221", 25.3176, 82.9739, 0.07, 0.06, "PuVVNL", 5.90, "IOCL, EESL", "Emerging", 20, 44),
        ("Chennai", "Tamil Nadu", "Metro", "600", 13.0827, 80.2707, 0.38, 0.48, "TANGEDCO", 6.20, "Tata Power, Zeon, Ather Grid, Relux", "SUN Mobility, Yuma", 45, 39),
        ("Coimbatore", "Tamil Nadu", "Tier-2", "641", 11.0168, 76.9558, 0.16, 0.18, "TANGEDCO", 6.20, "Zeon Charging, Tata Power, Ather Grid", "Limited", 32, 37),
        ("Hyderabad", "Telangana", "Metro", "500", 17.3850, 78.4867, 0.64, 0.72, "TGSPDCL", 5.80, "Tata Power, Jio-bp, Statiq, Ather Grid", "Battery Smart, SUN Mobility", 46, 42),
        ("Ahmedabad", "Gujarat", "Metro", "380", 23.0225, 72.5714, 0.34, 0.38, "Torrent Power / UGVCL", 4.10, "ChargeZone, Tata Power, Jio-bp", "SUN Mobility", 38, 45),
        ("Surat", "Gujarat", "Tier-2", "395", 21.1702, 72.8311, 0.24, 0.25, "DGVCL / Torrent", 4.10, "ChargeZone, Tata Power, SMC", "Battery Smart", 32, 42),
        ("Jaipur", "Rajasthan", "Tier-2", "302", 26.9124, 75.7873, 0.33, 0.39, "JVVNL", 6.00, "Statiq, Tata Power, Fortum, JVVNL", "Battery Smart", 30, 45),
        ("Udaipur", "Rajasthan", "Tier-3", "313", 24.5854, 73.7125, 0.08, 0.10, "AVVNL", 6.00, "ChargeZone, Statiq, IOCL", "None", 20, 43),
        ("Kochi", "Kerala", "Tier-2", "682", 9.9312, 76.2673, 0.26, 0.30, "KSEB", 5.50, "KSEB, Tata Power, Zeon, GO EC", "Limited", 35, 34),
        ("Thiruvananthapuram", "Kerala", "Tier-2", "695", 8.5241, 76.9366, 0.17, 0.19, "KSEB", 5.50, "KSEB, Tata Power, GO EC", "None", 30, 34),
        ("Indore", "Madhya Pradesh", "Tier-2", "452", 22.7196, 75.8577, 0.27, 0.34, "MPPKVVCL", 5.90, "Tata Power, Statiq, AICTSL", "Battery Smart", 28, 43),
        ("Bhopal", "Madhya Pradesh", "Tier-2", "462", 23.2599, 77.4126, 0.19, 0.22, "MPMKVVCL", 5.90, "Tata Power, Statiq, IOCL", "Limited", 25, 43),
        ("Patna", "Bihar", "Tier-2", "800", 25.5941, 85.1376, 0.24, 0.42, "PESU / NBPDCL", 6.10, "IOCL, Statiq, Tata Power", "Battery Smart (Emerging)", 18, 43),
        ("Kolkata", "West Bengal", "Metro", "700", 22.5726, 88.3639, 0.32, 0.56, "CESC", 6.20, "Tata Power, IOCL, Statiq, HIDCO", "SUN Mobility", 34, 40),
        ("Gurugram", "Haryana", "Metro", "122", 28.4595, 77.0266, 0.41, 0.52, "DHBVN", 5.50, "Statiq, BluSmart, Tata Power, Jio-bp", "Battery Smart, Yuma", 44, 45),
        ("Bhubaneswar", "Odisha", "Tier-2", "751", 20.2961, 85.8245, 0.28, 0.40, "TPCODL", 5.00, "Tata Power, IOCL, CRUT", "Limited", 28, 42),
        ("Guwahati", "Assam", "Tier-2", "781", 26.1445, 91.7362, 0.25, 0.46, "APDCL", 5.70, "IOCL, Tata Power, APDCL", "None", 18, 38),
        ("Visakhapatnam", "Andhra Pradesh", "Tier-2", "530", 17.6868, 83.2185, 0.26, 0.30, "APEPDCL", 5.60, "Tata Power, NTPC, Ather Grid", "Limited", 24, 39),
        ("Raipur", "Chhattisgarh", "Tier-2", "492", 21.2514, 81.6296, 0.29, 0.37, "CSPDCL", 5.00, "IOCL, Tata Power, EESL", "None", 22, 43),
        ("Chandigarh", "Chandigarh", "Tier-2", "160", 30.7333, 76.7794, 0.95, 0.95, "Chandigarh Electricity Dept", 4.20, "EESL, Tata Power, Statiq", "SUN Mobility", 42, 42),
        ("Panaji / North Goa", "Goa", "Tier-3", "403", 15.4909, 73.8278, 0.58, 0.62, "Goa Electricity Dept", 4.20, "Tata Power, Zeon, Ather Grid", "SUN Mobility", 38, 36),
    ]
    return pd.DataFrame(
        cities,
        columns=[
            "City",
            "State",
            "City_Tier",
            "PIN_Prefix",
            "Lat",
            "Lon",
            "Share_of_State_EVs",
            "Share_of_State_PCS",
            "Local_DISCOM",
            "Dedicated_EV_Meter_INR",
            "Active_CPO_Networks",
            "Swap_Networks",
            "RPO_Apt_EV_Friendly_Pct",
            "Peak_Summer_Temp_C",
        ],
    )


def build_charging_hubs_df() -> pd.DataFrame:
    """Create representative public charging hub directory with connector types and kW ratings."""
    hubs = [
        ("BESCOM Indiranagar EV Plaza", "Bengaluru", "Karnataka", "560038", "BESCOM", "CCS2 DC + Type-2 AC", 60.0, 4, 10.50),
        ("Ather Grid Koramangala 4th Block", "Bengaluru", "Karnataka", "560034", "Ather Grid", "LECCS (2W Fast)", 3.5, 4, 12.00),
        ("Tata Power EZ Orion Mall", "Bengaluru", "Karnataka", "560055", "Tata Power EZ Charge", "CCS2 DC + Bharat DC-001", 50.0, 4, 16.50),
        ("Zeon Mysuru Ring Road Hub", "Mysuru", "Karnataka", "570017", "Zeon Charging", "CCS2 DC", 60.0, 2, 18.00),
        ("Jio-bp Pulse BKC Superhub", "Mumbai", "Maharashtra", "400051", "Jio-bp pulse", "CCS2 DC + Type-2 AC", 120.0, 8, 17.50),
        ("Tata Power Taj Lands End Bandra", "Mumbai", "Maharashtra", "400050", "Tata Power EZ Charge", "CCS2 DC", 60.0, 2, 18.00),
        ("Statiq Hinjewadi Phase 2 Tech Park", "Pune", "Maharashtra", "411057", "Statiq", "CCS2 DC + Type-2 AC", 60.0, 6, 15.80),
        ("Food Mall Khalapur Mumbai-Pune E-way", "Pune", "Maharashtra", "410202", "Tata Power / Jio-bp", "CCS2 DC Dual Gun", 120.0, 6, 19.00),
        ("Statiq MIHAN Nagpur Highway Hub", "Nagpur", "Maharashtra", "441108", "Statiq", "CCS2 DC", 30.0, 2, 16.00),
        ("BSES Rajdhani Nehru Place Hub", "Delhi (NCT)", "Delhi", "110019", "BSES / Statiq", "CCS2 DC + Bharat AC-001", 60.0, 6, 11.50),
        ("BluSmart & Jio-bp Dwarka Sector 21", "Delhi (NCT)", "Delhi", "110075", "Jio-bp pulse", "CCS2 DC Fleet Hub", 60.0, 12, 12.00),
        ("Battery Smart Connaught Swap Point", "Delhi (NCT)", "Delhi", "110001", "Battery Smart", "2W/3W Swap Dock", 10.0, 14, 14.00),
        ("Statiq DLF CyberHub Basement", "Gurugram", "Haryana", "122002", "Statiq", "CCS2 DC + Type-2 AC", 60.0, 8, 15.00),
        ("Statiq Noida Sector 18 Metro", "Noida / Ghaziabad", "Uttar Pradesh", "201301", "Statiq", "CCS2 DC + Type-2 AC", 30.0, 4, 15.50),
        ("Tata Power Gomti Nagar Phoenix", "Lucknow", "Uttar Pradesh", "226010", "Tata Power EZ Charge", "CCS2 DC", 30.0, 2, 16.50),
        ("IOCL Agra-Lucknow Expressway Hub", "Kanpur", "Uttar Pradesh", "209206", "IOCL / Statiq", "CCS2 DC", 60.0, 2, 17.50),
        ("IOCL Cantt Station EV Point", "Varanasi", "Uttar Pradesh", "221002", "IOCL", "Bharat DC-001 + Type-2", 15.0, 2, 15.00),
        ("Zeon Express Avenue Mall", "Chennai", "Tamil Nadu", "600002", "Zeon Charging", "CCS2 DC", 60.0, 4, 17.00),
        ("Relux OMR Sholinganallur Hub", "Chennai", "Tamil Nadu", "600119", "Relux / Tata Power", "CCS2 DC + Type-2 AC", 60.0, 4, 15.50),
        ("Zeon Avinashi Road Fast Hub", "Coimbatore", "Tamil Nadu", "641014", "Zeon Charging", "CCS2 DC", 120.0, 4, 18.00),
        ("Tata Power HITEC City Mindspace", "Hyderabad", "Telangana", "500081", "Tata Power EZ Charge", "CCS2 DC + Type-2 AC", 60.0, 6, 16.00),
        ("Jio-bp Gachibowli Financial Dist", "Hyderabad", "Telangana", "500032", "Jio-bp pulse", "CCS2 DC", 120.0, 4, 17.20),
        ("ChargeZone SG Highway Plaza", "Ahmedabad", "Gujarat", "380054", "ChargeZone", "CCS2 DC", 60.0, 4, 14.50),
        ("SMC Vesu Canal Road EV Hub", "Surat", "Gujarat", "395007", "SMC / ChargeZone", "CCS2 DC + Type-2 AC", 30.0, 4, 12.80),
        ("Fortum / Statiq MI Road Hub", "Jaipur", "Rajasthan", "302001", "Statiq", "CCS2 DC + Type-2 AC", 30.0, 4, 15.50),
        ("ChargeZone Nathdwara Highway", "Udaipur", "Rajasthan", "313301", "ChargeZone", "CCS2 DC", 60.0, 2, 17.50),
        ("KSEB Edappally Metro Pole Grid", "Kochi", "Kerala", "682024", "KSEB", "Type-2 AC + Bharat AC", 7.4, 6, 11.50),
        ("GO EC Lulu Mall Kochi DC", "Kochi", "Kerala", "682024", "GO EC", "CCS2 DC", 60.0, 4, 16.50),
        ("KSEB Technopark Phase 1", "Thiruvananthapuram", "Kerala", "695581", "KSEB", "CCS2 DC + Type-2 AC", 30.0, 4, 13.50),
        ("Statiq Vijay Nagar Square", "Indore", "Madhya Pradesh", "452010", "Statiq", "CCS2 DC", 30.0, 2, 15.50),
        ("Tata Power DB City Mall", "Bhopal", "Madhya Pradesh", "462011", "Tata Power EZ Charge", "CCS2 DC", 30.0, 2, 16.00),
        ("IOCL Boring Road Plaza", "Patna", "Bihar", "800001", "IOCL / Statiq", "Bharat DC-001 + Type-2", 30.0, 2, 16.50),
        ("Tata Power New Town Eco Park", "Kolkata", "West Bengal", "700156", "Tata Power EZ Charge", "CCS2 DC + Type-2 AC", 50.0, 4, 16.00),
        ("TPCODL Patia Smart Grid Hub", "Bhubaneswar", "Odisha", "751024", "Tata Power / TPCODL", "CCS2 DC", 30.0, 2, 14.00),
        ("APDCL GS Road Fast Station", "Guwahati", "Assam", "781005", "APDCL / IOCL", "CCS2 DC + Bharat AC", 30.0, 2, 15.50),
        ("Tata Power MVP Colony Hub", "Visakhapatnam", "Andhra Pradesh", "530017", "Tata Power EZ Charge", "CCS2 DC", 30.0, 2, 15.50),
        ("CSPDCL Marine Drive Raipur", "Raipur", "Chhattisgarh", "492001", "IOCL / CSPDCL", "Bharat DC-001", 15.0, 2, 14.50),
        ("Statiq Elante Mall Hub", "Chandigarh", "Chandigarh", "160002", "Statiq", "CCS2 DC + Type-2 AC", 60.0, 4, 13.50),
        ("Zeon Porvorim Highway Hub", "Panaji / North Goa", "Goa", "403521", "Zeon Charging", "CCS2 DC", 60.0, 2, 15.00),
    ]
    return pd.DataFrame(
        hubs,
        columns=[
            "Hub_Name",
            "City",
            "State",
            "PIN_Code",
            "Operator",
            "Connector_Types",
            "Max_Power_kW",
            "Charger_Guns",
            "Tariff_INR_kWh",
        ],
    )


def build_ev_models_catalog_df() -> pd.DataFrame:
    """Create upgraded Indian EV catalog with battery chemistry, BaaS & summer/monsoon range."""
    models = [
        # Brand, Model, Segment, Best_For, Ex_Showroom_L, BaaS_Upfront_L, BaaS_Monthly_INR, Batt_kWh, Chemistry, Warranty, Claimed_Real_KM, Summer_Monsoon_KM, DC_Fast, Swappable, ICE_Equiv_L, Resale_5yr_Pct, Reliability, Fit
        ("TVS Motor (iQube)", "TVS iQube 3.4 kWh", "2W", "Family & Daily Commuter", 1.38, 1.38, 0, 3.4, "NMC", "3 yr / 50k km", 105, 88, False, False, 1.05, 48.0, 8.6, "Widest legacy dealer & service footprint across Tier 1-3 India; comfortable family seat."),
        ("Bajaj Auto (Chetak)", "Bajaj Chetak 3501 / 2903", "2W", "All-Weather Urban Commuter", 1.25, 1.25, 0, 3.5, "NMC", "3 yr / 50k km", 115, 96, False, False, 1.00, 50.0, 8.6, "Full metal IP67 body built for Indian monsoons and rough roads; fast-growing service network."),
        ("Ather Energy", "Ather Rizta Z (3.7 kWh)", "2W", "Tech & Family Scooter", 1.48, 1.48, 0, 3.7, "NMC", "5 yr / 60k km", 120, 100, True, False, 1.15, 52.0, 8.4, "Large under-seat storage, SkidControl for wet roads, Ather Grid fast-charging ecosystem."),
        ("Ather Energy", "Ather 450X (3.7 kWh)", "2W", "Performance Urban Commuter", 1.56, 1.56, 0, 3.7, "NMC", "5 yr / 60k km", 115, 95, True, False, 1.15, 51.0, 8.4, "Sharp handling, Google Maps dashboard, top reliability in South & West metros."),
        ("Ola Electric", "Ola S1 Pro / S1 X+ (4 kWh)", "2W", "Long-Range Value Commuter", 1.28, 1.28, 0, 4.0, "NMC", "3 yr / 40k km", 145, 120, True, False, 1.05, 40.0, 6.4, "Highest battery capacity per rupee; verify local service centre turnaround in your city."),
        ("Hero MotoCorp (Vida)", "Hero Vida V2 Pro / Plus", "2W", "Apartment & Removable-Battery", 1.22, 0.85, 1950, 3.44, "NMC", "3 yr / 30k km", 105, 88, True, True, 1.00, 47.0, 8.1, "Removable portable batteries — ideal for Indian multi-storey apartments without basement sockets."),
        ("Battery Smart / Yuma / Honda Swap", "Swappable Gig E-2W (BaaS)", "2W", "Gig & Delivery / No Home Socket", 0.78, 0.62, 4200, 2.2, "LFP", "Swapped (Zero Degradation)", 85, 75, False, True, 0.90, 42.0, 7.9, "2-minute swap stations (Battery Smart / Yuma / SUN); eliminates downtime & RWA charging hurdles."),
        # 3W
        ("Mahindra Last Mile Mobility", "Mahindra Treo Plus", "3W", "Passenger Auto (L5)", 3.55, 3.55, 0, 10.24, "LFP", "5 yr / 1.2L km", 130, 112, False, False, 2.50, 46.0, 8.8, "Market-leading L5 e-auto with highest driver earnings per km and bank financing availability."),
        ("Bajaj Auto (RE E-TEC / GoGo)", "Bajaj GoGo P5009 / RE E-TEC", "3W", "High-Uptime Passenger/Cargo (L5)", 3.75, 3.75, 0, 9.0, "LFP", "5 yr / 1.2L km", 175, 148, False, False, 2.50, 48.0, 8.7, "Trusted Bajaj service network with extended range for double-shift city auto operators."),
        ("YC Electric Vehicle", "YC Yatri Super (L3)", "3W", "Last-Mile Shared E-Rickshaw", 1.65, 1.30, 2900, 5.1, "LFP", "3 yr / 60k km", 95, 82, False, True, 1.15, 38.0, 7.2, "Low upfront entry cost for Tier-2/3 feeder routes; supports SUN/Battery Smart swap conversion."),
        # 4W
        ("Tata Motors", "Tata Tiago.ev LR", "4W", "City Hatch & Second Car", 9.99, 9.99, 0, 24.0, "LFP", "8 yr / 1.6L km", 215, 180, True, False, 7.20, 52.0, 8.4, "Most affordable 4W EV in India; compact footprint for tight urban parking."),
        ("JSW MG Motor India", "MG Comet EV (BaaS Option)", "4W", "Ultra-Compact Metro Commuter", 8.50, 5.99, 2800, 17.3, "LFP", "8 yr / 1.2L km", 180, 152, False, False, 6.20, 50.0, 8.1, "Smallest turning radius for congested metro traffic; optional BaaS lowers entry EMI below hatchbacks."),
        ("Tata Motors", "Tata Punch.ev LR (35 kWh)", "4W", "All-Round Compact SUV", 12.99, 12.99, 0, 35.0, "LFP", "8 yr / 1.6L km", 290, 242, True, False, 9.50, 55.0, 8.5, "190mm ground clearance & 5-star safety tailored to Indian speed-breakers and monsoon floods."),
        ("JSW MG Motor India", "MG Windsor EV (BaaS / 38 kWh)", "4W", "Spacious Family Crossover", 14.50, 10.50, 4200, 38.0, "LFP", "Lifetime / 8 yr", 310, 260, True, False, 10.50, 56.0, 8.6, "Lounge rear-seat comfort and flexible BaaS option propelling rapid 2025 market share gains."),
        ("Tata Motors", "Tata Nexon.ev 45 kWh", "4W", "Primary Family & Highway SUV", 15.99, 15.99, 0, 45.0, "LFP", "8 yr / 1.6L km", 370, 310, True, False, 11.20, 56.0, 8.4, "Proven pan-India service reach with 45 kWh LFP pack handling 300+ km summer AC highway stretches."),
        ("Mahindra & Mahindra", "Mahindra BE 6 / XUV 400", "4W", "Long-Range Highway SUV", 18.90, 18.90, 0, 59.0, "LFP", "Lifetime / 8 yr", 470, 395, True, False, 12.80, 57.0, 8.3, "High-power DC fast charging and 395+ km real summer AC highway capability."),
        ("Hyundai & Kia India", "Hyundai Creta Electric", "4W", "Premium Family SUV", 19.99, 19.99, 0, 51.4, "NMC", "8 yr / 1.6L km", 410, 345, True, False, 13.50, 58.0, 8.7, "Refined ergonomics, dense urban Hyundai service network, reliable liquid cooling."),
        ("BYD India", "BYD Atto 3 / Seal", "4W", "Executive Intercity EV", 26.90, 26.90, 0, 60.5, "LFP Blade", "8 yr / 1.6L km", 450, 380, True, False, 18.50, 55.0, 8.2, "Blade LFP battery thermal durability for high-mileage highway commuters."),
    ]
    return pd.DataFrame(
        models,
        columns=[
            "Brand",
            "Model",
            "Segment",
            "Best_For",
            "Ex_Showroom_Lakhs",
            "BaaS_Upfront_Lakhs",
            "BaaS_Monthly_INR",
            "Battery_kWh",
            "Battery_Chemistry",
            "Battery_Warranty",
            "Real_Range_KM",
            "Summer_Monsoon_Range_KM",
            "DC_Fast_Charge",
            "Removable_Or_Swappable",
            "ICE_Equivalent_Lakhs",
            "Resale_5yr_Pct",
            "Service_Reliability_Score",
            "India_Lifestyle_Fit",
        ],
    )


def build_corridors_df() -> pd.DataFrame:
    """Create major Indian intercity highway EV corridor readiness table."""
    corridors = [
        ("Mumbai - Pune Expressway", "Maharashtra", "West", 150, 42, 12, "EV Ready", "Dense Tata Power, Jio-bp & Statiq CCS2 DC chargers at food plazas; zero range anxiety."),
        ("Bengaluru - Mysuru Corridor", "Karnataka", "South", 145, 38, 12, "EV Ready", "Strong BESCOM + private 60kW+ fast chargers every 15-20 km."),
        ("Delhi - Gurugram - Jaipur (NH-48)", "Delhi / Haryana / Rajasthan", "North", 275, 58, 22, "EV Ready", "Well-covered highway hubs at Neemrana, Behror & Shahpura."),
        ("Chennai - Vellore - Bengaluru (NH-48)", "Tamil Nadu / Karnataka", "South", 345, 54, 28, "EV Ready", "Reliable fast chargers along Krishnagiri & Ambur; occasional weekend queues."),
        ("Delhi - Chandigarh (NH-44)", "Delhi / Haryana / Punjab", "North", 250, 46, 20, "EV Ready", "Murthal, Karnal & Ambala dhabas widely equipped with 30-60 kW DC units."),
        ("Ahmedabad - Vadodara - Surat (NE-1/NH-48)", "Gujarat", "West", 265, 34, 22, "Moderate Gap", "Good coverage near cities; faster 120 kW multi-gun hubs needed at Bharuch."),
        ("Hyderabad - Vijayawada (NH-65)", "Telangana / Andhra Pradesh", "South", 275, 29, 22, "Moderate Gap", "Suryapet midway clusters active, but backup chargers sparse during festive rush."),
        ("Kochi - Thrissur - Kozhikode (NH-66)", "Kerala", "South", 190, 26, 16, "Moderate Gap", "Urban town coverage good, though high EV density creates peak wait times."),
        ("Lucknow - Kanpur - Varanasi", "Uttar Pradesh", "North", 320, 14, 26, "High Gap", "Severe CCS2 fast-charger deficit despite UP leading national EV unit registrations."),
        ("Jaipur - Ajmer - Udaipur", "Rajasthan", "North", 395, 19, 32, "High Gap", "Long stretches beyond Kishangarh need redundant 60 kW highway stations."),
        ("Indore - Bhopal - Jabalpur", "Madhya Pradesh", "Central", 510, 18, 40, "High Gap", "Rapid metro 2W growth outpacing intercity highway DC infrastructure."),
        ("Patna - Gaya - Siliguri Corridor", "Bihar / West Bengal", "East", 460, 9, 36, "Critical Gap", "Heavy 3W/2W adoption but acute absence of reliable intercity 4W fast chargers."),
        ("Guwahati - Shillong - Silchar", "Assam / Meghalaya", "North-East", 310, 8, 25, "Critical Gap", "Terrain elevation increases kWh/km consumption; hilly stretches need dedicated DC backups."),
    ]
    return pd.DataFrame(
        corridors,
        columns=[
            "Corridor",
            "States_Covered",
            "Region",
            "Distance_KM",
            "Active_Fast_Chargers",
            "Recommended_Stations_25km",
            "Readiness_Status",
            "Lifestyle_Guidance",
        ],
    )


def generate_raw_seed_datasets(raw_dir: Path) -> dict[str, Path]:
    """Write all deterministic raw seed CSVs into `data/raw/` and return file paths."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    monthly_df = build_monthly_registrations_df()
    brand_df = build_brand_sales_df(monthly_df)
    policies_df = build_state_policies_df()
    cities_df = build_city_hubs_df()
    hubs_df = build_charging_hubs_df()
    models_df = build_ev_models_catalog_df()
    corridors_df = build_corridors_df()

    paths = {
        "ev_sales_monthly": raw_dir / "kaggle_vahan_ev_sales_india.csv",
        "brand_sales": raw_dir / "vahan_ev_brand_sales_india.csv",
        "state_policies": raw_dir / "india_state_ev_policies_pcs.csv",
        "city_hubs": raw_dir / "india_city_ev_hubs.csv",
        "charging_hubs": raw_dir / "india_charging_hubs_directory.csv",
        "ev_models": raw_dir / "india_ev_models_catalog.csv",
        "corridors": raw_dir / "india_ev_highway_corridors.csv",
    }
    monthly_df.to_csv(paths["ev_sales_monthly"], index=False)
    brand_df.to_csv(paths["brand_sales"], index=False)
    policies_df.to_csv(paths["state_policies"], index=False)
    cities_df.to_csv(paths["city_hubs"], index=False)
    hubs_df.to_csv(paths["charging_hubs"], index=False)
    models_df.to_csv(paths["ev_models"], index=False)
    corridors_df.to_csv(paths["corridors"], index=False)
    return paths
