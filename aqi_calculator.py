"""Official CPCB (India) National AQI Calculator & WHO 2021 Guideline Checker.

Reference breakpoints:
- CPCB National AQI (India), Oct 2014: https://www.pib.gov.in/newsite/printrelease.aspx?relid=110654
- WHO Global Air Quality Guidelines (2021): https://pmc.ncbi.nlm.nih.gov/articles/PMC12052406/
"""
from __future__ import annotations
from typing import Dict, Any, List, Tuple

# Breakpoints: list of (C_low, C_high, I_low, I_high)
# Units: PM2.5, PM10, NO2, SO2, O3 in ug/m3; CO in mg/m3
CPCB_BREAKPOINTS: Dict[str, List[Tuple[float, float, float, float]]] = {
    "pm25": [
        (0.0, 30.0, 0.0, 50.0),
        (30.0, 60.0, 51.0, 100.0),
        (60.0, 90.0, 101.0, 200.0),
        (90.0, 120.0, 201.0, 300.0),
        (120.0, 250.0, 301.0, 400.0),
        (250.0, 500.0, 401.0, 500.0),
    ],
    "pm10": [
        (0.0, 50.0, 0.0, 50.0),
        (50.0, 100.0, 51.0, 100.0),
        (100.0, 250.0, 101.0, 200.0),
        (250.0, 350.0, 201.0, 300.0),
        (350.0, 430.0, 301.0, 400.0),
        (430.0, 600.0, 401.0, 500.0),
    ],
    "no2": [
        (0.0, 40.0, 0.0, 50.0),
        (40.0, 80.0, 51.0, 100.0),
        (80.0, 180.0, 101.0, 200.0),
        (180.0, 280.0, 201.0, 300.0),
        (280.0, 400.0, 301.0, 400.0),
        (400.0, 600.0, 401.0, 500.0),
    ],
    "so2": [
        (0.0, 40.0, 0.0, 50.0),
        (40.0, 80.0, 51.0, 100.0),
        (80.0, 380.0, 101.0, 200.0),
        (380.0, 800.0, 201.0, 300.0),
        (800.0, 1600.0, 301.0, 400.0),
        (1600.0, 2400.0, 401.0, 500.0),
    ],
    "co": [
        (0.0, 1.0, 0.0, 50.0),
        (1.0, 2.0, 51.0, 100.0),
        (2.0, 10.0, 101.0, 200.0),
        (10.0, 17.0, 201.0, 300.0),
        (17.0, 34.0, 301.0, 400.0),
        (34.0, 50.0, 401.0, 500.0),
    ],
    "o3": [
        (0.0, 50.0, 0.0, 50.0),
        (50.0, 100.0, 51.0, 100.0),
        (100.0, 168.0, 101.0, 200.0),
        (168.0, 208.0, 201.0, 300.0),
        (208.0, 748.0, 301.0, 400.0),
        (748.0, 1000.0, 401.0, 500.0),
    ],
}

WHO_2021_LIMITS: Dict[str, Dict[str, Any]] = {
    "pm25": {"limit": 15.0, "unit": "ug/m3", "window": "24-hour", "label": "PM2.5"},
    "pm10": {"limit": 45.0, "unit": "ug/m3", "window": "24-hour", "label": "PM10"},
    "no2":  {"limit": 25.0, "unit": "ug/m3", "window": "24-hour", "label": "NO2"},
    "so2":  {"limit": 40.0, "unit": "ug/m3", "window": "24-hour", "label": "SO2"},
    "co":   {"limit": 4.0,  "unit": "mg/m3", "window": "24-hour", "label": "CO"},
    "o3":   {"limit": 100.0,"unit": "ug/m3", "window": "8-hour",  "label": "O3"},
}

AQI_CATEGORIES = [
    {"id": 0, "name": "Good", "range": "0-50", "min": 0, "max": 50, "color": "#16a34a",
     "advisory": "Minimal impact. Air quality is clean for outdoor activity."},
    {"id": 1, "name": "Satisfactory", "range": "51-100", "min": 51, "max": 100, "color": "#65a30d",
     "advisory": "Minor breathing discomfort to sensitive people."},
    {"id": 2, "name": "Moderately Polluted", "range": "101-200", "min": 101, "max": 200, "color": "#d97706",
     "advisory": "Breathing discomfort to people with lung or heart disease, children, and older adults."},
    {"id": 3, "name": "Poor", "range": "201-300", "min": 201, "max": 300, "color": "#ea580c",
     "advisory": "Breathing discomfort to most people on prolonged exposure; reduce heavy outdoor exertion."},
    {"id": 4, "name": "Very Poor", "range": "301-400", "min": 301, "max": 400, "color": "#dc2626",
     "advisory": "Respiratory illness on prolonged exposure; pronounced impact on people with lung or heart disease."},
    {"id": 5, "name": "Severe", "range": "401-500", "min": 401, "max": 500, "color": "#7f1d1d",
     "advisory": "Affects healthy people and seriously impacts those with existing respiratory or cardiac conditions."},
]


def pollutant_sub_index(pollutant: str, value: float) -> float:
    """Linear interpolation of CPCB AQI sub-index for one pollutant."""
    val = max(0.0, float(value))
    bps = CPCB_BREAKPOINTS[pollutant]
    for c_lo, c_hi, i_lo, i_hi in bps:
        if val <= c_hi:
            if c_hi == c_lo:
                return i_hi
            return i_lo + ((i_hi - i_lo) / (c_hi - c_lo)) * (val - c_lo)
    # Extrapolate capped at 500
    return 500.0


def category_from_aqi(aqi: float) -> Dict[str, Any]:
    val = max(0.0, min(500.0, float(aqi)))
    if val <= 50.0:
        return AQI_CATEGORIES[0]
    if val <= 100.0:
        return AQI_CATEGORIES[1]
    if val <= 200.0:
        return AQI_CATEGORIES[2]
    if val <= 300.0:
        return AQI_CATEGORIES[3]
    if val <= 400.0:
        return AQI_CATEGORIES[4]
    return AQI_CATEGORIES[5]


def compute_cpcb_aqi(readings: Dict[str, float]) -> Dict[str, Any]:
    """Compute CPCB National AQI, sub-indices, governing pollutant, and WHO ratios."""
    sub_indices: Dict[str, float] = {}
    who_ratios: Dict[str, float] = {}
    for key in ("pm25", "pm10", "no2", "so2", "co", "o3"):
        val = float(readings[key])
        sub_indices[key] = round(pollutant_sub_index(key, val), 2)
        who_ratios[key] = round(val / WHO_2021_LIMITS[key]["limit"], 2)

    governing_key = max(sub_indices, key=lambda k: sub_indices[k])
    overall_aqi = round(sub_indices[governing_key], 2)
    cat = category_from_aqi(overall_aqi)
    return {
        "cpcb_aqi": overall_aqi,
        "category": cat["name"],
        "category_id": cat["id"],
        "color": cat["color"],
        "advisory": cat["advisory"],
        "governing_pollutant": WHO_2021_LIMITS[governing_key]["label"],
        "sub_indices": sub_indices,
        "who_2021_ratios": who_ratios,
    }
