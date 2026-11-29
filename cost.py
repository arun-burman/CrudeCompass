"""
cost.py — Maritime Route Freight, Bunker, Tariff, Sanction & Weather-Penalty Cost Engine
Compatible with:
  - `risk.py` (uses weather risk report to compute rough-sea bunker fuel penalties)
  - DataFrames (`routes_df`, `waypoints_df`, `ports_df`) OR SQLite (`sample.db`)
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd


# ==============================================================================
# 1. DEFAULT INDIA-SPECIFIC MARITIME & CRUDE LOGISTICS PARAMETERS
# ==============================================================================

DEFAULT_COST_CONFIG: Dict[str, Any] = {
    # Vessel & Bunker Assumptions (Standard Aframax / Suezmax Crude Tanker)
    "default_cargo_barrels": 750_000.0,        # ~100,000 DWT Aframax standard load
    "crude_price_usd_per_bbl": 76.0,           # Benchmark Brent/Indian basket crude price
    "vessel_speed_knots": 13.5,                # Service speed (~25.0 km/h)
    "base_fuel_burn_tons_per_day": 42.0,       # Main + auxiliary engine VLSFO consumption
    "bunker_price_usd_per_ton": 580.0,         # VLSFO bunker fuel price (USD/MT)
    "daily_charter_rate_usd": 32_000.0,        # Time-charter equivalent (TCE) opex/day

    # Canal & Chokepoint Transit Tolls (USD per transit)
    "suez_canal_toll_usd": 365_000.0,
    "cape_route_surcharge_usd": 15_000.0,      # Extra pilotage/weather routing off South Africa

    # Insurance & War-Risk Premiums (% of cargo value)
    "base_marine_insurance_pct": 0.0008,       # 0.08% standard hull & cargo insurance
    "chokepoint_war_risk_pct": 0.0015,         # +0.15% for Red Sea / Hormuz / Bab-el-Mandeb

    # Indian Port Handling & Tariff Defaults
    "default_origin_port_fee_usd": 45_000.0,
    "default_indian_port_fee_usd": 55_000.0,
    "indian_crude_customs_duty_pct": 0.0,      # Basic Customs Duty on crude petroleum in India is 0%
    "indian_nccd_usd_per_ton": 0.60,           # National Calamity Contingent Duty (~INR 50/MT)
    "port_congestion_buffer_days": 1.2,        # Average anchorage/berthing wait at Indian ports
}

# Indian Discharge Port Specific Fees (USD per call)
INDIAN_PORT_FEES_USD: Dict[str, float] = {
    "mumbai": 58_000.0,
    "jnpt": 60_000.0,
    "vadinar": 52_000.0,
    "sikka": 52_000.0,
    "mundra": 54_000.0,
    "kandla": 50_000.0,
    "paradip": 49_000.0,
    "visakhapatnam": 51_000.0,
    "vizag": 51_000.0,
    "kochi": 53_000.0,
    "cochin": 53_000.0,
    "mangalore": 50_000.0,
    "new mangalore": 50_000.0,
    "haldia": 62_000.0,
    "chennai": 55_000.0,
    "ennore": 54_000.0,
}

# Sanctions & Geopolitical Compliance Risk Tiers by Origin Country / Region
SANCTION_PROFILES: Dict[str, Dict[str, Any]] = {
    "russia": {
        "sanction_status": "PRICE_CAP_MONITORED",
        "compliance_surcharge_pct": 0.0045,    # +0.45% shadow-fleet/P&I club & attestation overhead
        "extra_insurance_pct": 0.0025,
    },
    "iran": {
        "sanction_status": "HIGH_SANCTION_RISK",
        "compliance_surcharge_pct": 0.0120,    # +1.20% secondary-sanction/STS transfer risk premium
        "extra_insurance_pct": 0.0050,
    },
    "venezuela": {
        "sanction_status": "CONDITIONAL_LICENSE",
        "compliance_surcharge_pct": 0.0050,
        "extra_insurance_pct": 0.0020,
    },
    "libya": {
        "sanction_status": "FORCE_MAJEURE_WATCH",
        "compliance_surcharge_pct": 0.0015,
        "extra_insurance_pct": 0.0012,
    },
    "default": {
        "sanction_status": "CLEAR",
        "compliance_surcharge_pct": 0.0,
        "extra_insurance_pct": 0.0,
    },
}


# ==============================================================================
# 2. DATA LOADERS (CSV / DATAFRAMES / SQLITE SAMPLE.DB)
# ==============================================================================

def load_cost_data_from_db(
    db_path: Union[str, Path] = "sample.db",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Directly reads `routes`, `waypoints` (if present), and `ports` tables from SQLite DB.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        routes_df = pd.read_sql_query("SELECT * FROM routes", conn)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        ports_df = (
            pd.read_sql_query("SELECT * FROM ports", conn)
            if "ports" in tables
            else pd.DataFrame()
        )
        waypoints_df = (
            pd.read_sql_query("SELECT * FROM waypoints", conn)
            if "waypoints" in tables
            else pd.DataFrame()
        )
    finally:
        conn.close()

    return routes_df, waypoints_df, ports_df


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _resolve_route_distance_km(
    route_row: pd.Series,
    route_waypoints: pd.DataFrame,
) -> float:
    """
    Extracts route distance in km from `routes_df` columns or computes from `waypoints_df`.
    """
    for col in ("distance_km", "total_km", "length_km", "cum_km"):
        if col in route_row and pd.notna(route_row[col]) and float(route_row[col]) > 0:
            return float(route_row[col])

    if not route_waypoints.empty:
        if "cum_km" in route_waypoints.columns and route_waypoints["cum_km"].notna().any():
            max_cum = float(route_waypoints["cum_km"].max())
            if max_cum > 0:
                return max_cum

        if {"lat", "lon"}.issubset(route_waypoints.columns) and len(route_waypoints) >= 2:
            ordered = (
                route_waypoints.sort_values("seq")
                if "seq" in route_waypoints.columns
                else route_waypoints
            )
            coords = list(zip(ordered["lat"].astype(float), ordered["lon"].astype(float)))
            dist = sum(
                _haversine_km(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
                for i in range(len(coords) - 1)
            )
            if dist > 0:
                return dist

    # Fallback conservative distance if neither distance column nor waypoints are provided
    return 6500.0


def _resolve_port_metadata(
    route_row: pd.Series,
    ports_df: Optional[pd.DataFrame],
) -> Dict[str, str]:
    """
    Resolves origin port/country and destination Indian port from `ports_df` or route name.
    """
    route_name = str(route_row.get("name", ""))
    origin_name = ""
    origin_country = ""
    dest_name = ""

    if ports_df is not None and not ports_df.empty and "port_id" in ports_df.columns:
        port_lookup = ports_df.set_index("port_id").to_dict(orient="index")
        orig_id = route_row.get("origin_port_id")
        dest_id = route_row.get("dest_port_id")

        if orig_id in port_lookup:
            origin_name = str(port_lookup[orig_id].get("name", port_lookup[orig_id].get("port_name", "")))
            origin_country = str(port_lookup[orig_id].get("country", ""))
        if dest_id in port_lookup:
            dest_name = str(port_lookup[dest_id].get("name", port_lookup[dest_id].get("port_name", "")))

    # Fallback parsing from route name e.g. "Es Sider (Libya) to Mumbai (base)"
    if not origin_name and " to " in route_name.lower():
        parts = route_name.split(" to ", 1)
        origin_name = parts[0].strip()
        dest_name = dest_name or parts[1].split("(")[0].strip()

    if not origin_country and "(" in origin_name and ")" in origin_name:
        origin_country = origin_name.split("(")[1].split(")")[0].strip()

    return {
        "origin_port": origin_name or "Unknown Origin",
        "origin_country": origin_country or "Unknown",
        "dest_port": dest_name or "Indian Discharge Port",
    }


# ==============================================================================
# 3. WEATHER & WAVE-HEIGHT PENALTY MODEL
# ==============================================================================

def compute_weather_fuel_penalty(
    weather_report: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Translates marine weather metrics (from `risk.py`'s `calculate_route_weather_risk`)
    into vessel speed-loss factor and bunker fuel burn multiplier.

    Physical basis:
      - Added wave resistance scales roughly quadratically above 1.5m significant wave height.
      - Strong adverse currents (> 3 km/h) and low visibility (< 5 km) force slow-steaming / detours.
    """
    if not weather_report:
        return {
            "fuel_penalty_multiplier": 1.0,
            "voyage_time_multiplier": 1.0,
            "weather_risk_score_used": 0.0,
        }

    risk_score = float(weather_report.get("weather_risk_score") or 0.0)
    max_wave = weather_report.get("max_wave_height_m")
    max_curr = weather_report.get("max_current_speed_kmph")
    min_vis = weather_report.get("min_visibility_m")

    # 1. Wave height added resistance penalty
    wave_penalty = 0.0
    if max_wave is not None and not pd.isna(max_wave) and float(max_wave) > 1.5:
        excess_wave = float(max_wave) - 1.5
        # +2.2% fuel burn per meter above 1.5m, quadratic bump in heavy swell
        wave_penalty = 0.022 * excess_wave + 0.006 * (excess_wave ** 2)

    # 2. Ocean current drag penalty
    curr_penalty = 0.0
    if max_curr is not None and not pd.isna(max_curr) and float(max_curr) > 2.5:
        curr_penalty = 0.012 * (float(max_curr) - 2.5)

    # 3. Low visibility slow-steaming delay
    vis_delay = 0.0
    if min_vis is not None and not pd.isna(min_vis) and float(min_vis) < 5000.0:
        vis_delay = 0.03 * ((5000.0 - float(min_vis)) / 5000.0)

    # 4. Composite risk score anchor (ensures smooth scaling even if individual max is missing)
    composite_penalty = 0.18 * (risk_score / 100.0)

    total_fuel_uplift = min(0.35, max(wave_penalty + curr_penalty, composite_penalty))
    total_time_uplift = min(0.25, total_fuel_uplift * 0.65 + vis_delay)

    return {
        "fuel_penalty_multiplier": round(1.0 + total_fuel_uplift, 4),
        "voyage_time_multiplier": round(1.0 + total_time_uplift, 4),
        "weather_risk_score_used": round(risk_score, 2),
    }


# ==============================================================================
# 4. CORE ROUTE COST CALCULATOR & MULTI-ROUTE COMPARISON
# ==============================================================================

def calculate_route_cost(
    route_id: int,
    routes_df: pd.DataFrame,
    waypoints_df: Optional[pd.DataFrame] = None,
    ports_df: Optional[pd.DataFrame] = None,
    weather_report: Optional[Dict[str, Any]] = None,
    cargo_barrels: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Computes full landed voyage logistics cost (USD & USD/bbl) for a given `route_id`.
    """
    cfg = {**DEFAULT_COST_CONFIG, **(config or {})}
    barrels = float(cargo_barrels or cfg["default_cargo_barrels"])
    cargo_tons = barrels / 7.33  # Standard crude oil conversion (~7.33 bbl per metric ton)
    cargo_value_usd = barrels * float(cfg["crude_price_usd_per_bbl"])

    route_match = routes_df[routes_df["route_id"] == route_id]
    if route_match.empty:
        raise ValueError(f"route_id={route_id} not found in routes_df.")
    route_row = route_match.iloc[0]

    route_name = str(route_row.get("name", f"Route {route_id}"))
    route_type = str(route_row.get("route_type", "base")).lower()

    route_wps = (
        waypoints_df[waypoints_df["route_id"] == route_id]
        if (waypoints_df is not None and not waypoints_df.empty and "route_id" in waypoints_df.columns)
        else pd.DataFrame()
    )

    distance_km = _resolve_route_distance_km(route_row, route_wps)
    port_meta = _resolve_port_metadata(route_row, ports_df)
    weather_adj = compute_weather_fuel_penalty(weather_report)

    # --- A. Voyage Duration & Fuel Cost ---
    speed_kmph = float(cfg["vessel_speed_knots"]) * 1.852
    base_sailing_days = distance_km / speed_kmph
    adjusted_sailing_days = base_sailing_days * weather_adj["voyage_time_multiplier"]
    total_voyage_days = adjusted_sailing_days + float(cfg["port_congestion_buffer_days"])

    base_fuel_tons = base_sailing_days * float(cfg["base_fuel_burn_tons_per_day"])
    actual_fuel_tons = base_fuel_tons * weather_adj["fuel_penalty_multiplier"]
    extra_weather_fuel_tons = actual_fuel_tons - base_fuel_tons

    base_bunker_cost_usd = base_fuel_tons * float(cfg["bunker_price_usd_per_ton"])
    weather_fuel_penalty_usd = extra_weather_fuel_tons * float(cfg["bunker_price_usd_per_ton"])
    charter_hire_cost_usd = total_voyage_days * float(cfg["daily_charter_rate_usd"])

    # --- B. Canal & Chokepoint Tolls ---
    name_lower = route_name.lower()
    is_cape = ("cape" in route_type) or ("cape" in name_lower)
    uses_suez = (not is_cape) and any(
        k in name_lower
        for k in ("suez", "med", "libya", "es sider", "algeria", "egypt", "black sea", "novorossiysk", "usa", "houston", "rotterdam", "north sea")
    )

    canal_toll_usd = 0.0
    if uses_suez:
        canal_toll_usd = float(cfg["suez_canal_toll_usd"])
    elif is_cape:
        canal_toll_usd = float(cfg["cape_route_surcharge_usd"])

    # --- C. Indian Port Charges & Statutory Tariffs ---
    dest_key = port_meta["dest_port"].lower().strip()
    indian_port_fee_usd = float(cfg["default_indian_port_fee_usd"])
    for key, fee in INDIAN_PORT_FEES_USD.items():
        if key in dest_key:
            indian_port_fee_usd = fee
            break

    origin_port_fee_usd = float(cfg["default_origin_port_fee_usd"])
    customs_duty_usd = cargo_value_usd * float(cfg["indian_crude_customs_duty_pct"])
    nccd_tariff_usd = cargo_tons * float(cfg["indian_nccd_usd_per_ton"])
    total_port_and_tariff_usd = (
        origin_port_fee_usd + indian_port_fee_usd + customs_duty_usd + nccd_tariff_usd
    )

    # --- D. Sanctions, Compliance & Marine Insurance ---
    country_key = port_meta["origin_country"].lower()
    sanction_profile = SANCTION_PROFILES["default"]
    for c_key, profile in SANCTION_PROFILES.items():
        if c_key != "default" and (c_key in country_key or c_key in name_lower):
            sanction_profile = profile
            break

    chokepoint_war_risk = (
        float(cfg["chokepoint_war_risk_pct"])
        if any(k in name_lower for k in ("red sea", "suez", "hormuz", "basrah", "ras tanura", "fujairah", "jebel dhanna", "kuwait"))
        else 0.0
    )

    total_insurance_pct = (
        float(cfg["base_marine_insurance_pct"])
        + chokepoint_war_risk
        + float(sanction_profile["extra_insurance_pct"])
    )
    insurance_cost_usd = cargo_value_usd * total_insurance_pct
    sanction_compliance_usd = cargo_value_usd * float(sanction_profile["compliance_surcharge_pct"])

    # --- E. Total Voyage Logistics Cost ---
    total_logistics_cost_usd = (
        base_bunker_cost_usd
        + weather_fuel_penalty_usd
        + charter_hire_cost_usd
        + canal_toll_usd
        + total_port_and_tariff_usd
        + insurance_cost_usd
        + sanction_compliance_usd
    )
    cost_per_barrel_usd = total_logistics_cost_usd / barrels

    return {
        "route_id": int(route_id),
        "route_name": route_name,
        "route_type": route_type,
        "origin_port": port_meta["origin_port"],
        "origin_country": port_meta["origin_country"],
        "dest_port": port_meta["dest_port"],
        "distance_km": round(distance_km, 1),
        "estimated_voyage_days": round(total_voyage_days, 2),
        "cargo_barrels": round(barrels, 0),
        "sanction_status": sanction_profile["sanction_status"],
        "weather_risk_score_used": weather_adj["weather_risk_score_used"],
        "base_bunker_cost_usd": round(base_bunker_cost_usd, 2),
        "weather_fuel_penalty_usd": round(weather_fuel_penalty_usd, 2),
        "charter_hire_cost_usd": round(charter_hire_cost_usd, 2),
        "canal_toll_usd": round(canal_toll_usd, 2),
        "port_and_tariff_cost_usd": round(total_port_and_tariff_usd, 2),
        "insurance_cost_usd": round(insurance_cost_usd, 2),
        "sanction_compliance_usd": round(sanction_compliance_usd, 2),
        "total_logistics_cost_usd": round(total_logistics_cost_usd, 2),
        "cost_per_barrel_usd": round(cost_per_barrel_usd, 3),
    }


def compare_route_costs(
    route_ids: List[int],
    routes_df: pd.DataFrame,
    waypoints_df: Optional[pd.DataFrame] = None,
    ports_df: Optional[pd.DataFrame] = None,
    weather_reports_by_route: Optional[Dict[int, Dict[str, Any]]] = None,
    cargo_barrels: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates and ranks candidate routes from lowest to highest total logistics cost.
    """
    weather_map = weather_reports_by_route or {}
    evaluations = [
        calculate_route_cost(
            route_id=rid,
            routes_df=routes_df,
            waypoints_df=waypoints_df,
            ports_df=ports_df,
            weather_report=weather_map.get(rid),
            cargo_barrels=cargo_barrels,
            config=config,
        )
        for rid in route_ids
    ]

    ranked = sorted(evaluations, key=lambda x: x["total_logistics_cost_usd"])
    cheapest = ranked[0] if ranked else None

    return {
        "cheapest_route_id": cheapest["route_id"] if cheapest else None,
        "cheapest_route": cheapest["route_name"] if cheapest else None,
        "lowest_total_cost_usd": cheapest["total_logistics_cost_usd"] if cheapest else None,
        "lowest_cost_per_barrel_usd": cheapest["cost_per_barrel_usd"] if cheapest else None,
        "routes": ranked,
    }