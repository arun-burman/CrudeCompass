"""
risk.py — CrudeCompass Weather-Based Maritime Route Risk Engine

Evaluates marine weather risk across route waypoints using outputs from
`stat_weather_data.py` (`waypoint_weather.csv` or `fetch_weather()` results)
and integrates cleanly with `cost.py`.

Inputs supported:
  - routes CSV:    route_id, name, origin_port_id, dest_port_id, route_type, distance_km, alt_of_route_id, note
  - waypoints CSV: point_id, route_id, seq, lat, lon, cum_km
  - weather CSV:   point_id, timestamp, wave_height_m, wave_period_s,
                   ocean_current_speed_kmph, ocean_current_direction_deg, visibility_m
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


# ==============================================================================
# 1. CONFIGURABLE WEATHER RISK THRESHOLDS & WEIGHTS
# ==============================================================================

# Component weights (must sum to 1.0)
WEIGHT_WAVE_HEIGHT: float = 0.35       # Significant wave height hazard
WEIGHT_WAVE_STEEPNESS: float = 0.20    # Short-period steep waves (slamming/pitching risk)
WEIGHT_CURRENT_FORCE: float = 0.25     # Strong / opposing ocean current hazard
WEIGHT_VISIBILITY: float = 0.20        # Low visibility (fog, squalls, collision risk)

# Operational maritime reference thresholds (Tanker / VLCC / Suezmax safety limits)
WAVE_HEIGHT_SAFE_M: float = 1.5        # Below this: minimal wave risk
WAVE_HEIGHT_SEVERE_M: float = 6.0      # At/above this: 100/100 wave height risk

STEEPNESS_SAFE_RATIO: float = 0.02     # wave_height / wavelength threshold (calm swell)
STEEPNESS_SEVERE_RATIO: float = 0.08   # At/above this: dangerous steep sea state

CURRENT_SAFE_KMPH: float = 1.5         # Below this: minimal current hazard
CURRENT_SEVERE_KMPH: float = 8.0       # At/above this: 100/100 current hazard

VISIBILITY_CLEAR_M: float = 10_000.0   # >= 10 km: clear visibility (0 risk)
VISIBILITY_DANGER_M: float = 1_000.0   # <= 1 km: dense fog / heavy squall (100 risk)

# Peak-vs-Mean blending: accounts for both sustained rough seas and severe storm spikes
MEAN_RISK_BLEND: float = 0.60
PEAK_RISK_BLEND: float = 0.40

EARTH_RADIUS_KM: float = 6371.0088


# ==============================================================================
# 2. GEODESIC & VECTOR HELPERS (North = 0 deg, East = 90 deg)
# ==============================================================================

def forward_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Ship travel vector bearing from (lat1, lon1) -> (lat2, lon2).
    Convention: North = 0 deg, East = 90 deg, South = 180 deg, West = 270 deg.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)

    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def smallest_angle_diff_deg(angle_a: float, angle_b: float) -> float:
    """Smallest angular difference in [0, 180] degrees."""
    return abs(((angle_a - angle_b + 180.0) % 360.0) - 180.0)


def _clamp_score(value: float) -> float:
    """Clamps a risk score into [0.0, 100.0]."""
    return float(max(0.0, min(100.0, value)))


# ==============================================================================
# 3. INDIVIDUAL WEATHER HAZARD SUB-SCORES (0 to 100)
# ==============================================================================

def score_wave_height(wave_height_m: float) -> float:
    """Scores significant wave height hazard from 0 (calm) to 100 (severe)."""
    if wave_height_m <= WAVE_HEIGHT_SAFE_M:
        return 0.0
    ratio = (wave_height_m - WAVE_HEIGHT_SAFE_M) / (WAVE_HEIGHT_SEVERE_M - WAVE_HEIGHT_SAFE_M)
    return _clamp_score(ratio * 100.0)


def score_wave_steepness(wave_height_m: float, wave_period_s: float) -> float:
    """
    Computes deep-water wave steepness S = H / L, where L = (g * T^2) / (2 * pi).
    Short-period high waves cause severe vessel slamming and cargo stress.
    """
    if wave_height_m <= 0.0 or wave_period_s <= 0.0:
        return 0.0
    wavelength_m = (9.80665 * (wave_period_s ** 2)) / (2.0 * math.pi)
    steepness = wave_height_m / max(wavelength_m, 1.0)

    if steepness <= STEEPNESS_SAFE_RATIO:
        return 0.0
    ratio = (steepness - STEEPNESS_SAFE_RATIO) / (STEEPNESS_SEVERE_RATIO - STEEPNESS_SAFE_RATIO)
    return _clamp_score(ratio * 100.0)


def score_ocean_current(
    current_speed_kmph: float,
    current_dir_deg: Optional[float] = None,
    ship_bearing_deg: Optional[float] = None,
) -> float:
    """
    Scores ocean current risk based on speed and directional opposition to ship heading.
    Head-on currents amplify navigational/control hazard; following currents reduce it.
    """
    if current_speed_kmph <= CURRENT_SAFE_KMPH:
        base_score = 0.0
    else:
        ratio = (current_speed_kmph - CURRENT_SAFE_KMPH) / (CURRENT_SEVERE_KMPH - CURRENT_SAFE_KMPH)
        base_score = _clamp_score(ratio * 100.0)

    if current_dir_deg is None or ship_bearing_deg is None or pd.isna(current_dir_deg):
        return base_score

    # delta_theta = 0 deg (following) -> 0.75x risk; 180 deg (head-on) -> 1.25x risk
    delta_theta = smallest_angle_diff_deg(ship_bearing_deg, float(current_dir_deg))
    direction_factor = 1.0 - 0.25 * math.cos(math.radians(delta_theta))
    return _clamp_score(base_score * direction_factor)


def score_visibility(visibility_m: float) -> float:
    """Scores low-visibility collision/navigation risk from 0 (>=10 km) to 100 (<=1 km)."""
    if visibility_m >= VISIBILITY_CLEAR_M:
        return 0.0
    if visibility_m <= VISIBILITY_DANGER_M:
        return 100.0
    ratio = (VISIBILITY_CLEAR_M - visibility_m) / (VISIBILITY_CLEAR_M - VISIBILITY_DANGER_M)
    return _clamp_score(ratio * 100.0)


def classify_risk_band(risk_score: float) -> str:
    """Maps a 0–100 numerical risk score to a human-readable operational tier."""
    if risk_score < 25.0:
        return "LOW"
    if risk_score < 50.0:
        return "MODERATE"
    if risk_score < 75.0:
        return "HIGH"
    return "CRITICAL"


# ==============================================================================
# 4. WAYPOINT & ROUTE WEATHER RISK ENGINE
# ==============================================================================

def _prepare_ordered_waypoints(waypoints_df: pd.DataFrame, route_id: int) -> pd.DataFrame:
    """
    Orders waypoints from ORIGIN -> DESTINATION.
    In `seeding_waypoints.csv`, seq=1 starts at the Indian destination port,
    so sorting `seq` DESCENDING gives the true ship heading vector.
    """
    sub = waypoints_df[waypoints_df["route_id"] == route_id].copy()
    if sub.empty:
        return sub
    return sub.sort_values("seq", ascending=False).reset_index(drop=True)


def weather_results_to_df(
    weather_results: List[Tuple[int, List[Dict[str, Any]]]],
) -> pd.DataFrame:
    """
    Converts the return value of either `fetch_weather()` or `call_weather_api()`
    from `stat_weather_data.py` into a standardized DataFrame matching `waypoint_weather.csv`.
    """
    rows: List[Dict[str, Any]] = []
    for point_id, records in weather_results:
        for rec in records:
            wh = rec.get("wave_height_m") if rec.get("wave_height_m") is not None else rec.get("wave_height")
            wp = rec.get("wave_period_s") if rec.get("wave_period_s") is not None else rec.get("wave_period")
            cs = rec.get("ocean_current_speed_kmph") if rec.get("ocean_current_speed_kmph") is not None else rec.get("ocean_current_speed")
            cd = rec.get("ocean_current_direction_deg") if rec.get("ocean_current_direction_deg") is not None else rec.get("ocean_current_direction")
            vis = rec.get("visibility_m") if rec.get("visibility_m") is not None else rec.get("visibility")

            rows.append(
                {
                    "point_id": point_id,
                    "timestamp": rec.get("timestamp"),
                    "wave_height_m": wh,
                    "wave_period_s": wp,
                    "ocean_current_speed_kmph": cs,
                    "ocean_current_direction_deg": cd,
                    "visibility_m": vis,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "point_id",
                "timestamp",
                "wave_height_m",
                "wave_period_s",
                "ocean_current_speed_kmph",
                "ocean_current_direction_deg",
                "visibility_m",
            ]
        )
    return pd.DataFrame(rows)

def calculate_route_weather_risk(
    route_id: int,
    routes_df: pd.DataFrame,
    waypoints_df: pd.DataFrame,
    weather_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Computes weather risk breakdown (0–100) for a single `route_id` using
    conservative arrival-window metrics (mean + worst-case percentile across timestamps).
    """
    route_match = routes_df[routes_df["route_id"] == route_id]
    if route_match.empty:
        raise ValueError(f"route_id={route_id} not found in routes_df")
    route_row = route_match.iloc[0]

    ordered_wp = _prepare_ordered_waypoints(waypoints_df, route_id)
    if ordered_wp.empty or weather_df is None or weather_df.empty:
        return {
            "route_id": int(route_id),
            "route_name": str(route_row["name"]),
            "route_type": str(route_row.get("route_type", "")),
            "waypoints_evaluated": 0,
            "weather_coverage_pct": 0.0,
            "wave_height_risk": 0.0,
            "wave_steepness_risk": 0.0,
            "current_risk": 0.0,
            "visibility_risk": 0.0,
            "max_wave_height_m": None,
            "min_visibility_m": None,
            "max_current_speed_kmph": None,
            "weather_risk_score": 0.0,
            "risk_level": "UNKNOWN",
        }

    # Compute leg headings for each waypoint
    bearings_by_point: Dict[int, float] = {}
    for i in range(len(ordered_wp) - 1):
        p1 = ordered_wp.iloc[i]
        p2 = ordered_wp.iloc[i + 1]
        bearings_by_point[int(p1["point_id"])] = forward_bearing_deg(
            p1["lat"], p1["lon"], p2["lat"], p2["lon"]
        )
    if len(ordered_wp) >= 2:
        last_pid = int(ordered_wp.iloc[-1]["point_id"])
        prev_pid = int(ordered_wp.iloc[-2]["point_id"])
        bearings_by_point[last_pid] = bearings_by_point[prev_pid]

    wp_ids = ordered_wp["point_id"].astype(int).tolist()
    w_sub = weather_df[weather_df["point_id"].isin(wp_ids)].copy()

    if w_sub.empty:
        return {
            "route_id": int(route_id),
            "route_name": str(route_row["name"]),
            "route_type": str(route_row.get("route_type", "")),
            "waypoints_evaluated": 0,
            "weather_coverage_pct": 0.0,
            "wave_height_risk": 0.0,
            "wave_steepness_risk": 0.0,
            "current_risk": 0.0,
            "visibility_risk": 0.0,
            "max_wave_height_m": None,
            "min_visibility_m": None,
            "max_current_speed_kmph": None,
            "weather_risk_score": 0.0,
            "risk_level": "UNKNOWN",
        }

    # Aggregate arrival window conservatively per waypoint (worst-case conditions in window)
    wp_agg = w_sub.groupby("point_id", as_index=False).agg(
        wave_height_m=("wave_height_m", "max"),
        wave_period_s=("wave_period_s", "min"),
        ocean_current_speed_kmph=("ocean_current_speed_kmph", "max"),
        ocean_current_direction_deg=("ocean_current_direction_deg", "mean"),
        visibility_m=("visibility_m", "min"),
    )

    wave_scores: List[float] = []
    steep_scores: List[float] = []
    curr_scores: List[float] = []
    vis_scores: List[float] = []
    wp_composite_scores: List[float] = []

    for _, row in wp_agg.iterrows():
        pid = int(row["point_id"])
        wh = float(row["wave_height_m"]) if pd.notna(row["wave_height_m"]) else 0.0
        wp_sec = float(row["wave_period_s"]) if pd.notna(row["wave_period_s"]) else 10.0
        cs = float(row["ocean_current_speed_kmph"]) if pd.notna(row["ocean_current_speed_kmph"]) else 0.0
        cd = float(row["ocean_current_direction_deg"]) if pd.notna(row["ocean_current_direction_deg"]) else None
        vis = float(row["visibility_m"]) if pd.notna(row["visibility_m"]) else VISIBILITY_CLEAR_M

        s_wave = score_wave_height(wh)
        s_steep = score_wave_steepness(wh, wp_sec)
        s_curr = score_ocean_current(cs, cd, bearings_by_point.get(pid))
        s_vis = score_visibility(vis)

        comp = (
            WEIGHT_WAVE_HEIGHT * s_wave
            + WEIGHT_WAVE_STEEPNESS * s_steep
            + WEIGHT_CURRENT_FORCE * s_curr
            + WEIGHT_VISIBILITY * s_vis
        )

        wave_scores.append(s_wave)
        steep_scores.append(s_steep)
        curr_scores.append(s_curr)
        vis_scores.append(s_vis)
        wp_composite_scores.append(comp)

    mean_risk = float(np.mean(wp_composite_scores))
    peak_risk = float(np.percentile(wp_composite_scores, 90))  # 90th percentile storm spike
    final_risk = _clamp_score(MEAN_RISK_BLEND * mean_risk + PEAK_RISK_BLEND * peak_risk)

    coverage_pct = (len(wp_agg) / max(len(ordered_wp), 1)) * 100.0

    return {
        "route_id": int(route_id),
        "route_name": str(route_row["name"]),
        "route_type": str(route_row.get("route_type", "")),
        "waypoints_evaluated": int(len(wp_agg)),
        "weather_coverage_pct": round(coverage_pct, 1),
        "wave_height_risk": round(float(np.mean(wave_scores)), 2),
        "wave_steepness_risk": round(float(np.mean(steep_scores)), 2),
        "current_risk": round(float(np.mean(curr_scores)), 2),
        "visibility_risk": round(float(np.mean(vis_scores)), 2),
        "max_wave_height_m": round(float(wp_agg["wave_height_m"].max()), 2),
        "min_visibility_m": round(float(wp_agg["visibility_m"].min()), 1),
        "max_current_speed_kmph": round(float(wp_agg["ocean_current_speed_kmph"].max()), 2),
        "weather_risk_score": round(final_risk, 2),
        "risk_level": classify_risk_band(final_risk),
    }


def compare_route_weather_risks(
    route_ids: List[int],
    routes_df: pd.DataFrame,
    waypoints_df: pd.DataFrame,
    weather_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Compares weather risk scores across candidate routes (e.g., Suez vs Cape)
    and identifies the safest maritime weather corridor.
    """
    results = [
        calculate_route_weather_risk(rid, routes_df, waypoints_df, weather_df)
        for rid in route_ids
    ]
    results.sort(key=lambda x: x["weather_risk_score"])
    safest = results[0] if results else None

    return {
        "safest_route": safest["route_name"] if safest else None,
        "safest_route_id": safest["route_id"] if safest else None,
        "lowest_weather_risk_score": safest["weather_risk_score"] if safest else None,
        "routes": results,
    }


# ==============================================================================
# 5. CSV LOADER HELPER
# ==============================================================================

def load_weather_risk_data(
    routes_path: Union[str, Path],
    waypoints_path: Union[str, Path],
    weather_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    routes_df = pd.read_csv(routes_path)
    waypoints_df = pd.read_csv(waypoints_path)
    weather_df = pd.read_csv(weather_path) if weather_path else None
    return routes_df, waypoints_df, weather_df











