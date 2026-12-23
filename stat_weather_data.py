import pandas as pd
import requests
import sqlite3
from datetime import datetime, timedelta, timezone
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def create_retry_session(retries=4, backoff_factor=2.0):
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,  # waits 2s, 4s, 8s, 16s between retries
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


db_path=Path(__file__).resolve().parent/"sample.db"
table_name="waypoint_weather"
csv_path="waypoint_weather.csv"


def get_waypoints_data(route_id: int,db_path: str=db_path,  max_speed: float=28, min_speed: float=10) -> list[tuple]: #returns list of tuples (point_id,lat,lon,min_time,max_time)
    """Queries the waypoints table and returns a list of formatted tuples."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    query = """
        SELECT point_id, lat, lon, cum_km 
        FROM waypoints 
        WHERE route_id = ? 
        ORDER BY seq ASC
    """
    cursor.execute(query, (route_id,))
    rows = cursor.fetchall()
    conn.close()
    
    # Format each row as (point_id, lat, lon, cum_km/max_speed, cum_km/min_speed)
    return [
        (point_id, lat, lon, cum_km / max_speed, cum_km / min_speed)
        for point_id, lat, lon, cum_km in rows
    ]


def fetch_weather(route_id: int,db_path: str=db_path,max_speed: float=28,min_speed: float=10,current_time: datetime | None = None,batch_size: int = 50,) -> list[tuple[int, list[dict]]]:
    """
    Fetches marine parameters and visibility for all waypoints on a route
    using Open-Meteo's multi-coordinate batch API and connection pooling.
    """
    if current_time is None:
        current_time = datetime.now(timezone.utc)
    elif current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    max_forecast_dt = current_time + timedelta(days=8)
    waypoints = get_waypoints_data( route_id,db_path, max_speed, min_speed)
    weather_results: list[tuple[int, list[dict]]] = []

    # Filter out waypoints whose earliest arrival exceeds the 16-day forecast limit
    valid_waypoints = []
    for point_id, lat, lon, start_offset, end_offset in waypoints:
        start_dt = current_time + timedelta(hours=start_offset) 
        end_dt = min(current_time + timedelta(hours=end_offset), max_forecast_dt) 
        if start_dt <= max_forecast_dt:
            valid_waypoints.append((point_id, lat, lon, start_dt, end_dt))
        else:
            weather_results.append((point_id, []))

    # Reuse TCP/TLS connections across all batch requests
    with create_retry_session() as session:
        for i in range(0, len(valid_waypoints), batch_size):
            chunk = valid_waypoints[i : i + batch_size]

            # Find the overall min start_date and max end_date across this batch
            batch_start_date = min(wp[3] for wp in chunk).strftime("%Y-%m-%d")
            batch_end_date = max(wp[4] for wp in chunk).strftime("%Y-%m-%d")

            lats = ",".join(f"{wp[1]:.4f}" for wp in chunk)
            lons = ",".join(f"{wp[2]:.4f}" for wp in chunk)

            shared_params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": batch_start_date,
                "end_date": batch_end_date,
                "timezone": "UTC",
            }

            marine_params = {
                **shared_params,
                "hourly": [
                    "wave_height",
                    "wave_period",
                    "ocean_current_velocity",
                    "ocean_current_direction",
                ],
                "cell_selection": "sea",
            }

            forecast_params = {
                **shared_params,
                "hourly": ["visibility"],
                "cell_selection": "sea",
            }

            # Fire the Marine batch and Visibility batch in parallel
            with ThreadPoolExecutor(max_workers=2) as pool:
                marine_future = pool.submit(
                    session.get,
                    "https://marine-api.open-meteo.com/v1/marine",
                    params=marine_params,
                    timeout=(10,45),
                )
                forecast_future = pool.submit(
                    session.get,
                    "https://api.open-meteo.com/v1/forecast",
                    params=forecast_params,
                    timeout=(10,45),
                )

                marine_res = marine_future.result()
                forecast_res = forecast_future.result()

            marine_res.raise_for_status()
            forecast_res.raise_for_status()

            marine_json = marine_res.json()
            forecast_json = forecast_res.json()

            # Open-Meteo returns a dict for 1 coordinate, or a list of dicts for >1 coordinates
            if isinstance(marine_json, dict):
                marine_json = [marine_json]
            if isinstance(forecast_json, dict):
                forecast_json = [forecast_json]

            # Slice each waypoint's exact [start_dt, end_dt] arrival window from the batch response
            for idx, (point_id, _, _, start_dt, end_dt) in enumerate(chunk):
                m_hourly = marine_json[idx].get("hourly", {})
                f_hourly = forecast_json[idx].get("hourly", {})

                vis_map = dict(
                    zip(f_hourly.get("time", []), f_hourly.get("visibility", []))
                )

                window_start = start_dt.replace(minute=0, second=0, microsecond=0)
                window_end = end_dt.replace(minute=0, second=0, microsecond=0) + (
                    timedelta(hours=1)
                    if (end_dt.minute > 0 or end_dt.second > 0)
                    else timedelta(0)
                )

                times = m_hourly.get("time", [])
                w_heights = m_hourly.get("wave_height", [])
                w_periods = m_hourly.get("wave_period", [])
                c_speeds = m_hourly.get("ocean_current_velocity", [])
                c_dirs = m_hourly.get("ocean_current_direction", [])

                records = []
                for t_idx, time_str in enumerate(times):
                    forecast_dt = datetime.fromisoformat(time_str).replace(
                        tzinfo=timezone.utc
                    )
                    if window_start <= forecast_dt <= window_end:
                        row_values = [
                            w_heights[t_idx],
                            w_periods[t_idx],
                            c_speeds[t_idx],
                            c_dirs[t_idx],
                            vis_map.get(time_str),
                        ]
                        # Only keep rows where all 5 weather parameters are present
                        if all(val is not None for val in row_values):
                            records.append(
                                {
                                    "timestamp": time_str,
                                    "wave_height_m": w_heights[t_idx],
                                    "wave_period_s": w_periods[t_idx],
                                    "ocean_current_speed_kmph": c_speeds[t_idx],
                                    "ocean_current_direction_deg": c_dirs[t_idx],
                                    "visibility_m": vis_map.get(time_str),
                                }
                            )

                weather_results.append((point_id, records))

    # for i in weather_results:
    #     print(i)
    #     print()
    #     # if i[0]>10:
    #     #     break

    return weather_results

 
def append_weather_to_csv(route_id:int,csv_path: str = csv_path,) -> int:
    """
    Appends the return object of fetch_weather() into a CSV file with columns:
    point_id, timestamp, wave_height, wave_period, ocean_current_speed,
    ocean_current_direction, visibility.

    Returns the number of rows written.
    """

    weather_results=fetch_weather(route_id)
    fieldnames = [
        "point_id",
        "timestamp",
        "wave_height_m",
        "wave_period_s",
        "ocean_current_speed_kmph",
        "ocean_current_direction_deg",
        "visibility_m",
    ]

    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    rows_written = 0

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        for point_id, records in weather_results:
            for record in records:
                writer.writerow(
                    {
                        "point_id": point_id,
                        "timestamp": record.get("timestamp"),
                        "wave_height_m": record.get("wave_height_m"),
                        "wave_period_s": record.get("wave_period_s"),
                        "ocean_current_speed_kmph": record.get("ocean_current_speed_kmph"),
                        "ocean_current_direction_deg": record.get("ocean_current_direction_deg"),
                        "visibility_m": record.get("visibility_m"),
                    }
                )
                rows_written += 1

    print(rows_written)


def csv_to_sqlite_table(csv_path: str = csv_path,db_path: str = db_path,table_name: str = table_name,) -> int:
    """
    Reads `csv_path` and atomically overwrites `table_name` inside `db_path`.
    Returns the number of rows written.
    """
    df = pd.read_csv(csv_path)
    temp_table = f"{table_name}_tmp"

    with sqlite3.connect(db_path) as conn:
        # 1. Write CSV contents to a temporary staging table
        df.to_sql(temp_table, conn, if_exists="replace", index=False)

        # 2. Atomically swap the staging table into the target table name
        cursor = conn.cursor()
        cursor.execute(f"DROP TABLE IF EXISTS {table_name};")
        cursor.execute(f"ALTER TABLE {temp_table} RENAME TO {table_name};")
        conn.commit()

    return len(df)



if __name__ == "__main__":
    append_weather_to_csv(route_id=91) #for now, fetch weather for route with route_id=91
    csv_to_sqlite_table()
 