"""Build the enriched Sri Lanka Dengue Surveillance & Climate Dataset (2006-2026).

Sources:
1. Official weekly dengue case counts (Epidemiology Unit, Ministry of Health,
   Sri Lanka) compiled via `thiyangt/denguedatahub` (CRAN, GPL-3).
2. Historical daily agro-meteorological data (MERRA-2 / CERES) per Sri Lankan
   RDHS division via the NASA POWER API (Public Domain).
3. Official district population (2024 Census Preliminary Report) and area
   statistics from the Department of Census and Statistics (DCS), Sri Lanka,
   and Eastern Provincial Directorate of Health Services (Kalmunai RDHS split).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DENGUE_PATH = ROOT / "data" / "raw" / "srilanka_weekly_dengue_raw.csv"
WEATHER_CACHE_DIR = ROOT / "data" / "cache" / "nasa_power"
WEATHER_CACHE_PATH = ROOT / "data" / "cache" / "weather_daily_26_districts.csv"
OUTPUT_DATASET_PATH = ROOT / "dataset" / "sri_lanka_dengue_climate_2006_2026.csv"

DENGUE_RAW_URL = (
    "https://raw.githubusercontent.com/thiyangt/denguedatahub/"
    "master/data-raw/srilanka_weekly_data.csv"
)
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# Standardize raw Epidemiology Unit / denguedatahub spellings
DISTRICT_NAME_MAP: Dict[str, str] = {
    "Hambanthota": "Hambantota",
    "Kalmune": "Kalmunai",
    "NuwaraEliya": "Nuwara Eliya",
}

# Official 26 RDHS health divisions of Sri Lanka
# Population: DCS Sri Lanka 2024 Census Preliminary Report (Total = 21,763,170).
# Note: Ampara administrative district (pop 738,409; area 4,415 km2) is split
# into two Ministry of Health RDHS divisions: Kalmunai RDHS (~495,000; 1,250 km2)
# and Ampara RDHS (~243,409; 3,165 km2).
DISTRICT_META: Dict[str, Dict[str, object]] = {
    "Colombo": {"province": "Western", "climate_zone": "Wet", "lat": 6.9271, "lon": 79.8612, "area_km2": 693, "population_2024": 2375415},
    "Gampaha": {"province": "Western", "climate_zone": "Wet", "lat": 7.0873, "lon": 80.0144, "area_km2": 1418, "population_2024": 2436142},
    "Kalutara": {"province": "Western", "climate_zone": "Wet", "lat": 6.5854, "lon": 79.9607, "area_km2": 1647, "population_2024": 1305784},
    "Kandy": {"province": "Central", "climate_zone": "Wet", "lat": 7.2906, "lon": 80.6337, "area_km2": 1927, "population_2024": 1461895},
    "Matale": {"province": "Central", "climate_zone": "Intermediate", "lat": 7.4675, "lon": 80.6234, "area_km2": 2058, "population_2024": 525489},
    "Nuwara Eliya": {"province": "Central", "climate_zone": "Wet", "lat": 6.9497, "lon": 80.7891, "area_km2": 1745, "population_2024": 733395},
    "Galle": {"province": "Southern", "climate_zone": "Wet", "lat": 6.0535, "lon": 80.2210, "area_km2": 1617, "population_2024": 1097372},
    "Matara": {"province": "Southern", "climate_zone": "Wet", "lat": 5.9549, "lon": 80.5550, "area_km2": 1317, "population_2024": 832298},
    "Hambantota": {"province": "Southern", "climate_zone": "Dry", "lat": 6.1429, "lon": 81.1212, "area_km2": 2627, "population_2024": 664570},
    "Jaffna": {"province": "Northern", "climate_zone": "Dry", "lat": 9.6615, "lon": 80.0255, "area_km2": 1298, "population_2024": 597613},
    "Kilinochchi": {"province": "Northern", "climate_zone": "Dry", "lat": 9.3803, "lon": 80.3770, "area_km2": 1565, "population_2024": 134863},
    "Mannar": {"province": "Northern", "climate_zone": "Dry", "lat": 8.9810, "lon": 79.9044, "area_km2": 2047, "population_2024": 114177},
    "Vavuniya": {"province": "Northern", "climate_zone": "Dry", "lat": 8.7542, "lon": 80.4982, "area_km2": 1934, "population_2024": 171573},
    "Mullaitivu": {"province": "Northern", "climate_zone": "Dry", "lat": 9.2671, "lon": 80.8142, "area_km2": 2681, "population_2024": 104809},
    "Batticaloa": {"province": "Eastern", "climate_zone": "Dry", "lat": 7.7310, "lon": 81.6747, "area_km2": 2854, "population_2024": 588675},
    "Ampara": {"province": "Eastern", "climate_zone": "Dry", "lat": 7.2975, "lon": 81.6820, "area_km2": 3165, "population_2024": 243409},
    "Kalmunai": {"province": "Eastern", "climate_zone": "Dry", "lat": 7.4167, "lon": 81.8167, "area_km2": 1250, "population_2024": 495000},
    "Trincomalee": {"province": "Eastern", "climate_zone": "Dry", "lat": 8.5874, "lon": 81.2152, "area_km2": 2727, "population_2024": 436450},
    "Kurunegala": {"province": "North Western", "climate_zone": "Intermediate", "lat": 7.4863, "lon": 80.3647, "area_km2": 4816, "population_2024": 1768156},
    "Puttalam": {"province": "North Western", "climate_zone": "Dry", "lat": 8.0362, "lon": 79.8283, "area_km2": 3072, "population_2024": 817016},
    "Anuradhapura": {"province": "North Central", "climate_zone": "Dry", "lat": 8.3114, "lon": 80.4037, "area_km2": 7179, "population_2024": 958197},
    "Polonnaruwa": {"province": "North Central", "climate_zone": "Dry", "lat": 7.9403, "lon": 81.0188, "area_km2": 3293, "population_2024": 441757},
    "Badulla": {"province": "Uva", "climate_zone": "Intermediate", "lat": 6.9934, "lon": 81.0550, "area_km2": 2861, "population_2024": 868770},
    "Monaragala": {"province": "Uva", "climate_zone": "Intermediate", "lat": 6.8728, "lon": 81.3507, "area_km2": 5639, "population_2024": 524821},
    "Ratnapura": {"province": "Sabaragamuwa", "climate_zone": "Wet", "lat": 6.6828, "lon": 80.3992, "area_km2": 3275, "population_2024": 1145423},
    "Kegalle": {"province": "Sabaragamuwa", "climate_zone": "Wet", "lat": 7.2513, "lon": 80.3464, "area_km2": 1693, "population_2024": 863222},
}


def get_sri_lanka_monsoon(month: int) -> str:
    """Map calendar month to Sri Lanka's four meteorological monsoon seasons."""
    if month in (3, 4):
        return "First Inter-Monsoon"
    if month in (5, 6, 7, 8, 9):
        return "Southwest Monsoon"
    if month in (10, 11):
        return "Second Inter-Monsoon"
    return "Northeast Monsoon"


def parse_mixed_date(series: pd.Series) -> pd.Series:
    """Parse mixed MM/DD/YYYY and YYYY-MM-DD date strings cleanly."""
    cleaned = series.astype(str).str.strip()
    iso_mask = cleaned.str.contains("-", regex=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed.loc[iso_mask] = pd.to_datetime(cleaned.loc[iso_mask], format="%Y-%m-%d")
    parsed.loc[~iso_mask] = pd.to_datetime(cleaned.loc[~iso_mask], format="%m/%d/%Y")
    if parsed.isna().any():
        bad = cleaned[parsed.isna()].head(5).tolist()
        raise ValueError(f"Unparseable dates found: {bad}")
    return parsed


def load_and_clean_dengue() -> pd.DataFrame:
    """Download (if missing) and clean the official Sri Lanka weekly dengue records."""
    RAW_DENGUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_DENGUE_PATH.exists():
        print(f"Downloading raw dengue data from {DENGUE_RAW_URL} ...")
        resp = requests.get(DENGUE_RAW_URL, timeout=60)
        resp.raise_for_status()
        RAW_DENGUE_PATH.write_bytes(resp.content)

    df = pd.read_csv(RAW_DENGUE_PATH)
    df = df.rename(columns={"start.date": "start_date", "end.date": "end_date"})

    df["district"] = df["district"].astype(str).str.strip().replace(DISTRICT_NAME_MAP)
    unknown = set(df["district"].unique()) - set(DISTRICT_META.keys())
    if unknown:
        raise ValueError(f"Unexpected district names: {unknown}")

    df["start_date"] = parse_mixed_date(df["start_date"])
    df["end_date"] = parse_mixed_date(df["end_date"])
    df["year"] = df["year"].astype(int)
    df["week"] = df["week"].astype(int)
    df["cases"] = pd.to_numeric(df["cases"], errors="raise").astype(int)

    # Drop any exact duplicate keys if ever introduced in future raw updates
    df = df.drop_duplicates(subset=["year", "week", "district"]).copy()
    df = df.sort_values(["district", "start_date"]).reset_index(drop=True)
    return df


def _fetch_single_district_power(
    district: str, start_ymd: str, end_ymd: str
) -> pd.DataFrame:
    """Fetch (or load from per-district cache) NASA POWER daily weather for one division."""
    WEATHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = district.lower().replace(" ", "_")
    cache_file = WEATHER_CACHE_DIR / f"{safe_name}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file, parse_dates=["date"])

    meta = DISTRICT_META[district]
    params = {
        "parameters": "T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,WS10M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": meta["lon"],
        "latitude": meta["lat"],
        "start": start_ymd,
        "end": end_ymd,
        "format": "JSON",
    }

    for attempt in range(4):
        try:
            resp = requests.get(NASA_POWER_URL, params=params, timeout=60)
            resp.raise_for_status()
            param_dict = resp.json()["properties"]["parameter"]
            sub = pd.DataFrame(param_dict)
            sub.index.name = "date"
            sub = sub.reset_index()
            sub["date"] = pd.to_datetime(sub["date"], format="%Y%m%d")
            sub["district"] = district

            # Replace NASA POWER missing-value sentinel (-999) with NaN
            num_cols = [
                "T2M",
                "T2M_MAX",
                "T2M_MIN",
                "RH2M",
                "PRECTOTCORR",
                "WS10M",
                "ALLSKY_SFC_SW_DWN",
            ]
            for col in num_cols:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
                sub.loc[sub[col] <= -900, col] = np.nan

            # Interpolate rare single-day satellite gaps linearly within each district
            sub = sub.sort_values("date")
            sub[num_cols] = sub[num_cols].interpolate(method="linear", limit_direction="both")

            sub = sub.rename(
                columns={
                    "T2M": "temperature_2m_mean",
                    "T2M_MAX": "temperature_2m_max",
                    "T2M_MIN": "temperature_2m_min",
                    "RH2M": "relative_humidity_2m_mean",
                    "PRECTOTCORR": "precipitation_sum",
                    "WS10M": "wind_speed_10m_ms",
                    "ALLSKY_SFC_SW_DWN": "shortwave_radiation_sum",
                }
            )
            sub["wind_speed_10m_max"] = (sub["wind_speed_10m_ms"] * 3.6).round(2)
            sub = sub.drop(columns=["wind_speed_10m_ms"])
            sub.to_csv(cache_file, index=False)
            return sub
        except requests.RequestException as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed fetching NASA POWER for {district}") from exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Unreachable retry exit for {district}")


def fetch_daily_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch or load cached daily NASA POWER weather for all 26 Sri Lankan RDHS divisions."""
    WEATHER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if WEATHER_CACHE_PATH.exists():
        cached = pd.read_csv(WEATHER_CACHE_PATH, parse_dates=["date"])
        if cached["district"].nunique() == len(DISTRICT_META):
            print(
                f"Loaded cached daily weather ({len(cached):,} rows) from {WEATHER_CACHE_PATH.name}",
                flush=True,
            )
            return cached

    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")
    districts = sorted(DISTRICT_META.keys())
    print(
        f"Fetching NASA POWER daily weather ({start_date} to {end_date}) for {len(districts)} divisions...",
        flush=True,
    )

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            pool.submit(_fetch_single_district_power, dist, start_ymd, end_ymd): dist
            for dist in districts
        }
        done_count = 0
        for fut in as_completed(future_map):
            dist = future_map[fut]
            sub = fut.result()
            frames.append(sub)
            done_count += 1
            print(f"  [{done_count:02d}/{len(districts)}] {dist}: {len(sub):,} days ready", flush=True)

    weather = pd.concat(frames, ignore_index=True)
    weather["date"] = pd.to_datetime(weather["date"])
    weather.to_csv(WEATHER_CACHE_PATH, index=False)
    print(f"Saved combined weather cache to {WEATHER_CACHE_PATH}", flush=True)
    return weather


def aggregate_weather_to_epi_weeks(dengue_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily district weather over each exact epidemiological week [start_date, end_date]."""
    # Build a fast date -> (year, week) mapping per district using the dengue intervals
    weather_by_district = {
        dist: grp.sort_values("date").set_index("date")
        for dist, grp in weather_df.groupby("district")
    }

    records: List[Dict[str, object]] = []
    for row in dengue_df.itertuples(index=False):
        w_df = weather_by_district[row.district]
        window = w_df.loc[row.start_date : row.end_date]

        if window.empty:
            records.append(
                {
                    "rainfall_mm_sum": np.nan,
                    "rainy_days": np.nan,
                    "temp_mean_c": np.nan,
                    "temp_max_c": np.nan,
                    "temp_min_c": np.nan,
                    "humidity_mean_pct": np.nan,
                    "wind_max_kmh": np.nan,
                    "solar_rad_mj_sum": np.nan,
                }
            )
        else:
            precip = window["precipitation_sum"]
            records.append(
                {
                    "rainfall_mm_sum": round(float(precip.sum()), 2),
                    "rainy_days": int((precip >= 1.0).sum()),
                    "temp_mean_c": round(float(window["temperature_2m_mean"].mean()), 2),
                    "temp_max_c": round(float(window["temperature_2m_max"].max()), 2),
                    "temp_min_c": round(float(window["temperature_2m_min"].min()), 2),
                    "humidity_mean_pct": round(float(window["relative_humidity_2m_mean"].mean()), 2),
                    "wind_max_kmh": round(float(window["wind_speed_10m_max"].max()), 2),
                    "solar_rad_mj_sum": round(float(window["shortwave_radiation_sum"].sum()), 2),
                }
            )

    weather_weekly = pd.DataFrame(records, index=dengue_df.index)
    return pd.concat([dengue_df, weather_weekly], axis=1)


def enrich_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Attach Sri Lankan DCS 2024 census demographics, monsoon season, and incidence rate."""
    meta_df = (
        pd.DataFrame.from_dict(DISTRICT_META, orient="index")
        .rename_axis("district")
        .reset_index()
        .rename(columns={"lat": "latitude", "lon": "longitude"})
    )
    meta_df["pop_density_per_km2"] = (
        meta_df["population_2024"] / meta_df["area_km2"]
    ).round(1)

    merged = df.merge(meta_df, on="district", how="left", validate="many_to_one")

    merged["month"] = merged["start_date"].dt.month
    merged["quarter"] = merged["start_date"].dt.quarter
    merged["monsoon_season"] = merged["month"].map(get_sri_lanka_monsoon)
    merged["incidence_per_100k"] = (
        (merged["cases"] / merged["population_2024"]) * 100_000
    ).round(3)

    # Order columns cleanly for readability and publication
    ordered_cols = [
        "year",
        "week",
        "start_date",
        "end_date",
        "month",
        "quarter",
        "monsoon_season",
        "district",
        "province",
        "climate_zone",
        "latitude",
        "longitude",
        "area_km2",
        "population_2024",
        "pop_density_per_km2",
        "rainfall_mm_sum",
        "rainy_days",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "humidity_mean_pct",
        "wind_max_kmh",
        "solar_rad_mj_sum",
        "cases",
        "incidence_per_100k",
    ]
    merged = merged[ordered_cols].sort_values(["start_date", "district"]).reset_index(drop=True)
    merged["start_date"] = merged["start_date"].dt.strftime("%Y-%m-%d")
    merged["end_date"] = merged["end_date"].dt.strftime("%Y-%m-%d")
    return merged


def main() -> None:
    dengue_df = load_and_clean_dengue()
    print(
        f"Cleaned dengue records: {len(dengue_df):,} rows | "
        f"{dengue_df['start_date'].min().date()} to {dengue_df['end_date'].max().date()} | "
        f"{dengue_df['district'].nunique()} RDHS divisions"
    )

    min_date = dengue_df["start_date"].min().strftime("%Y-%m-%d")
    max_date = dengue_df["end_date"].max().strftime("%Y-%m-%d")
    weather_df = fetch_daily_weather(min_date, max_date)

    combined = aggregate_weather_to_epi_weeks(dengue_df, weather_df)
    final_df = enrich_metadata(combined)

    OUTPUT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_DATASET_PATH, index=False)

    print("\n=== FINAL DATASET SUMMARY ===")
    print(f"Saved to: {OUTPUT_DATASET_PATH}")
    print(f"Shape: {final_df.shape[0]:,} rows x {final_df.shape[1]} columns")
    print(f"Missing values per column:\n{final_df.isna().sum()[final_df.isna().sum() > 0]}")
    if final_df.isna().sum().sum() == 0:
        print("Missing values: 0 (100% complete!)")
    print(f"Total dengue cases recorded: {final_df['cases'].sum():,}")
    print(f"File size: {OUTPUT_DATASET_PATH.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
