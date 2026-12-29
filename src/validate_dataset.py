"""Audit and summarize the enriched Sri Lanka Dengue & Climate Dataset (2006-2026)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "sri_lanka_dengue_climate_2006_2026.csv"


def main() -> None:
    df = pd.read_csv(DATASET_PATH, parse_dates=["start_date", "end_date"])
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"Date range: {df['start_date'].min().date()} to {df['end_date'].max().date()}")
    print(f"RDHS divisions: {df['district'].nunique()} | Provinces: {df['province'].nunique()}")
    print(f"Total missing cells: {int(df.isna().sum().sum())}")
    print(f"Duplicate (year, week, district) keys: {int(df.duplicated(['year', 'week', 'district']).sum())}")

    # Sanity checks
    assert df["cases"].min() >= 0, "Negative case count detected!"
    assert df["latitude"].between(5.8, 10.0).all(), "Latitude outside Sri Lanka!"
    assert df["longitude"].between(79.5, 82.0).all(), "Longitude outside Sri Lanka!"
    assert df["temp_mean_c"].between(10.0, 38.0).all(), "Unexpected temperature value!"
    assert df["humidity_mean_pct"].between(30.0, 100.0).all(), "Unexpected humidity value!"
    assert df["rainfall_mm_sum"].min() >= 0, "Negative rainfall!"
    print("All domain sanity assertions PASSED.")

    print("\nTop 10 RDHS divisions by total dengue cases (2006-2026):")
    top_dist = (
        df.groupby(["district", "province", "climate_zone"], as_index=False)
        .agg(
            total_cases=("cases", "sum"),
            mean_weekly=("cases", "mean"),
            max_weekly=("cases", "max"),
            mean_incidence=("incidence_per_100k", "mean"),
        )
        .sort_values("total_cases", ascending=False)
    )
    print(top_dist.head(10).to_string(index=False))

    print("\nAverage weekly cases & rainfall by Sri Lankan Monsoon Season:")
    monsoon = (
        df.groupby("monsoon_season", as_index=False)
        .agg(
            rows=("cases", "size"),
            mean_cases=("cases", "mean"),
            mean_rainfall_mm=("rainfall_mm_sum", "mean"),
            mean_temp_c=("temp_mean_c", "mean"),
            mean_humidity_pct=("humidity_mean_pct", "mean"),
        )
        .sort_values("mean_cases", ascending=False)
    )
    print(monsoon.to_string(index=False))

    print("\nNumeric column summary:")
    num_cols = [
        "cases",
        "incidence_per_100k",
        "rainfall_mm_sum",
        "rainy_days",
        "temp_mean_c",
        "humidity_mean_pct",
        "wind_max_kmh",
        "solar_rad_mj_sum",
        "pop_density_per_km2",
    ]
    print(df[num_cols].describe().round(2).to_string())


if __name__ == "__main__":
    main()
