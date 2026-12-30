"""Shared, leakage-free feature engineering for training and Streamlit inference.

All features predict `target_next_week_cases` (cases at week t+1) using ONLY
information available at or before week t (current week t cases, past lags,
rolling statistics, weather up to week t, monsoon/calendar cyclicals, and
Sri Lanka district census demographics).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

CATEGORICAL_COLS: List[str] = [
    "district",
    "province",
    "climate_zone",
    "monsoon_season",
]

NUMERIC_COLS: List[str] = [
    # Spatial & DCS 2024 Census demographics
    "latitude",
    "longitude",
    "area_km2",
    "population_2024",
    "pop_density_per_km2",
    # Calendar & cyclical seasonality
    "week",
    "month",
    "quarter",
    "week_sin",
    "week_cos",
    "month_sin",
    "month_cos",
    # Current week weather (week t)
    "rainfall_mm_sum",
    "rainy_days",
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "temp_range_c",
    "humidity_mean_pct",
    "wind_max_kmh",
    "solar_rad_mj_sum",
    # Epidemiologically lagged weather (matching Aedes breeding & incubation cycle)
    "rain_lag_1",
    "rain_lag_2",
    "rain_lag_3",
    "rain_lag_4",
    "rain_lag_6",
    "rain_roll_4w_sum",
    "rain_roll_8w_sum",
    "rainy_days_roll_4w",
    "temp_lag_2",
    "temp_lag_4",
    "temp_roll_4w_mean",
    "humidity_lag_2",
    "humidity_lag_4",
    "humidity_roll_4w_mean",
    # Historical dengue momentum (strictly <= week t, zero future leakage)
    "cases_t",
    "cases_lag_1",
    "cases_lag_2",
    "cases_lag_3",
    "cases_lag_4",
    "cases_roll_4w_mean",
    "cases_roll_4w_std",
    "cases_roll_4w_max",
    "cases_roll_8w_mean",
    "cases_trend_1w",
    "cases_ratio_4w",
    "log_cases_t",
    "log_cases_roll_4w",
    "incidence_t_per_100k",
    # District-week historical seasonal baseline (computed strictly on training split)
    "district_month_hist_mean",
]

FEATURE_COLS: List[str] = CATEGORICAL_COLS + NUMERIC_COLS


def build_feature_table(
    raw_df: pd.DataFrame,
    train_end_year: int = 2022,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create supervised next-week forecasting table + train-only seasonal reference table.

    Returns:
        feat_df: Supervised table with FEATURE_COLS, target_next_week_cases,
                 target_log1p, start_date, target_date, year, target_year.
        hist_profile: Train-only (<= train_end_year) district-month average cases
                      and outbreak threshold (75th percentile) for leak-free inference.
    """
    df = raw_df.copy()
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    df = df.sort_values(["district", "start_date"]).reset_index(drop=True)

    # Cyclical seasonality features
    df["week_sin"] = np.sin(2 * np.pi * df["week"] / 52.0)
    df["week_cos"] = np.cos(2 * np.pi * df["week"] / 52.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["temp_range_c"] = df["temp_max_c"] - df["temp_min_c"]

    # Current week epidemiological state (week t)
    df["cases_t"] = df["cases"].astype(float)
    df["incidence_t_per_100k"] = df["incidence_per_100k"].astype(float)
    df["log_cases_t"] = np.log1p(df["cases_t"])

    g = df.groupby("district", sort=False)

    # Weather lags & rolling accumulations (2-8 week mosquito lifecycle window)
    for lag in (1, 2, 3, 4, 6):
        df[f"rain_lag_{lag}"] = g["rainfall_mm_sum"].shift(lag)
    df["rain_roll_4w_sum"] = g["rainfall_mm_sum"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    df["rain_roll_8w_sum"] = g["rainfall_mm_sum"].transform(lambda s: s.rolling(8, min_periods=8).sum())
    df["rainy_days_roll_4w"] = g["rainy_days"].transform(lambda s: s.rolling(4, min_periods=4).sum())

    for lag in (2, 4):
        df[f"temp_lag_{lag}"] = g["temp_mean_c"].shift(lag)
        df[f"humidity_lag_{lag}"] = g["humidity_mean_pct"].shift(lag)
    df["temp_roll_4w_mean"] = g["temp_mean_c"].transform(lambda s: s.rolling(4, min_periods=4).mean())
    df["humidity_roll_4w_mean"] = g["humidity_mean_pct"].transform(lambda s: s.rolling(4, min_periods=4).mean())

    # Case lags & momentum features (all <= week t)
    for lag in (1, 2, 3, 4):
        df[f"cases_lag_{lag}"] = g["cases_t"].shift(lag)
    df["cases_roll_4w_mean"] = g["cases_t"].transform(lambda s: s.rolling(4, min_periods=4).mean())
    df["cases_roll_4w_std"] = g["cases_t"].transform(lambda s: s.rolling(4, min_periods=4).std()).fillna(0.0)
    df["cases_roll_4w_max"] = g["cases_t"].transform(lambda s: s.rolling(4, min_periods=4).max())
    df["cases_roll_8w_mean"] = g["cases_t"].transform(lambda s: s.rolling(8, min_periods=8).mean())
    df["cases_trend_1w"] = df["cases_t"] - df["cases_lag_1"]
    df["cases_ratio_4w"] = (df["cases_t"] + 1.0) / (df["cases_roll_4w_mean"] + 1.0)
    df["log_cases_roll_4w"] = np.log1p(df["cases_roll_4w_mean"])

    # Next-week target (t + 1) — verify consecutive reporting interval (<= 14 days gap)
    df["target_next_week_cases"] = g["cases_t"].shift(-1)
    df["target_date"] = g["start_date"].shift(-1)
    df["target_year"] = g["year"].shift(-1)
    day_gap = (df["target_date"] - df["start_date"]).dt.days
    df.loc[day_gap > 14, "target_next_week_cases"] = np.nan

    # Train-only historical seasonal profile (strictly <= train_end_year -> ZERO leakage)
    train_slice = df[df["year"] <= train_end_year]
    dist_month = (
        train_slice.groupby(["district", "month"], as_index=False)["cases_t"]
        .mean()
        .rename(columns={"cases_t": "district_month_hist_mean"})
    )
    dist_thresholds = (
        train_slice.groupby("district", as_index=False)["cases_t"]
        .agg(
            p50_threshold=lambda s: float(np.percentile(s, 50)),
            p75_outbreak_threshold=lambda s: float(np.percentile(s, 75)),
            p90_severe_threshold=lambda s: float(np.percentile(s, 90)),
        )
    )
    hist_profile = dist_month.merge(dist_thresholds, on="district", how="left")

    df = df.merge(dist_month, on=["district", "month"], how="left")
    df = df.merge(dist_thresholds, on="district", how="left")

    # Drop warm-up lag rows (first 8 weeks per district) and final row without t+1 target
    required = FEATURE_COLS + ["target_next_week_cases"]
    feat_df = df.dropna(subset=required).copy()
    feat_df["target_year"] = feat_df["target_year"].astype(int)
    feat_df["target_log1p"] = np.log1p(feat_df["target_next_week_cases"])
    feat_df["is_outbreak_next_week"] = (
        feat_df["target_next_week_cases"] >= feat_df["p75_outbreak_threshold"]
    ).astype(int)

    return feat_df.reset_index(drop=True), hist_profile
