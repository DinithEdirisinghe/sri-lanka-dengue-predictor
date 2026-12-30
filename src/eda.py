"""Exploratory Data Analysis & publication-quality visualizations for Sri Lanka Dengue (2006-2026)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "sri_lanka_dengue_climate_2006_2026.csv"
FIG_DIR = ROOT / "reports" / "figures"
SUMMARY_PATH = ROOT / "reports" / "eda_summary.json"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_PATH, parse_dates=["start_date", "end_date"])

    # 1. National Weekly Trend (2007-2026) highlighting major outbreaks
    national = df.groupby("start_date", as_index=False)["cases"].sum()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(national["start_date"], national["cases"], alpha=0.25, color="#d62728")
    ax.plot(national["start_date"], national["cases"], color="#b2182b", linewidth=1.2)
    peak_row = national.loc[national["cases"].idxmax()]
    ax.annotate(
        f"2017 Major Epidemic\n({int(peak_row['cases']):,} cases/wk)",
        xy=(peak_row["start_date"], peak_row["cases"]),
        xytext=(peak_row["start_date"] - pd.Timedelta(days=1100), peak_row["cases"] * 0.85),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=9,
        fontweight="bold",
    )
    ax.set_title("Sri Lanka National Weekly Dengue Cases (2006–2026)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Weekly Reported Cases (All 26 RDHS Divisions)")
    fig.savefig(FIG_DIR / "eda_01_national_trend.png")
    plt.close(fig)

    # 2. Top 12 RDHS Divisions by Total Cases & Mean Weekly Incidence Rate
    dist_stats = (
        df.groupby(["district", "climate_zone"], as_index=False)
        .agg(total_cases=("cases", "sum"), mean_incidence=("incidence_per_100k", "mean"))
        .sort_values("total_cases", ascending=False)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    zone_colors = {"Wet": "#1f77b4", "Intermediate": "#ff7f0e", "Dry": "#d62728"}
    top12_cases = dist_stats.head(12)
    axes[0].barh(
        top12_cases["district"][::-1],
        top12_cases["total_cases"][::-1] / 1000.0,
        color=[zone_colors[z] for z in top12_cases["climate_zone"][::-1]],
    )
    axes[0].set_title("Top 12 RDHS Divisions by Total Cases (2006–2026)", fontweight="bold")
    axes[0].set_xlabel("Total Cases (Thousands)")

    top12_inc = dist_stats.sort_values("mean_incidence", ascending=False).head(12)
    axes[1].barh(
        top12_inc["district"][::-1],
        top12_inc["mean_incidence"][::-1],
        color=[zone_colors[z] for z in top12_inc["climate_zone"][::-1]],
    )
    axes[1].set_title("Top 12 RDHS Divisions by Mean Incidence / 100k", fontweight="bold")
    axes[1].set_xlabel("Mean Weekly Cases per 100,000 Population")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=f"{z} Zone")
        for z, c in zone_colors.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_02_top_districts.png")
    plt.close(fig)

    # 3. Seasonal Monsoon Cycle: Monthly Rainfall vs Dengue Cases (Wet vs Dry Zone)
    monthly = (
        df.groupby(["climate_zone", "month"], as_index=False)
        .agg(mean_cases=("cases", "mean"), mean_rain=("rainfall_mm_sum", "mean"))
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
    for ax, zone in zip(axes, ["Wet", "Dry"]):
        sub = monthly[monthly["climate_zone"] == zone]
        ax2 = ax.twinx()
        ax.bar(sub["month"], sub["mean_rain"], alpha=0.35, color="#1f77b4", label="Weekly Rainfall (mm)")
        ax2.plot(sub["month"], sub["mean_cases"], color="#d62728", marker="o", linewidth=2.2, label="Mean Weekly Cases")
        ax.set_title(f"Sri Lanka {zone} Zone: Rainfall & Dengue Seasonality", fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_xticks(range(1, 13))
        ax.set_ylabel("Mean Weekly Rainfall (mm)", color="#1f77b4")
        ax2.set_ylabel("Mean Weekly Cases / Division", color="#d62728")
        ax2.grid(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_03_monsoon_seasonality.png")
    plt.close(fig)

    # 4. Lagged Rainfall & Humidity Correlation Analysis (0 to 12 weeks lag)
    df_sorted = df.sort_values(["district", "start_date"]).copy()
    lag_corrs = []
    for lag in range(0, 13):
        rain_lag = df_sorted.groupby("district")["rainfall_mm_sum"].shift(lag)
        hum_lag = df_sorted.groupby("district")["humidity_mean_pct"].shift(lag)
        temp_lag = df_sorted.groupby("district")["temp_mean_c"].shift(lag)
        y_log = np.log1p(df_sorted["cases"])
        lag_corrs.append(
            {
                "lag_weeks": lag,
                "rainfall_corr": float(rain_lag.corr(y_log)),
                "humidity_corr": float(hum_lag.corr(y_log)),
                "temp_corr": float(temp_lag.corr(y_log)),
            }
        )
    lag_df = pd.DataFrame(lag_corrs)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(lag_df["lag_weeks"], lag_df["rainfall_corr"], marker="o", label="Rainfall (mm)")
    ax.plot(lag_df["lag_weeks"], lag_df["humidity_corr"], marker="s", label="Humidity (%)")
    ax.plot(lag_df["lag_weeks"], lag_df["temp_corr"], marker="^", label="Mean Temp (°C)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("Climate-to-Dengue Lagged Correlation with log(1 + Cases)", fontweight="bold")
    ax.set_xlabel("Weather Lag (Weeks Prior to Dengue Cases)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_xticks(range(0, 13))
    ax.legend()
    fig.savefig(FIG_DIR / "eda_04_weather_lag_correlation.png")
    plt.close(fig)

    # Save concise EDA JSON summary for report & app
    best_rain_lag = int(lag_df.loc[lag_df["rainfall_corr"].idxmax(), "lag_weeks"])
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "date_start": str(df["start_date"].min().date()),
        "date_end": str(df["end_date"].max().date()),
        "total_cases": int(df["cases"].sum()),
        "peak_national_week_date": str(peak_row["start_date"].date()),
        "peak_national_week_cases": int(peak_row["cases"]),
        "peak_rainfall_lag_weeks": best_rain_lag,
        "peak_rainfall_lag_corr": round(float(lag_df["rainfall_corr"].max()), 4),
        "top_5_districts": dist_stats.head(5).to_dict(orient="records"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved 4 EDA figures to {FIG_DIR}")
    print(f"Saved EDA summary to {SUMMARY_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
