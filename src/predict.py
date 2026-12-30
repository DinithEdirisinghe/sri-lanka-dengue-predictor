"""Production inference & SHAP explainability module for Sri Lanka Dengue Early-Warning App."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor

from src.build_dataset import DISTRICT_META, get_sri_lanka_monsoon
from src.features import CATEGORICAL_COLS, FEATURE_COLS, build_feature_table

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "sri_lanka_dengue_climate_2006_2026.csv"
MODELS_DIR = ROOT / "models"


@dataclass
class PredictionResult:
    predicted_cases: float
    lgb_cases: float
    catboost_cases: float
    xgb_cases: float
    incidence_per_100k: float
    risk_level: str
    risk_color: str
    p50_threshold: float
    p75_threshold: float
    p90_threshold: float
    shap_drivers: pd.DataFrame
    feature_row: pd.DataFrame


class DengueForecastService:
    """Loads saved ensemble artifacts and serves predictions + SHAP explanations."""

    def __init__(self) -> None:
        self.metadata: Dict[str, Any] = json.loads(
            (MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.lgb_model = joblib.load(MODELS_DIR / "lgb_model.joblib")
        self.cb_model = CatBoostRegressor()
        self.cb_model.load_model(str(MODELS_DIR / "catboost_model.cbm"))
        self.xgb_model = joblib.load(MODELS_DIR / "xgb_model.joblib")
        self.meta_model = joblib.load(MODELS_DIR / "stacking_meta_model.joblib")
        self.profiles = pd.read_csv(MODELS_DIR / "district_profiles.csv")
        self.raw_df = pd.read_csv(DATASET_PATH, parse_dates=["start_date", "end_date"])
        self.explainer = shap.TreeExplainer(self.lgb_model)

        self.cat_categories: Dict[str, List[str]] = self.metadata["cat_categories"]
        w = self.metadata["best_hyperparameters"]["stacking_weights"]
        self.weights = np.array([w["lightgbm"], w["catboost"], w["xgboost"]], dtype=float)
        # Precompute 2024-2026 holdout feature table once for instant map snapshots
        feat_df, _ = build_feature_table(self.raw_df, train_end_year=2022)
        self.test_feat_df = feat_df[feat_df["target_year"] >= 2024].copy()

    def _classify_risk(
        self, pred_cases: float, p50: float, p75: float, p90: float
    ) -> Tuple[str, str]:
        if pred_cases >= p90:
            return "Severe (Epidemic Alert)", "#b2182b"
        if pred_cases >= p75:
            return "High (Outbreak Alert)", "#e66101"
        if pred_cases >= p50:
            return "Moderate (Watch)", "#d9a016"
        return "Low (Normal)", "#1b7837"

    def _format_for_gbdt(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        X_cat = df[FEATURE_COLS].copy()
        X_cb = df[FEATURE_COLS].copy()
        for col in CATEGORICAL_COLS:
            X_cat[col] = pd.Categorical(
                X_cat[col].astype(str), categories=self.cat_categories[col]
            )
            X_cb[col] = X_cb[col].astype(str)
        return X_cat, X_cb

    def get_district_latest_defaults(self, district: str) -> Dict[str, Any]:
        """Return the latest complete 2026 observed inputs for a district."""
        sub = self.raw_df[self.raw_df["district"] == district].sort_values("start_date")
        # Use second-to-last week (Week 36 of 2026) to avoid partial final-week WER lag
        sub_complete = sub.iloc[:-1] if len(sub) > 10 else sub
        last8 = sub_complete.tail(8)
        cur = last8.iloc[-1]
        cases_list = last8["cases"].tolist()
        return {
            "district": district,
            "week": int(cur["week"]),
            "cases_t": int(cases_list[-1]),
            "cases_lag_1": int(cases_list[-2]),
            "cases_lag_2": int(cases_list[-3]),
            "cases_lag_3": int(cases_list[-4]),
            "cases_lag_4": int(cases_list[-5]),
            "cases_roll_8w_mean": float(np.mean(cases_list)),
            "rainfall_mm_sum": float(cur["rainfall_mm_sum"]),
            "rain_prior_4w_avg": float(last8["rainfall_mm_sum"].iloc[-5:-1].mean()),
            "rainy_days": int(cur["rainy_days"]),
            "temp_mean_c": float(cur["temp_mean_c"]),
            "humidity_mean_pct": float(cur["humidity_mean_pct"]),
            "wind_max_kmh": float(cur["wind_max_kmh"]),
            "solar_rad_mj_sum": float(cur["solar_rad_mj_sum"]),
            "latest_date": str(cur["start_date"].date()),
        }

    def predict_from_user_inputs(
        self,
        district: str,
        week: int,
        cases_t: float,
        cases_lag_1: float,
        cases_lag_2: float,
        cases_lag_3: float,
        rainfall_mm_sum: float,
        rain_prior_4w_avg: float,
        rainy_days: int,
        temp_mean_c: float,
        humidity_mean_pct: float,
        wind_max_kmh: float = 20.0,
        solar_rad_mj_sum: float = 135.0,
    ) -> PredictionResult:
        """Build the exact feature vector from user inputs and run Stacking + SHAP."""
        meta = DISTRICT_META[district]
        month = min(12, max(1, int(np.ceil(week * 12.0 / 52.0))))
        quarter = (month - 1) // 3 + 1
        monsoon = get_sri_lanka_monsoon(month)

        prof_row = self.profiles[
            (self.profiles["district"] == district) & (self.profiles["month"] == month)
        ].iloc[0]
        hist_mean = float(prof_row["district_month_hist_mean"])
        p50 = float(prof_row["p50_threshold"])
        p75 = float(prof_row["p75_outbreak_threshold"])
        p90 = float(prof_row["p90_severe_threshold"])

        pop = float(meta["population_2024"])
        area = float(meta["area_km2"])
        pop_density = round(pop / area, 1)

        recent_4w = np.array([cases_t, cases_lag_1, cases_lag_2, cases_lag_3], dtype=float)
        roll_4w_mean = float(np.mean(recent_4w))
        roll_4w_std = float(np.std(recent_4w, ddof=1)) if len(recent_4w) > 1 else 0.0
        roll_4w_max = float(np.max(recent_4w))
        cases_lag_4 = float(cases_lag_3)
        roll_8w_mean = float(0.65 * roll_4w_mean + 0.35 * hist_mean)

        row_dict: Dict[str, Any] = {
            "district": district,
            "province": meta["province"],
            "climate_zone": meta["climate_zone"],
            "monsoon_season": monsoon,
            "latitude": float(meta["lat"]),
            "longitude": float(meta["lon"]),
            "area_km2": area,
            "population_2024": pop,
            "pop_density_per_km2": pop_density,
            "week": int(week),
            "month": int(month),
            "quarter": int(quarter),
            "week_sin": float(np.sin(2 * np.pi * week / 52.0)),
            "week_cos": float(np.cos(2 * np.pi * week / 52.0)),
            "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
            "rainfall_mm_sum": float(rainfall_mm_sum),
            "rainy_days": int(rainy_days),
            "temp_mean_c": float(temp_mean_c),
            "temp_max_c": float(temp_mean_c + 3.2),
            "temp_min_c": float(temp_mean_c - 3.0),
            "temp_range_c": 6.2,
            "humidity_mean_pct": float(humidity_mean_pct),
            "wind_max_kmh": float(wind_max_kmh),
            "solar_rad_mj_sum": float(solar_rad_mj_sum),
            "rain_lag_1": float(rain_prior_4w_avg),
            "rain_lag_2": float(rain_prior_4w_avg),
            "rain_lag_3": float(rain_prior_4w_avg),
            "rain_lag_4": float(rain_prior_4w_avg),
            "rain_lag_6": float(rain_prior_4w_avg),
            "rain_roll_4w_sum": float(rainfall_mm_sum + 3.0 * rain_prior_4w_avg),
            "rain_roll_8w_sum": float(rainfall_mm_sum + 7.0 * rain_prior_4w_avg),
            "rainy_days_roll_4w": float(min(28, rainy_days * 4)),
            "temp_lag_2": float(temp_mean_c),
            "temp_lag_4": float(temp_mean_c),
            "temp_roll_4w_mean": float(temp_mean_c),
            "humidity_lag_2": float(humidity_mean_pct),
            "humidity_lag_4": float(humidity_mean_pct),
            "humidity_roll_4w_mean": float(humidity_mean_pct),
            "cases_t": float(cases_t),
            "cases_lag_1": float(cases_lag_1),
            "cases_lag_2": float(cases_lag_2),
            "cases_lag_3": float(cases_lag_3),
            "cases_lag_4": cases_lag_4,
            "cases_roll_4w_mean": roll_4w_mean,
            "cases_roll_4w_std": roll_4w_std,
            "cases_roll_4w_max": roll_4w_max,
            "cases_roll_8w_mean": roll_8w_mean,
            "cases_trend_1w": float(cases_t - cases_lag_1),
            "cases_ratio_4w": float((cases_t + 1.0) / (roll_4w_mean + 1.0)),
            "log_cases_t": float(np.log1p(cases_t)),
            "log_cases_roll_4w": float(np.log1p(roll_4w_mean)),
            "incidence_t_per_100k": float((cases_t / pop) * 100_000.0),
            "district_month_hist_mean": hist_mean,
        }

        row_df = pd.DataFrame([row_dict])
        X_cat, X_cb = self._format_for_gbdt(row_df)

        pred_lgb = float(np.clip(self.lgb_model.predict(X_cat)[0], 0.0, None))
        pred_cb = float(np.clip(self.cb_model.predict(X_cb)[0], 0.0, None))
        pred_xgb = float(np.clip(self.xgb_model.predict(X_cat)[0], 0.0, None))
        pred_stack = float(
            np.clip(np.dot(self.weights, [pred_lgb, pred_cb, pred_xgb]), 0.0, None)
        )

        incidence = round((pred_stack / pop) * 100_000.0, 2)
        risk_level, risk_color = self._classify_risk(pred_stack, p50, p75, p90)

        # Compute per-prediction SHAP values from the LightGBM Tweedie component
        sv = self.explainer.shap_values(X_cat)[0]
        friendly_names = {
            "cases_t": "Current week cases (t)",
            "log_cases_t": "Log current cases (t)",
            "cases_lag_1": "Cases 1 week ago",
            "cases_lag_2": "Cases 2 weeks ago",
            "cases_lag_3": "Cases 3 weeks ago",
            "cases_lag_4": "Cases 4 weeks ago",
            "cases_roll_4w_mean": "4-week avg cases",
            "log_cases_roll_4w": "Log 4-week avg cases",
            "cases_roll_8w_mean": "8-week avg cases",
            "cases_roll_4w_max": "4-week peak cases",
            "cases_trend_1w": "1-week case trend",
            "cases_ratio_4w": "Surge ratio vs 4w avg",
            "incidence_t_per_100k": "Current incidence / 100k",
            "district_month_hist_mean": "District seasonal norm",
            "rain_roll_4w_sum": "4-week cumulative rain",
            "rain_roll_8w_sum": "8-week cumulative rain",
            "rainfall_mm_sum": "Current week rainfall",
            "rain_lag_2": "Rainfall 2 weeks ago",
            "rain_lag_3": "Rainfall 3 weeks ago",
            "rain_lag_4": "Rainfall 4 weeks ago",
            "rain_lag_6": "Rainfall 6 weeks ago",
            "humidity_mean_pct": "Relative humidity (%)",
            "humidity_roll_4w_mean": "4-week avg humidity",
            "temp_mean_c": "Mean temperature (°C)",
            "temp_roll_4w_mean": "4-week avg temp (°C)",
            "pop_density_per_km2": "Population density",
            "population_2024": "District population",
            "monsoon_season": "Monsoon season",
            "district": "RDHS district",
            "week_sin": "Seasonal week (sin)",
            "week_cos": "Seasonal week (cos)",
        }
        shap_df = pd.DataFrame(
            {
                "Feature": [friendly_names.get(c, c) for c in FEATURE_COLS],
                "RawFeature": FEATURE_COLS,
                "SHAP_Impact": sv,
                "AbsImpact": np.abs(sv),
            }
        ).sort_values("AbsImpact", ascending=False)

        return PredictionResult(
            predicted_cases=round(pred_stack, 1),
            lgb_cases=round(pred_lgb, 1),
            catboost_cases=round(pred_cb, 1),
            xgb_cases=round(pred_xgb, 1),
            incidence_per_100k=incidence,
            risk_level=risk_level,
            risk_color=risk_color,
            p50_threshold=round(p50, 1),
            p75_threshold=round(p75, 1),
            p90_threshold=round(p90, 1),
            shap_drivers=shap_df.head(10).reset_index(drop=True),
            feature_row=row_df,
        )

    def predict_national_snapshot(self, target_date: str | None = None) -> pd.DataFrame:
        """Predict next-week cases across all 26 Sri Lankan RDHS divisions for a chosen test week."""
        test_df = self.test_feat_df

        if target_date is None:
            chosen_date = test_df["start_date"].max()
        else:
            chosen_date = pd.to_datetime(target_date)

        snap = test_df[test_df["start_date"] == chosen_date].copy()
        if snap.empty:
            chosen_date = test_df["start_date"].max()
            snap = test_df[test_df["start_date"] == chosen_date].copy()

        X_cat, X_cb = self._format_for_gbdt(snap)
        pred_lgb = np.clip(self.lgb_model.predict(X_cat), 0.0, None)
        pred_cb = np.clip(self.cb_model.predict(X_cb), 0.0, None)
        pred_xgb = np.clip(self.xgb_model.predict(X_cat), 0.0, None)
        snap["predicted_next_week"] = np.round(
            np.clip(
                self.weights[0] * pred_lgb
                + self.weights[1] * pred_cb
                + self.weights[2] * pred_xgb,
                0.0,
                None,
            ),
            1,
        )
        snap["pred_incidence_100k"] = np.round(
            (snap["predicted_next_week"] / snap["population_2024"]) * 100_000.0, 2
        )

        risk_info = [
            self._classify_risk(p, p50, p75, p90)
            for p, p50, p75, p90 in zip(
                snap["predicted_next_week"],
                snap["p50_threshold"],
                snap["p75_outbreak_threshold"],
                snap["p90_severe_threshold"],
            )
        ]
        snap["risk_level"] = [r[0] for r in risk_info]
        snap["risk_color"] = [r[1] for r in risk_info]
        return snap.sort_values("predicted_next_week", ascending=False).reset_index(drop=True)
