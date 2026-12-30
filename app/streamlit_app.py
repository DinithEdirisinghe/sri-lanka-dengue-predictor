"""Sri Lanka Dengue Outbreak Early-Warning System — Interactive Streamlit ML Application."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.build_dataset import DISTRICT_META, get_sri_lanka_monsoon
from src.predict import DengueForecastService

st.set_page_config(
    page_title="Sri Lanka Dengue Early-Warning System",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom subtle CSS for clean presentation-grade cards
st.markdown(
    """
    <style>
    .risk-banner {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        color: white;
        margin-bottom: 1rem;
    }
    .risk-banner h2 { margin: 0; font-size: 1.45rem; color: white; }
    .risk-banner p { margin: 0.3rem 0 0 0; font-size: 0.95rem; opacity: 0.95; }
    .small-caption { color: #555; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_service() -> DengueForecastService:
    return DengueForecastService()


@st.cache_data
def get_available_test_dates(_service: DengueForecastService) -> list[str]:
    sub = _service.raw_df[_service.raw_df["year"] >= 2024]
    dates = sorted(sub["start_date"].dt.strftime("%Y-%m-%d").unique().tolist())
    # Exclude the final week (no t+1 actual ground truth)
    return dates[:-1] if len(dates) > 1 else dates


@st.cache_data
def get_snapshot(_service: DengueForecastService, date_str: str) -> pd.DataFrame:
    return _service.predict_national_snapshot(date_str)


VIVA_PRESETS = {
    "Custom / Latest 2026 Data": None,
    "Colombo — Southwest Monsoon Surge": {
        "district": "Colombo",
        "week": 26,
        "cases_t": 420,
        "cases_lag_1": 360,
        "cases_lag_2": 295,
        "cases_lag_3": 240,
        "rainfall_mm_sum": 115.0,
        "rain_prior_4w_avg": 95.0,
        "rainy_days": 6,
        "temp_mean_c": 27.6,
        "humidity_mean_pct": 86.0,
    },
    "Gampaha — Post-Rain Rising Trend": {
        "district": "Gampaha",
        "week": 24,
        "cases_t": 210,
        "cases_lag_1": 175,
        "cases_lag_2": 145,
        "cases_lag_3": 120,
        "rainfall_mm_sum": 90.0,
        "rain_prior_4w_avg": 85.0,
        "rainy_days": 5,
        "temp_mean_c": 27.4,
        "humidity_mean_pct": 85.0,
    },
    "Jaffna — Northeast Monsoon Peak": {
        "district": "Jaffna",
        "week": 49,
        "cases_t": 155,
        "cases_lag_1": 125,
        "cases_lag_2": 95,
        "cases_lag_3": 70,
        "rainfall_mm_sum": 130.0,
        "rain_prior_4w_avg": 110.0,
        "rainy_days": 6,
        "temp_mean_c": 26.2,
        "humidity_mean_pct": 87.0,
    },
    "Kandy — Moderate Hill-Country Week": {
        "district": "Kandy",
        "week": 15,
        "cases_t": 52,
        "cases_lag_1": 48,
        "cases_lag_2": 50,
        "cases_lag_3": 45,
        "rainfall_mm_sum": 40.0,
        "rain_prior_4w_avg": 38.0,
        "rainy_days": 4,
        "temp_mean_c": 24.8,
        "humidity_mean_pct": 81.0,
    },
    "Nuwara Eliya — Cool Low-Risk Week": {
        "district": "Nuwara Eliya",
        "week": 8,
        "cases_t": 3,
        "cases_lag_1": 2,
        "cases_lag_2": 4,
        "cases_lag_3": 3,
        "rainfall_mm_sum": 12.0,
        "rain_prior_4w_avg": 15.0,
        "rainy_days": 2,
        "temp_mean_c": 19.5,
        "humidity_mean_pct": 76.0,
    },
}


def main() -> None:
    service = load_service()

    st.title("🦟 Sri Lanka Dengue Outbreak Early-Warning System")
    st.caption(
        "Next-week dengue forecasting across all 26 Sri Lankan RDHS health divisions · "
        "Powered by an Optuna-Tuned Tweedie Stacking Ensemble (LightGBM + CatBoost) trained on 2006–2026 data."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 District Forecast & SHAP",
            "🗺️ Sri Lanka Risk Map (26 Divisions)",
            "📊 Model Evaluation & Insights",
        ]
    )

    # =========================================================================
    # SIDEBAR CONTROLS (Drive Tab 1 Live Forecast)
    # =========================================================================
    with st.sidebar:
        st.header("⚙️ Forecast Inputs")
        preset_name = st.selectbox(
            "Quick Scenario Preset",
            list(VIVA_PRESETS.keys()),
            help="Select a realistic Sri Lankan dengue scenario or choose Custom to load latest 2026 data.",
        )

        preset = VIVA_PRESETS[preset_name]
        districts_sorted = sorted(DISTRICT_META.keys())

        if preset is not None:
            default_district = preset["district"]
            defaults = preset
        else:
            default_district = "Colombo"
            defaults = service.get_district_latest_defaults(default_district)

        district = st.selectbox(
            "RDHS Health Division (District)",
            districts_sorted,
            index=districts_sorted.index(default_district),
        )

        if preset is None and district != default_district:
            defaults = service.get_district_latest_defaults(district)

        meta = DISTRICT_META[district]
        st.info(
            f"**{district}** · {meta['province']} Province · **{meta['climate_zone']} Zone**  \n"
            f"2024 Pop: `{meta['population_2024']:,}` · Density: `{meta['population_2024']/meta['area_km2']:,.0f}/km²`"
        )

        week = st.slider("Epidemiological Week (1–52)", 1, 52, int(defaults["week"]))
        month_est = min(12, max(1, int(np.ceil(week * 12.0 / 52.0))))
        st.caption(f"Season: **{get_sri_lanka_monsoon(month_est)}** (Month ~{month_est})")

        st.subheader("📈 Recent Weekly Dengue Cases")
        c1, c2 = st.columns(2)
        cases_t = c1.number_input("This week (t)", 0, 3000, int(defaults["cases_t"]), step=5)
        cases_lag_1 = c2.number_input("1 wk ago (t-1)", 0, 3000, int(defaults["cases_lag_1"]), step=5)
        cases_lag_2 = c1.number_input("2 wks ago (t-2)", 0, 3000, int(defaults["cases_lag_2"]), step=5)
        cases_lag_3 = c2.number_input("3 wks ago (t-3)", 0, 3000, int(defaults["cases_lag_3"]), step=5)

        st.subheader("🌧️ Recent Weather Conditions")
        rainfall_mm_sum = st.slider(
            "Current week rainfall (mm)", 0.0, 350.0, float(min(350.0, defaults["rainfall_mm_sum"])), step=5.0
        )
        rain_prior_4w_avg = st.slider(
            "Prior 4-week avg weekly rain (mm)", 0.0, 250.0, float(min(250.0, defaults["rain_prior_4w_avg"])), step=5.0
        )
        rainy_days = st.slider("Rainy days this week (>=1mm)", 0, 7, int(defaults["rainy_days"]))
        temp_mean_c = st.slider(
            "Mean temperature (°C)", 18.0, 33.0, float(np.clip(defaults["temp_mean_c"], 18.0, 33.0)), step=0.2
        )
        humidity_mean_pct = st.slider(
            "Mean relative humidity (%)", 55.0, 96.0, float(np.clip(defaults["humidity_mean_pct"], 55.0, 96.0)), step=1.0
        )

    # Run Live Prediction
    result = service.predict_from_user_inputs(
        district=district,
        week=week,
        cases_t=cases_t,
        cases_lag_1=cases_lag_1,
        cases_lag_2=cases_lag_2,
        cases_lag_3=cases_lag_3,
        rainfall_mm_sum=rainfall_mm_sum,
        rain_prior_4w_avg=rain_prior_4w_avg,
        rainy_days=rainy_days,
        temp_mean_c=temp_mean_c,
        humidity_mean_pct=humidity_mean_pct,
    )

    # =========================================================================
    # TAB 1: LIVE DISTRICT FORECASTER & SHAP EXPLANATION
    # =========================================================================
    with tab1:
        delta_cases = result.predicted_cases - cases_t
        delta_pct = ((delta_cases / cases_t) * 100.0) if cases_t > 0 else 0.0
        direction_word = "increase" if delta_cases > 0 else ("decrease" if delta_cases < 0 else "remain stable")

        st.markdown(
            f"""
            <div class="risk-banner" style="background-color: {result.risk_color};">
                <h2>{district} RDHS — Next-Week Risk: {result.risk_level}</h2>
                <p>
                    Forecast: <b>{result.predicted_cases:.0f} cases</b> next week
                    ({delta_cases:+.1f} vs. current week; expected to {direction_word}) ·
                    District Outbreak Threshold (75th pct): <b>{result.p75_threshold:.0f} cases/wk</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Predicted Next-Week Cases",
            f"{result.predicted_cases:.0f}",
            f"{delta_cases:+.1f} ({delta_pct:+.1f}%)" if cases_t > 0 else f"{delta_cases:+.1f}",
            delta_color="inverse",
        )
        k2.metric("Predicted Incidence / 100k", f"{result.incidence_per_100k:.2f}")
        k3.metric("LightGBM / CatBoost", f"{result.lgb_cases:.0f}  /  {result.catboost_cases:.0f}")
        k4.metric("Severe Threshold (90th pct)", f"{result.p90_threshold:.0f} cases")

        left_col, right_col = st.columns([1.05, 1.15])

        with left_col:
            st.subheader("🔍 Why This Prediction? (SHAP)")
            shap_top = result.shap_drivers.iloc[::-1].copy()
            shap_top["Direction"] = np.where(
                shap_top["SHAP_Impact"] >= 0, "Increases Risk", "Reduces Risk"
            )
            fig_shap = px.bar(
                shap_top,
                x="SHAP_Impact",
                y="Feature",
                color="Direction",
                orientation="h",
                color_discrete_map={"Increases Risk": "#d62728", "Reduces Risk": "#2b83ba"},
                labels={"SHAP_Impact": "SHAP Impact (Log-Link)", "Feature": ""},
            )
            fig_shap.update_layout(
                autosize=True,
                height=380,
                margin=dict(l=10, r=15, t=15, b=65),
                legend=dict(
                    title="",
                    orientation="h",
                    yanchor="top",
                    y=-0.22,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(fig_shap, width="stretch", config={"displayModeBar": False})

        with right_col:
            st.subheader(f"📉 {district} Trend (2024–2026) & Forecast")
            hist = service.raw_df[
                (service.raw_df["district"] == district) & (service.raw_df["year"] >= 2024)
            ].sort_values("start_date")

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=hist["start_date"],
                    y=hist["cases"],
                    mode="lines",
                    name="Actual Cases",
                    line=dict(color="#1f77b4", width=2),
                )
            )
            next_date = hist["start_date"].max() + pd.Timedelta(days=7)
            fig_ts.add_trace(
                go.Scatter(
                    x=[next_date],
                    y=[result.predicted_cases],
                    mode="markers+text",
                    name="Next-Week Forecast",
                    text=[f"{result.predicted_cases:.0f}"],
                    textposition="top center",
                    marker=dict(color=result.risk_color, size=13, symbol="star"),
                )
            )
            fig_ts.add_hline(
                y=result.p75_threshold,
                line_dash="dash",
                line_color="#e66101",
                annotation_text=f"Outbreak Threshold ({result.p75_threshold:.0f})",
                annotation_position="top left",
            )
            fig_ts.update_layout(
                autosize=True,
                height=380,
                margin=dict(l=10, r=15, t=15, b=65),
                xaxis_title="Date",
                yaxis_title="Weekly Cases",
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.22,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(fig_ts, width="stretch", config={"displayModeBar": False})

        with st.expander("📋 View Ensemble Component Breakdown & Public Health Action Guide"):
            w = service.metadata["best_hyperparameters"]["stacking_weights"]
            st.write(
                f"- **Stacking Ensemble Formula:** `{w['lightgbm']*100:.1f}% × LightGBM-Tweedie ({result.lgb_cases:.1f})` "
                f"+ `{w['catboost']*100:.1f}% × CatBoost-Tweedie ({result.catboost_cases:.1f})` "
                f"= **`{result.predicted_cases:.1f}` cases**"
            )
            if "Severe" in result.risk_level or "High" in result.risk_level:
                st.warning(
                    "**Recommended MOH / PHI Action:** Intensify fogging & breeding-site inspections in high-density GN divisions, "
                    "issue public monsoon drainage advisories, and prepare hospital dengue ward surge capacity."
                )
            elif "Moderate" in result.risk_level:
                st.info(
                    "**Recommended MOH / PHI Action:** Maintain routine larval surveillance and school/construction-site checks, "
                    "especially if weekly rainfall remains above 40 mm."
                )
            else:
                st.success(
                    "**Recommended MOH / PHI Action:** Normal baseline level — continue standard weekly WER reporting."
                )

    # =========================================================================
    # TAB 2: INTERACTIVE SRI LANKA NATIONWIDE RISK MAP
    # =========================================================================
    with tab2:
        st.subheader("🗺️ Nationwide Next-Week Dengue Risk Forecast (All 26 RDHS Divisions)")
        dates = get_available_test_dates(service)
        selected_date = st.select_slider(
            "Select Reference Epidemiological Week (2024–2026 Holdout)",
            options=dates,
            value=dates[-1],
        )

        snap = get_snapshot(service, selected_date)
        high_risk_count = int(snap["risk_level"].str.contains("High|Severe").sum())
        total_pred = float(snap["predicted_next_week"].sum())
        total_actual = float(snap["target_next_week_cases"].sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted National Cases (Next Wk)", f"{total_pred:,.0f}")
        m2.metric("Actual National Cases (Next Wk)", f"{total_actual:,.0f}")
        m3.metric("Divisions on Outbreak Alert", f"{high_risk_count} / 26")
        m4.metric("Top Predicted Hotspot", f"{snap.iloc[0]['district']} ({snap.iloc[0]['predicted_next_week']:.0f})")

        map_col, tbl_col = st.columns([1.05, 1.1])
        with map_col:
            # Show clean landmark labels on map; hover reveals all 26 RDHS divisions
            landmark_labels = {
                "Colombo", "Kandy", "Jaffna", "Galle", "Batticaloa",
                "Anuradhapura", "Trincomalee", "Hambantota", "Badulla", "Puttalam",
            }
            snap_plot = snap.copy()
            snap_plot["map_label"] = snap_plot["district"].where(
                snap_plot["district"].isin(landmark_labels), ""
            )
            fig_map = px.scatter_geo(
                snap_plot,
                lat="latitude",
                lon="longitude",
                size="predicted_next_week",
                color="risk_level",
                hover_name="district",
                text="map_label",
                hover_data={
                    "province": True,
                    "predicted_next_week": ":.0f",
                    "target_next_week_cases": ":.0f",
                    "pred_incidence_100k": ":.2f",
                    "rainfall_mm_sum": ":.1f",
                    "map_label": False,
                    "latitude": False,
                    "longitude": False,
                },
                color_discrete_map={
                    "Severe (Epidemic Alert)": "#b2182b",
                    "High (Outbreak Alert)": "#e66101",
                    "Moderate (Watch)": "#d9a016",
                    "Low (Normal)": "#1b7837",
                },
                size_max=34,
            )
            fig_map.update_traces(textposition="top center", textfont=dict(size=9))
            fig_map.update_geos(
                resolution=50,
                showcoastlines=True,
                coastlinecolor="#4a5568",
                showland=True,
                landcolor="#f7fafc",
                showocean=True,
                oceancolor="#e6f0fa",
                showcountries=True,
                countrycolor="#718096",
                lataxis_range=[5.7, 10.05],
                lonaxis_range=[79.35, 82.15],
            )
            fig_map.update_layout(
                autosize=True,
                height=540,
                margin=dict(l=0, r=0, t=5, b=40),
                legend=dict(
                    title="",
                    orientation="h",
                    yanchor="top",
                    y=-0.02,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(fig_map, width="stretch", config={"displayModeBar": False})

        with tbl_col:
            st.markdown("**Predicted vs. Actual Next-Week Cases by RDHS Division**")
            disp = snap[
                [
                    "district",
                    "province",
                    "predicted_next_week",
                    "target_next_week_cases",
                    "risk_level",
                ]
            ].rename(
                columns={
                    "district": "District",
                    "province": "Province",
                    "predicted_next_week": "Predicted",
                    "target_next_week_cases": "Actual",
                    "risk_level": "Risk Tier",
                }
            )
            st.dataframe(disp, width="stretch", height=505, hide_index=True)

    # =========================================================================
    # TAB 3: MODEL EVALUATION & EXPLAINABILITY
    # =========================================================================
    with tab3:
        st.subheader("📊 Holdout Test Evaluation (2024–2026 · 3,691 Weekly Records)")
        metrics_df = pd.DataFrame(service.metadata["test_metrics"])
        st.dataframe(
            metrics_df.style.highlight_min(
                subset=["RMSE", "MAE", "RMSLE"], color="#d9f0d3"
            ).highlight_max(
                subset=["R2", "Outbreak_F1", "Outbreak_ROC_AUC"], color="#d9f0d3"
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            """
            **Key Modeling Justification:**
            * **Chronological Split (Zero Leakage):** Train `2007–2022` (`21,528` rows) → Validation `2023` (`1,326` rows) → Test `2024–2026` (`3,691` rows).
            * **Why Tweedie Count Regression?** Weekly dengue counts are non-negative, zero-inflated, and right-skewed (`0`–`2,631`), violating Linear Regression's Gaussian and homoscedasticity assumptions. Tweedie boosting (`variance_power` tuned via Optuna) models count dispersion directly.
            * **Stacking Ensemble (`55.3%` LightGBM + `44.7%` CatBoost):** Beats every baseline across all 6 primary regression and outbreak-detection metrics, reducing RMSLE by **16.6%** and boosting Outbreak ROC-AUC by **+4.6%** over Linear Regression.
            """
        )

        fig_dir = ROOT / "reports" / "figures"
        c1, c2 = st.columns(2)
        if (fig_dir / "eval_01_model_comparison.png").exists():
            c1.image(str(fig_dir / "eval_01_model_comparison.png"), caption="Baseline vs. Tuned Complex Models (2024–2026 Test)")
        if (fig_dir / "eval_03_shap_summary.png").exists():
            c2.image(str(fig_dir / "eval_03_shap_summary.png"), caption="Global SHAP Feature Importance (Top 15 Drivers)")

        c3, c4 = st.columns(2)
        if (fig_dir / "eval_02_actual_vs_predicted.png").exists():
            c3.image(str(fig_dir / "eval_02_actual_vs_predicted.png"), caption="2024–2026 Holdout Forecasts Across 4 Key Districts")
        if (fig_dir / "eda_03_monsoon_seasonality.png").exists():
            c4.image(str(fig_dir / "eda_03_monsoon_seasonality.png"), caption="Sri Lanka Wet vs. Dry Zone Monsoon Rainfall & Dengue Cycle")


if __name__ == "__main__":
    main()
