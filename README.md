# Sri Lanka Dengue Outbreak Early-Warning System (2006–2026)

> **CM4371 – Machine Learning & Pattern Recognition (Continuous Assessment)**  
> Building and deploying an end-to-end ML application for weekly district-level dengue case forecasting and outbreak risk assessment in Sri Lanka.

---

## Project Overview

Dengue fever is one of Sri Lanka's most pressing recurring public health challenges, driven strongly by monsoon rainfall cycles, temperature, humidity, and urban population density. This project builds an end-to-end machine learning pipeline and interactive web application that forecasts **next-week dengue cases** and **outbreak risk levels** across all **26 Sri Lankan RDHS health divisions** (all 25 administrative districts + Kalmunai RDHS).

### Key Components
1. **Published Sri Lankan Dataset (`26,753` rows × `25` columns):** Nearly 20 years (Dec 2006 – Sep 2026) of official weekly dengue counts from the **Epidemiology Unit, Ministry of Health, Sri Lanka**, enriched with **NASA POWER** district-level meteorological data and **Department of Census & Statistics (DCS) 2024 Census** demographics.
2. **Baseline vs. Advanced Count-Distribution Models:** Strict chronological split (**Train `<=2022`**: 21,528 rows · **Val `2023`**: 1,326 rows · **Test `2024–2026`**: 3,691 rows) comparing lecture baselines (**Linear Regression**, **Single Decision Tree**, **Naive Persistence**) against Optuna-tuned **LightGBM-Tweedie**, **CatBoost-Tweedie**, **XGBoost-Tweedie**, and a **Stacking Ensemble** (`55.3%` LightGBM + `44.7%` CatBoost) with **SHAP** explainability.
3. **Interactive ML Application *(Next Step)*:** Local (and optional cloud) **Streamlit** application allowing users to select any Sri Lankan district, monsoon season, recent weather, and recent dengue trend to receive next-week case forecasts, risk alerts, interactive Sri Lanka district risk maps, and SHAP explanations.

---

## Model Evaluation Results (2024–2026 Holdout Test Set)

| Model | RMSE ↓ | MAE ↓ | RMSLE ↓ | R² ↑ | Outbreak F1 ↑ | Outbreak ROC-AUC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stacking Ensemble (LGB+CB+XGB)** | **49.909** | **15.260** | 0.5619 | **0.8117** | 0.8240 | 0.8714 |
| **LightGBM-Tweedie (Optuna)** | 49.917 | 15.269 | **0.5616** | 0.8116 | 0.8235 | **0.8725** |
| **XGBoost-Tweedie (Optuna)** | 51.997 | 15.788 | 0.5695 | 0.7956 | 0.8208 | 0.8692 |
| **CatBoost-Tweedie (Optuna)** | 53.551 | 15.897 | 0.5675 | 0.7832 | **0.8243** | 0.8673 |
| *Linear Regression (Baseline)* | 50.923 | 15.891 | 0.6740 | 0.8039 | 0.8087 | 0.8252 |
| *Naive Persistence (Baseline)* | 54.973 | 16.793 | 0.6465 | 0.7715 | 0.8070 | 0.8437 |
| *Decision Tree (Baseline)* | 58.118 | 17.910 | 0.6125 | 0.7446 | 0.8138 | 0.8593 |

*Why Tweedie + Stacking?* Weekly dengue cases are non-negative, zero-inflated, overdispersed count data (`0`–`2,631` cases/week), violating OLS normality and homoscedasticity assumptions. Modeling the count variance directly via **Tweedie regression** (`variance_power` tuned via Optuna between `1.1`–`1.45`) and combining diverse GBDTs via non-negative Ridge stacking outperforms every baseline across all regression and outbreak-detection metrics.

---

## Published Dataset & Links

* **Public GitHub Repository:** https://github.com/DinithEdirisinghe/sri-lanka-dengue-predictor
* **Published Dataset (CSV):** https://github.com/DinithEdirisinghe/sri-lanka-dengue-predictor/blob/main/dataset/sri_lanka_dengue_climate_2006_2026.csv
* **Dataset Data Card:** https://github.com/DinithEdirisinghe/sri-lanka-dengue-predictor/blob/main/dataset/DATA_CARD.md
* **Quick Stats:** `26,753` weekly records · `26` RDHS divisions · `9` provinces · `898,550` total dengue cases · `0` missing values

---

## Repository Structure

```text
.
├── dataset/
│   ├── sri_lanka_dengue_climate_2006_2026.csv   # Published cleaned & enriched dataset
│   └── DATA_CARD.md                             # Dataset documentation & limitations
├── data/
│   └── raw/
│       └── srilanka_weekly_dengue_raw.csv       # Raw Ministry of Health WER compilation
├── src/
│   ├── build_dataset.py                         # Reproducible data ingestion & enrichment pipeline
│   └── validate_dataset.py                      # Automated data quality audit script
├── models/                                      # Trained Tweedie GBDTs, Stacking meta-learner & metadata
├── reports/figures/                             # 9 EDA, evaluation & SHAP plots
├── app/
│   └── streamlit_app.py                         # Interactive Streamlit early-warning web application
├── .streamlit/config.toml                       # Streamlit UI theme configuration
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Rebuild & Validate the Dataset (Optional — already included in `dataset/`)
```bash
python src/build_dataset.py
python src/validate_dataset.py
```

### 3. Run EDA & Train / Tune Models
```bash
python -m src.eda
python -m src.train_models
```
Outputs are saved to `reports/figures/` (9 EDA, evaluation & SHAP plots), `reports/model_comparison.csv`, and `models/` (`lgb_model.joblib`, `catboost_model.cbm`, `xgb_model.joblib`, `stacking_meta_model.joblib`, `model_metadata.json`).

### 4. Launch the Interactive ML Application (Local Deployment)
```bash
streamlit run app/streamlit_app.py
```
Then open `http://localhost:8501` in your browser. The app includes:
* **Tab 1 — Live District Forecast & SHAP:** Select any of the 26 Sri Lankan RDHS divisions (or 1-click realistic monsoon presets), adjust recent weekly cases and weather, and view predicted next-week cases, outbreak risk tier, live per-prediction SHAP feature drivers, and 2024–2026 historical trends.
* **Tab 2 — Nationwide Sri Lanka Risk Map (Offline-Safe):** Interactive Plotly geo-map across all 26 RDHS divisions comparing predicted vs. actual next-week cases for any holdout week in 2024–2026.
* **Tab 3 — Model Evaluation & Insights:** Full baseline vs. tuned complex model benchmark table and EDA/SHAP figures.

---

## Citations & Acknowledgements

* **Epidemiology Unit, Ministry of Health, Sri Lanka** — Weekly Epidemiological Reports (WER).
* **Talagala, T. S.** — [`denguedatahub`](https://github.com/thiyangt/denguedatahub) (CRAN R package, GPL-3.0).
* **NASA Langley Research Center (LaRC)** — POWER Project funded through the NASA Earth Science/Applied Science Program.
* **Department of Census and Statistics, Sri Lanka** — *Census of Population and Housing 2024 Preliminary Report* & *Statistical Pocket Book*.
