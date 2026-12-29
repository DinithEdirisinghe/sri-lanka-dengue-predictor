# Sri Lanka Dengue Outbreak Early-Warning System (2006–2026)

> **CM4371 – Machine Learning & Pattern Recognition (Continuous Assessment)**  
> Building and deploying an end-to-end ML application for weekly district-level dengue case forecasting and outbreak risk assessment in Sri Lanka.

---

## Project Overview

Dengue fever is one of Sri Lanka's most pressing recurring public health challenges, driven strongly by monsoon rainfall cycles, temperature, humidity, and urban population density. This project builds an end-to-end machine learning pipeline and interactive web application that forecasts **next-week dengue cases** and **outbreak risk levels** across all **26 Sri Lankan RDHS health divisions** (all 25 administrative districts + Kalmunai RDHS).

### Key Components
1. **Published Sri Lankan Dataset (`26,753` rows × `25` columns):** Nearly 20 years (Dec 2006 – Sep 2026) of official weekly dengue counts from the **Epidemiology Unit, Ministry of Health, Sri Lanka**, enriched with **NASA POWER** district-level meteorological data and **Department of Census & Statistics (DCS) 2024 Census** demographics.
2. **Baseline vs. Advanced Models *(Day 2)*:** Strict temporal train/validation/test split comparing simple baselines (**Linear Regression**, **Single Decision Tree**) against tuned ensemble methods (**LightGBM**, **CatBoost**, **XGBoost**, and a **Stacking Ensemble**) with Optuna hyperparameter tuning and SHAP explainability.
3. **Interactive ML Application *(Day 3)*:** Local (and optional cloud) **Streamlit** application allowing users to select any Sri Lankan district, monsoon season, recent weather, and recent dengue trend to receive next-week case forecasts, risk alerts, interactive Sri Lanka district risk maps, and SHAP explanations.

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
├── models/                                      # Trained model artifacts (Day 2)
├── reports/figures/                             # EDA & evaluation plots (Day 2)
├── app/                                         # Streamlit ML application (Day 3)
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

### 3. Train Models & Launch the App
*(Training and Streamlit app commands will be added in the upcoming commits as those stages are completed.)*

---

## Citations & Acknowledgements

* **Epidemiology Unit, Ministry of Health, Sri Lanka** — Weekly Epidemiological Reports (WER).
* **Talagala, T. S.** — [`denguedatahub`](https://github.com/thiyangt/denguedatahub) (CRAN R package, GPL-3.0).
* **NASA Langley Research Center (LaRC)** — POWER Project funded through the NASA Earth Science/Applied Science Program.
* **Department of Census and Statistics, Sri Lanka** — *Census of Population and Housing 2024 Preliminary Report* & *Statistical Pocket Book*.
