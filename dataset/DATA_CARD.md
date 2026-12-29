# Data Card: Sri Lanka Weekly Dengue Surveillance & Climate Dataset (2006–2026)

**File:** [`sri_lanka_dengue_climate_2006_2026.csv`](./sri_lanka_dengue_climate_2006_2026.csv)  
**Public URL:** https://github.com/DinithEdirisinghe/sri-lanka-dengue-predictor/blob/main/dataset/sri_lanka_dengue_climate_2006_2026.csv  
**Maintainer:** Dinith Edirisinghe (`DinithEdirisinghe`) — CM4371 Machine Learning & Pattern Recognition  
**License:** GPL-3.0 (inherited from `denguedatahub` epidemiological records; NASA POWER weather data is Public Domain)

---

## 1. Dataset Summary

This dataset provides nearly **20 years of weekly, sub-national dengue case surveillance** across all **26 Regional Director of Health Services (RDHS) divisions** of Sri Lanka (covering all 25 administrative districts, with Ampara split into Ampara RDHS and Kalmunai RDHS per Ministry of Health reporting), enriched with **district-level weekly meteorological data** and **official 2024 Sri Lankan Census demographics**.

* **Number of Records:** `26,753` rows × `25` columns (`4.16 MB`)
* **Temporal Coverage:** `2006-12-23` to `2026-09-13` (Epidemiological Week 52 of 2006 through Week 37 of 2026; `1,029` weeks)
* **Spatial Coverage:** `26` RDHS health divisions across all `9` provinces of Sri Lanka
* **Total Recorded Dengue Cases:** `898,550` cases
* **Missing Values:** `0` missing cells (`100%` complete across all 25 columns)

---

## 2. Data Sources & Attribution

1. **Epidemiological Surveillance Data (Dengue Cases):**
   * **Primary Authority:** Epidemiology Unit, Ministry of Health, Sri Lanka (*Weekly Epidemiological Reports — WER*).
   * **Compiled Distribution:** [`thiyangt/denguedatahub`](https://github.com/thiyangt/denguedatahub) (CRAN R package, GPL-3.0), curated by Dr. Thiyanga S. Talagala (University of Sri Jayewardenepura).
2. **Meteorological Data (Daily Weather Aggregated to Epidemiological Weeks):**
   * **Source:** NASA Prediction Of Worldwide Energy Resources (**NASA POWER** Agroclimatology API — MERRA-2 & CERES reanalysis, Public Domain), queried at the coordinates of each RDHS division's main urban center and aggregated over each exact `[start_date, end_date]` epidemiological week.
3. **Demographic & Geographic Metadata:**
   * **Source:** Department of Census and Statistics (DCS), Sri Lanka — *Census of Population and Housing 2024 Preliminary Report* (total national population: `21,763,170`) and *Statistical Pocket Book* district area measurements.
   * **Kalmunai RDHS Split:** Eastern Provincial Directorate of Health Services (`ep.gov.lk`), which administers the coastal belt of Ampara District (~495,000 population; ~1,250 km²) separately from Ampara RDHS (~243,409 population; ~3,165 km²).

---

## 3. Column Descriptions

| Column | Type | Unit / Values | Description |
| :--- | :--- | :--- | :--- |
| `year` | `int` | `2006`–`2026` | Epidemiological reporting year |
| `week` | `int` | `1`–`53` | Epidemiological week number within the year |
| `start_date` | `date` | `YYYY-MM-DD` | Start date of the epidemiological reporting week |
| `end_date` | `date` | `YYYY-MM-DD` | End date of the epidemiological reporting week |
| `month` | `int` | `1`–`12` | Calendar month derived from `start_date` |
| `quarter` | `int` | `1`–`4` | Calendar quarter derived from `start_date` |
| `monsoon_season` | `string` | 4 categories | Sri Lankan monsoon season: `First Inter-Monsoon` (Mar–Apr), `Southwest Monsoon` (May–Sep), `Second Inter-Monsoon` (Oct–Nov), `Northeast Monsoon` (Dec–Feb) |
| `district` | `string` | 26 divisions | Standardized Sri Lankan RDHS health division name |
| `province` | `string` | 9 provinces | Administrative province of Sri Lanka |
| `climate_zone` | `string` | `Wet`, `Intermediate`, `Dry` | Agro-ecological climate zone of the district |
| `latitude` | `float` | Degrees N | Latitude of the RDHS division center used for weather extraction |
| `longitude` | `float` | Degrees E | Longitude of the RDHS division center used for weather extraction |
| `area_km2` | `int` | km² | Total geographic area of the RDHS division |
| `population_2024` | `int` | Persons | 2024 Census Preliminary population of the RDHS division |
| `pop_density_per_km2` | `float` | Persons/km² | Population density (`population_2024 / area_km2`) |
| `rainfall_mm_sum` | `float` | mm | Total weekly precipitation (`PRECTOTCORR` summed over `[start_date, end_date]`) |
| `rainy_days` | `int` | `0`–`7` days | Number of days in the reporting week with precipitation `>= 1.0 mm` |
| `temp_mean_c` | `float` | °C | Mean daily 2-meter air temperature (`T2M`) during the week |
| `temp_max_c` | `float` | °C | Maximum daily 2-meter air temperature (`T2M_MAX`) during the week |
| `temp_min_c` | `float` | °C | Minimum daily 2-meter air temperature (`T2M_MIN`) during the week |
| `humidity_mean_pct` | `float` | % | Mean daily 2-meter relative humidity (`RH2M`) during the week |
| `wind_max_kmh` | `float` | km/h | Weekly peak of daily mean 10-meter wind speed (`WS10M × 3.6`) |
| `solar_rad_mj_sum` | `float` | MJ/m² | Weekly sum of daily all-sky surface shortwave downward irradiance (`ALLSKY_SFC_SW_DWN`) |
| `cases` | `int` | Count | Weekly reported dengue cases in the RDHS division (primary target) |
| `incidence_per_100k` | `float` | Cases / 100k | Weekly dengue incidence rate per 100,000 population |

---

## 4. Cleaning & Preprocessing Summary

The raw dataset was built reproducibly via [`src/build_dataset.py`](../src/build_dataset.py) and audited via [`src/validate_dataset.py`](../src/validate_dataset.py):

1. **Standardized District Names:** Corrected three inconsistent raw spellings (`Hambanthota` → `Hambantota`, `Kalmune` → `Kalmunai`, `NuwaraEliya` → `Nuwara Eliya`).
2. **Unified Mixed Date Formats:** The raw WER compilation contained `26,311` rows formatted as `MM/DD/YYYY` (2006–2025) and `442` rows formatted as `YYYY-MM-DD` (2026). All dates were parsed explicitly and standardized to ISO-8601 (`YYYY-MM-DD`).
3. **Exact Epidemiological Week Alignment:** Daily NASA POWER meteorological observations (`7,205` days × `26` divisions = `187,330` daily records) were aggregated strictly within each row's exact `[start_date, end_date]` window.
4. **Satellite Gap Handling:** NASA POWER missing sentinel values (`-999.0`, rare in recent satellite irradiance days) were converted to `NaN` and linearly interpolated within each district before weekly aggregation.

---

## 5. Known Limitations

* **Single Missing Surveillance Entry:** `Puttalam` is missing `1` reporting week (`2026, Week 7`) in the original Ministry of Health WER compilation (`1,028` weeks instead of `1,029`). This missing label was intentionally **not** fabricated so downstream models evaluate only on real observations.
* **Static Population Reference:** `population_2024` reflects the 2024 Census Preliminary Report applied uniformly across 2006–2026 for cross-district scale normalization; historical incidence rates in earlier years (e.g., 2007–2012) are therefore slight underestimates relative to historical populations.
* **Ampara / Kalmunai RDHS Split:** Because the DCS Census reports population at the administrative district level (`Ampara = 738,409`), the split between `Kalmunai RDHS` (`495,000`) and `Ampara RDHS` (`243,409`) is an approximation aligned with Eastern Provincial Health Services figures.
* **Point-Coordinate Reanalysis Weather:** Weather variables are sampled at each division's main urban center using MERRA-2/CERES gridded reanalysis (`~0.5°` resolution) rather than ground rain-gauge networks, which may smooth localized micro-climates (especially in central highland districts like Nuwara Eliya and Kandy).
* **Surveillance & Pandemic Shifts:** Official WER case counts reflect clinically notified cases; reporting intensity improved over the 20-year span and dipped anomalously during COVID-19 mobility restrictions (2020–2021).
