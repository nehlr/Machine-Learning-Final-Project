# BCN SafeRoute: Predicting Traffic Accident Severity & Urban Risk Hotspots in Barcelona

**Course:** Machine Learning — Final Project (Development of a Product with Machine Learning)  
**Institution:** La Salle – Universitat Ramon Llull  
**Date:** December 2026  

---

## 1. Goals & Problem Statement

### 1.1 The Problem and Its Relevance
Urban traffic accidents represent a major public health and emergency-response challenge in dense European cities like Barcelona. When an emergency call is logged by the *Guàrdia Urbana* or *Sistema d'Emergències Mèdiques (SEM)*, dispatchers must immediately decide whether an incident requires a standard traffic patrol or a priority trauma/medical unit.

Between 2022 and 2025, Barcelona recorded **31,000 police-managed traffic accidents**, resulting in **67 fatalities**, **907 serious injuries**, and **34,067 minor injuries**. While severe or fatal accidents account for only **2.99%** of all incidents, they carry disproportionate human and healthcare costs.

### 1.2 Project Objectives (Prioritized)
1. **Build a leak-free ML pipeline** using real multi-year open data from **Open Data BCN** (2022–2025), harmonizing schemas across three relational tables (`accidents`, `tipus`, `vehicles`).
2. **Combine unsupervised and supervised learning**: discover urban spatial risk hotspots via K-Means clustering and train/compare at least three supervised models against a baseline to predict severe/fatal outcomes (`is_severe`).
3. **Evaluate with imbalance-aware metrics** (PR-AUC, ROC-AUC, Recall, F1) rather than accuracy alone, addressing the Accuracy Paradox.
4. **Provide model explainability and error analysis** using Permutation Feature Importance and discuss concrete limitations.
5. **Deliver a working ML product (`BCN SafeRoute`)**: an interactive web application enabling real-time severity risk scoring and dispatch guidance.

---

## 2. Context & Related Work

Open municipal data portals—such as **Open Data BCN**—enable data-driven urban mobility and Vision Zero safety initiatives. Prior traffic-safety ML studies consistently show that vulnerable road users (pedestrians, motorcyclists, cyclists, and e-scooter/VMP riders) face markedly higher injury severity than car occupants, and that temporal factors (nighttime, weekends) and crash mechanics (pedestrian hits, fixed-object collisions) strongly influence trauma outcomes.

Unlike generic static analyses, **BCN SafeRoute** integrates three official Open Data BCN datasets (`accidents-gu-bcn`, `accidents-tipus-gu-bcn`, and `accidents-vehicles-gu-bcn`) and validates generalization strictly on **future unseen data (2025)** after training on **2022–2024**.

---

## 3. Dataset Analysis

### 3.1 Data Sources & Schema Harmonization
We downloaded and merged 12 official CSV files covering **2022–2025** (`31,000` accidents, `39` engineered/harmonized columns):
- **Main Accidents (`accidents-gu-bcn`)**: temporal attributes, district/neighborhood, WGS84 coordinates, pedestrian cause, vehicle count, and injury/fatality outcomes.
- **Accident Type (`accidents-tipus-gu-bcn`)**: crash mechanism (e.g., *Col·lisió lateral*, *Abast*, *Atropellament*, *Caiguda (dues rodes)*, *Xoc contra element estàtic*).
- **Involved Vehicles (`accidents-vehicles-gu-bcn`)**: vehicle types (*Turisme*, *Motocicleta*, *Bicicleta*, *Veh. mobilitat personal amb motor*, *Autobús*, etc.) and driver license tenure (`Antiguitat_carnet`).

### 3.2 Target Distribution & Class Imbalance
We define the binary target **`is_severe = 1`** if `Numero_morts > 0` or `Numero_lesionats_greus > 0`, and `0` otherwise.
- **Total dataset (2022–2025):** `927` severe/fatal accidents (**2.99%**) vs. `30,073` non-severe (**97.01%**).
- **Yearly trend:** 2022 (`2.41%`), 2023 (`3.02%`), 2024 (`3.30%`), 2025 (`3.26%`).

![Class Imbalance and Yearly Trend](figures/fig1_class_imbalance_yearly.png)

### 3.3 Exploratory Patterns & Missing Values
- **Missing values & encoding drift:**
  - In 2022, coordinates were named `Longitud`/`Latitud` instead of `Longitud_WGS84`/`Latitud_WGS84`, and `169` records had `Nom_districte = "Desconegut"`.
  - In 2024–2025, zero-count injury columns were encoded as `NaN` rather than `0`, requiring explicit zero-imputation for outcome columns.
  - `min_license_years` / `mean_license_years` are missing in **9.71%** of merged records (e.g., hit-and-run or non-licensed riders).
- **Temporal patterns:** Accident volume peaks during daytime commute hours (08:00–20:00), whereas **severity rate spikes late at night (00:00–05:00)** and on **weekends**.
- **Road-user & crash-type risk:** Pedestrian hits (*Atropellament*), fixed-object crashes (*Xoc contra element estàtic*), two-wheel falls (*Caiguda*), and motorcycles exhibit the highest severe-injury rates.
- **Districts:** **Eixample** has the highest total volume (`8,178` accidents, `2.96%` severe), while **Horta-Guinardó** (`3.92%`) and **Les Corts** (`3.67%`) have the highest severity rates.

![Temporal Patterns](figures/fig2_temporal_patterns.png)
![Severity by Type and Vehicle](figures/fig3_accident_type_vehicle_severity.png)
![District Volume and Severity](figures/fig4_district_severity.png)
![Spatial Distribution](figures/fig5_spatial_hotspots.png)

### 3.4 Potential Biases
1. **Reporting bias:** Minor fender-benders without injuries or police intervention are underrepresented compared to injury crashes, slightly inflating the apparent injury rate among police-attended incidents.
2. **Schema/coding drift:** Changes in `NaN` vs. `0` encoding between 2022–2023 and 2024–2025 could silently corrupt models if not harmonized.
3. **Geographic/traffic exposure bias:** Raw accident counts reflect traffic density (e.g., Eixample) rather than per-kilometer risk.

---

## 4. Methodology & Data Preprocessing (Leak-Free)

### 4.1 Avoiding Data Leakage
We enforced three strict anti-leakage safeguards:
1. **Temporal Holdout Split:** Models are trained exclusively on **2022–2024** (`n = 23,259`, `2.90%` severe) and evaluated once on **2025** (`n = 7,741`, `3.26%` severe).
2. **Outcome Exclusion:** `Numero_morts`, `Numero_lesionats_greus`, `Numero_lesionats_lleus`, and `Numero_victimes` are strictly excluded from input features `X`.
3. **Train-Only Fitting:** All imputers, `StandardScaler`, `OneHotEncoder`, **unsupervised K-Means spatial clustering (`k=15`)**, and **Laplace-smoothed cluster severity rates** (`α = 20`) are fit **only on 2022–2024** and transformed onto 2025.

### 4.2 Feature Engineering & Preprocessing Pipeline
- **Cyclical temporal features:** `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, plus `is_weekend`, `is_night`, `is_rush_hour`.
- **Unsupervised spatial features:** `spatial_cluster` (15 K-Means zones) and `cluster_hist_severe_rate`.
- **Road-user & crash flags:** `has_motorcycle`, `has_car`, `has_bicycle`, `has_vmp`, `has_heavy_vehicle`, `is_pedestrian_hit`, `is_two_wheel_fall`, `is_static_crash`, `min_license_years`, `mean_license_years`.
- **Pipeline:** `ColumnTransformer` with median imputation + `StandardScaler` for numerical features, and constant `"Desconegut"` imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features.

### 4.3 Models Trained & Compared
1. **Baseline:** `DummyClassifier(strategy="stratified")` (plus majority-class accuracy reference of `96.74%`).
2. **Logistic Regression:** `class_weight="balanced"`, `C=0.5` (linear, interpretable baseline).
3. **Random Forest:** `250` trees, `max_depth=12`, `min_samples_leaf=10`, `class_weight="balanced_subsample"`.
4. **HistGradientBoosting:** `250` iterations, `learning_rate=0.05`, `min_samples_leaf=30`, `class_weight="balanced"`.

Decision thresholds were tuned via **5-fold Stratified Cross-Validation** on the 2022–2024 training set to maximize F1-score, avoiding any test-set peeking.

---

## 5. Evaluation, Results & Discussion

### 5.1 Justification of Evaluation Metrics
In safety-critical and healthcare-adjacent triage, **accuracy alone is misleading**: a trivial model predicting `0` ("Non-Severe") for every 2025 accident achieves **96.74% accuracy** with **0.00 Recall**—missing all 252 severe/fatal crashes. Therefore, we prioritize:
- **PR-AUC (Average Precision):** Measures precision-recall tradeoff under severe class imbalance (`3.26%` base rate).
- **ROC-AUC:** Measures overall ranking discrimination across thresholds.
- **Recall (Sensitivity) & F1-Score:** Quantify how many true severe crashes are caught vs. false-alarm rate.

### 5.2 Quantitative Benchmark (2025 Temporal Holdout, n = 7,741)

| Model | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dummy Stratified)** | 0.5006 | 0.0326 | 0.0306 | 0.0278 | 0.0340 | 0.9426 |
| **Logistic Regression** | 0.7902 | **0.1852** | 0.1949 | 0.2262 | **0.1712** | **0.9392** |
| **Random Forest** | 0.7890 | 0.1558 | 0.1667 | 0.2222 | 0.1333 | 0.9277 |
| **HistGradientBoosting** | **0.7974** | 0.1722 | **0.2074** | **0.2897** | 0.1615 | 0.9279 |

**Key findings:**
- All three ML models substantially outperform the stratified baseline (`PR-AUC 0.0326` → `0.1852`, a **5.7× lift**; `ROC-AUC 0.50` → `0.797`).
- **Logistic Regression** achieves the highest **PR-AUC (`0.1852`)** and best precision (`17.1%` vs. `3.3%` base rate), making it our selected production model for calibrated ranking and interpretability.
- **HistGradientBoosting** achieves the highest **ROC-AUC (`0.7974`)**, **F1 (`0.2074`)**, and **Recall (`28.97%`, catching 73/252 severe crashes)**, offering a strong alternative when maximizing recall is paramount.

![ROC and PR Curves](figures/fig6_model_comparison_roc_pr.png)
![Confusion Matrix and Threshold](figures/fig7_confusion_matrix_threshold.png)

### 5.3 Explainability & Spatial Hotspot Insights
Using **Permutation Feature Importance (PR-AUC drop)** on the 2025 test set:
1. **`primary_accident_type` (`0.1470`)**, **`is_static_crash` (`0.0954`)**, and **`is_two_wheel_fall` (`0.0931`)** are the strongest predictors of severe injury.
2. **`has_motorcycle` (`0.0349`)** and **`is_pedestrian_hit` (`0.0261`)** confirm that unprotected road users face elevated trauma risk.
3. **`Nom_districte` (`0.0184`)**, **`hour_sin` (`0.0168`)**, **`spatial_cluster` (`0.0136`)**, and **`mean_license_years` (`0.0110`)** capture urban geography, nighttime risk, and driver experience.

Our unsupervised **K-Means (k=15)** spatial clustering identified **Cluster 11** (Zona Franca / Port industrial corridor, `4.90%` severe rate) and **Cluster 8** (Sant Martí / Besòs, `3.78%` severe rate) as elevated-severity zones compared to the `2.90%` citywide training average.

![Permutation Feature Importance](figures/fig8_feature_importance.png)
![Spatial Risk Clusters](figures/fig9_spatial_clusters.png)

### 5.4 Limitations
1. **Unobserved physical variables:** The dataset lacks vehicle speed at impact, weather/rain, road surface condition, helmet/seatbelt usage, and driver age/alcohol test results—all major determinants of crash severity.
2. **Precision-Recall tradeoff:** At a `3.26%` base rate, achieving high recall inevitably produces false positives (`16–17%` precision), meaning predictions should serve as **decision-support triage** rather than autonomous dispatch.
3. **Evolving urban mobility:** Rapid growth in e-scooters (VMP) and bike-lane changes may shift risk patterns year-over-year.

---

## 6. Conclusions & Future Work

We successfully built **BCN SafeRoute**, an end-to-end ML product trained on 31,000 real Barcelona traffic accidents (2022–2025). By combining schema harmonization, leak-free temporal validation, unsupervised spatial clustering, and balanced supervised classification, we achieved a **5.7× lift in PR-AUC** over baseline and deployed an interactive web application for real-time severity risk scoring.

**Future extensions:**
- Integrate `accidents-causes-gu-bcn` (mediate causes such as speeding/alcohol) and historical meteorological data.
- Incorporate OpenStreetMap road-type and speed-limit attributes per coordinate.
- Calibrate probabilities via isotonic regression for multi-tier EMS dispatch thresholds.

---

## 7. Bibliography / Webliography

1. **Ajuntament de Barcelona — Open Data BCN.** *Accidents gestionats per la Guàrdia Urbana a la ciutat de Barcelona (2022–2025).* https://opendata-ajuntament.barcelona.cat/data/dataset/accidents-gu-bcn
2. **Ajuntament de Barcelona — Open Data BCN.** *Accidents per tipus gestionats per la Guàrdia Urbana (2022–2025).* https://opendata-ajuntament.barcelona.cat/data/dataset/accidents-tipus-gu-bcn
3. **Ajuntament de Barcelona — Open Data BCN.** *Vehicles implicats en accidents gestionats per la Guàrdia Urbana (2022–2025).* https://opendata-ajuntament.barcelona.cat/data/dataset/accidents-vehicles-gu-bcn
4. **Pedregosa, F. et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
5. **Saito, T., & Rehmsmeier, M. (2015).** *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 10(3), e0118432.
