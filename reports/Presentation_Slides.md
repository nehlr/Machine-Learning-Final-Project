# BCN SafeRoute — Class Presentation Slides

---

## Slide 1: Title
**BCN SafeRoute: Predicting Traffic Accident Severity & Urban Risk Hotspots in Barcelona**  
- Machine Learning Final Project — La Salle (Universitat Ramon Llull)  
- Product: Real-time EMS/Traffic Triage & Risk Scoring Web App  
- Data: Open Data BCN (Guàrdia Urbana, 2022–2025, 31,000 accidents)

---

## Slide 2: The Problem & Why It Matters
- **31,000 accidents** in Barcelona (2022–2025): **67 deaths**, **907 serious injuries**, **34,067 minor injuries**.
- Only **2.99%** are severe/fatal, but they represent the highest human and medical urgency.
- **Product Goal:** Help *Guàrdia Urbana* & *SEM* dispatchers score severity risk at call time using location, time, crash type, and vehicles involved.

---

## Slide 3: Dataset & Real-World Data Quality
- Merged **3 Open Data BCN tables** across 4 years (12 CSVs):
  1. `accidents-gu-bcn` (location, time, outcomes)
  2. `accidents-tipus-gu-bcn` (crash mechanism)
  3. `accidents-vehicles-gu-bcn` (vehicles & license tenure)
- **Data quality challenges solved:**
  - Column renames (`Longitud` vs `Longitud_WGS84`)
  - 2024–2025 `NaN` vs `0` encoding drift for injury counts
  - `"Desconegut"` districts (`169` rows) & missing license tenure (`9.71%`)

---

## Slide 4: Exploratory Data Analysis (Key Insights)
- **Class imbalance:** `97.01%` non-severe vs `2.99%` severe/fatal (`fig1_class_imbalance_yearly.png`).
- **Temporal risk:** Volume peaks during commute hours, but **severity rate spikes at night (00:00–05:00) and weekends** (`fig2`).
- **Vulnerable road users:** Pedestrian hits (*Atropellament*), fixed-object crashes, and motorcycles carry the highest severe-injury rates (`fig3`).
- **Districts:** Eixample has the most crashes (`8,178`); Horta-Guinardó (`3.92%`) and Les Corts (`3.67%`) have the highest severity rates (`fig4`).

---

## Slide 5: Leak-Free Methodology & Feature Engineering
- **Temporal Holdout Split:** Train on **2022–2024** (`n = 23,259`), Test on **2025** (`n = 7,741`).
- **Zero Data Leakage:**
  - Outcome columns (`Numero_morts`, `Numero_lesionats_*`, `Numero_victimes`) strictly excluded.
  - All imputers, scalers, encoders, and **K-Means (k=15) spatial clusters** fit **only on 2022–2024**.
- **Engineered features:** Cyclical hour/month (`sin`/`cos`), night/weekend/rush-hour flags, Laplace-smoothed spatial cluster risk, vehicle & crash flags.

---

## Slide 6: Why Accuracy Alone Fails (Evaluation Strategy)
- Predicting "Non-Severe" for every 2025 accident yields **96.74% accuracy** and **0% Recall** (catches 0 of 252 severe crashes!).
- Therefore, we evaluate using:
  - **PR-AUC** (primary metric under 3.26% base rate)
  - **ROC-AUC** (overall ranking)
  - **Recall, Precision, F1-Score** (at CV-tuned threshold)

---

## Slide 7: Model Benchmark (2025 Temporal Holdout)
| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Dummy Stratified) | 0.5006 | 0.0326 | 0.0306 | 0.0278 | 0.0340 |
| **Logistic Regression** | 0.7902 | **0.1852** | 0.1949 | 0.2262 | **0.1712** |
| Random Forest | 0.7890 | 0.1558 | 0.1667 | 0.2222 | 0.1333 |
| **HistGradientBoosting** | **0.7974** | 0.1722 | **0.2074** | **0.2897** | 0.1615 |

- **5.7× lift in PR-AUC** over baseline (`0.0326` → `0.1852`).

---

## Slide 8: Explainability & Spatial Hotspots
- **Top Permutation Importance Drivers (`fig8`):**
  1. `primary_accident_type` (`0.147`)
  2. `is_static_crash` (`0.095`)
  3. `is_two_wheel_fall` (`0.093`)
  4. `has_motorcycle` (`0.035`)
  5. `is_pedestrian_hit` (`0.026`)
- **Unsupervised K-Means Hotspots (`fig9`):** Cluster 11 (Zona Franca / Port, `4.90%`) and Cluster 8 (Sant Martí / Besòs, `3.78%`) show elevated severity.

---

## Slide 9: Live Product Demo — BCN SafeRoute
- Run `python3 src/app.py` and open `http://127.0.0.1:8050`.
- **Demo 1 (Critical):** Pedestrian hit by motorcycle at 23:00 in Horta-Guinardó → **88.2% (`CRITICAL`)** → Priority SEM trauma dispatch.
- **Demo 2 (Low):** Daytime rear-end car collision at 11:00 in Eixample → **2.2% (`LOW`)** → Standard patrol.

---

## Slide 10: Limitations & Future Work
- **Limitations:** No impact speed, weather, road surface, lighting, or alcohol/helmet data; `17%` precision at `3.26%` base rate means human-in-the-loop triage is essential.
- **Future Work:** Add `accidents-causes-gu-bcn`, live weather API, and OpenStreetMap speed limits.
