# BCN SafeRoute — Barcelona Traffic Accident Severity & Risk Predictor

**La Salle – Universitat Ramon Llull | Machine Learning Final Project**

## Project Structure
- `data/`: Open Data BCN CSVs (2022–2025 `accidents`, `tipus`, `vehicles`) and harmonized `barcelona_accidents_2022_2025.csv` (31,000 rows).
- `src/data_loader.py`: Schema harmonization and relational join across `accidents`, `tipus`, and `vehicles`.
- `src/eda.py`: Exploratory Data Analysis and figure generation (`reports/figures/fig1`–`fig5`).
- `src/train_pipeline.py`: Leak-free temporal split (Train 2022–2024 / Test 2025), unsupervised K-Means spatial clustering, 4-model benchmark, permutation importance, and model bundle export.
- `src/app.py`: **BCN SafeRoute** interactive web application (zero extra web dependencies).
- `models/bcn_saferoute_bundle.joblib`: Trained production pipeline and spatial clusterer.
- `reports/ML_Final_Report.md`: Complete written report following the course rubric.
- `reports/Presentation_Slides.md`: 10-slide presentation deck with live demo script.

## Quickstart (Reproducible on Any Team Member's Computer)
```bash
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. Harmonize & merge the dataset
python3 src/data_loader.py

# 3. Run EDA & generate figures
MPLCONFIGDIR=/tmp/matplotlib python3 src/eda.py

# 4. Train models, evaluate on 2025 holdout, and export bundle
MPLCONFIGDIR=/tmp/matplotlib python3 src/train_pipeline.py

# 5. Launch the interactive ML web product
python3 src/app.py
# Open http://127.0.0.1:8050 in your browser
```
