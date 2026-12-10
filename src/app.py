"""
BCN SafeRoute — Interactive ML Web Product for Barcelona Accident Severity Prediction.
Zero external web framework dependencies (uses Python standard library http.server + joblib).
Run: python3 src/app.py
Then open http://localhost:8050 in your browser.
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "models", "bcn_saferoute_bundle.joblib")
RESULTS_PATH = os.path.join(BASE_DIR, "reports", "model_results.json")

BUNDLE = joblib.load(BUNDLE_PATH)
with open(RESULTS_PATH, "r") as f:
    RESULTS = json.load(f)


def _humanize_feature(name: str) -> str:
    """Convert sklearn ColumnTransformer feature names into readable labels."""
    clean = name.replace("num__", "").replace("cat__", "")
    mapping = {
        "is_pedestrian_hit": "Pedestrian Hit",
        "is_two_wheel_fall": "Two-Wheel Fall",
        "is_static_crash": "Fixed-Object Crash",
        "has_motorcycle": "Motorcycle / Moped",
        "has_car": "Car / Taxi",
        "has_bicycle": "Bicycle",
        "has_vmp": "E-Scooter (VMP)",
        "has_heavy_vehicle": "Bus / Truck / Van",
        "is_night": "Nighttime (22:00–05:59)",
        "is_weekend": "Weekend",
        "is_rush_hour": "Rush Hour",
        "is_pedestrian_cause": "Pedestrian Cause",
        "cluster_hist_severe_rate": "Cluster Historical Risk",
        "Numero_vehicles_implicats": "Vehicles Involved",
        "min_license_years": "Min Driver License Years",
        "mean_license_years": "Mean Driver License Years",
        "Hora_dia": "Hour of Day",
        "hour_sin": "Time of Day (Cycle)",
        "hour_cos": "Time of Day (Phase)",
        "Longitud_WGS84": "Longitude (East–West)",
        "Latitud_WGS84": "Latitude (North–South)",
    }
    if clean in mapping:
        return mapping[clean]
    if clean.startswith("primary_accident_type_"):
        return "Type: " + clean.replace("primary_accident_type_", "")
    if clean.startswith("Nom_districte_"):
        return "District: " + clean.replace("Nom_districte_", "")
    if clean.startswith("Descripcio_torn_"):
        return "Shift: " + clean.replace("Descripcio_torn_", "")
    if clean.startswith("spatial_cluster_"):
        return "Spatial Cluster " + clean.replace("spatial_cluster_", "")
    return clean


def _compute_local_drivers(X: pd.DataFrame) -> dict:
    """Compute per-prediction log-odds contributions for linear models."""
    pipe = BUNDLE["model"]
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return {"positive": [], "negative": []}

    prep = pipe.named_steps["prep"]
    x_trans = np.asarray(prep.transform(X))[0]
    names = prep.get_feature_names_out()
    coefs = clf.coef_[0]

    items = []
    for raw_name, val, w in zip(names, x_trans, coefs):
        if val == 0:
            continue
        contrib = float(val * w)
        if abs(contrib) < 0.02:
            continue
        items.append({"feature": _humanize_feature(raw_name), "impact": round(contrib, 3)})

    pos = sorted([i for i in items if i["impact"] > 0], key=lambda d: d["impact"], reverse=True)[:4]
    neg = sorted([i for i in items if i["impact"] < 0], key=lambda d: d["impact"])[:3]
    return {"positive": pos, "negative": neg}


def predict_accident_risk(payload: dict) -> dict:
    """Run leak-free feature engineering, spatial cluster assignment, and model inference."""
    district = payload.get("district", "Eixample")
    coords = BUNDLE["district_coords"].get(
        district, {"Longitud_WGS84": BUNDLE["med_lon"], "Latitud_WGS84": BUNDLE["med_lat"]}
    )
    lon = float(payload.get("lon", coords["Longitud_WGS84"]))
    lat = float(payload.get("lat", coords["Latitud_WGS84"]))

    hour = int(payload.get("hour", 14))
    month = int(payload.get("month", 6))
    day_name = payload.get("day_of_week", "Dilluns")
    acc_type = payload.get("accident_type", "Col.lisió lateral")
    n_veh = int(payload.get("num_vehicles", 2))
    lic_years = float(payload.get("license_years", 10))

    if 6 <= hour < 14:
        torn = "Matí"
    elif 14 <= hour < 22:
        torn = "Tarda"
    else:
        torn = "Nit"

    coords_df = pd.DataFrame(
        [[lon, lat]], columns=["Longitud_WGS84", "Latitud_WGS84"]
    )
    cluster_id = int(BUNDLE["kmeans"].predict(coords_df)[0])
    cluster_rate = float(
        BUNDLE["cluster_rate_map"].get(cluster_id, BUNDLE["global_rate"])
    )

    row = {
        "Hora_dia": hour,
        "Mes_any": month,
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "month_sin": np.sin(2 * np.pi * month / 12.0),
        "month_cos": np.cos(2 * np.pi * month / 12.0),
        "is_weekend": int(day_name in ["Dissabte", "Diumenge"]),
        "is_night": int(hour >= 22 or hour <= 5),
        "is_rush_hour": int(hour in [8, 9, 13, 14, 18, 19, 20]),
        "Longitud_WGS84": lon,
        "Latitud_WGS84": lat,
        "cluster_hist_severe_rate": cluster_rate,
        "Numero_vehicles_implicats": n_veh,
        "has_motorcycle": int(bool(payload.get("has_motorcycle", False))),
        "has_car": int(bool(payload.get("has_car", True))),
        "has_bicycle": int(bool(payload.get("has_bicycle", False))),
        "has_vmp": int(bool(payload.get("has_vmp", False))),
        "has_heavy_vehicle": int(bool(payload.get("has_heavy_vehicle", False))),
        "is_pedestrian_hit": int("Atropellament" in acc_type or bool(payload.get("is_pedestrian_hit", False))),
        "is_two_wheel_fall": int("Caiguda" in acc_type),
        "is_static_crash": int("Xoc contra" in acc_type),
        "min_license_years": lic_years,
        "mean_license_years": lic_years,
        "is_pedestrian_cause": int(bool(payload.get("is_pedestrian_cause", False))),
        "Nom_districte": district,
        "Descripcio_torn": torn,
        "primary_accident_type": acc_type,
        "spatial_cluster": str(cluster_id),
    }

    X = pd.DataFrame([row])[BUNDLE["feature_cols"]]
    prob = float(BUNDLE["model"].predict_proba(X)[0, 1])
    drivers = _compute_local_drivers(X)

    if prob >= 0.75:
        tier = "CRITICAL"
        advice = "High risk of severe/fatal injury. Recommend immediate priority EMS/SEM trauma unit dispatch."
    elif prob >= 0.55:
        tier = "HIGH"
        advice = "Elevated severity risk. Dispatch medical assessment alongside Guàrdia Urbana patrol."
    elif prob >= 0.35:
        tier = "MODERATE"
        advice = "Moderate risk profile. Standard patrol response with medical standby."
    else:
        tier = "LOW"
        advice = "Low predicted severity risk. Standard traffic management protocol."

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 1),
        "threshold_pct": round(BUNDLE["threshold"] * 100, 1),
        "risk_tier": tier,
        "advice": advice,
        "spatial_cluster": cluster_id,
        "cluster_hist_rate_pct": round(cluster_rate * 100, 2),
        "model_name": BUNDLE["best_model_name"],
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "drivers": drivers,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BCN SafeRoute — Barcelona Accident Severity Data Tool</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #FCECE3;
    --card: rgba(255, 246, 240, 0.78);
    --surface: #F7DFD2;
    --border: rgba(217, 119, 92, 0.22);
    --text: #2D1814;
    --muted: #6E4A42;
    --terracotta: #E05A3A;
    --apricot: #FFB085;
    --mint-bg: #E3EFE8;
    --mint-fg: #4D8B6F;
    --display: "Instrument Serif", Georgia, serif;
    --mono: "JetBrains Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    min-height: 100vh;
    background-color: #FAD8C8;
    background-image:
      radial-gradient(circle at 15% 10%, rgba(255, 241, 230, 0.65) 0%, transparent 48%),
      radial-gradient(circle at 85% 20%, rgba(255, 210, 190, 0.5) 0%, transparent 45%),
      linear-gradient(160deg, #FAD8C8 0%, #F7C6B4 100%);
    background-attachment: fixed;
    color: var(--text);
    font-family: var(--sans);
    padding: 36px 24px 56px;
    line-height: 1.5;
  }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .container { max-width: 1220px; margin: 0 auto; }

  /* Unboxed Editorial Header */
  header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 24px;
    padding: 8px 4px 20px;
    background: transparent;
    border: none;
    border-bottom: 1px solid rgba(217, 119, 92, 0.28);
    box-shadow: none;
  }
  .brand-row { display: flex; align-items: center; gap: 12px; }
  .brand-dot { width: 12px; height: 12px; border-radius: 50%; background: var(--terracotta); }
  h1 {
    font-family: var(--display);
    font-size: 3rem;
    font-weight: 400;
    letter-spacing: -0.01em;
    line-height: 1.02;
    color: var(--text);
  }
  .subtitle { color: var(--muted); font-size: 0.96rem; margin-top: 6px; font-weight: 500; }
  .authors {
    margin-top: 4px;
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--terracotta);
    letter-spacing: 0.01em;
  }
  .header-tag {
    font-family: var(--mono);
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--text);
    background: rgba(255, 246, 240, 0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    padding: 7px 14px;
    border-radius: 999px;
  }

  .grid { display: grid; grid-template-columns: 1.08fr 0.92fr; gap: 18px; margin-bottom: 18px; }
  .card {
    background: var(--card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 8px 24px rgba(138, 62, 44, 0.07);
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  h2 { font-size: 0.98rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text); }

  /* Quick Demo Presets */
  .presets-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .preset-btn {
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text);
    background: var(--surface);
    border: 1px solid var(--border);
    border-bottom-width: 2px;
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
    transition: background 0.12s ease, transform 0.08s ease;
  }
  .preset-btn:hover { background: #FAE3D2; border-color: var(--apricot); }
  .preset-btn:active { transform: translateY(1px); border-bottom-width: 1px; }
  .preset-btn.active { background: var(--terracotta); color: #FFFDFB; border-color: #B84226; }

  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  label.field-lbl {
    display: block;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 5px;
  }
  select, input[type=number] {
    width: 100%;
    padding: 9px 11px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 0.88rem;
    font-weight: 600;
    outline: none;
  }
  select:focus, input[type=number]:focus { border-color: var(--terracotta); background: #FFF8F4; }

  /* 24-Hour Visual Slider */
  .hour-box {
    grid-column: 1 / -1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .hour-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  .hour-readout { font-family: var(--mono); font-size: 1.05rem; font-weight: 700; color: var(--text); }
  .phase-pill {
    font-size: 0.78rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 6px;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text);
  }
  input[type=range] {
    -webkit-appearance: none;
    width: 100%;
    height: 8px;
    border-radius: 4px;
    background: linear-gradient(90deg, #3D2C2E 0%, #FFB085 28%, #FFE0B5 52%, #FFB085 78%, #3D2C2E 100%);
    border: 1px solid var(--border);
    outline: none;
    cursor: pointer;
  }
  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 20px;
    height: 20px;
    border-radius: 6px;
    background: var(--terracotta);
    border: 2px solid #FFFDFB;
    cursor: grab;
  }
  .hour-ticks {
    display: flex;
    justify-content: space-between;
    font-family: var(--mono);
    font-size: 0.7rem;
    color: var(--muted);
    margin-top: 5px;
  }

  /* Tactile Vehicle Icon Chips */
  .chips-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 14px; }
  .chip {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 9px 11px;
    border-radius: 9px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-bottom-width: 2px;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text);
    cursor: pointer;
    user-select: none;
    transition: background 0.12s ease, border-color 0.12s ease, transform 0.06s ease;
  }
  .chip input { position: absolute; opacity: 0; width: 0; height: 0; pointer-events: none; }
  .chip:hover { background: var(--surface); }
  .chip:active { transform: translateY(1px); border-bottom-width: 1px; }
  .chip.active {
    background: #FDE2D4;
    border-color: var(--terracotta);
    color: var(--text);
  }

  /* Compare Scenario Toggle */
  .compare-toggle {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
  .switch {
    position: relative;
    width: 38px;
    height: 20px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    transition: background 0.15s ease;
  }
  .switch::after {
    content: "";
    position: absolute;
    top: 2px; left: 2px;
    width: 14px; height: 14px;
    border-radius: 50%;
    background: var(--muted);
    transition: transform 0.15s ease, background 0.15s ease;
  }
  .compare-toggle input { display: none; }
  .compare-toggle input:checked + .switch { background: #FFF0E8; border-color: var(--terracotta); }
  .compare-toggle input:checked + .switch::after { transform: translateX(18px); background: var(--terracotta); }

  /* Output Readout & Delta */
  .score-panel {
    padding: 16px 18px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 12px;
  }
  .score-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
  }
  /* Crisp Segmented Peach-to-Coral Risk Meter */
  .meter-bar {
    display: grid;
    grid-template-columns: repeat(10, 1fr);
    gap: 5px;
    margin-top: 14px;
  }
  .meter-seg {
    height: 10px;
    border-radius: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    transition: background 0.18s ease, border-color 0.18s ease;
  }
  /* Cute Dispatch Advice Callout Banner */
  .advice-banner {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 11px 13px;
    border-radius: 10px;
    background: #FFF4EC;
    border: 1px solid #F3CDB4;
    margin-bottom: 12px;
  }
  .advice-icon {
    font-size: 1.15rem;
    line-height: 1.25;
    flex-shrink: 0;
  }
  .advice-text {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.45;
  }
  /* Top 4-Card KPI Strip */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 18px;
  }
  .kpi-card {
    background: var(--card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 15px 18px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    box-shadow: 0 6px 18px rgba(138, 62, 44, 0.06);
  }
  .kpi-val {
    font-family: var(--mono);
    font-size: 1.35rem;
    font-weight: 800;
    color: var(--text);
  }
  .kpi-lbl {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .kpi-sub {
    font-size: 0.76rem;
    color: var(--terracotta);
    font-weight: 600;
  }
  .score-num { font-family: var(--mono); font-size: 2.6rem; font-weight: 800; line-height: 1; color: var(--text); }
  .tier-badge {
    display: inline-block;
    font-family: var(--mono);
    font-size: 0.76rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid transparent;
    letter-spacing: 0.04em;
  }
  .CRITICAL { background: #FDE8E4; color: #A62614; border-color: #F3B3A8; }
  .HIGH { background: #FFF0E0; color: #B84A14; border-color: #F5C89E; }
  .MODERATE { background: #FFF7DF; color: #8A5A10; border-color: #EAD296; }
  .LOW { background: var(--mint-bg); color: var(--mint-fg); border-color: #B4DEC9; }

  .delta-pill {
    display: none;
    margin-top: 6px;
    font-family: var(--mono);
    font-size: 0.78rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 6px;
  }
  .delta-up { background: #FDE8E4; color: #B8331B; border: 1px solid #F3B3A8; }
  .delta-down { background: var(--mint-bg); color: var(--mint-fg); border: 1px solid #B4DEC9; }
  .delta-flat { background: var(--surface); color: var(--muted); border: 1px solid var(--border); }

  .stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 12px 0; }
  .stat-cell {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 10px;
  }
  .stat-lbl { font-size: 0.69rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .stat-val { font-family: var(--mono); font-size: 0.88rem; font-weight: 700; color: var(--text); margin-top: 2px; }

  /* Local Drivers */
  .drivers-wrap { display: grid; gap: 6px; margin-top: 8px; }
  .driver-row {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.8rem;
    padding: 5px 8px;
    border-radius: 7px;
    background: var(--bg);
    border: 1px solid var(--border);
  }
  .driver-name { font-weight: 600; min-width: 145px; color: var(--text); }
  .driver-track { flex: 1; height: 8px; border-radius: 4px; background: var(--surface); overflow: hidden; }
  .driver-pos { height: 100%; background: var(--terracotta); border-radius: 4px; }
  .driver-neg { height: 100%; background: var(--mint-fg); border-radius: 4px; }
  .driver-val { font-family: var(--mono); font-weight: 700; width: 50px; text-align: right; }

  /* Real Interactive Leaflet Map */
  .map-layout { display: grid; grid-template-columns: 1.35fr 0.65fr; gap: 18px; align-items: stretch; }
  #bcn_map {
    width: 100%;
    height: 360px;
    border-radius: 12px;
    border: 1px solid var(--border);
    z-index: 1;
  }
  .map-info-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    display: grid;
    gap: 10px;
  }

  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }
  td.num { font-family: var(--mono); font-weight: 600; }
  .bar-track { background: var(--surface); border-radius: 4px; height: 8px; width: 100%; overflow: hidden; }
  .bar-fill { background: var(--terracotta); height: 100%; border-radius: 4px; }

  @media (max-width: 920px) {
    .grid, .map-layout, .stat-row { grid-template-columns: 1fr; }
    .kpi-strip { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <div class="brand-row">
        <span class="brand-dot"></span>
        <h1>BCN SafeRoute</h1>
      </div>
      <div class="subtitle">Barcelona Traffic Accident Severity &amp; Urban Risk Tool · Open Data BCN (2022–2025)</div>
      <div class="authors">Nehir Karameşe, Laura Maria Galan</div>
    </div>
    <div class="header-tag">MODEL: LOGISTIC REGRESSION · 2025 HOLDOUT</div>
  </header>

  <div class="kpi-strip">
    <div class="kpi-card">
      <div class="kpi-lbl">Dataset Volume</div>
      <div class="kpi-val">31,000</div>
      <div class="kpi-sub">Accidents (2022–2025)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-lbl">Severe / Fatal Rate</div>
      <div class="kpi-val">2.99%</div>
      <div class="kpi-sub">927 critical cases</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-lbl">PR-AUC Lift</div>
      <div class="kpi-val">5.7×</div>
      <div class="kpi-sub">0.1852 vs 0.0326 baseline</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-lbl">Temporal Validation</div>
      <div class="kpi-val">2025</div>
      <div class="kpi-sub">Holdout set (n = 7,741)</div>
    </div>
  </div>

  <div class="grid">
    <!-- Left: Interactive Controls -->
    <div class="card">
      <div class="card-head">
        <h2>Incident Parameters</h2>
        <span class="mono" style="font-size:0.75rem; color:var(--muted);">LIVE UPDATE</span>
      </div>

      <div class="presets-bar">
        <button type="button" class="preset-btn" onclick="applyPreset('critical', this)">Night Moto + Pedestrian</button>
        <button type="button" class="preset-btn" onclick="applyPreset('moderate', this)">Afternoon E-Scooter</button>
        <button type="button" class="preset-btn" onclick="applyPreset('low', this)">Daytime Car Collision</button>
      </div>

      <div class="form-grid">
        <div>
          <label class="field-lbl">District</label>
          <select id="district" onchange="onDistrictChange()"></select>
        </div>
        <div>
          <label class="field-lbl">Primary Accident Type</label>
          <select id="accident_type" onchange="runPredict()"></select>
        </div>

        <div class="hour-box">
          <div class="hour-top">
            <span class="field-lbl" style="margin:0;">Time of Day</span>
            <div style="display:flex; align-items:center; gap:8px;">
              <span id="hour_readout" class="hour-readout">22:00</span>
              <span id="phase_pill" class="phase-pill">🌙 Night</span>
            </div>
          </div>
          <input type="range" id="hour" min="0" max="23" value="22" oninput="onHourInput()">
          <div class="hour-ticks">
            <span>00:00</span><span>06:00</span><span>12:00</span><span>18:00</span><span>23:00</span>
          </div>
        </div>

        <div>
          <label class="field-lbl">Day of Week</label>
          <select id="day_of_week" onchange="runPredict()">
            <option value="Dilluns">Monday</option>
            <option value="Dimarts">Tuesday</option>
            <option value="Dimecres">Wednesday</option>
            <option value="Dijous">Thursday</option>
            <option value="Divendres">Friday</option>
            <option value="Dissabte">Saturday</option>
            <option value="Diumenge">Sunday</option>
          </select>
        </div>
        <div>
          <label class="field-lbl">Vehicles &amp; License Yrs</label>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
            <input type="number" id="num_vehicles" min="1" max="10" value="1" title="Vehicles Involved" oninput="runPredict()">
            <input type="number" id="license_years" min="0" max="70" value="8" title="Driver License Years" oninput="runPredict()">
          </div>
        </div>
      </div>

      <div class="chips-grid">
        <label class="chip active"><input type="checkbox" id="has_motorcycle" checked onchange="onChipToggle(this)"> 🏍️ Motorcycle / Moped</label>
        <label class="chip"><input type="checkbox" id="has_car" onchange="onChipToggle(this)"> 🚗 Car / Taxi</label>
        <label class="chip"><input type="checkbox" id="has_bicycle" onchange="onChipToggle(this)"> 🚲 Bicycle</label>
        <label class="chip"><input type="checkbox" id="has_vmp" onchange="onChipToggle(this)"> 🛴 E-Scooter (VMP)</label>
        <label class="chip"><input type="checkbox" id="has_heavy_vehicle" onchange="onChipToggle(this)"> 🚌 Bus / Truck / Van</label>
        <label class="chip"><input type="checkbox" id="is_pedestrian_cause" onchange="onChipToggle(this)"> 🚶 Pedestrian Cause</label>
      </div>
    </div>

    <!-- Right: Live Prediction & Compare Panel -->
    <div class="card">
      <div class="card-head">
        <h2>Severity Risk Output</h2>
        <label class="compare-toggle" title="Lock current scenario as baseline to see live percentage delta">
          <input type="checkbox" id="compare_toggle" onchange="toggleCompare()">
          <span class="switch"></span>
          <span>Compare Scenario</span>
        </label>
      </div>

      <div class="score-panel">
        <div class="score-top">
          <div>
            <div class="stat-lbl">Severe / Fatal Risk</div>
            <div id="prob" class="score-num">—%</div>
            <div id="delta_pill" class="delta-pill delta-flat">Baseline locked</div>
          </div>
          <div style="text-align:right;">
            <div id="tier" class="tier-badge LOW">READY</div>
            <div id="baseline_note" class="mono" style="font-size:0.74rem; color:var(--muted); margin-top:6px;"></div>
          </div>
        </div>
        <div class="meter-bar" id="meter_bar" aria-label="Risk severity meter">
          <div class="meter-seg"></div><div class="meter-seg"></div><div class="meter-seg"></div>
          <div class="meter-seg"></div><div class="meter-seg"></div><div class="meter-seg"></div>
          <div class="meter-seg"></div><div class="meter-seg"></div><div class="meter-seg"></div>
          <div class="meter-seg"></div>
        </div>
      </div>

      <div id="advice_banner" class="advice-banner">
        <span id="advice_icon" class="advice-icon">🍑</span>
        <div id="advice" class="advice-text">
          Adjust any control to update the risk prediction live.
        </div>
      </div>

      <div class="stat-row">
        <div class="stat-cell">
          <div class="stat-lbl">Spatial Cluster</div>
          <div class="stat-val" id="cluster">—</div>
        </div>
        <div class="stat-cell">
          <div class="stat-lbl">Cluster Rate</div>
          <div class="stat-val" id="cluster_rate">—</div>
        </div>
        <div class="stat-cell">
          <div class="stat-lbl">Coordinates</div>
          <div class="stat-val" id="coord_short" style="font-size:0.76rem;">—</div>
        </div>
      </div>

      <div style="margin-top:12px;">
        <div class="stat-lbl">Local Feature Drivers (Log-Odds Contribution)</div>
        <div id="drivers_list" class="drivers-wrap"></div>
      </div>
    </div>
  </div>

  <!-- Real Interactive Barcelona Map -->
  <div class="card" style="margin-bottom:18px;">
    <div class="card-head">
      <h2>Barcelona Risk Map (Click Anywhere or Select a District)</h2>
      <span id="map_active_pill" class="mono" style="font-size:0.78rem; font-weight:700; color:var(--terracotta);">Selected: Eixample</span>
    </div>
    <div class="map-layout">
      <div id="bcn_map"></div>

      <div class="map-info-box">
        <div>
          <div class="stat-lbl">Active District</div>
          <div id="map_dist_name" style="font-size:1.15rem; font-weight:800; color:var(--text);">Eixample</div>
        </div>
        <div>
          <div class="stat-lbl">Historical Accident Volume (2022–2025)</div>
          <div id="map_dist_vol" class="mono" style="font-size:1rem; font-weight:700;">—</div>
        </div>
        <div>
          <div class="stat-lbl">Historical Severe Rate</div>
          <div id="map_dist_rate" class="mono" style="font-size:1rem; font-weight:700; color:var(--terracotta);">—</div>
        </div>
        <div style="font-size:0.78rem; color:var(--muted);">
          Real OpenStreetMap of Barcelona showing the 15 K-Means spatial risk clusters (circles) and clickable district centers. Click anywhere on the map to predict at exact coordinates.
        </div>
      </div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-head">
        <h2>Model Benchmark (2025 Holdout)</h2>
        <span class="mono" style="font-size:0.75rem; color:var(--muted);">n = 7,741</span>
      </div>
      <table id="models_table">
        <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1</th><th>Recall</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <div class="card-head">
        <h2>Top Drivers (Permutation Importance)</h2>
        <span class="mono" style="font-size:0.75rem; color:var(--muted);">PR-AUC DROP</span>
      </div>
      <table id="imp_table">
        <thead><tr><th>Feature</th><th>Importance</th><th style="width:38%">Impact</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let map, userMarker;
let districtMarkers = {};
let selectedLat = null, selectedLon = null;
let districtCoords = {};
let districtStats = {};
let compareEnabled = false;
let baselineProb = null;
let lastProb = null;

function updateHourUI() {
  const h = Number(document.getElementById('hour').value);
  const hh = String(h).padStart(2, '0') + ':00';
  document.getElementById('hour_readout').textContent = hh;
  const pill = document.getElementById('phase_pill');
  if (h >= 22 || h <= 5) {
    pill.textContent = '🌙 Night';
  } else if (h >= 6 && h <= 13) {
    pill.textContent = '🌅 Morning';
  } else {
    pill.textContent = '☀️ Afternoon';
  }
}

function onHourInput() {
  updateHourUI();
  runPredict();
}

function onChipToggle(cb) {
  cb.parentElement.classList.toggle('active', cb.checked);
  runPredict();
}

function setCheckbox(id, val) {
  const cb = document.getElementById(id);
  cb.checked = val;
  cb.parentElement.classList.toggle('active', val);
}

function highlightDistrictMap(distName) {
  document.getElementById('map_active_pill').textContent = 'Selected: ' + distName;
  document.getElementById('map_dist_name').textContent = distName;
  const st = districtStats[distName];
  if (st) {
    document.getElementById('map_dist_vol').textContent = st.count.toLocaleString() + ' accidents';
    document.getElementById('map_dist_rate').textContent = st.rate + '% severe';
  }
  Object.entries(districtMarkers).forEach(([name, m]) => {
    const isAct = name === distName;
    m.setStyle({
      radius: isAct ? 9 : 6,
      fillColor: isAct ? '#E05A3A' : '#FFB085',
      color: isAct ? '#2B1D16' : '#FFFDFB',
      weight: isAct ? 2.5 : 1.5,
      fillOpacity: isAct ? 0.95 : 0.8
    });
  });
}

function selectDistrictFromMap(distName) {
  const dSel = document.getElementById('district');
  dSel.value = distName;
  const c = districtCoords[distName];
  if (c) {
    selectedLat = c.Latitud_WGS84;
    selectedLon = c.Longitud_WGS84;
    if (userMarker) userMarker.setLatLng([selectedLat, selectedLon]);
    if (map) map.panTo([selectedLat, selectedLon]);
  }
  highlightDistrictMap(distName);
  runPredict();
}

function onDistrictChange() {
  selectDistrictFromMap(document.getElementById('district').value);
}

function toggleCompare() {
  compareEnabled = document.getElementById('compare_toggle').checked;
  const deltaEl = document.getElementById('delta_pill');
  const noteEl = document.getElementById('baseline_note');
  if (compareEnabled && lastProb !== null) {
    baselineProb = lastProb;
    deltaEl.style.display = 'inline-block';
    deltaEl.className = 'delta-pill delta-flat';
    deltaEl.textContent = '0.0 pts vs. Baseline';
    noteEl.textContent = 'Baseline: ' + baselineProb.toFixed(1) + '%';
  } else {
    baselineProb = null;
    deltaEl.style.display = 'none';
    noteEl.textContent = '';
  }
}

function applyPreset(kind, btn) {
  document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');

  const dSel = document.getElementById('district');
  const tSel = document.getElementById('accident_type');

  if (kind === 'critical') {
    dSel.value = 'Horta-Guinardó';
    tSel.value = 'Atropellament';
    document.getElementById('hour').value = 23;
    document.getElementById('day_of_week').value = 'Dissabte';
    document.getElementById('num_vehicles').value = 1;
    document.getElementById('license_years').value = 3;
    setCheckbox('has_motorcycle', true);
    setCheckbox('has_car', false);
    setCheckbox('has_bicycle', false);
    setCheckbox('has_vmp', false);
    setCheckbox('has_heavy_vehicle', false);
    setCheckbox('is_pedestrian_cause', false);
  } else if (kind === 'moderate') {
    dSel.value = 'Sant Martí';
    tSel.value = 'Caiguda (dues rodes)';
    document.getElementById('hour').value = 17;
    document.getElementById('day_of_week').value = 'Divendres';
    document.getElementById('num_vehicles').value = 1;
    document.getElementById('license_years').value = 5;
    setCheckbox('has_motorcycle', false);
    setCheckbox('has_car', false);
    setCheckbox('has_bicycle', false);
    setCheckbox('has_vmp', true);
    setCheckbox('has_heavy_vehicle', false);
    setCheckbox('is_pedestrian_cause', false);
  } else {
    dSel.value = 'Eixample';
    tSel.value = 'Abast';
    document.getElementById('hour').value = 11;
    document.getElementById('day_of_week').value = 'Dimarts';
    document.getElementById('num_vehicles').value = 2;
    document.getElementById('license_years').value = 14;
    setCheckbox('has_motorcycle', false);
    setCheckbox('has_car', true);
    setCheckbox('has_bicycle', false);
    setCheckbox('has_vmp', false);
    setCheckbox('has_heavy_vehicle', false);
    setCheckbox('is_pedestrian_cause', false);
  }

  updateHourUI();
  selectDistrictFromMap(dSel.value);
}

async function init() {
  const res = await fetch('/api/meta');
  const meta = await res.json();
  districtCoords = meta.district_coords || {};
  districtStats = meta.district_stats || {};

  const dSel = document.getElementById('district');
  meta.districts.forEach(d => {
    const o = document.createElement('option');
    o.value = d; o.textContent = d;
    if (d === 'Eixample') o.selected = true;
    dSel.appendChild(o);
  });

  const tSel = document.getElementById('accident_type');
  meta.accident_types.forEach(t => {
    const o = document.createElement('option');
    o.value = t; o.textContent = t;
    if (t.includes('Atropellament')) o.selected = true;
    tSel.appendChild(o);
  });

  const mBody = document.querySelector('#models_table tbody');
  Object.entries(meta.results.models).forEach(([name, m]) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><strong>${name}</strong></td><td class="num">${m.roc_auc}</td><td class="num">${m.pr_auc}</td><td class="num">${m.f1}</td><td class="num">${m.recall}</td>`;
    mBody.appendChild(tr);
  });

  const iBody = document.querySelector('#imp_table tbody');
  const top = meta.results.top_features.slice(0, 8);
  const maxImp = Math.max(...top.map(x => x.importance));
  top.forEach(f => {
    const pct = Math.max(2, (f.importance / maxImp) * 100);
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${f.feature}</td><td class="num">${f.importance.toFixed(4)}</td><td><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div></td>`;
    iBody.appendChild(tr);
  });

  updateHourUI();

  if (typeof L !== 'undefined') {
    const startC = districtCoords['Eixample'] || {Latitud_WGS84: 41.39218, Longitud_WGS84: 2.16412};
    selectedLat = startC.Latitud_WGS84;
    selectedLon = startC.Longitud_WGS84;
    map = L.map('bcn_map').setView([selectedLat, selectedLon], 12);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19
    }).addTo(map);

    // 15 K-Means spatial risk clusters
    (meta.results.clusters || []).forEach(c => {
      const rate = c.smoothed_severe_rate_pct;
      const color = rate >= 3.6 ? '#B8331B' : (rate >= 2.9 ? '#E05A3A' : '#FFB085');
      L.circle([c.center_lat, c.center_lon], {
        radius: 620,
        color: color,
        fillColor: color,
        fillOpacity: 0.22,
        weight: 1.5
      }).bindPopup(`<strong>Cluster ${c.cluster_id}</strong><br>Train Accidents: ${c.train_count}<br>Severe Rate: <b>${rate}%</b>`).addTo(map);
    });

    // 10 clickable District center dots
    Object.entries(districtCoords).forEach(([name, c]) => {
      const cm = L.circleMarker([c.Latitud_WGS84, c.Longitud_WGS84], {
        radius: 6,
        fillColor: '#FFB085',
        color: '#FFFDFB',
        weight: 1.5,
        fillOpacity: 0.85
      }).bindTooltip(name).addTo(map);
      cm.on('click', () => selectDistrictFromMap(name));
      districtMarkers[name] = cm;
    });

    userMarker = L.marker([selectedLat, selectedLon]).addTo(map);
    map.on('click', (e) => {
      selectedLat = e.latlng.lat;
      selectedLon = e.latlng.lng;
      userMarker.setLatLng([selectedLat, selectedLon]);
      runPredict();
    });
  }

  highlightDistrictMap('Eixample');
  runPredict();
}

async function runPredict() {
  const payload = {
    district: document.getElementById('district').value,
    accident_type: document.getElementById('accident_type').value,
    hour: Number(document.getElementById('hour').value),
    day_of_week: document.getElementById('day_of_week').value,
    num_vehicles: Number(document.getElementById('num_vehicles').value),
    license_years: Number(document.getElementById('license_years').value),
    has_motorcycle: document.getElementById('has_motorcycle').checked,
    has_car: document.getElementById('has_car').checked,
    has_bicycle: document.getElementById('has_bicycle').checked,
    has_vmp: document.getElementById('has_vmp').checked,
    has_heavy_vehicle: document.getElementById('has_heavy_vehicle').checked,
    is_pedestrian_cause: document.getElementById('is_pedestrian_cause').checked,
  };
  if (selectedLat !== null && selectedLon !== null) {
    payload.lat = selectedLat;
    payload.lon = selectedLon;
  }

  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  lastProb = out.probability_pct;

  document.getElementById('prob').textContent = out.probability_pct.toFixed(1) + '%';
  const tierEl = document.getElementById('tier');
  tierEl.textContent = out.risk_tier;
  tierEl.className = 'tier-badge ' + out.risk_tier;

  // Update 10-segment peach-to-coral risk meter
  const segPalette = [
    '#4D8B6F', '#6DA489', '#F5C49E', '#FFB085', '#FA9C6D',
    '#F08458', '#E86E46', '#E05A3A', '#CC4729', '#B33519'
  ];
  const activeCount = Math.max(1, Math.min(10, Math.round(out.probability_pct / 10)));
  document.querySelectorAll('#meter_bar .meter-seg').forEach((seg, idx) => {
    if (idx < activeCount) {
      seg.style.background = segPalette[idx];
      seg.style.borderColor = segPalette[idx];
    } else {
      seg.style.background = 'var(--surface)';
      seg.style.borderColor = 'var(--border)';
    }
  });

  // Update Dispatch Advice callout banner
  const iconMap = { CRITICAL: '🚨', HIGH: '⚠️', MODERATE: '🛡️', LOW: '✅' };
  const banner = document.getElementById('advice_banner');
  document.getElementById('advice_icon').textContent = iconMap[out.risk_tier] || '🍑';
  document.getElementById('advice').textContent = out.advice;
  if (out.risk_tier === 'LOW') {
    banner.style.background = '#E3EFE8';
    banner.style.borderColor = 'rgba(77, 139, 111, 0.35)';
  } else if (out.risk_tier === 'CRITICAL') {
    banner.style.background = '#FBE2DB';
    banner.style.borderColor = 'rgba(224, 90, 58, 0.45)';
  } else {
    banner.style.background = '#FCECE3';
    banner.style.borderColor = 'var(--border)';
  }
  document.getElementById('cluster').textContent = 'Cluster ' + out.spatial_cluster;
  document.getElementById('cluster_rate').textContent = out.cluster_hist_rate_pct + '%';
  document.getElementById('coord_short').textContent = `${out.lat.toFixed(3)}, ${out.lon.toFixed(3)}`;

  if (compareEnabled && baselineProb !== null) {
    const diff = out.probability_pct - baselineProb;
    const deltaEl = document.getElementById('delta_pill');
    deltaEl.style.display = 'inline-block';
    if (Math.abs(diff) < 0.05) {
      deltaEl.className = 'delta-pill delta-flat';
      deltaEl.textContent = '0.0 pts vs. Baseline';
    } else if (diff > 0) {
      deltaEl.className = 'delta-pill delta-up';
      deltaEl.textContent = `+${diff.toFixed(1)} pts vs. Baseline`;
    } else {
      deltaEl.className = 'delta-pill delta-down';
      deltaEl.textContent = `${diff.toFixed(1)} pts vs. Baseline`;
    }
  }

  const dWrap = document.getElementById('drivers_list');
  dWrap.innerHTML = '';
  const allDrivers = [...(out.drivers?.positive || []), ...(out.drivers?.negative || [])];
  const maxAbs = Math.max(0.5, ...allDrivers.map(d => Math.abs(d.impact)));
  allDrivers.forEach(d => {
    const isPos = d.impact > 0;
    const barPct = Math.min(100, Math.max(6, (Math.abs(d.impact) / maxAbs) * 100));
    const sign = isPos ? '+' : '';
    const row = document.createElement('div');
    row.className = 'driver-row';
    row.innerHTML = `
      <span class="driver-name">${d.feature}</span>
      <div class="driver-track"><div class="${isPos ? 'driver-pos' : 'driver-neg'}" style="width:${barPct}%"></div></div>
      <span class="driver-val" style="color:${isPos ? '#E05A3A' : '#4D8B6F'}">${sign}${d.impact.toFixed(2)}</span>
    `;
    dWrap.appendChild(row);
  });
}

init();
</script>
</body>
</html>
"""

class AppHandler(BaseHTTPRequestHandler):
    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/meta":
            self._send_json(
                {
                    "districts": BUNDLE["districts"],
                    "accident_types": BUNDLE["accident_types"],
                    "district_coords": BUNDLE["district_coords"],
                    "results": RESULTS,
                }
            )
        elif self.path == "/" or self.path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/predict":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self._send_json(predict_accident_risk(payload))
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        pass


def main():
    port = int(os.environ.get("PORT", 8050))
    server = HTTPServer(("127.0.0.1", port), AppHandler)
    print(f"BCN SafeRoute running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
