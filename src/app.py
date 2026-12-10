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
<title>BCN SafeRoute — Barcelona Accident Severity ML Product</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {
    --text: #6B1D3A;
    --muted: #8E4A65;
    --berry: #D81B60;
    --raspberry: #E11D48;
    --pink: #FF85A1;
    --glass: rgba(255, 255, 255, 0.64);
    --glass-strong: rgba(255, 255, 255, 0.80);
    --border: rgba(255, 255, 255, 0.86);
    --shadow: 0 20px 50px rgba(167, 65, 112, 0.14), 0 4px 14px rgba(216, 27, 96, 0.08);
    --gloss: inset 0 1.5px 0 rgba(255, 255, 255, 0.96), inset 0 -1px 0 rgba(255, 182, 206, 0.25);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: "SF Pro Display", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body {
    min-height: 100vh;
    color: var(--text);
    padding: 28px 24px 52px;
    line-height: 1.5;
    background:
      radial-gradient(circle at 12% 14%, #FFD6E0 0%, transparent 48%),
      radial-gradient(circle at 86% 18%, #EAD7FF 0%, transparent 46%),
      radial-gradient(circle at 78% 85%, #FFE5D9 0%, transparent 50%),
      radial-gradient(circle at 18% 84%, #FFD6E0 0%, transparent 46%),
      linear-gradient(135deg, #FFF0F5 0%, #FFE5D9 52%, #EAD7FF 100%);
    background-attachment: fixed;
  }
  .container { max-width: 1220px; margin: 0 auto; }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 24px;
    padding: 18px 26px;
    border-radius: 24px;
    background: var(--glass-strong);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    box-shadow: var(--shadow), var(--gloss);
  }
  h1 {
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #6B1D3A 0%, #C9184A 52%, #FF758F 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .subtitle { color: var(--muted); font-size: 0.92rem; font-weight: 500; }
  .pill-tag {
    padding: 7px 16px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    color: #6B1D3A;
    background: linear-gradient(180deg, rgba(255,255,255,0.92) 0%, rgba(255,214,224,0.68) 100%);
    border: 1px solid rgba(255, 255, 255, 0.95);
    box-shadow: 0 4px 12px rgba(201, 24, 74, 0.12), inset 0 1px 0 #fff;
  }
  .grid { display: grid; grid-template-columns: 1.12fr 0.88fr; gap: 22px; margin-bottom: 22px; }
  .card {
    position: relative;
    overflow: hidden;
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-radius: 24px;
    padding: 24px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow), var(--gloss);
  }
  .card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 40%;
    background: linear-gradient(180deg, rgba(255,255,255,0.45) 0%, rgba(255,255,255,0) 100%);
    pointer-events: none;
  }
  h2 { font-size: 1.12rem; font-weight: 800; margin-bottom: 14px; color: var(--text); position: relative; }

  /* Quick Demo Presets */
  .presets-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; position: relative; }
  .preset-pill {
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    color: #6B1D3A;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(255, 133, 161, 0.45);
    box-shadow: 0 3px 10px rgba(216, 27, 96, 0.08), inset 0 1px 0 #fff;
    cursor: pointer;
    transition: all 0.18s ease;
  }
  .preset-pill:hover {
    transform: translateY(-1px);
    background: linear-gradient(135deg, #FFD6E0, #FFE5D9);
    border-color: #C9184A;
    box-shadow: 0 6px 16px rgba(201, 24, 74, 0.16);
  }
  .preset-pill.active {
    background: linear-gradient(135deg, #FF758F, #C9184A);
    color: #fff;
    border-color: transparent;
  }

  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; position: relative; }
  label { display: block; font-size: 0.79rem; font-weight: 700; color: var(--muted); margin-bottom: 5px; }
  select, input[type=number] {
    width: 100%;
    padding: 10px 12px;
    border-radius: 13px;
    border: 1px solid rgba(255, 255, 255, 0.92);
    background: rgba(255, 255, 255, 0.76);
    color: var(--text);
    font-size: 0.9rem;
    font-weight: 600;
    box-shadow: inset 0 2px 5px rgba(107, 29, 58, 0.06), 0 1px 0 rgba(255,255,255,0.85);
    outline: none;
    transition: all 0.2s ease;
  }
  select:focus, input[type=number]:focus {
    background: rgba(255, 255, 255, 0.96);
    border-color: #FF758F;
    box-shadow: 0 0 0 3px rgba(255, 117, 143, 0.25);
  }

  /* Clickable Icon Toggle Pills */
  .checks { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 16px; position: relative; }
  .toggle-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
    font-weight: 700;
    color: #6B1D3A;
    padding: 9px 13px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.62);
    border: 1.5px solid rgba(255, 255, 255, 0.9);
    box-shadow: 0 3px 10px rgba(107, 29, 58, 0.06), inset 0 1px 0 #fff;
    cursor: pointer;
    user-select: none;
    transition: all 0.18s ease;
    margin-bottom: 0;
  }
  .toggle-pill input { position: absolute; opacity: 0; width: 0; height: 0; pointer-events: none; }
  .toggle-pill:hover { transform: translateY(-1px); background: rgba(255, 255, 255, 0.88); }
  .toggle-pill:has(input:checked), .toggle-pill.checked {
    background: linear-gradient(135deg, #FFE0EA 0%, #FFD6E0 55%, #FFE5D9 100%);
    border-color: #E11D48;
    color: #6B1D3A;
    box-shadow: 0 6px 16px rgba(225, 29, 72, 0.18), inset 0 1px 0 rgba(255,255,255,0.9);
  }

  button.predict-btn {
    position: relative;
    overflow: hidden;
    margin-top: 18px;
    width: 100%;
    padding: 13px 18px;
    border: 1px solid rgba(255, 255, 255, 0.65);
    border-radius: 15px;
    background: linear-gradient(135deg, #C9184A 0%, #FF4D6D 55%, #FF85A1 100%);
    color: #ffffff;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: 0.01em;
    text-shadow: 0 1px 2px rgba(107, 29, 58, 0.3);
    box-shadow: 0 12px 26px rgba(201, 24, 74, 0.32), inset 0 1.5px 0 rgba(255, 255, 255, 0.65);
    cursor: pointer;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
  }
  button.predict-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 32px rgba(201, 24, 74, 0.42), inset 0 1.5px 0 rgba(255, 255, 255, 0.85);
  }
  button.predict-btn:active { transform: translateY(0); }

  /* Animated Semicircular Gauge */
  .gauge-box {
    position: relative;
    text-align: center;
    padding: 18px 18px 16px;
    border-radius: 22px;
    background: linear-gradient(160deg, rgba(255,255,255,0.88) 0%, rgba(255,229,217,0.55) 100%);
    margin-bottom: 14px;
    border: 1px solid rgba(255, 255, 255, 0.95);
    box-shadow: 0 10px 26px rgba(167, 65, 112, 0.1), inset 0 2px 0 #fff;
  }
  .gauge-wrap { position: relative; width: 220px; height: 126px; margin: 0 auto; }
  .gauge-svg { width: 100%; height: 100%; overflow: visible; }
  .gauge-bg { fill: none; stroke: rgba(107, 29, 58, 0.1); stroke-width: 16; stroke-linecap: round; }
  .gauge-fill {
    fill: none;
    stroke-width: 16;
    stroke-linecap: round;
    stroke-dasharray: 251.33;
    stroke-dashoffset: 251.33;
    transition: stroke-dashoffset 0.85s cubic-bezier(0.22, 1, 0.36, 1), stroke 0.45s ease;
  }
  @keyframes pulseRaspberry {
    0%, 100% { filter: drop-shadow(0 0 6px rgba(225, 29, 72, 0.45)); }
    50% { filter: drop-shadow(0 0 16px rgba(225, 29, 72, 0.85)); }
  }
  .gauge-fill.pulsing { animation: pulseRaspberry 1.5s infinite ease-in-out; }
  .gauge-center {
    position: absolute;
    left: 0; right: 0; bottom: 8px;
    text-align: center;
  }
  .prob-big {
    font-size: 2.35rem;
    font-weight: 900;
    letter-spacing: -0.03em;
    color: var(--text);
    line-height: 1.05;
  }
  .badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-weight: 800;
    font-size: 0.78rem;
    letter-spacing: 0.05em;
    margin-top: 6px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08), inset 0 1px 0 rgba(255,255,255,0.7);
  }
  .CRITICAL { background: linear-gradient(135deg, #E11D48, #9F1239); color: #fff; }
  .HIGH { background: linear-gradient(135deg, #FB923C, #E11D48); color: #fff; }
  .MODERATE { background: linear-gradient(135deg, #FDBA74, #FB923C); color: #6B1D3A; }
  .LOW { background: linear-gradient(135deg, #6EE7B7, #10B981); color: #064E3B; }

  /* Horizontal Stat Badges */
  .stat-badges {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 12px 0 14px;
    position: relative;
  }
  .stat-badge {
    padding: 10px 10px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.92);
    box-shadow: 0 4px 12px rgba(107, 29, 58, 0.06), inset 0 1px 0 #fff;
    text-align: center;
  }
  .stat-label { font-size: 0.7rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
  .stat-value { font-size: 0.9rem; font-weight: 800; color: var(--text); margin-top: 2px; }

  /* SHAP-style Local Feature Drivers */
  .drivers-wrap { margin-top: 10px; display: grid; gap: 7px; }
  .driver-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.82rem;
    gap: 10px;
    padding: 6px 10px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.75);
    transition: all 0.16s ease;
  }
  .driver-row:hover {
    background: rgba(255, 255, 255, 0.85);
    transform: translateX(3px);
    box-shadow: 0 4px 12px rgba(107, 29, 58, 0.08);
  }
  .driver-name { font-weight: 700; color: var(--text); min-width: 148px; }
  .driver-bar-bg {
    flex: 1;
    height: 10px;
    border-radius: 999px;
    background: rgba(234, 215, 255, 0.6);
    box-shadow: inset 0 1px 3px rgba(107, 29, 58, 0.1);
    overflow: hidden;
  }
  .driver-pos { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #FF758F, #E11D48); transition: width 0.5s ease; }
  .driver-neg { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6EE7B7, #10B981); transition: width 0.5s ease; }
  .driver-val { font-weight: 800; width: 52px; text-align: right; font-variant-numeric: tabular-nums; }

  #map {
    height: 360px;
    width: 100%;
    border-radius: 18px;
    border: 1px solid rgba(255, 255, 255, 0.92);
    box-shadow: inset 0 2px 8px rgba(107, 29, 58, 0.1);
    z-index: 1;
  }
  .map-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .coord-pill {
    font-size: 0.8rem; font-weight: 700; color: #6B1D3A;
    padding: 5px 13px; border-radius: 999px;
    background: rgba(255,255,255,0.82); border: 1px solid rgba(255,255,255,0.95);
    box-shadow: 0 3px 10px rgba(107, 29, 58, 0.08);
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; position: relative; }
  th, td { padding: 9px 10px; text-align: left; border-bottom: 1px solid rgba(107, 29, 58, 0.1); }
  th { color: var(--muted); font-weight: 700; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
  .bar-wrap {
    background: rgba(234, 215, 255, 0.55);
    border-radius: 999px;
    height: 10px;
    width: 100%;
    overflow: hidden;
    box-shadow: inset 0 1px 2px rgba(107, 29, 58, 0.1);
  }
  .bar-fill {
    background: linear-gradient(90deg, #FF758F 0%, #C9184A 100%);
    height: 100%;
    border-radius: 999px;
  }
  @media (max-width: 900px) {
    .grid { grid-template-columns: 1fr; }
    .stat-badges { grid-template-columns: 1fr; }
    header { flex-direction: column; align-items: flex-start; gap: 10px; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>BCN SafeRoute</h1>
      <div class="subtitle">Barcelona Traffic Accident Severity &amp; Urban Risk Predictor (Open Data BCN 2022–2025)</div>
    </div>
    <div class="pill-tag">La Salle URL — ML Final Project</div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Incident Scenario Input</h2>

      <div class="presets-bar">
        <span class="preset-pill" onclick="applyPreset('critical', this)">🌙 Night Moto + Pedestrian</span>
        <span class="preset-pill" onclick="applyPreset('moderate', this)">🛴 Afternoon E-Scooter Fall</span>
        <span class="preset-pill" onclick="applyPreset('low', this)">🚗 Daytime Car Fender-Bender</span>
      </div>

      <div class="form-grid">
        <div>
          <label>District (Barcelona)</label>
          <select id="district"></select>
        </div>
        <div>
          <label>Primary Accident Type</label>
          <select id="accident_type"></select>
        </div>
        <div>
          <label>Hour of Day (0–23)</label>
          <input type="number" id="hour" min="0" max="23" value="22">
        </div>
        <div>
          <label>Day of Week</label>
          <select id="day_of_week">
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
          <label>Vehicles Involved</label>
          <input type="number" id="num_vehicles" min="1" max="10" value="1">
        </div>
        <div>
          <label>Driver License Years</label>
          <input type="number" id="license_years" min="0" max="70" value="8">
        </div>
      </div>

      <div class="checks">
        <label class="toggle-pill checked"><input type="checkbox" id="has_motorcycle" checked onchange="syncPill(this)"> 🏍️ Motorcycle / Moped</label>
        <label class="toggle-pill"><input type="checkbox" id="has_car" onchange="syncPill(this)"> 🚗 Car / Taxi</label>
        <label class="toggle-pill"><input type="checkbox" id="has_bicycle" onchange="syncPill(this)"> 🚲 Bicycle</label>
        <label class="toggle-pill"><input type="checkbox" id="has_vmp" onchange="syncPill(this)"> 🛴 E-Scooter (VMP)</label>
        <label class="toggle-pill"><input type="checkbox" id="has_heavy_vehicle" onchange="syncPill(this)"> 🚌 Bus / Truck / Van</label>
        <label class="toggle-pill"><input type="checkbox" id="is_pedestrian_cause" onchange="syncPill(this)"> 🚶 Pedestrian Cause</label>
      </div>

      <button class="predict-btn" onclick="runPredict()">Predict Severity Risk</button>
    </div>

    <div class="card">
      <h2>Prediction &amp; Dispatch Guidance</h2>
      <div class="gauge-box">
        <div class="gauge-wrap">
          <svg class="gauge-svg" viewBox="0 0 200 112">
            <path class="gauge-bg" d="M 20 100 A 80 80 0 0 1 180 100"></path>
            <path id="gauge_arc" class="gauge-fill" d="M 20 100 A 80 80 0 0 1 180 100" stroke="#10B981"></path>
          </svg>
          <div class="gauge-center">
            <div id="prob" class="prob-big">—%</div>
          </div>
        </div>
        <div id="tier" class="badge LOW">READY</div>
      </div>

      <p id="advice" style="margin-bottom:4px; font-size:0.9rem; font-weight:600; color:#6B1D3A; position:relative;">
        Configure an incident scenario and click "Predict Severity Risk".
      </p>

      <div class="stat-badges">
        <div class="stat-badge">
          <div class="stat-label">Spatial Cluster</div>
          <div class="stat-value" id="cluster">—</div>
        </div>
        <div class="stat-badge">
          <div class="stat-label">Cluster Rate</div>
          <div class="stat-value" id="cluster_rate">—</div>
        </div>
        <div class="stat-badge">
          <div class="stat-label">Active Model</div>
          <div class="stat-value" id="model_name">—</div>
        </div>
      </div>

      <div style="position:relative;">
        <div style="font-size:0.78rem; font-weight:800; color:#8E4A65; text-transform:uppercase; letter-spacing:0.04em;">
          Why This Score? (Local Feature Drivers)
        </div>
        <div id="drivers_list" class="drivers-wrap"></div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:22px;">
    <div class="map-header">
      <h2 style="margin-bottom:0;">Interactive Barcelona Risk Map (Click Anywhere to Predict)</h2>
      <div class="coord-pill" id="coord_pill">Lat: 41.3888, Lon: 2.1619</div>
    </div>
    <div id="map"></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Model Benchmark (2025 Temporal Holdout, n=7,741)</h2>
      <table id="models_table">
        <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1</th><th>Recall</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h2>Top Drivers (Permutation Importance on PR-AUC)</h2>
      <table id="imp_table">
        <thead><tr><th>Feature</th><th>Importance</th><th style="width:40%">Relative Impact</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let map, userMarker, districtCoords = {};
let selectedLat = null, selectedLon = null;

function syncPill(cb) {
  cb.parentElement.classList.toggle('checked', cb.checked);
}

function setCheckbox(id, val) {
  const cb = document.getElementById(id);
  cb.checked = val;
  syncPill(cb);
}

function applyPreset(kind, el) {
  document.querySelectorAll('.preset-pill').forEach(p => p.classList.remove('active'));
  if (el) el.classList.add('active');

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

  const c = districtCoords[dSel.value];
  if (c) {
    selectedLat = c.Latitud_WGS84;
    selectedLon = c.Longitud_WGS84;
    if (userMarker) userMarker.setLatLng([selectedLat, selectedLon]);
    if (map) map.panTo([selectedLat, selectedLon]);
  }
  runPredict();
}

async function init() {
  const res = await fetch('/api/meta');
  const meta = await res.json();
  districtCoords = meta.district_coords || {};

  const dSel = document.getElementById('district');
  meta.districts.forEach(d => {
    const o = document.createElement('option');
    o.value = d; o.textContent = d;
    if (d === 'Eixample') o.selected = true;
    dSel.appendChild(o);
  });

  dSel.addEventListener('change', () => {
    const c = districtCoords[dSel.value];
    if (c) {
      selectedLat = c.Latitud_WGS84;
      selectedLon = c.Longitud_WGS84;
      if (userMarker) userMarker.setLatLng([selectedLat, selectedLon]);
      if (map) map.panTo([selectedLat, selectedLon]);
    }
    runPredict();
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
    tr.innerHTML = `<td><strong>${name}</strong></td><td>${m.roc_auc}</td><td>${m.pr_auc}</td><td>${m.f1}</td><td>${m.recall}</td>`;
    mBody.appendChild(tr);
  });

  const iBody = document.querySelector('#imp_table tbody');
  const top = meta.results.top_features.slice(0, 8);
  const maxImp = Math.max(...top.map(x => x.importance));
  top.forEach(f => {
    const pct = Math.max(2, (f.importance / maxImp) * 100);
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${f.feature}</td><td>${f.importance.toFixed(4)}</td><td><div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div></td>`;
    iBody.appendChild(tr);
  });

  if (typeof L !== 'undefined') {
    const startC = districtCoords['Eixample'] || {Latitud_WGS84: 41.3888, Longitud_WGS84: 2.1619};
    selectedLat = startC.Latitud_WGS84;
    selectedLon = startC.Longitud_WGS84;
    map = L.map('map').setView([selectedLat, selectedLon], 13);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19
    }).addTo(map);

    (meta.results.clusters || []).forEach(c => {
      const rate = c.smoothed_severe_rate_pct;
      const color = rate >= 3.6 ? '#E11D48' : (rate >= 2.9 ? '#FF758F' : '#FB923C');
      L.circle([c.center_lat, c.center_lon], {
        radius: 650,
        color: color,
        fillColor: color,
        fillOpacity: 0.24,
        weight: 1.5
      }).bindPopup(`<strong>Cluster ${c.cluster_id}</strong><br>Train Accidents: ${c.train_count}<br>Severe Rate: <b>${rate}%</b>`).addTo(map);
    });

    userMarker = L.marker([selectedLat, selectedLon]).addTo(map);
    map.on('click', (e) => {
      selectedLat = e.latlng.lat;
      selectedLon = e.latlng.lng;
      userMarker.setLatLng([selectedLat, selectedLon]);
      runPredict();
    });
  }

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

  // Animate semicircular SVG gauge (arc length = pi * 80 = 251.33)
  const pct = Math.max(0, Math.min(100, out.probability_pct));
  const arc = document.getElementById('gauge_arc');
  const maxLen = 251.33;
  arc.style.strokeDashoffset = maxLen * (1 - pct / 100);
  arc.classList.remove('pulsing');
  if (pct >= 75) {
    arc.setAttribute('stroke', '#E11D48');
    arc.classList.add('pulsing');
  } else if (pct >= 35) {
    arc.setAttribute('stroke', '#FB923C');
  } else {
    arc.setAttribute('stroke', '#10B981');
  }

  document.getElementById('prob').textContent = out.probability_pct + '%';
  const tierEl = document.getElementById('tier');
  tierEl.textContent = out.risk_tier;
  tierEl.className = 'badge ' + out.risk_tier;
  document.getElementById('advice').textContent = out.advice;
  document.getElementById('cluster').textContent = 'Cluster ' + out.spatial_cluster;
  document.getElementById('cluster_rate').textContent = out.cluster_hist_rate_pct + '%';
  document.getElementById('model_name').textContent = out.model_name;
  document.getElementById('coord_pill').textContent = `Lat: ${out.lat}, Lon: ${out.lon} (Cluster ${out.spatial_cluster})`;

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
      <div class="driver-bar-bg"><div class="${isPos ? 'driver-pos' : 'driver-neg'}" style="width:${barPct}%"></div></div>
      <span class="driver-val" style="color:${isPos ? '#E11D48' : '#059669'}">${sign}${d.impact.toFixed(2)}</span>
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
