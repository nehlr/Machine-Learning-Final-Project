"""
Exploratory Data Analysis (EDA) for Barcelona Traffic Accidents (2022-2025).
Generates summary statistics (JSON) and publication-ready figures.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "barcelona_accidents_2022_2025.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 150


def run_eda():
    df = pd.read_csv(DATA_PATH)
    summary = {}

    summary["total_rows"] = int(len(df))
    summary["total_cols"] = int(df.shape[1])
    summary["severe_count"] = int(df["is_severe"].sum())
    summary["severe_rate_pct"] = round(float(df["is_severe"].mean() * 100), 2)
    summary["deaths_total"] = int(df["Numero_morts"].sum())
    summary["serious_injuries_total"] = int(df["Numero_lesionats_greus"].sum())
    summary["minor_injuries_total"] = int(df["Numero_lesionats_lleus"].sum())

    # Missingness & 'Desconegut' audit
    missing_pct = (df.isna().mean() * 100).round(2).to_dict()
    unknown_district = int((df["Nom_districte"] == "Desconegut").sum())
    unknown_type = int((df["primary_accident_type"] == "Desconegut").sum())
    summary["missing_pct_nonzero"] = {k: v for k, v in missing_pct.items() if v > 0}
    summary["unknown_district_count"] = unknown_district
    summary["unknown_accident_type_count"] = unknown_type

    # Yearly breakdown
    yearly = df.groupby("NK_Any").agg(
        total=("is_severe", "count"),
        severe=("is_severe", "sum"),
        severe_rate=("is_severe", "mean"),
    )
    yearly["severe_rate_pct"] = (yearly["severe_rate"] * 100).round(2)
    summary["yearly"] = yearly.to_dict(orient="index")

    # 1. Figure 1: Class Imbalance & Yearly Trend
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    counts = df["is_severe"].value_counts().sort_index()
    bars = axes[0].bar(
        ["Non-Severe (0)", "Severe / Fatal (1)"],
        counts.values,
        color=["#3b82f6", "#ef4444"],
        width=0.55,
    )
    axes[0].set_title("Target Class Distribution (2022–2025)", fontweight="bold")
    axes[0].set_ylabel("Number of Accidents")
    for b, c in zip(bars, counts.values):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 400,
            f"{c:,}\n({c/len(df)*100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.18)

    yrs = yearly.index.astype(str)
    ax2 = axes[1]
    ax2.bar(yrs, yearly["total"], color="#93c5fd", label="Total Accidents")
    ax2.set_ylabel("Total Accidents", color="#1d4ed8")
    ax2.set_title("Yearly Volume vs. Severe Accident Rate", fontweight="bold")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(
        yrs,
        yearly["severe_rate_pct"],
        color="#dc2626",
        marker="o",
        linewidth=2.5,
        label="Severe Rate (%)",
    )
    ax2_twin.set_ylabel("Severe / Fatal Rate (%)", color="#dc2626")
    ax2_twin.set_ylim(0, 4.5)
    for x, y_val in zip(yrs, yearly["severe_rate_pct"]):
        ax2_twin.text(x, y_val + 0.15, f"{y_val:.2f}%", color="#dc2626", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_class_imbalance_yearly.png"))
    plt.close()

    # 2. Figure 2: Temporal Patterns (Hour & Day of Week)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    hourly = df.groupby("Hora_dia").agg(
        total=("is_severe", "count"),
        severe_rate=("is_severe", lambda s: s.mean() * 100),
    )
    axes[0].bar(hourly.index, hourly["total"], color="#60a5fa", alpha=0.75)
    axes[0].set_xlabel("Hour of Day (0–23)")
    axes[0].set_ylabel("Accident Count", color="#1d4ed8")
    axes[0].set_title("Hourly Volume vs. Severity Rate", fontweight="bold")
    ax_h = axes[0].twinx()
    ax_h.plot(hourly.index, hourly["severe_rate"], color="#dc2626", marker="o", linewidth=2)
    ax_h.set_ylabel("Severe Rate (%)", color="#dc2626")

    day_order = ["Dilluns", "Dimarts", "Dimecres", "Dijous", "Divendres", "Dissabte", "Diumenge"]
    day_en = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    daily = df.groupby("Descripcio_dia_setmana").agg(
        total=("is_severe", "count"),
        severe_rate=("is_severe", lambda s: s.mean() * 100),
    ).reindex(day_order)
    axes[1].bar(day_en, daily["total"], color="#34d399", alpha=0.8)
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Accident Count", color="#047857")
    axes[1].set_title("Day-of-Week Volume vs. Severity Rate", fontweight="bold")
    ax_d = axes[1].twinx()
    ax_d.plot(day_en, daily["severe_rate"], color="#dc2626", marker="s", linewidth=2)
    ax_d.set_ylabel("Severe Rate (%)", color="#dc2626")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_temporal_patterns.png"))
    plt.close()

    # 3. Figure 3: Severity Rate by Accident Type & Vehicle Involvement
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    top_types = df["primary_accident_type"].value_counts().head(8).index
    type_stats = (
        df[df["primary_accident_type"].isin(top_types)]
        .groupby("primary_accident_type")
        .agg(count=("is_severe", "count"), rate=("is_severe", lambda s: s.mean() * 100))
        .sort_values("rate", ascending=True)
    )
    axes[0].barh(type_stats.index, type_stats["rate"], color="#f97316")
    axes[0].set_xlabel("Severe / Fatal Rate (%)")
    axes[0].set_title("Severity Rate by Top Accident Types", fontweight="bold")
    for i, (idx, row) in enumerate(type_stats.iterrows()):
        axes[0].text(row["rate"] + 0.15, i, f"{row['rate']:.2f}% (n={int(row['count'])})", va="center", fontsize=8)
    axes[0].set_xlim(0, type_stats["rate"].max() * 1.35)

    veh_cols = {
        "has_motorcycle": "Motorcycle / Moped",
        "has_bicycle": "Bicycle",
        "has_vmp": "E-Scooter (VMP)",
        "has_heavy_vehicle": "Bus / Truck / Van",
        "has_car": "Car / Taxi",
        "is_pedestrian_hit": "Pedestrian Hit",
    }
    veh_rates = []
    for col, label in veh_cols.items():
        sub = df[df[col] == 1]
        veh_rates.append({"label": label, "rate": sub["is_severe"].mean() * 100, "n": len(sub)})
    veh_df = pd.DataFrame(veh_rates).sort_values("rate", ascending=True)
    axes[1].barh(veh_df["label"], veh_df["rate"], color="#8b5cf6")
    axes[1].set_xlabel("Severe / Fatal Rate (%)")
    axes[1].set_title("Severity Rate by Involved Road User / Vehicle", fontweight="bold")
    for i, row in veh_df.iterrows():
        pass
    for idx_i, (_, row) in enumerate(veh_df.iterrows()):
        axes[1].text(row["rate"] + 0.15, idx_i, f"{row['rate']:.2f}% (n={int(row['n'])})", va="center", fontsize=8)
    axes[1].set_xlim(0, veh_df["rate"].max() * 1.35)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_accident_type_vehicle_severity.png"))
    plt.close()

    # 4. Figure 4: District Volume & Severity Rate
    dist_df = (
        df[df["Nom_districte"] != "Desconegut"]
        .groupby("Nom_districte")
        .agg(count=("is_severe", "count"), severe=("is_severe", "sum"), rate=("is_severe", lambda s: s.mean() * 100))
        .sort_values("count", ascending=True)
    )
    summary["district_stats"] = dist_df.round(2).to_dict(orient="index")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(dist_df.index, dist_df["count"], color="#0ea5e9")
    axes[0].set_title("Total Accidents by District (2022–2025)", fontweight="bold")
    axes[0].set_xlabel("Accident Count")

    dist_rate = dist_df.sort_values("rate", ascending=True)
    axes[1].barh(dist_rate.index, dist_rate["rate"], color="#ef4444")
    axes[1].set_title("Severe / Fatal Rate (%) by District", fontweight="bold")
    axes[1].set_xlabel("Severe Rate (%)")
    for i, (_, row) in enumerate(dist_rate.iterrows()):
        axes[1].text(row["rate"] + 0.08, i, f"{row['rate']:.2f}%", va="center", fontsize=8)
    axes[1].set_xlim(0, dist_rate["rate"].max() * 1.2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_district_severity.png"))
    plt.close()

    # 5. Figure 5: Spatial Distribution in Barcelona
    geo = df.dropna(subset=["Longitud_WGS84", "Latitud_WGS84"])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    non_sev = geo[geo["is_severe"] == 0]
    sev = geo[geo["is_severe"] == 1]
    ax.scatter(
        non_sev["Longitud_WGS84"],
        non_sev["Latitud_WGS84"],
        s=3,
        alpha=0.18,
        color="#64748b",
        label=f"Non-Severe (n={len(non_sev):,})",
    )
    ax.scatter(
        sev["Longitud_WGS84"],
        sev["Latitud_WGS84"],
        s=16,
        alpha=0.75,
        color="#dc2626",
        label=f"Severe / Fatal (n={len(sev):,})",
    )
    ax.set_title("Geospatial Distribution of Accidents in Barcelona (2022–2025)", fontweight="bold")
    ax.set_xlabel("Longitude (WGS84)")
    ax.set_ylabel("Latitude (WGS84)")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_spatial_hotspots.png"))
    plt.close()

    with open(os.path.join(REPORT_DIR, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("EDA complete! Summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_eda()
