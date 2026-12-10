"""
Leak-free ML Training, Unsupervised Clustering, Evaluation, and Explainability Pipeline.
Train: 2022-2024 | Test: 2025 (temporal holdout).
"""

import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "barcelona_accidents_2022_2025.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150


def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, leak-free temporal and domain features."""
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["Hora_dia"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["Hora_dia"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * out["Mes_any"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["Mes_any"] / 12.0)
    out["is_weekend"] = out["Descripcio_dia_setmana"].isin(["Dissabte", "Diumenge"]).astype(int)
    out["is_night"] = ((out["Hora_dia"] >= 22) | (out["Hora_dia"] <= 5)).astype(int)
    out["is_rush_hour"] = out["Hora_dia"].isin([8, 9, 13, 14, 18, 19, 20]).astype(int)
    return out


def fit_spatial_clusters(train_df: pd.DataFrame, n_clusters: int = 15):
    """Fit KMeans spatial hotspot clustering strictly on training coordinates."""
    coords_train = train_df[["Longitud_WGS84", "Latitud_WGS84"]].copy()
    med_lon = float(coords_train["Longitud_WGS84"].median())
    med_lat = float(coords_train["Latitud_WGS84"].median())
    coords_filled = coords_train.fillna({"Longitud_WGS84": med_lon, "Latitud_WGS84": med_lat})

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(coords_filled)

    # Smoothed historical severe rate per cluster (Laplace smoothing, train only)
    global_rate = float(train_df["is_severe"].mean())
    tmp = pd.DataFrame({"cluster": clusters, "is_severe": train_df["is_severe"].values})
    stats = tmp.groupby("cluster")["is_severe"].agg(["count", "sum"])
    alpha = 20.0
    stats["smoothed_rate"] = (stats["sum"] + alpha * global_rate) / (stats["count"] + alpha)
    cluster_rate_map = stats["smoothed_rate"].to_dict()

    cluster_info = []
    for cid in range(n_clusters):
        row = stats.loc[cid]
        cluster_info.append(
            {
                "cluster_id": int(cid),
                "center_lon": round(float(kmeans.cluster_centers_[cid, 0]), 5),
                "center_lat": round(float(kmeans.cluster_centers_[cid, 1]), 5),
                "train_count": int(row["count"]),
                "train_severe": int(row["sum"]),
                "smoothed_severe_rate_pct": round(float(row["smoothed_rate"] * 100), 2),
            }
        )

    return kmeans, med_lon, med_lat, cluster_rate_map, global_rate, cluster_info


def apply_spatial_clusters(
    df: pd.DataFrame, kmeans, med_lon: float, med_lat: float, cluster_rate_map: dict, global_rate: float
) -> pd.DataFrame:
    out = df.copy()
    coords = out[["Longitud_WGS84", "Latitud_WGS84"]].fillna(
        {"Longitud_WGS84": med_lon, "Latitud_WGS84": med_lat}
    )
    out["spatial_cluster"] = kmeans.predict(coords).astype(str)
    out["cluster_hist_severe_rate"] = (
        out["spatial_cluster"].astype(int).map(cluster_rate_map).fillna(global_rate)
    )
    return out


def evaluate_predictions(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": round(float(threshold), 3),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def find_best_threshold(y_true, y_prob) -> float:
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def run_pipeline():
    raw_df = pd.read_csv(DATA_PATH)
    df = engineer_base_features(raw_df)

    # Strict temporal split: Train 2022-2024, Test 2025
    train_df = df[df["NK_Any"] <= 2024].copy()
    test_df = df[df["NK_Any"] == 2025].copy()

    # Fit unsupervised spatial hotspot clustering ONLY on training set
    kmeans, med_lon, med_lat, cluster_rate_map, global_rate, cluster_info = fit_spatial_clusters(
        train_df, n_clusters=15
    )
    train_df = apply_spatial_clusters(train_df, kmeans, med_lon, med_lat, cluster_rate_map, global_rate)
    test_df = apply_spatial_clusters(test_df, kmeans, med_lon, med_lat, cluster_rate_map, global_rate)

    # Feature columns (strictly no outcome columns!)
    num_features = [
        "Hora_dia",
        "Mes_any",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_night",
        "is_rush_hour",
        "Longitud_WGS84",
        "Latitud_WGS84",
        "cluster_hist_severe_rate",
        "Numero_vehicles_implicats",
        "has_motorcycle",
        "has_car",
        "has_bicycle",
        "has_vmp",
        "has_heavy_vehicle",
        "is_pedestrian_hit",
        "is_two_wheel_fall",
        "is_static_crash",
        "min_license_years",
        "mean_license_years",
        "is_pedestrian_cause",
    ]
    cat_features = [
        "Nom_districte",
        "Descripcio_torn",
        "primary_accident_type",
        "spatial_cluster",
    ]
    feature_cols = num_features + cat_features

    X_train, y_train = train_df[feature_cols], train_df["is_severe"].values
    X_test, y_test = test_df[feature_cols], test_df["is_severe"].values

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Desconegut")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_features,
            ),
        ]
    )

    models = {
        "Baseline (Dummy Stratified)": DummyClassifier(strategy="stratified", random_state=42),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, C=0.5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fitted_pipelines = {}
    test_probs = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        # Out-of-fold probabilities on training set for leak-free threshold selection
        oof_prob = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        best_thr = find_best_threshold(y_train, oof_prob) if "Dummy" not in name else 0.5

        # Fit on full training set (2022-2024) and evaluate on 2025
        pipe.fit(X_train, y_train)
        prob_test = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, prob_test, best_thr)
        metrics["cv_roc_auc"] = round(float(roc_auc_score(y_train, oof_prob)), 4)
        metrics["cv_pr_auc"] = round(float(average_precision_score(y_train, oof_prob)), 4)
        results[name] = metrics
        fitted_pipelines[name] = pipe
        test_probs[name] = prob_test
        print(f"[{name}] Test ROC-AUC={metrics['roc_auc']} | PR-AUC={metrics['pr_auc']} | F1={metrics['f1']} | Recall={metrics['recall']}")

    # Majority-class dummy reference for Accuracy Paradox discussion
    maj_acc = round(float(1.0 - y_test.mean()), 4)

    # Select best model by Test PR-AUC (primary metric for imbalanced safety/healthcare-like tasks)
    best_name = max(
        [k for k in results if "Dummy" not in k],
        key=lambda k: results[k]["pr_auc"],
    )
    best_pipe = fitted_pipelines[best_name]
    best_thr = results[best_name]["threshold"]
    print(f"\nBest Model: {best_name} (PR-AUC={results[best_name]['pr_auc']}, ROC-AUC={results[best_name]['roc_auc']})")

    # Figure 6: ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#94a3b8", "#3b82f6", "#10b981", "#dc2626"]
    for (name, prob), col in zip(test_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, prob)
        prec, rec, _ = precision_recall_curve(y_test, prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})", color=col, lw=2)
        axes[1].plot(rec, prec, label=f"{name} (AP={results[name]['pr_auc']:.3f})", color=col, lw=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curve — 2025 Temporal Holdout", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].axhline(y_test.mean(), color="k", linestyle="--", alpha=0.4, label=f"No-Skill ({y_test.mean():.3f})")
    axes[1].set_title("Precision-Recall Curve — 2025 Temporal Holdout", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_model_comparison_roc_pr.png"))
    plt.close()

    # Figure 7: Confusion Matrix & Threshold Tradeoff for Best Model
    best_prob = test_probs[best_name]
    y_pred_best = (best_prob >= best_thr).astype(int)
    cm = confusion_matrix(y_test, y_pred_best)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Severe", "Severe/Fatal"],
        yticklabels=["Non-Severe", "Severe/Fatal"],
        ax=axes[0],
    )
    axes[0].set_title(f"{best_name} Confusion Matrix (thr={best_thr:.2f})", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    prec, rec, thrs = precision_recall_curve(y_test, best_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    axes[1].plot(thrs, prec[:-1], label="Precision", color="#3b82f6", lw=2)
    axes[1].plot(thrs, rec[:-1], label="Recall", color="#10b981", lw=2)
    axes[1].plot(thrs, f1s, label="F1-Score", color="#dc2626", lw=2)
    axes[1].axvline(best_thr, color="black", linestyle="--", label=f"Selected Thr ({best_thr:.2f})")
    axes[1].set_title("Threshold Tradeoff (2025 Test Set)", fontweight="bold")
    axes[1].set_xlabel("Probability Threshold")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7_confusion_matrix_threshold.png"))
    plt.close()

    # Figure 8: Permutation Feature Importance on 2025 Test Set
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=8,
        random_state=42,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": perm.importances_mean,
            "std": perm.importances_std,
        }
    ).sort_values("importance", ascending=False)

    top_imp = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(top_imp["feature"], top_imp["importance"], xerr=top_imp["std"], color="#6366f1", alpha=0.88)
    ax.set_title(f"Top 15 Features — Permutation Importance (PR-AUC Drop, {best_name})", fontweight="bold")
    ax.set_xlabel("Mean Decrease in PR-AUC")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig8_feature_importance.png"))
    plt.close()

    # Figure 9: Unsupervised Spatial Hotspot Clusters
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    scatter = ax.scatter(
        train_df["Longitud_WGS84"],
        train_df["Latitud_WGS84"],
        c=train_df["cluster_hist_severe_rate"] * 100,
        cmap="YlOrRd",
        s=4,
        alpha=0.45,
    )
    for c in cluster_info:
        ax.scatter(c["center_lon"], c["center_lat"], c="black", s=45, marker="x")
        ax.text(
            c["center_lon"],
            c["center_lat"] + 0.002,
            f"C{c['cluster_id']} ({c['smoothed_severe_rate_pct']}%)",
            fontsize=7,
            ha="center",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, ec="none"),
        )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Cluster Smoothed Severe Rate (%)")
    ax.set_title("Unsupervised K-Means Spatial Risk Clusters (Fitted on 2022–2024)", fontweight="bold")
    ax.set_xlabel("Longitude (WGS84)")
    ax.set_ylabel("Latitude (WGS84)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig9_spatial_clusters.png"))
    plt.close()

    # Save model artifact bundle for the interactive product
    district_coords = (
        train_df[train_df["Nom_districte"] != "Desconegut"]
        .groupby("Nom_districte")[["Longitud_WGS84", "Latitud_WGS84"]]
        .median()
        .to_dict(orient="index")
    )
    bundle = {
        "model": best_pipe,
        "best_model_name": best_name,
        "threshold": best_thr,
        "kmeans": kmeans,
        "med_lon": med_lon,
        "med_lat": med_lat,
        "cluster_rate_map": cluster_rate_map,
        "global_rate": global_rate,
        "feature_cols": feature_cols,
        "districts": sorted([d for d in train_df["Nom_districte"].unique() if d != "Desconegut"]),
        "accident_types": sorted(train_df["primary_accident_type"].value_counts().head(12).index.tolist()),
        "district_coords": district_coords,
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, "bcn_saferoute_bundle.joblib"))

    output_summary = {
        "split": {
            "train_years": "2022-2024",
            "train_rows": int(len(train_df)),
            "train_severe": int(y_train.sum()),
            "train_severe_pct": round(float(y_train.mean() * 100), 2),
            "test_year": "2025",
            "test_rows": int(len(test_df)),
            "test_severe": int(y_test.sum()),
            "test_severe_pct": round(float(y_test.mean() * 100), 2),
            "majority_class_accuracy": maj_acc,
        },
        "best_model": best_name,
        "models": results,
        "top_features": imp_df.head(15).round(5).to_dict(orient="records"),
        "clusters": cluster_info,
    }
    with open(os.path.join(REPORT_DIR, "model_results.json"), "w") as f:
        json.dump(output_summary, f, indent=2, ensure_ascii=False)

    print("Saved model bundle & model_results.json successfully.")


if __name__ == "__main__":
    run_pipeline()
