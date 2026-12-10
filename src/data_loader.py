"""
Data loading and schema harmonization for Barcelona Traffic Accidents (2022-2025).
Source: Open Data BCN (Guàrdia Urbana de Barcelona).
"""

import glob
import os
import numpy as np
import pandas as pd


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _clean_expedient(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def load_accidents_base(years=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    """Load and harmonize main accident CSVs across years."""
    dfs = []
    for y in years:
        path = os.path.join(DATA_DIR, f"{y}_accidents_gu_bcn.csv")
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        if "Longitud" in df.columns:
            df = df.rename(
                columns={"Longitud": "Longitud_WGS84", "Latitud": "Latitud_WGS84"}
            )
        if "Num_postal_caption" in df.columns:
            df = df.rename(columns={"Num_postal_caption": "Num_postal"})

        df["Numero_expedient"] = _clean_expedient(df["Numero_expedient"])
        for str_col in [
            "Nom_districte",
            "Nom_barri",
            "Nom_carrer",
            "Descripcio_dia_setmana",
            "Descripcio_torn",
            "Descripcio_causa_vianant",
        ]:
            if str_col in df.columns:
                df[str_col] = (
                    df[str_col]
                    .fillna("Desconegut")
                    .astype(str)
                    .str.strip()
                    .replace({"": "Desconegut", "nan": "Desconegut"})
                )

        # Normalize pedestrian cause wording
        df["Descripcio_causa_vianant"] = df["Descripcio_causa_vianant"].str.replace(
            r"\s+", " ", regex=True
        )

        # Outcome columns: 2024-2025 encode 0 as NaN
        for col in [
            "Numero_morts",
            "Numero_lesionats_lleus",
            "Numero_lesionats_greus",
            "Numero_victimes",
        ]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        df["Numero_vehicles_implicats"] = (
            pd.to_numeric(df["Numero_vehicles_implicats"], errors="coerce")
            .fillna(1)
            .astype(int)
        )
        df["Longitud_WGS84"] = pd.to_numeric(df["Longitud_WGS84"], errors="coerce")
        df["Latitud_WGS84"] = pd.to_numeric(df["Latitud_WGS84"], errors="coerce")

        # Filter invalid coordinates outside Barcelona bounding box (if any)
        valid_lon = df["Longitud_WGS84"].between(2.0, 2.3)
        valid_lat = df["Latitud_WGS84"].between(41.3, 41.5)
        df.loc[~valid_lon, "Longitud_WGS84"] = np.nan
        df.loc[~valid_lat, "Latitud_WGS84"] = np.nan

        dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    # Binary target: severe or fatal accident
    full["is_severe"] = (
        (full["Numero_morts"] > 0) | (full["Numero_lesionats_greus"] > 0)
    ).astype(int)
    return full


def load_tipus_aggregated(years=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    """Load and aggregate accident type per Numero_expedient."""
    dfs = []
    for y in years:
        path = os.path.join(DATA_DIR, f"{y}_tipus.csv")
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        df["Numero_expedient"] = _clean_expedient(df["Numero_expedient"])
        df["Descripcio_tipus_accident"] = (
            df["Descripcio_tipus_accident"].fillna("Desconegut").astype(str).str.strip()
        )
        dfs.append(df[["Numero_expedient", "Descripcio_tipus_accident"]])

    tipus = pd.concat(dfs, ignore_index=True)
    # Primary type (first recorded) + key binary indicators
    tipus["is_pedestrian_hit"] = (
        tipus["Descripcio_tipus_accident"].str.contains("Atropellament", case=False)
    ).astype(int)
    tipus["is_two_wheel_fall"] = (
        tipus["Descripcio_tipus_accident"].str.contains("Caiguda", case=False)
    ).astype(int)
    tipus["is_static_crash"] = (
        tipus["Descripcio_tipus_accident"].str.contains("Xoc contra", case=False)
    ).astype(int)

    agg = (
        tipus.groupby("Numero_expedient", as_index=False)
        .agg(
            primary_accident_type=("Descripcio_tipus_accident", "first"),
            is_pedestrian_hit=("is_pedestrian_hit", "max"),
            is_two_wheel_fall=("is_two_wheel_fall", "max"),
            is_static_crash=("is_static_crash", "max"),
        )
    )
    return agg


def load_vehicles_aggregated(years=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    """Load and aggregate involved vehicle characteristics per Numero_expedient."""
    dfs = []
    for y in years:
        path = os.path.join(DATA_DIR, f"{y}_vehicles.csv")
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        df["Numero_expedient"] = _clean_expedient(df["Numero_expedient"])
        df["Descripcio_tipus_vehicle"] = (
            df["Descripcio_tipus_vehicle"].fillna("Desconegut").astype(str).str.strip()
        )
        df["Antiguitat_carnet"] = pd.to_numeric(
            df.get("Antiguitat_carnet"), errors="coerce"
        )
        # Filter unrealistic negative or >80 license years
        df.loc[
            ~df["Antiguitat_carnet"].between(0, 80), "Antiguitat_carnet"
        ] = np.nan
        dfs.append(
            df[
                [
                    "Numero_expedient",
                    "Descripcio_tipus_vehicle",
                    "Antiguitat_carnet",
                ]
            ]
        )

    veh = pd.concat(dfs, ignore_index=True)
    vtype = veh["Descripcio_tipus_vehicle"]
    veh["has_motorcycle"] = vtype.str.contains(
        "Motocicleta|Ciclomotor", case=False
    ).astype(int)
    veh["has_car"] = vtype.str.contains("Turisme|Taxi", case=False).astype(int)
    veh["has_bicycle"] = vtype.str.contains("Bicicleta", case=False).astype(int)
    veh["has_vmp"] = vtype.str.contains(
        "mobilitat personal", case=False
    ).astype(int)
    veh["has_heavy_vehicle"] = vtype.str.contains(
        "Autobús|Camió|Furgoneta|Autocar", case=False
    ).astype(int)

    agg = (
        veh.groupby("Numero_expedient", as_index=False)
        .agg(
            has_motorcycle=("has_motorcycle", "max"),
            has_car=("has_car", "max"),
            has_bicycle=("has_bicycle", "max"),
            has_vmp=("has_vmp", "max"),
            has_heavy_vehicle=("has_heavy_vehicle", "max"),
            min_license_years=("Antiguitat_carnet", "min"),
            mean_license_years=("Antiguitat_carnet", "mean"),
            vehicle_records_count=("Descripcio_tipus_vehicle", "count"),
        )
    )
    return agg


def build_merged_dataset(save: bool = True) -> pd.DataFrame:
    """Build and optionally save the harmonized 2022-2025 dataset."""
    base = load_accidents_base()
    tipus = load_tipus_aggregated()
    vehicles = load_vehicles_aggregated()

    merged = base.merge(tipus, on="Numero_expedient", how="left")
    merged = merged.merge(vehicles, on="Numero_expedient", how="left")

    merged["primary_accident_type"] = merged["primary_accident_type"].fillna(
        "Desconegut"
    )
    for col in [
        "is_pedestrian_hit",
        "is_two_wheel_fall",
        "is_static_crash",
        "has_motorcycle",
        "has_car",
        "has_bicycle",
        "has_vmp",
        "has_heavy_vehicle",
    ]:
        merged[col] = merged[col].fillna(0).astype(int)

    # Pedestrian involvement flag
    merged["is_pedestrian_cause"] = (
        merged["Descripcio_causa_vianant"] != "No és causa del vianant"
    ).astype(int)

    if save:
        out_path = os.path.join(DATA_DIR, "barcelona_accidents_2022_2025.csv")
        merged.to_csv(out_path, index=False)
        print(f"Saved merged dataset: {out_path} ({merged.shape[0]} rows, {merged.shape[1]} cols)")

    return merged


if __name__ == "__main__":
    build_merged_dataset(save=True)
