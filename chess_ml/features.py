from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_LABELS = ["white", "black", "draw"]

NUMERIC_FEATURES = [
    "rated",
    "white_rating",
    "black_rating",
    "rating_diff",
    "opening_ply",
    "time_base",
    "time_increment",
]

CATEGORICAL_FEATURES = ["opening_eco", "opening_name"]


def load_games_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    dataframe = pd.read_csv(csv_path)
    dataframe.columns = [column.strip().lower() for column in dataframe.columns]
    return dataframe


def _safe_column(df: pd.DataFrame, column: str, default_value: object) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default_value] * len(df), index=df.index)


def _coerce_rated(series: pd.Series) -> pd.Series:
    mapping = {
        "true": 1,
        "false": 0,
        "t": 1,
        "f": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    }
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    mapped = normalized.map(mapping)
    numeric = pd.to_numeric(series, errors="coerce")
    return mapped.fillna(numeric).fillna(0).astype(int)


def _parse_increment_code(value: object) -> tuple[Optional[float], Optional[float]]:
    if pd.isna(value):
        return None, None

    text_value = str(value).strip()
    if not text_value or "+" not in text_value:
        return None, None

    base_text, increment_text = text_value.split("+", 1)
    try:
        base_value = float(base_text)
    except ValueError:
        base_value = None

    try:
        increment_value = float(increment_text)
    except ValueError:
        increment_value = None

    return base_value, increment_value


def _build_target(df: pd.DataFrame) -> pd.Series:
    winner = _safe_column(df, "winner", "").fillna("").astype(str).str.strip().str.lower()
    victory_status = (
        _safe_column(df, "victory_status", "").fillna("").astype(str).str.strip().str.lower()
    )

    winner = winner.replace({"none": "", "nan": "", "null": ""})
    draw_mask = (winner == "draw") | (victory_status == "draw")
    winner = winner.where(winner.isin({"white", "black"}), "")
    winner = winner.mask(draw_mask, "draw")
    winner = winner.replace("", "draw")
    return winner


def prepare_features(
    df: pd.DataFrame, require_target: bool = True
) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    dataset = df.copy()
    dataset.columns = [column.strip().lower() for column in dataset.columns]

    increments = _safe_column(dataset, "increment_code", "")
    parsed_time_control = increments.apply(_parse_increment_code)

    features = pd.DataFrame(index=dataset.index)
    features["rated"] = _coerce_rated(_safe_column(dataset, "rated", 0))
    features["white_rating"] = pd.to_numeric(
        _safe_column(dataset, "white_rating", None), errors="coerce"
    )
    features["black_rating"] = pd.to_numeric(
        _safe_column(dataset, "black_rating", None), errors="coerce"
    )
    features["rating_diff"] = features["white_rating"] - features["black_rating"]
    features["opening_ply"] = pd.to_numeric(
        _safe_column(dataset, "opening_ply", None), errors="coerce"
    )
    features["time_base"] = parsed_time_control.map(lambda value: value[0])
    features["time_increment"] = parsed_time_control.map(lambda value: value[1])
    features["opening_eco"] = (
        _safe_column(dataset, "opening_eco", "Unknown").fillna("Unknown").astype(str)
    )
    features["opening_name"] = (
        _safe_column(dataset, "opening_name", "Unknown").fillna("Unknown").astype(str)
    )

    if not require_target:
        return features, None

    target = _build_target(dataset)
    return features, target


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

