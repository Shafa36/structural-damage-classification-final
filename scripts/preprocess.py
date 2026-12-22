"""Preprocessing data menggunakan Pipeline dan ColumnTransformer."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "count_floors_pre_eq", "age_building", "plinth_area_sq_ft",
    "height_ft_pre_eq", "height_per_floor", "area_per_floor",
    "building_volume_proxy",
]
CATEGORICAL_FEATURES = [
    "district_id", "vdcmun_id", "ward_id", "land_surface_condition",
    "foundation_type", "roof_type", "ground_floor_type", "other_floor_type",
    "position", "plan_configuration", "superstructure",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor():
    """Membangun ColumnTransformer untuk fitur numerik dan kategorikal."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ], remainder="drop")


def select_features(dataframe):
    """Memilih fitur model dan memastikan fitur kategorikal konsisten."""
    missing = sorted(set(FEATURE_COLUMNS) - set(dataframe.columns))
    if missing:
        raise ValueError(f"Fitur berikut tidak ditemukan: {missing}")
    result = dataframe[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype("string").fillna("__MISSING__").astype(str)
    for column in NUMERIC_FEATURES:
        result[column] = result[column].replace([float("inf"), float("-inf")], float("nan"))
    return result
