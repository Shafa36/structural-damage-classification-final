"""Training, validasi, kalibrasi kelas, dan penyimpanan model final."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from scripts.feature_engineering import add_engineered_features
from scripts.preprocess import build_preprocessor, select_features
from scripts.evaluate import evaluate_model

# Offset log-probability hasil eksperimen kalibrasi terdahulu.
# Urutan harus sama dengan LABEL_ORDER.
LABEL_ORDER = [f"Grade {i}" for i in range(1, 6)]
CLASS_LOGIT_OFFSETS = [-0.7, -0.2, 0.0, 0.0, 0.0]


def build_model(random_state=42):
    """Membangun pipeline preprocessing dan LightGBM multiclass classifier."""
    classifier = LGBMClassifier(
        objective="multiclass", n_estimators=350, learning_rate=0.035,
        num_leaves=63, max_depth=-1, min_child_samples=40,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_lambda=2.0, class_weight="balanced", random_state=random_state,
        n_jobs=-1, verbosity=-1,
    )
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def calibrated_predictions(model, features):
    """Menerapkan offset log-probability tetap dan mengembalikan label prediksi."""
    probabilities = model.predict_proba(features)
    classes = list(model.named_steps["classifier"].classes_)
    offsets = np.array([CLASS_LOGIT_OFFSETS[LABEL_ORDER.index(label)] for label in classes])
    adjusted = np.log(np.clip(probabilities, 1e-12, 1.0)) + offsets
    return np.asarray(classes)[np.argmax(adjusted, axis=1)]


def train_model(train_path, model_path, report_dir, random_state=42, valid_size=0.20):
    """Melakukan stratified validation, evaluasi, lalu fit ulang pada seluruh data."""
    data = pd.read_csv(train_path)
    target = data["damage_grade"].astype(str)
    raw_features = data.drop(columns=["building_id", "damage_grade"])
    features = select_features(add_engineered_features(raw_features))
    x_train, x_valid, y_train, y_valid = train_test_split(
        features, target, test_size=valid_size, random_state=random_state, stratify=target
    )
    validation_model = build_model(random_state)
    print("\nTraining validation model (LightGBM, 350 estimators)...", flush=True)
    validation_model.fit(x_train, y_train)
    predictions = calibrated_predictions(validation_model, x_valid)
    score = evaluate_model(y_valid, predictions, report_dir)

    Path(report_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(report_dir) / "calibration.json", "w", encoding="utf-8") as file:
        json.dump({"label_order": LABEL_ORDER, "class_logit_offsets": CLASS_LOGIT_OFFSETS,
                   "note": "Fixed offsets from prior calibration experiment; validate on the competition split."}, file, indent=2)

    print("\nTraining final model using 100% training data...", flush=True)
    final_model = build_model(random_state)
    final_model.fit(features, target)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path, compress=3)
    print(f"Model tersimpan: {model_path}")
    return final_model, score
