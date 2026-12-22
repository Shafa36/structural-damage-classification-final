"""Membuat submission Kaggle sesuai urutan sample_submission."""
from pathlib import Path
import joblib
import pandas as pd
from scripts.feature_engineering import add_engineered_features
from scripts.preprocess import select_features
from scripts.train import calibrated_predictions


def create_submission(test_path, sample_path, model_path, output_path):
    """Memprediksi test.csv dan memvalidasi format submission."""
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)
    model = joblib.load(model_path)
    features = select_features(add_engineered_features(test.drop(columns=["building_id"], errors="ignore")))
    predictions = calibrated_predictions(model, features)
    predicted = pd.DataFrame({"building_id": test["building_id"], "damage_grade": predictions})
    submission = sample[["building_id"]].merge(predicted, on="building_id", how="left", validate="one_to_one")
    if submission["damage_grade"].isna().any():
        raise ValueError("Tidak semua building_id pada sample_submission mendapat prediksi.")
    submission["damage_grade"] = submission["damage_grade"].astype(str)
    if not submission["damage_grade"].isin([f"Grade {i}" for i in range(1, 6)]).all():
        raise ValueError("Prediksi target berada di luar kelas Grade 1 sampai Grade 5.")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(f"\nSubmission berhasil dibuat: {output_path}")
    print(submission.head())
    print("Shape:", submission.shape)
    print("Predicted class distribution:")
    print(submission["damage_grade"].value_counts().sort_index())
    return submission
