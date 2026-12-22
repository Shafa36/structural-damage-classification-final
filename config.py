"""Konfigurasi utama proyek Structural Damage Classification."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
SUBMISSION_DIR = ROOT_DIR / "submissions"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"
MODEL_PATH = MODEL_DIR / "best_pipeline.joblib"
SUBMISSION_PATH = SUBMISSION_DIR / "submission.csv"

RANDOM_STATE = 42
VALID_SIZE = 0.20
