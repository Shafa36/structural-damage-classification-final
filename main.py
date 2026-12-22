"""Entry point: jalankan EDA, training, evaluasi, dan pembuatan submission."""
import argparse
from config import (TRAIN_PATH, TEST_PATH, SAMPLE_SUBMISSION_PATH, MODEL_PATH,
                    SUBMISSION_PATH, FIGURE_DIR, RANDOM_STATE, VALID_SIZE)
from scripts.eda import run_eda
from scripts.train import train_model
from scripts.predict import create_submission


def main():
    """Menjalankan seluruh workflow proyek dalam satu perintah."""
    parser = argparse.ArgumentParser(description="Structural Damage Classification workflow")
    parser.add_argument("--skip-eda", action="store_true", help="Lewati EDA jika sudah pernah dijalankan")
    parser.add_argument("--estimators-note", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    for path in [TRAIN_PATH, TEST_PATH, SAMPLE_SUBMISSION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"File dataset tidak ditemukan: {path}")

    print("=" * 72)
    print("STRUCTURAL DAMAGE CLASSIFICATION - FULL WORKFLOW")
    print("=" * 72)
    if not args.skip_eda:
        run_eda(TRAIN_PATH, TEST_PATH, FIGURE_DIR)
    train_model(TRAIN_PATH, MODEL_PATH, FIGURE_DIR.parent / "validation",
                random_state=RANDOM_STATE, valid_size=VALID_SIZE)
    create_submission(TEST_PATH, SAMPLE_SUBMISSION_PATH, MODEL_PATH, SUBMISSION_PATH)
    print("\nWorkflow selesai. Periksa folder reports/ dan submissions/.")


if __name__ == "__main__":
    main()
