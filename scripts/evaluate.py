"""Evaluasi klasifikasi dengan Macro F1 sebagai metrik utama."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)


def evaluate_model(y_true, y_pred, output_dir):
    """Menghitung Macro F1 dan menyimpan laporan serta confusion matrix."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    score = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    print(f"\nValidation Macro F1-Score: {score:.6f}")
    print(classification_report(y_true, y_pred, zero_division=0))
    with open(output_dir / "classification_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    labels = sorted(set(y_true) | set(y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    display = ConfusionMatrixDisplay(matrix, display_labels=labels)
    display.plot(cmap="Blues", xticks_rotation=35, values_format="d")
    plt.title("Validation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close()
    return score
