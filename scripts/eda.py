"""Exploratory Data Analysis dan penyimpanan visualisasi."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def run_eda(train_path, test_path, figure_dir):
    """Membuat ringkasan dataset dan plot distribusi target/fitur utama."""
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print("\n=== DATA OVERVIEW ===")
    print(f"Train shape: {train.shape}; Test shape: {test.shape}")
    print("\nMissing values (train):")
    print(train.isna().sum().sort_values(ascending=False).head(20))
    print("\nTarget distribution:")
    print(train["damage_grade"].value_counts().sort_index())

    counts = train["damage_grade"].value_counts().sort_index()
    ax = counts.plot(kind="bar", figsize=(8, 5), rot=0)
    ax.set(title="Distribusi Damage Grade", xlabel="Damage grade", ylabel="Jumlah bangunan")
    plt.tight_layout()
    plt.savefig(figure_dir / "damage_grade_distribution.png", dpi=180)
    plt.close()

    numeric = ["count_floors_pre_eq", "age_building", "plinth_area_sq_ft", "height_ft_pre_eq"]
    train[numeric].hist(figsize=(10, 7), bins=30)
    plt.tight_layout()
    plt.savefig(figure_dir / "numeric_feature_distributions.png", dpi=180)
    plt.close()

    summary = pd.DataFrame({
        "dataset": ["train", "test"],
        "rows": [len(train), len(test)],
        "columns": [train.shape[1], test.shape[1]],
        "missing_values": [int(train.isna().sum().sum()), int(test.isna().sum().sum())],
    })
    summary.to_csv(figure_dir.parent / "dataset_summary.csv", index=False)
    return train, test
