# Structural Damage Classification — Nepal Earthquake

Proyek Supervised Machine Learning untuk memprediksi `damage_grade` (Grade 1–5) pada data bangunan pascagempa Nepal. Metrik kompetisi: **Macro F1-Score**. Model yang digunakan adalah LightGBM (non-neural network).

## Isi repository

```text
structural-damage-classification/
├── README.md
├── main.py
├── config.py
├── requirements.txt
├── .gitignore
├── data/                 # CSV lokal, tidak di-push ke GitHub
├── notebooks/            # ruang notebook eksperimen tambahan
├── scripts/
│   ├── eda.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/               # model hasil training (lokal)
├── submissions/          # submission.csv (lokal)
└── reports/figures/      # grafik EDA dan evaluasi
│   ├── model_comparison.md # perbandingan model dan experiment log
```

## Persyaratan
- Python 3.10 atau lebih baru (disarankan Python 3.11)
- RAM disarankan minimal 8 GB; 16 GB lebih nyaman
- Dataset kompetisi: `train.csv`, `test.csv`, `sample_submission.csv`

## Menjalankan di VS Code

1. Extract ZIP dan buka folder proyek di VS Code.
2. Pastikan tiga file CSV tersedia di `data/`.
3. Buat virtual environment:

   **Windows:**
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   Jika PowerShell memblokir aktivasi, gunakan terminal Command Prompt:
   ```cmd
   .venv\Scripts\activate.bat
   ```
4. Install dependency:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Jalankan seluruh workflow:
   ```bash
   python main.py
   ```

Script akan menjalankan EDA, membuat stratified validation split, melatih LightGBM, menghitung Macro F1, menyimpan confusion matrix dan classification report, melatih ulang model pada seluruh data train, lalu membuat submission.

Jika hanya ingin mengulang training/prediksi tanpa membuat ulang grafik EDA:
```bash
python main.py --skip-eda
```

## Perbandingan model dan hasil eksperimen

Ringkasan hasil eksperimen terdahulu, konfigurasi, Macro F1, analisis per kelas, dan rencana benchmark lanjutan tersedia di [`reports/model_comparison.md`](reports/model_comparison.md). Hasil validasi lokal dibedakan dari skor Kaggle leaderboard. Eksperimen subset dan full-data tidak dibandingkan secara langsung.

Hasil terbaik yang tercatat pada holdout independen adalah LightGBM dengan probability calibration, Macro F1 **0,5368**. Angka ini merupakan validasi lokal, bukan skor Kaggle. Target eksperimen berikutnya adalah melampaui 0,55.

## Output
- `models/best_pipeline.joblib`: pipeline final hasil training.
- `reports/dataset_summary.csv`: ringkasan dataset.
- `reports/figures/damage_grade_distribution.png`: distribusi target.
- `reports/figures/numeric_feature_distributions.png`: distribusi fitur numerik.
- `reports/validation/confusion_matrix.png`: confusion matrix validasi.
- `reports/validation/classification_report.json`: precision, recall, dan F1 per kelas.
- `submissions/submission.csv`: file siap diunggah ke Kaggle.

## Metodologi
- `building_id` hanya digunakan sebagai identifier dan tidak menjadi fitur prediksi.
- `district_id`, `vdcmun_id`, dan `ward_id` diperlakukan sebagai fitur kategorikal.
- Fitur numerik dan kategorikal diproses menggunakan `ColumnTransformer` di dalam `Pipeline`.
- Fitur turunan: tinggi per lantai, luas per lantai, dan proksi volume bangunan.
- Validasi menggunakan `train_test_split` dengan `stratify=y`.
- Macro F1 menjadi metrik pemilihan/evaluasi utama.
- `class_weight="balanced"` digunakan sebagai penanganan awal ketidakseimbangan kelas; efektivitasnya perlu dibandingkan pada eksperimen lanjutan.

## Catatan interpretasi
Data train berisi 533.465 baris dan 16 kolom prediktor/target, sedangkan test berisi 228.629 baris dan 16 kolom prediktor. Target terdiri dari Grade 1–5 dengan distribusi tidak seimbang; Grade 5 merupakan kelas terbesar dan Grade 1 terkecil. Tidak ditemukan missing value pada pemeriksaan awal dataset. Hasil Macro F1 final harus diisi berdasarkan output eksperimen aktual, bukan diasumsikan sebelumnya.

## GitHub
Dataset CSV, model hasil training, dan file submission dikecualikan melalui `.gitignore`. Jangan menghapus aturan tersebut ketika melakukan push. Dokumentasikan sumber dan cara memperoleh dataset pada repository sesuai ketentuan kompetisi.

## Versi eksperimen terkalibrasi

Pipeline menggunakan LightGBM dengan 350 estimators dan penyesuaian log-probability per kelas (Grade 1: -0.7; Grade 2: -0.2; Grade 3–5: 0). Penyesuaian ini berasal dari eksperimen kalibrasi terdahulu dan diterapkan konsisten pada validasi serta prediksi test. Jangan menganggapnya sebagai jaminan skor Kaggle; nilai validasi dan public leaderboard tetap harus diperiksa setelah workflow selesai.

### Push ke GitHub

Setelah menjalankan workflow dan memeriksa laporan:

```bash
git init
git add .
git commit -m "Add structural damage classification pipeline"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

Ganti URL remote dengan repository milik kelompok. File CSV, model, dan submission tetap dikecualikan dari Git melalui `.gitignore`.
