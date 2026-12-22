# Model Comparison & Experiment Log

Dokumen ini merangkum eksperimen model yang sudah pernah dijalankan untuk klasifikasi `damage_grade` (Grade 1–5). Metrik utama adalah **Macro F1**, karena setiap kelas perlu dinilai secara seimbang.

> **Penting:** skor di bawah bukan skor Kaggle Public/Private Leaderboard. Skor merupakan hasil validasi lokal. Eksperimen yang menggunakan subset data atau skema split berbeda tidak boleh dibandingkan secara langsung.

## 1. Ringkasan hasil eksperimen

| Model / konfigurasi | Data & skema pengujian | Macro F1 | Status perbandingan |
|---|---|---:|---|
| LightGBM, 100 estimators, `learning_rate=0.06`, `num_leaves=63`, class weight balanced | Subset stratified 120.000 baris; validasi 20% | 0.5085 | Baseline subset |
| LightGBM, 300 estimators, `learning_rate=0.04`, `num_leaves=63`, class weight balanced | Subset stratified 120.000 baris; validasi 20% | 0.5177 | Varian subset |
| LightGBM, 300 estimators, tanpa class weight | Subset stratified 120.000 baris; validasi 20% | 0.5075 | Varian subset |
| LightGBM, 450 estimators, `num_leaves=31`, class weight balanced | Subset stratified 120.000 baris; validasi 20% | 0.5101 | Varian subset |
| LightGBM, 200 estimators, `learning_rate=0.05`, class weight balanced | Seluruh data train; stratified validation 80:20 | 0.5265 | Validasi penuh |
| LightGBM, 350 estimators, `learning_rate=0.035`, `num_leaves=63`, `min_child_samples=40`, `reg_lambda=2`, class weight balanced | Seluruh data train; stratified validation 80:20 | 0.5291 | Validasi penuh |
| CatBoost, 120 iterations, depth 7, `learning_rate=0.08`, auto class weights Balanced | Subset 100.000 baris; validasi 20% | 0.5043 | **Tidak apple-to-apple** dengan validasi penuh |
| LightGBM + class log-probability offsets `[-0.7, -0.2, 0, 0, 0]` | Fit 80% dari development split, kalibrasi pada 20%, evaluasi pada holdout terpisah | **0.5368** | Holdout independen untuk eksperimen kalibrasi |

## 2. Interpretasi

- Hasil terbaik yang tercatat pada holdout independen adalah **LightGBM + probability calibration: Macro F1 0.5368**.
- LightGBM dengan 350 estimators memperoleh **0.5291** pada validasi penuh 80:20.
- CatBoost memperoleh 0.5043, tetapi pengujian hanya menggunakan subset 100.000 baris sehingga belum menjadi perbandingan final yang adil.
- Eksperimen subset membantu menyaring konfigurasi, tetapi keputusan akhir sebaiknya didasarkan pada split dan preprocessing yang sama untuk semua kandidat.
- Belum ada bukti dari eksperimen ini bahwa target 0.55 atau 0.60 sudah tercapai. Skor 0.80 juga belum tercapai.

## 3. Analisis kelas pada eksperimen kalibrasi terbaik

| Kelas | F1-score |
|---|---:|
| Grade 1 | 0.65 |
| Grade 2 | 0.40 |
| Grade 3 | 0.42 |
| Grade 4 | 0.50 |
| Grade 5 | 0.71 |

Kelas Grade 2 dan Grade 3 merupakan area peningkatan utama. Karena Macro F1 menghitung rata-rata F1 antar-kelas, peningkatan pada kelas-kelas ini berpotensi lebih bermanfaat daripada hanya meningkatkan performa Grade 5.

## 4. Kandidat eksperimen lanjutan

Kandidat berikut **belum diklaim sudah memperoleh skor**. Semuanya perlu dijalankan menggunakan train/validation split, fitur, dan metrik yang sama:

1. LightGBM: tuning `num_leaves`, `min_child_samples`, `learning_rate`, `n_estimators`, regularisasi, dan class weighting.
2. CatBoost: native categorical features, depth, iterations, learning rate, dan class weights.
3. XGBoost: histogram tree method, tuning depth, estimators, learning rate, dan regularisasi.
4. ExtraTrees dan Random Forest: pembanding tree ensemble.
5. Ordinal classification: memanfaatkan urutan alami Grade 1–5.
6. Soft voting / stacking: hanya menggabungkan kandidat yang sudah tervalidasi dan memberi prediksi probabilitas.

## 5. Protokol perbandingan yang direkomendasikan

- Gunakan satu stratified holdout split yang sama untuk semua model.
- Pisahkan data kalibrasi dari data evaluasi akhir; jangan mengoptimalkan offset pada holdout.
- Laporkan Macro F1, weighted F1, accuracy, F1 per kelas, confusion matrix, dan waktu training.
- Gunakan random seed yang sama dan simpan parameter eksperimen.
- Jangan memilih model berdasarkan public leaderboard saja; periksa juga validasi lokal dan hindari tuning berulang terhadap public score.
- Catat skor Kaggle Public dan Private secara terpisah jika tersedia.

## 6. Reproduksibilitas

Angka pada bagian ringkasan adalah catatan hasil eksperimen terdahulu. Untuk replikasi penuh, jalankan workflow dari source code pada lingkungan lokal dan simpan output aktual ke `reports/validation/`. Jangan mengubah angka laporan ini menjadi klaim skor Kaggle.
