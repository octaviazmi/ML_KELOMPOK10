"""
04 - Skenario 3 (Imbalanced 1: SMOTE-ENN)
Alur: Cek Missing Value -> MinMaxScaler -> SMOTE-ENN -> 1D-CNN -> Evaluasi
Dikerjakan oleh: Anggota 2
Jalankan dengan: python 04_skenario3_smoteenn.py

Yang perlu diisi di file ini:
- Salin pola dari 02_skenario1_baseline.py (import, load_data(), cek missing value,
  MinMaxScaler, build_cnn, train_and_evaluate, plot, simpan).
- Urutan proses: scaler -> resampling. Resampling (imblearn.combine.SMOTEENN(random_state=SEED)) hanya pada data training,
  jangan pada data test.
- Cetak distribusi kelas sebelum dan sesudah resampling (untuk laporan).
- Pakai build_cnn dengan arsitektur default yang sama dengan skenario lain. Kalau
  hyperparameter diubah, kabari tim dan catat untuk laporan.
- input_dim untuk build_cnn mengikuti jumlah kolom data training setelah semua proses.
- Set NAMA = "skenario3", lalu simpan dengan save_results(NAMA, metrics) dan
  save_artifacts(NAMA, model, scaler=scaler).
"""
