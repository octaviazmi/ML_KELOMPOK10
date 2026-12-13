"""
07 - Skenario 6 (PCA + Imbalanced 2: RUS)
Alur: Cek Missing Value -> MinMaxScaler -> PCA -> Random Under-Sampling -> 1D-CNN -> Evaluasi
Dikerjakan oleh: Anggota 3
Jalankan dengan: python 07_skenario6_pca_rus.py

Yang perlu diisi di file ini:
- Salin pola dari 02_skenario1_baseline.py (import, load_data(), cek missing value,
  MinMaxScaler, build_cnn, train_and_evaluate, plot, simpan).
- PCA di-fit pada data training yang sudah di-scale, lalu transform ke data test (contoh: 03_skenario2_pca.py).
- Urutan proses: scaler -> PCA -> resampling. Resampling (imblearn.under_sampling.RandomUnderSampler(random_state=SEED)) hanya pada data training,
  jangan pada data test.
- Cetak distribusi kelas sebelum dan sesudah resampling (untuk laporan).
- Pakai build_cnn dengan arsitektur default yang sama dengan skenario lain. Kalau
  hyperparameter diubah, kabari tim dan catat untuk laporan.
- input_dim untuk build_cnn mengikuti jumlah kolom data training setelah semua proses.
- Set NAMA = "skenario6", lalu simpan dengan save_results(NAMA, metrics) dan
  save_artifacts(NAMA, model, scaler=scaler, pca=pca).
"""
