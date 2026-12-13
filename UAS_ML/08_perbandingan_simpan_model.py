"""
08 - Perbandingan 6 Skenario & Simpan Model Terbaik
Dikerjakan oleh: Anggota 2 (jalankan setelah skenario 1-6 selesai)
Jalankan dengan: python 08_perbandingan_simpan_model.py

Yang perlu diisi di file ini:
- Baca results/skenario1.json sampai results/skenario6.json, gabungkan jadi satu DataFrame
  (baris = skenario, kolom = akurasi, presisi, recall, auc, waktu_training, waktu_testing).
  Simpan juga ke results/perbandingan.csv.
- Buat grafik perbandingan antar skenario, simpan ke results/figures/ (untuk laporan).
- Tentukan skenario terbaik dan tulis alasannya. Data imbalanced, jadi jangan hanya
  melihat akurasi; pertimbangkan recall, presisi, dan AUC.
- Salin file skenario terbaik ke nama tetap yang dibaca app.py:
  models/{nama}.keras        -> models/model_terbaik.keras
  models/scaler_{nama}.pkl   -> models/scaler.pkl
  models/pca_{nama}.pkl      -> models/pca.pkl (hanya kalau skenario terbaik memakai PCA;
                                hapus pca.pkl lama kalau tidak)
"""
