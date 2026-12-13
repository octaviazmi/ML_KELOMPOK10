"""
UI Streamlit (dikerjakan oleh: Anggota 3)

Yang perlu diisi:
- Muat model dan preprocessing hasil 08_perbandingan_simpan_model.ipynb:
  models/model_terbaik.keras, models/scaler.pkl, models/pca.pkl (opsional, hanya kalau ada),
  data/processed/feature_columns.json (urutan kolom fitur).
- Buat form input untuk setiap fitur di feature_columns.json. Pakai nama fitur sebagai label,
  number_input untuk angka dan selectbox/radio (0/1) untuk fitur biner.
- Alur prediksi, urutannya harus sama dengan saat training:
  input -> DataFrame (urutan kolom sesuai feature_columns) -> scaler.transform
  -> pca.transform (kalau ada) -> reshape (1, n_fitur, 1) -> model.predict
- Tampilkan probabilitas dan label hasil (threshold 0.5).
- Tampilkan juga tabel perbandingan 6 skenario dari results/perbandingan.csv dan info model terbaik.
- Jalankan dengan: streamlit run app.py (dari folder project, setelah 08_ selesai)
"""
