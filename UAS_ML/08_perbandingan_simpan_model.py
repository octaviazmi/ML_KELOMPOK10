import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

SKENARIO_LIST = [
    ("skenario1", "Baseline", False),
    ("skenario2", "PCA", True),
    ("skenario3", "SMOTE-ENN", False),
    ("skenario4", "RUS", False),
    ("skenario5", "PCA + SMOTE-ENN", True),
    ("skenario6", "PCA + RUS", True),
]
METRIK_KOLOM = ["akurasi", "presisi", "recall", "auc", "waktu_training", "waktu_testing"]

# 1. gabungkan hasil evaluasi skenario 1-6
rows = []
pca_map = {}
for nama, metode, pakai_pca in SKENARIO_LIST:
    path = os.path.join("results", f"{nama}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File hasil belum ada: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    row = {"skenario": nama, "metode": metode}
    for k in METRIK_KOLOM:
        row[k] = float(data[k])
    rows.append(row)
    pca_map[nama] = pakai_pca

df = pd.DataFrame(rows)
df.to_csv("results/perbandingan.csv", index=False)

print("=== PERBANDINGAN HASIL SKENARIO 1-6 ===")
print(df.to_string(index=False))
print("\nTabel perbandingan disimpan ke results/perbandingan.csv")

# 2. buat grafik perbandingan metrik dan waktu komputasi
os.makedirs("results/figures", exist_ok=True)
labels = [f"{r.skenario}\n({r.metode})" for r in df.itertuples()]
x = np.arange(len(df))

# grafik metrik klasifikasi
fig, ax = plt.subplots(figsize=(12, 5.5))
metrik_plot = ["akurasi", "presisi", "recall", "auc"]
lebar = 0.2
for i, m in enumerate(metrik_plot):
    posisi = x + (i - 1.5) * lebar
    bars = ax.bar(posisi, df[m], width=lebar, label=m.upper())
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )

ax.axhline(0.85, color="red", linestyle="--", linewidth=1, label="Target Akurasi 85%")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Skor")
ax.set_title("Perbandingan Metrik Evaluasi Skenario 1-6 (1D-CNN)")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
plt.tight_layout()
plt.savefig("results/figures/perbandingan_metrik.png", dpi=150, bbox_inches="tight")
plt.close()

# grafik waktu komputasi
labels_waktu = [f"{r.skenario}\n({r.metode.replace(' + ', ' +\n')})" for r in df.itertuples()]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for idx, (kolom, judul, warna) in enumerate([
    ("waktu_training", "Waktu Training (detik)", "#4C72B0"),
    ("waktu_testing", "Waktu Testing (detik)", "#DD8452"),
]):
    bars = ax[idx].bar(x, df[kolom], color=warna, width=0.6)
    for bar in bars:
        h = bar.get_height()
        ax[idx].text(
            bar.get_x() + bar.get_width() / 2,
            h,
            f"{h:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax[idx].set_xticks(x)
    ax[idx].set_xticklabels(labels_waktu, fontsize=8)
    ax[idx].set_ylabel("Detik")
    ax[idx].set_title(judul)
    ax[idx].set_ylim(0, df[kolom].max() * 1.18 if df[kolom].max() > 0 else 1)

plt.tight_layout()
plt.savefig("results/figures/perbandingan_waktu.png", dpi=150, bbox_inches="tight")
plt.close()

print("Grafik disimpan ke results/figures/perbandingan_metrik.png dan perbandingan_waktu.png")

# 3. pilih skenario terbaik berdasarkan metrik untuk data imbalanced
# data test sangat timpang sehingga akurasi saja bisa menyesatkan
kandidat = df[(df["recall"] > 0) & (df["presisi"] > 0) & (df["akurasi"] > 0.5)]
if kandidat.empty:
    kandidat = df
kandidat = kandidat.sort_values(
    by=["auc", "recall", "presisi", "akurasi"], ascending=False
)
terbaik = kandidat.iloc[0]
nama_terbaik = terbaik["skenario"]
pakai_pca = pca_map[nama_terbaik]

print(f"\n=== SKENARIO TERBAIK: {nama_terbaik} ({terbaik['metode']}) ===")
print(
    f"Akurasi={terbaik['akurasi']:.4f}, Presisi={terbaik['presisi']:.4f}, "
    f"Recall={terbaik['recall']:.4f}, AUC={terbaik['auc']:.4f}, "
    f"Training={terbaik['waktu_training']:.2f}s, Testing={terbaik['waktu_testing']:.2f}s"
)
print("Alasan pemilihan:")
print(
    "- Dataset Biopsy sangat tidak seimbang, sehingga akurasi tinggi saja tidak menjamin "
    "model mampu mendeteksi kelas positif."
)
print(
    f"- {nama_terbaik} dipilih karena memiliki AUC tertinggi ({terbaik['auc']:.4f}) di antara "
    "model yang mampu memprediksi kedua kelas (precision > 0, recall > 0, akurasi > 0.50)."
)
print(
    f"- Dibanding skenario dengan recall 0 (gagal mendeteksi kasus positif) atau recall 1 "
    "dengan akurasi sangat rendah (menebak hampir semua positif), skenario ini memberi "
    "keseimbangan deteksi kelas positif dan kemampuan pemisahan kelas terbaik."
)

# 4. salin artefak skenario terbaik ke nama tetap untuk app.py
src_model = os.path.join("models", f"{nama_terbaik}.keras")
src_scaler = os.path.join("models", f"scaler_{nama_terbaik}.pkl")
src_pca = os.path.join("models", f"pca_{nama_terbaik}.pkl")

for p in [src_model, src_scaler]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Artefak tidak ditemukan: {p}")

shutil.copy2(src_model, os.path.join("models", "model_terbaik.keras"))
shutil.copy2(src_scaler, os.path.join("models", "scaler.pkl"))
print(f"\nDisalin: {src_model} -> models/model_terbaik.keras")
print(f"Disalin: {src_scaler} -> models/scaler.pkl")

dst_pca = os.path.join("models", "pca.pkl")
if pakai_pca:
    if not os.path.exists(src_pca):
        raise FileNotFoundError(f"Artefak PCA tidak ditemukan: {src_pca}")
    shutil.copy2(src_pca, dst_pca)
    print(f"Disalin: {src_pca} -> models/pca.pkl")
else:
    if os.path.exists(dst_pca):
        os.remove(dst_pca)
        print("Dihapus: models/pca.pkl lama (skenario terbaik tidak memakai PCA)")
    else:
        print("Tidak memakai PCA (models/pca.pkl tidak dibuat)")
