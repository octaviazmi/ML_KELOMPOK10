
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from imblearn.under_sampling import RandomUnderSampler

from utils import (
    SEED,
    build_cnn,
    load_data,
    plot_evaluation,
    plot_history,
    save_artifacts,
    save_results,
    set_seed,
    train_and_evaluate,
)

# 1. Inisialisasi
set_seed()
NAMA = "skenario6"

# 2. Memuat data hasil preprocessing
X_train, X_test, y_train, y_test = load_data()

print("Missing value train:", X_train.isnull().sum().sum())
print("Missing value test:", X_test.isnull().sum().sum())
print("Ukuran train dan test:", X_train.shape, X_test.shape)

# 3. Normalisasi menggunakan MinMaxScaler
scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 4. Feature extraction menggunakan PCA
pca = PCA(n_components=0.95, random_state=SEED)
X_train_p = pca.fit_transform(X_train_s)
X_test_p = pca.transform(X_test_s)

print("\nJumlah fitur awal:", X_train_s.shape[1])
print("Jumlah komponen PCA:", pca.n_components_)
print(
    "Total explained variance:",
    round(pca.explained_variance_ratio_.sum(), 4),
)

# 5. Menangani data tidak seimbang menggunakan Random Under-Sampling
print("\nDistribusi kelas sebelum RUS:")
print(y_train.value_counts().sort_index())

rus = RandomUnderSampler(random_state=SEED)
X_train_res, y_train_res = rus.fit_resample(
    X_train_p,
    y_train,
)

print("\nDistribusi kelas setelah RUS:")
print(pd.Series(y_train_res).value_counts().sort_index())

print("Ukuran train setelah RUS:", X_train_res.shape)

# 6. Membangun model 1D-CNN
model = build_cnn(X_train_res.shape[1])
model.summary()

# 7. Training dan evaluasi
metrics, history, y_pred, y_prob = train_and_evaluate(
    model,
    X_train_res,
    y_train_res,
    X_test_p,
    y_test,
)

print("\nHasil evaluasi skenario 6:")
print(pd.Series(metrics))

# 8. Menyimpan grafik hasil training dan evaluasi
plot_history(history, NAMA)
plot_evaluation(y_test, y_pred, y_prob, NAMA)

# 9. Menyimpan hasil evaluasi dan artifacts
save_results(NAMA, metrics)
save_artifacts(NAMA, model, scaler=scaler, pca=pca)

print("\nSkenario 6 selesai.")
print("Hasil evaluasi tersimpan di results/skenario6.json")
print("Model tersimpan di models/skenario6.keras")
