import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.preprocessing import MinMaxScaler

from utils import (SEED, build_cnn, load_data, plot_evaluation, plot_history,
                   save_artifacts, save_results, set_seed, train_and_evaluate)

set_seed()
NAMA = "skenario3"

# muat data hasil preprocessing
X_train, X_test, y_train, y_test = load_data()
print("Missing value train:", X_train.isnull().sum().sum())
print("Missing value test:", X_test.isnull().sum().sum())
print("Ukuran train, test:", X_train.shape, X_test.shape)

# normalisasi dengan minmaxscaler
scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# resampling smote-enn hanya pada data training
print("\nDistribusi kelas sebelum SMOTE-ENN:")
print(y_train.value_counts().sort_index())

smote_enn = SMOTEENN(random_state=SEED)
X_train_res, y_train_res = smote_enn.fit_resample(X_train_s, y_train)

print("\nDistribusi kelas setelah SMOTE-ENN:")
print(pd.Series(y_train_res).value_counts().sort_index())
print("Ukuran train setelah SMOTE-ENN:", X_train_res.shape)

# bangun dan latih model 1d-cnn
model = build_cnn(X_train_res.shape[1])
model.summary()

metrics, history, y_pred, y_prob = train_and_evaluate(
    model, X_train_res, y_train_res, X_test_s, y_test
)
print("\nHasil evaluasi skenario 3:")
print(pd.Series(metrics))

# simpan grafik, hasil evaluasi, dan model
plot_history(history, NAMA)
plot_evaluation(y_test, y_pred, y_prob, NAMA)
save_results(NAMA, metrics)
save_artifacts(NAMA, model, scaler=scaler)
