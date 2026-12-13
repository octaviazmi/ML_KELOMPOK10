import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

from utils import (SEED, build_cnn, load_data, plot_evaluation, plot_history,
                   save_artifacts, save_results, set_seed, train_and_evaluate)

set_seed()
NAMA = "skenario2"

X_train, X_test, y_train, y_test = load_data()
print("Missing value train:", X_train.isnull().sum().sum())
print("Missing value test:", X_test.isnull().sum().sum())
print("Ukuran train, test:", X_train.shape, X_test.shape)

scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

pca = PCA(n_components=0.95, random_state=SEED)
X_train_p = pca.fit_transform(X_train_s)
X_test_p = pca.transform(X_test_s)
print("Fitur awal:", X_train_s.shape[1], "-> komponen:", pca.n_components_)
print("Total variance:", pca.explained_variance_ratio_.sum().round(4))

model = build_cnn(X_train_p.shape[1])
model.summary()

metrics, history, y_pred, y_prob = train_and_evaluate(model, X_train_p, y_train, X_test_p, y_test)
print(pd.Series(metrics))

plot_history(history, NAMA)
plot_evaluation(y_test, y_pred, y_prob, NAMA)
save_results(NAMA, metrics)
save_artifacts(NAMA, model, scaler=scaler, pca=pca)
