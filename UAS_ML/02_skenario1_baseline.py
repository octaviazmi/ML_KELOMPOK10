import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from utils import (build_cnn, load_data, plot_evaluation, plot_history,
                   save_artifacts, save_results, set_seed, train_and_evaluate)

set_seed()
NAMA = "skenario1"

X_train, X_test, y_train, y_test = load_data()
print("Missing value train:", X_train.isnull().sum().sum())
print("Missing value test:", X_test.isnull().sum().sum())
print("Ukuran train, test:", X_train.shape, X_test.shape)

scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = build_cnn(X_train_s.shape[1])
model.summary()

metrics, history, y_pred, y_prob = train_and_evaluate(model, X_train_s, y_train, X_test_s, y_test)
print(pd.Series(metrics))

plot_history(history, NAMA)
plot_evaluation(y_test, y_pred, y_prob, NAMA)
save_results(NAMA, metrics)
save_artifacts(NAMA, model, scaler=scaler)
