import json
import os
import random
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, precision_score,
                             recall_score, roc_auc_score)
from tensorflow.keras import layers, models

os.chdir(os.path.dirname(os.path.abspath(__file__)))

SEED = 42
TARGET = "Biopsy"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_data():
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train, y_train = train.drop(columns=TARGET), train[TARGET]
    X_test, y_test = test.drop(columns=TARGET), test[TARGET]
    return X_train, X_test, y_train, y_test


def build_cnn(input_dim, filters=(64, 128), kernel_size=3,
              dense_units=64, dropout=0.3, lr=1e-3):
    model = models.Sequential([layers.Input(shape=(input_dim, 1))])
    for i, f in enumerate(filters):
        model.add(layers.Conv1D(f, kernel_size, activation="relu", padding="same"))
        model.add(layers.BatchNormalization())
        if i < len(filters) - 1:
            model.add(layers.MaxPooling1D(2))
    model.add(layers.GlobalAveragePooling1D())
    model.add(layers.Dense(dense_units, activation="relu"))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def train_and_evaluate(model, X_train, y_train, X_test, y_test,
                       epochs=50, batch_size=32):
    X_train = np.asarray(X_train, dtype="float32")[..., np.newaxis]
    X_test = np.asarray(X_test, dtype="float32")[..., np.newaxis]
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    start = time.time()
    history = model.fit(X_train, y_train, epochs=epochs,
                        batch_size=batch_size, verbose=0)
    train_time = time.time() - start

    start = time.time()
    y_prob = model.predict(X_test, verbose=0).ravel()
    test_time = time.time() - start
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "akurasi": float(accuracy_score(y_test, y_pred)),
        "presisi": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_test, y_prob)),
        "waktu_training": float(train_time),
        "waktu_testing": float(test_time),
    }
    return metrics, history, y_pred, y_prob


def plot_history(history, nama):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history.history["loss"])
    ax[0].set_title("Loss")
    ax[0].set_xlabel("Epoch")
    ax[1].plot(history.history["accuracy"])
    ax[1].set_title("Akurasi")
    ax[1].set_xlabel("Epoch")
    plt.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    plt.savefig(f"results/figures/{nama}_history.png", dpi=150)
    plt.close()


def plot_evaluation(y_test, y_pred, y_prob, nama):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax[0], colorbar=False)
    ax[0].set_title("Confusion Matrix")
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax[1])
    ax[1].set_title("ROC")
    plt.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    plt.savefig(f"results/figures/{nama}_evaluasi.png", dpi=150)
    plt.close()


def save_results(nama, metrics):
    with open(f"results/{nama}.json", "w") as f:
        json.dump(metrics, f, indent=2)


def save_artifacts(nama, model, scaler=None, pca=None):
    model.save(f"models/{nama}.keras")
    if scaler is not None:
        joblib.dump(scaler, f"models/scaler_{nama}.pkl")
    if pca is not None:
        joblib.dump(pca, f"models/pca_{nama}.pkl")
