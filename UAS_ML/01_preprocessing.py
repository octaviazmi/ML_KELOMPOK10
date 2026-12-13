import json

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from utils import SEED, TARGET

df = pd.read_csv("data/cervical_cancer.csv", na_values="?")
df.columns = df.columns.str.strip()
df = df.apply(pd.to_numeric, errors="coerce")
print("Ukuran data:", df.shape)

missing = df.isnull().sum()
tabel_missing = pd.DataFrame({"jumlah": missing, "persen": (missing / len(df) * 100).round(2)})
print(tabel_missing.query("jumlah > 0").sort_values("jumlah", ascending=False))

df = df.drop(columns=["Hinselmann", "Schiller", "Citology", "Cytology"], errors="ignore")
print("Duplikat:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
df[TARGET] = df[TARGET].astype(int)
print("Ukuran setelah hapus duplikat:", df.shape)
print(df[TARGET].value_counts())

sparse_cols = df.columns[df.isnull().mean() > 0.5].tolist()
print("Kolom dibuang (missing > 50%):", sparse_cols)
df = df.drop(columns=sparse_cols)

X = df.drop(columns=TARGET)
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Distribusi train:", y_train.value_counts().to_dict())
print("Distribusi test:", y_test.value_counts().to_dict())

bin_cols = [c for c in X_train.columns if X_train[c].dropna().nunique() <= 2]
num_cols = [c for c in X_train.columns if c not in bin_cols]
X_train, X_test = X_train.copy(), X_test.copy()

for cols, strategy in [(bin_cols, "most_frequent"), (num_cols, "median")]:
    if cols:
        imp = SimpleImputer(strategy=strategy).fit(X_train[cols])
        X_train[cols] = imp.transform(X_train[cols])
        X_test[cols] = imp.transform(X_test[cols])

print("Sisa missing (train, test):", X_train.isnull().sum().sum(), X_test.isnull().sum().sum())

const_cols = [c for c in X_train.columns if X_train[c].nunique() <= 1]
print("Kolom konstan dibuang:", const_cols)
X_train = X_train.drop(columns=const_cols)
X_test = X_test.drop(columns=const_cols)
print("Ukuran train, test:", X_train.shape, X_test.shape)

X_train.assign(**{TARGET: y_train.values}).to_csv("data/processed/train.csv", index=False)
X_test.assign(**{TARGET: y_test.values}).to_csv("data/processed/test.csv", index=False)

with open("data/processed/feature_columns.json", "w") as f:
    json.dump(X_train.columns.tolist(), f, indent=2)

print("Selesai. Data tersimpan di data/processed/")
