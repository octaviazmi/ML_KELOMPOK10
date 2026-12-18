
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "model_terbaik.keras"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
PCA_PATH = BASE_DIR / "models" / "pca.pkl"

FEATURE_PATH = BASE_DIR / "data" / "processed" / "feature_columns.json"
COMPARISON_PATH = BASE_DIR / "results" / "perbandingan.csv"

st.set_page_config(
    page_title="Prediksi Kanker Serviks",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Sistem Prediksi Kanker Serviks")
st.write(
    "Aplikasi klasifikasi kanker serviks menggunakan "
    "model Deep Learning 1D-CNN."
)

st.warning(
    "Aplikasi ini merupakan demonstrasi akademik Machine Learning "
    "dan bukan alat diagnosis medis."
)


# ============================================================
# 2. MEMBACA DAFTAR FITUR
# ============================================================

if not FEATURE_PATH.exists():
    st.error("File feature_columns.json tidak ditemukan.")
    st.stop()

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    feature_columns = json.load(file)

if not feature_columns:
    st.error("Daftar fitur kosong.")
    st.stop()


# ============================================================
# 3. MENGIDENTIFIKASI JENIS FITUR
# ============================================================

binary_features = [
    "Smokes",
    "Hormonal Contraceptives",
    "IUD",
    "STDs",
    "STDs:condylomatosis",
    "STDs:vaginal condylomatosis",
    "STDs:vulvo-perineal condylomatosis",
    "STDs:syphilis",
    "STDs:pelvic inflammatory disease",
    "STDs:genital herpes",
    "STDs:molluscum contagiosum",
    "STDs:HIV",
    "STDs:Hepatitis B",
    "STDs:HPV",
    "Dx:Cancer",
    "Dx:CIN",
    "Dx:HPV",
    "Dx",
]

numeric_defaults = {
    "Age": (13.0, 84.0, 1.0),
    "Number of sexual partners": (1.0, 28.0, 1.0),
    "First sexual intercourse": (10.0, 32.0, 1.0),
    "Num of pregnancies": (0.0, 11.0, 1.0),
    "Smokes (years)": (0.0, 37.0, 0.5),
    "Smokes (packs/year)": (0.0, 37.0, 0.5),
    "Hormonal Contraceptives (years)": (0.0, 30.0, 0.5),
    "IUD (years)": (0.0, 19.0, 0.5),
    "STDs (number)": (0.0, 4.0, 1.0),
    "STDs: Number of diagnosis": (0.0, 3.0, 1.0),
}


# ============================================================
# 4. MEMERIKSA MODEL DAN PREPROCESSING
# ============================================================

required_files = [
    MODEL_PATH,
    SCALER_PATH,
]

missing_files = [
    path.name for path in required_files if not path.exists()
]

if missing_files:
    st.info(
        "Model final belum tersedia. Aplikasi sudah disiapkan, "
        "tetapi prediksi baru dapat dilakukan setelah Anggota 2 "
        "menyimpan model terbaik dan scaler."
    )
    st.write("File yang masih ditunggu:")
    for filename in missing_files:
        st.write(f"- {filename}")

    if not PCA_PATH.exists():
        st.caption(
            "pca.pkl juga akan diperlukan apabila model terbaik "
            "menggunakan PCA."
        )

    st.stop()


# ============================================================
# 5. MEMUAT MODEL DAN PREPROCESSING
# ============================================================

@st.cache_resource
def load_model_and_preprocessing():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    pca = None
    if PCA_PATH.exists():
        pca = joblib.load(PCA_PATH)

    return model, scaler, pca


try:
    model, scaler, pca = load_model_and_preprocessing()
except Exception as error:
    st.error(f"Gagal memuat model atau preprocessing: {error}")
    st.stop()


# ============================================================
# 6. FORM INPUT PENGGUNA
# ============================================================

st.header("Formulir Data Pengguna")
st.write("Masukkan nilai fitur sesuai data yang akan diprediksi.")

input_values = {}

with st.form("prediction_form"):

    st.subheader("A. Data Demografi")

    cols = st.columns(2)

    demographic_features = [
        "Age",
        "Number of sexual partners",
        "First sexual intercourse",
        "Num of pregnancies",
    ]

    for index, feature in enumerate(demographic_features):
        if feature in feature_columns:
            minimum, maximum, step = numeric_defaults[feature]

            with cols[index % 2]:
                input_values[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=minimum,
                    step=step,
                )

    st.divider()
    st.subheader("B. Kebiasaan Merokok")

    cols = st.columns(2)

    smoking_features = [
        "Smokes",
        "Smokes (years)",
        "Smokes (packs/year)",
    ]

    for index, feature in enumerate(smoking_features):
        if feature in feature_columns:
            with cols[index % 2]:
                if feature in binary_features:
                    input_values[feature] = st.selectbox(
                        feature,
                        options=[0, 1],
                        format_func=lambda value: (
                            "Tidak (0)" if value == 0 else "Ya (1)"
                        ),
                    )
                else:
                    minimum, maximum, step = numeric_defaults[feature]
                    input_values[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=minimum,
                        step=step,
                    )

    st.divider()
    st.subheader("C. Penggunaan Kontrasepsi")

    contraception_features = [
        "Hormonal Contraceptives",
        "Hormonal Contraceptives (years)",
        "IUD",
        "IUD (years)",
    ]

    cols = st.columns(2)

    for index, feature in enumerate(contraception_features):
        if feature in feature_columns:
            with cols[index % 2]:
                if feature in binary_features:
                    input_values[feature] = st.selectbox(
                        feature,
                        options=[0, 1],
                        format_func=lambda value: (
                            "Tidak (0)" if value == 0 else "Ya (1)"
                        ),
                    )
                else:
                    minimum, maximum, step = numeric_defaults[feature]
                    input_values[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=minimum,
                        step=step,
                    )

    st.divider()
    st.subheader("D. Riwayat Penyakit Menular Seksual")

    std_features = [
        "STDs",
        "STDs (number)",
        "STDs:condylomatosis",
        "STDs:vaginal condylomatosis",
        "STDs:vulvo-perineal condylomatosis",
        "STDs:syphilis",
        "STDs:pelvic inflammatory disease",
        "STDs:genital herpes",
        "STDs:molluscum contagiosum",
        "STDs:HIV",
        "STDs:Hepatitis B",
        "STDs:HPV",
        "STDs: Number of diagnosis",
    ]

    cols = st.columns(2)

    for index, feature in enumerate(std_features):
        if feature in feature_columns:
            with cols[index % 2]:
                if feature in binary_features:
                    input_values[feature] = st.selectbox(
                        feature,
                        options=[0, 1],
                        format_func=lambda value: (
                            "Tidak (0)" if value == 0 else "Ya (1)"
                        ),
                    )
                else:
                    minimum, maximum, step = numeric_defaults[feature]
                    input_values[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=minimum,
                        step=step,
                    )

    st.divider()
    st.subheader("E. Riwayat Diagnosis")

    diagnosis_features = [
        "Dx:Cancer",
        "Dx:CIN",
        "Dx:HPV",
        "Dx",
    ]

    cols = st.columns(2)

    for index, feature in enumerate(diagnosis_features):
        if feature in feature_columns:
            with cols[index % 2]:
                input_values[feature] = st.selectbox(
                    feature,
                    options=[0, 1],
                    format_func=lambda value: (
                        "Tidak (0)" if value == 0 else "Ya (1)"
                    ),
                )

    submitted = st.form_submit_button(
        "Prediksi",
        use_container_width=True,
    )


# ============================================================
# 7. PROSES PREDIKSI
# ============================================================

if submitted:
    try:
        # Menjaga urutan fitur sama seperti saat training.
        input_df = pd.DataFrame(
            [[input_values[feature] for feature in feature_columns]],
            columns=feature_columns,
        )

        # Normalisasi.
        input_scaled = scaler.transform(input_df)

        # PCA jika digunakan oleh model terbaik.
        if pca is not None:
            input_processed = pca.transform(input_scaled)
        else:
            input_processed = input_scaled

        # Menambahkan dimensi channel untuk CNN.
        input_cnn = input_processed.reshape(
            1,
            input_processed.shape[1],
            1,
        )

        # Prediksi probabilitas.
        probability = float(
            model.predict(input_cnn, verbose=0)[0][0]
        )

        # Threshold 0.5.
        prediction = 1 if probability >= 0.5 else 0

        st.divider()
        st.header("Hasil Prediksi")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Probabilitas kelas positif",
                f"{probability * 100:.2f}%",
            )

        with col2:
            st.metric(
                "Probabilitas kelas negatif",
                f"{(1 - probability) * 100:.2f}%",
            )

        if prediction == 1:
            st.error(
                "Hasil klasifikasi model: Positif (Biopsy = 1)"
            )
        else:
            st.success(
                "Hasil klasifikasi model: Negatif (Biopsy = 0)"
            )

        st.caption(
            "Hasil ini merupakan prediksi model untuk keperluan "
            "pembelajaran, bukan diagnosis atau penilaian risiko klinis."
        )

    except Exception as error:
        st.error(f"Terjadi kesalahan saat prediksi: {error}")


# ============================================================
# 8. PERBANDINGAN ENAM SKENARIO
# ============================================================

st.divider()
st.header("Perbandingan Enam Skenario")

if COMPARISON_PATH.exists():
    try:
        comparison_df = pd.read_csv(COMPARISON_PATH)

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )

    except Exception as error:
        st.error(f"Gagal membaca tabel perbandingan: {error}")
else:
    st.info(
        "Tabel perbandingan belum tersedia. "
        "Tabel akan ditampilkan setelah Anggota 2 "
        "menjalankan proses perbandingan keenam skenario."
    )
