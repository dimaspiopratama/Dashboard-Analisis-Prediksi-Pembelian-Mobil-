from io import BytesIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

CSV_PATH = Path(__file__).with_name("car_purchasing.csv")
FEATURES = ["age", "annual Salary", "credit card debt", "net worth"]
TARGET = "car purchase amount"
RANDOM_STATE = 42

st.set_page_config(page_title="Analisis Pembelian Mobil", layout="wide")


def age_group(age):
    if age < 30:
        return "20-30"
    if age < 40:
        return "30-40"
    if age < 50:
        return "40-50"
    if age < 60:
        return "50-60"
    return "60+"


@st.cache_data
def load_data(path):
    return pd.read_csv(path, encoding="latin-1")


@st.cache_resource
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    linear = LinearRegression().fit(X_train_scaled, y_train)

    svr_grid = GridSearchCV(
        SVR(),
        {
            "C": [0.01, 0.1, 0.5],
            "kernel": ["linear", "rbf", "poly"],
            "degree": [2, 3, 4],
        },
        cv=5,
        n_jobs=-1,
    ).fit(X_train_scaled, y_train)

    rfr_grid = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE),
        {
            "n_estimators": [11, 12, 10, 13, 14, 15, 16, 17],
            "max_depth": [8, 9, 10, 11, 12],
        },
        cv=5,
        n_jobs=-1,
    ).fit(X_train_scaled, np.asarray(y_train).ravel())

    models = {
        "Linear Regression": linear,
        "SVR (GridSearchCV)": svr_grid,
        "Random Forest (GridSearchCV)": rfr_grid,
    }
    results = []
    for name, model in models.items():
        prediksi = model.predict(X_test_scaled)
        results.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, prediksi),
                "MSE": mean_squared_error(y_test, prediksi),
                "RMSE": np.sqrt(mean_squared_error(y_test, prediksi)),
                "R2": r2_score(y_test, prediksi),
            }
        )

    return {
        "scaler": scaler,
        "models": models,
        "results": pd.DataFrame(results),
        "best_svr": svr_grid.best_params_,
        "best_rfr": rfr_grid.best_params_,
        "coef": pd.DataFrame({"Fitur": FEATURES, "Koefisien": linear.coef_}),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def pickle_bytes(obj):
    buffer = BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getvalue()


st.sidebar.header("Pengaturan Data")
uploaded = st.sidebar.file_uploader("Unggah CSV (opsional)", type=["csv"])
if uploaded is not None:
    df_raw = pd.read_csv(uploaded, encoding="latin-1")
    source = "CSV unggahan"
else:
    df_raw = load_data(CSV_PATH)
    source = "car_purchasing.csv"

hapus_israel = st.sidebar.checkbox("Hapus country = Israel (sesuai latihan)", value=True)
st.sidebar.caption(f"Sumber data: {source}")

df = df_raw.copy()
df["country"] = df["country"].str.strip()
if hapus_israel:
    df = df[df["country"].str.lower() != "israel"]
df["Gender"] = df["gender"].apply(lambda x: "Female" if x == 1 else "Male")
df["age_range"] = df["age"].apply(age_group)
df = df.reset_index(drop=True)

st.title("Dashboard Analisis & Prediksi Pembelian Mobil")
st.caption("Reproduksi alur kerja latihan: eksplorasi data, pemodelan, dan prediksi.")

with st.spinner("Melatih model..."):
    trained = train_models(df[FEATURES], df[TARGET])

tab_eda, tab_model, tab_prediksi = st.tabs(
    ["Eksplorasi Data", "Pemodelan", "Prediksi"]
)

with tab_eda:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah baris", len(df))
    col2.metric("Jumlah kolom", df.shape[1])
    col3.metric("Missing value", int(df.isna().sum().sum()))
    col4.metric("Duplikat", int(df.duplicated().sum()))

    with st.expander("Data & statistik deskriptif"):
        st.dataframe(df, width="stretch")
        st.write("Informasi kolom")
        st.dataframe(
            pd.DataFrame(
                {
                    "Kolom": df.columns,
                    "Tipe": df.dtypes.astype(str),
                    "Missing": df.isna().sum().astype(int),
                }
            ),
            width="stretch",
        )
        st.write("Statistik numerik")
        st.dataframe(df.describe(), width="stretch")
        st.write("Statistik kategorikal")
        st.dataframe(df.describe(include=["object", "str"]).astype(str), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Korelasi antar variabel")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            df[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax
        )
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("Usia vs jumlah pembelian")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(df["age"], df[TARGET], alpha=0.5)
        ax.set_xlabel("Age")
        ax.set_ylabel("Car Purchase Amount")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Distribusi pelanggan")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Jumlah pelanggan per negara")
        st.bar_chart(df["country"].value_counts())
        st.write("Jumlah pelanggan per gender")
        st.bar_chart(df["Gender"].value_counts())
    with col2:
        st.write("Usia minimum per gender")
        min_age = df.groupby("Gender")["age"].min()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(min_age, labels=min_age.index, autopct="%1.1f%%")
        ax.set_title("Gender berdasarkan umur")
        st.pyplot(fig)
        plt.close(fig)
        st.write("Distribusi usia")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df["age"], edgecolor="black")
        ax.set_xlabel("Age")
        ax.set_ylabel("Frequency")
        ax.set_title("Histogram Age")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Agregasi data")
    gender_agg = pd.DataFrame(
        {
            "Rata-rata gaji": df.groupby("Gender")["annual Salary"].mean(),
            "Rata-rata net worth": df.groupby("Gender")["net worth"].mean(),
        }
    )
    st.bar_chart(gender_agg)
    st.dataframe(gender_agg.round(2), width="stretch")

    age_agg = pd.DataFrame(
        {
            "Rata-rata gaji": df.groupby("age_range")["annual Salary"].mean(),
            "Pembelian maksimum": df.groupby("age_range")[TARGET].max(),
        }
    ).sort_values("Rata-rata gaji", ascending=False)
    st.bar_chart(age_agg)
    st.dataframe(age_agg.round(2), width="stretch")

    st.write("Rata-rata gaji per gender dan kelompok usia")
    gender_age = (
        df.groupby(["Gender", "age_range"])["annual Salary"]
        .mean()
        .sort_values(ascending=False)
        .rename("Rata-rata gaji")
        .reset_index()
    )
    st.bar_chart(gender_age, x="age_range", y="Rata-rata gaji", color="Gender")
    st.dataframe(gender_age.round(2), width="stretch")

with tab_model:
    st.subheader("Train-test split & standardisasi")
    st.write(
        f"Fitur: {', '.join(FEATURES)} | Target: {TARGET} | "
        "test_size = 0.2 | random_state = 42"
    )
    col1, col2 = st.columns(2)
    col1.metric("Data latih", trained["n_train"])
    col2.metric("Data uji", trained["n_test"])

    st.subheader("Evaluasi model pada data uji")
    st.dataframe(trained["results"].round(2), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Parameter terbaik SVR")
        st.json(trained["best_svr"])
    with col2:
        st.write("Parameter terbaik Random Forest")
        st.json(trained["best_rfr"])

    st.write("Koefisien Linear Regression (data ter-scaling)")
    st.dataframe(trained["coef"].round(4), width="stretch")

    st.subheader("Simpan model (sesuai latihan)")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Unduh model_rfr.pkl",
            data=pickle_bytes(trained["models"]["Random Forest (GridSearchCV)"]),
            file_name="model_rfr.pkl",
        )
    with col2:
        st.download_button(
            "Unduh Scaler.pkl",
            data=pickle_bytes(trained["scaler"]),
            file_name="Scaler.pkl",
        )

with tab_prediksi:
    st.subheader("Prediksi jumlah pembelian mobil")
    model_name = st.selectbox("Model", list(trained["models"].keys()))

    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Usia", 20.0, 70.0, 46.0)
        salary = st.number_input(
            "Gaji tahunan", min_value=20000.0, max_value=100000.0, value=62092.72
        )
    with col2:
        debt = st.number_input(
            "Utang kartu kredit", min_value=100.0, max_value=20000.0, value=9606.14
        )
        net_worth = st.number_input(
            "Net worth", min_value=20000.0, max_value=1000000.0, value=430148.64
        )

    input_df = pd.DataFrame([[age, salary, debt, net_worth]], columns=FEATURES)
    st.write("Data input")
    st.dataframe(input_df, width="stretch")

    if st.button("Prediksi", type="primary"):
        input_scaled = trained["scaler"].transform(input_df)
        prediksi = trained["models"][model_name].predict(input_scaled)[0]
        st.success(f"Estimasi jumlah pembelian mobil: {prediksi:,.2f}")

        perbandingan = []
        for nama, model in trained["models"].items():
            hasil = model.predict(input_scaled)[0]
            perbandingan.append({"Model": nama, "Prediksi": hasil})
        st.write("Perbandingan semua model")
        st.dataframe(
            pd.DataFrame(perbandingan).round(2), width="stretch"
        )
