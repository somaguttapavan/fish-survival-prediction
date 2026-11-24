from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------- Configuration ----------------
ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
DATA_PATH = ROOT / "data" / "fish_survival_data.csv"
FEATURES = ["pH", "Temperature", "Turbidity", "Dissolved_Oxygen"]
TARGET = "Survival_Probability"
LOOKBACK = 10

st.set_page_config(page_title="Fish Survival Prediction", page_icon="🐟", layout="wide")

@st.cache_resource
def load_artifacts():
    model_files = list(ARTIFACT_DIR.glob("*_model.keras"))
    if not model_files:
        raise FileNotFoundError(
            "No trained model found in artifacts/. Run the notebook's save-artifacts cell "
            "and copy the resulting files into this project's artifacts/ folder."
        )
    model_path = model_files[0]
    model = tf.keras.models.load_model(model_path)
    feature_scaler = joblib.load(ARTIFACT_DIR / "feature_scaler.joblib")
    target_scaler = joblib.load(ARTIFACT_DIR / "target_scaler.joblib")
    return model, feature_scaler, target_scaler, model_path.stem.replace("_model", "").upper()

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df[required].replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()

st.title("🐟 Fish Survival Prediction")
st.caption("Deep-learning estimates from water-quality sensor readings")

st.info(
    "This is an experimental prediction tool. The model uses the previous 10 rows as a sequence, "
    "and the notebook assumes CSV row order represents time. Predictions are not a guarantee of fish survival."
)

with st.sidebar:
    st.header("Project information")
    st.write("**Model family:** LSTM / GRU")
    st.write("**Input window:** 10 sequential readings")
    st.write("**Features:** pH, temperature, turbidity, dissolved oxygen")
    st.divider()
    st.write("Place `fish_survival_data.csv` inside the `data/` folder.")
    st.write("Place the trained model and both scaler files inside `artifacts/`.")

tab_predict, tab_data, tab_about = st.tabs(["Prediction", "Dataset Explorer", "About"])

try:
    model, feature_scaler, target_scaler, model_name = load_artifacts()
except Exception as exc:
    model = feature_scaler = target_scaler = None
    model_name = None
    with st.container(border=True):
        st.error("Model artifacts are not ready.")
        st.write(str(exc))
        st.markdown(
            "1. Open your notebook and run all training cells.  \n"
            "2. Run its final save-artifacts cell.  \n"
            "3. Copy the saved files into this app's `artifacts/` folder."
        )

try:
    df = load_data()
except Exception as exc:
    df = None
    st.error(f"Could not load dataset: {exc}")

with tab_predict:
    st.subheader("Predict from the latest 10 sensor readings")
    if df is None:
        st.warning("Dataset not found or invalid. Add `data/fish_survival_data.csv`.")
    else:
        st.write(f"Dataset loaded: **{len(df):,} cleaned rows**")
        if len(df) < LOOKBACK:
            st.error(f"At least {LOOKBACK} valid rows are required.")
        else:
            recent = df[FEATURES].tail(LOOKBACK).to_numpy(dtype=float)
            st.write("Sensor values used for the prediction:")
            st.dataframe(
                pd.DataFrame(recent, columns=FEATURES, index=range(1, LOOKBACK + 1)),
                use_container_width=True
            )
            if st.button("Predict survival probability", type="primary", disabled=(model is None)):
                scaled = feature_scaler.transform(recent).reshape(1, LOOKBACK, len(FEATURES))
                scaled_prediction = model.predict(scaled, verbose=0).reshape(-1, 1)
                prediction = float(np.clip(target_scaler.inverse_transform(scaled_prediction)[0, 0], 0, 1))
                c1, c2 = st.columns(2)
                c1.metric("Predicted survival probability", f"{prediction:.3f}")
                c2.metric("Predicted survival estimate", f"{prediction * 100:.1f}%")
                st.progress(prediction)
                st.caption(f"Loaded model: {model_name}. This estimate is only as reliable as the training data and evaluation.")
            st.divider()
            st.subheader("Manual input")
            st.write("Enter 10 sequential rows in the required feature order. Values should be realistic for your data.")
            manual_df = pd.DataFrame(recent, columns=FEATURES)
            edited = st.data_editor(manual_df, num_rows="fixed", use_container_width=True, key="manual_inputs")
            if st.button("Predict from edited readings", disabled=(model is None), key="manual_predict"):
                try:
                    vals = edited[FEATURES].to_numpy(dtype=float)
                    if vals.shape != (LOOKBACK, len(FEATURES)) or not np.isfinite(vals).all():
                        st.error("Provide exactly 10 rows with four finite numeric values per row.")
                    else:
                        scaled = feature_scaler.transform(vals).reshape(1, LOOKBACK, len(FEATURES))
                        raw = model.predict(scaled, verbose=0).reshape(-1, 1)
                        pred = float(np.clip(target_scaler.inverse_transform(raw)[0, 0], 0, 1))
                        st.success(f"Predicted survival probability: {pred:.3f} ({pred*100:.1f}%)")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

with tab_data:
    st.subheader("Dataset overview")
    if df is None:
        st.warning("Add the CSV file to the data/ folder to enable this section.")
    else:
        a, b, c = st.columns(3)
        a.metric("Cleaned rows", f"{len(df):,}")
        b.metric("Input features", len(FEATURES))
        c.metric("Missing values after cleaning", int(df.isna().sum().sum()))
        st.dataframe(df.head(20), use_container_width=True)
        st.subheader("Sensor and target distributions")
        selected = st.selectbox("Choose a column", FEATURES + [TARGET])
        st.bar_chart(df[selected].value_counts(bins=25).sort_index() if selected == TARGET else df[selected])
        st.subheader("Correlation matrix")
        st.dataframe(df.corr(numeric_only=True).round(3), use_container_width=True)
        st.subheader("Target summary")
        st.dataframe(df[TARGET].describe().to_frame().T, use_container_width=True)

with tab_about:
    st.subheader("How the app works")
    st.markdown(
        """
        1. Reads the cleaned fish water-quality dataset.
        2. Loads the trained neural network and the exact scalers saved during training.
        3. Scales 10 sequential sensor rows using the saved feature scaler.
        4. Predicts the next survival probability and converts it back to the target scale.
        5. Clips the displayed estimate to the interval 0–1.

        **Important:** Do not fit new scalers in this app. Prediction-time preprocessing must match training-time preprocessing.
        """
    )
    st.warning(
        "Your current notebook's model scores were weak (the best reported R² was about 0.027). "
        "A polished UI does not improve model accuracy. Treat this as a prototype until the dataset, "
        "time ordering, target definition, and validation strategy are improved."
    )
