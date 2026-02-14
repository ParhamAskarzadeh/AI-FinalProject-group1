import sys
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.preprocessing.prepare import add_features
from src.utils.config import MODELS_DIR


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_best_model():
    metadata_files = list(MODELS_DIR.glob("*.metadata.json"))
    if not metadata_files:
        return None, None

    best_meta = None
    best_f1 = -1.0
    for meta_path in metadata_files:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            f1 = meta.get("metrics_val", {}).get("f1", -1.0)
            if f1 > best_f1:
                best_f1 = f1
                best_meta = meta
        except Exception:
            continue

    if not best_meta:
        return None, None

    model_path = MODELS_DIR / f"{best_meta['tag']}.joblib"
    if not model_path.exists():
        return None, None

    return joblib.load(model_path), best_meta.get("model", "Best Model")


model, model_name = load_best_model()

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival probability.")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.number_input("Age", min_value=0.1, max_value=90.0, value=30.0)
    sibsp = st.number_input("Siblings/Spouses (SibSp)", min_value=0, max_value=8, value=0)

with col2:
    parch = st.number_input("Parents/Children (Parch)", min_value=0, max_value=6, value=0)
    fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.0)
    embarked = st.selectbox("Embarked", ["S", "C", "Q"])
    title = st.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"])

has_cabin = st.checkbox("Has Cabin")


if st.button("Predict"):
    if model is None:
        st.error("No trained model found. Please run: python scripts/train_models.py")
        st.stop()
    name = f"User, {title}."
    cabin = "C123" if has_cabin else None

    raw_df = pd.DataFrame(
        [{
            "Name": name,
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked,
            "Cabin": cabin,
        }]
    )

    X = add_features(raw_df)
    X = X.drop(columns=["Name", "Cabin"], errors="ignore")

    prediction = model.predict(X)[0]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0][1]
        st.write(f"**Model:** {model_name}")
        st.write(f"**Survival Probability:** {proba:.2%}")
    st.success("Survived" if prediction == 1 else "Did not survive")
