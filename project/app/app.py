import json
from pathlib import Path

import streamlit as st

from predict import predict

META_PATH = Path(__file__).resolve().parent / "model_meta.json"
MLFLOW_UI_URL = "http://localhost:5000"

st.title("Iris Species Predictor")
st.write("Enter the measurements of an iris flower (in cm) and click Predict "
         "to see which species it is: Setosa, Versicolor or Virginica.")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=0.2, step=0.1)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species.capitalize()}")

st.divider()
st.subheader("Model in use")

if META_PATH.exists():
    meta = json.loads(META_PATH.read_text())
    st.write(f"**Version:** {meta['version']}")
    st.write(f"**Best model:** {meta['best_model']}")
    st.write(f"**MLflow run:** `{meta['mlflow_run_id']}`")
    st.write(f"**Accuracy ({meta.get('metrics_split', 'validation')}):** {meta['metrics']['accuracy']:.3f}")
    st.write(f"**F1-macro:** {meta['metrics']['f1_macro']:.3f}")
    if "registry_version" in meta:
        st.write(f"**Registry:** {meta['registered_model']} version {meta['registry_version']}")
    st.markdown(f"[Open MLflow UI]({MLFLOW_UI_URL})")
else:
    st.info("model_meta.json not found. Run train_model.py to create it.")
