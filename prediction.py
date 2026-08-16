import os
import streamlit as st
import numpy as np
import pandas as pd
import cv2

from core.trainer import Trainer
from core.model_builder import build_model
from core.utils import list_saved_models, load_model_bundle
from config import DEVICE, MODELS_DIR

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")
st.title("🔮 Prediction")

source = st.radio("Use model from", ["Current session", "Load a saved model"], horizontal=True)

model, model_config, preprocessing = None, None, None

if source == "Current session":
    if st.session_state.get("model") is None:
        st.warning("No model in the current session. Train one, or load a saved model below.")
    else:
        model = st.session_state.model
        model_config = st.session_state.model_config
        ds = st.session_state.dataset
        if st.session_state.dataset_kind == "tabular":
            preprocessing = {"scaler": ds.scaler, "label_encoder": ds.label_encoder,
                              "feature_columns": ds.feature_columns, "class_names": ds.class_names}
        else:
            preprocessing = {"class_names": ds.class_names, "image_size": ds.image_size, "grayscale": ds.grayscale}
else:
    saved = list_saved_models()
    if not saved:
        st.info("No saved models found yet. Train and save one from the Live Training page.")
    else:
        choice = st.selectbox("Saved model runs", saved)
        if st.button("Load model"):
            run_dir = os.path.join(MODELS_DIR, choice)
            model_config, preprocessing, state_dict = load_model_bundle(run_dir)
            model = build_model(model_config)
            model.load_state_dict(state_dict)
            model.eval()
            st.session_state.model = model
            st.session_state.model_config = model_config
            st.success(f"Loaded model from {run_dir}")

if model is not None and model_config is not None:
    trainer = Trainer(model, task_type=model_config["task_type"], device=DEVICE)

    if model_config["model_type"] == "ann":
        st.subheader("Enter feature values")
        feature_columns = preprocessing["feature_columns"]
        cols = st.columns(min(4, len(feature_columns)))
        values = []
        for i, feat in enumerate(feature_columns):
            with cols[i % len(cols)]:
                v = st.number_input(feat, value=0.0, format="%.4f", key=f"pred_{feat}")
                values.append(v)

        st.markdown("— or —")
        csv_file = st.file_uploader("Upload a CSV with the same feature columns for batch prediction", type=["csv"])

        if st.button("Predict", type="primary"):
            if csv_file is not None:
                batch_df = pd.read_csv(csv_file)
                X = batch_df[feature_columns].values.astype(np.float32)
            else:
                X = np.array(values, dtype=np.float32).reshape(1, -1)

            if preprocessing.get("scaler") is not None:
                X = preprocessing["scaler"].transform(X)

            preds, probs = trainer.predict(X)

            if model_config["task_type"] == "classification":
                class_names = preprocessing["class_names"]
                labels = [class_names[p] for p in preds]
                result_df = pd.DataFrame({"prediction": labels})
                if probs is not None:
                    for i, cname in enumerate(class_names):
                        result_df[f"prob_{cname}"] = probs[:, i]
            else:
                result_df = pd.DataFrame({"prediction": preds.reshape(-1)})

            st.dataframe(result_df, use_container_width=True)

    else:  # cnn
        st.subheader("Upload an image to classify")
        img_file = st.file_uploader("Image file", type=["png", "jpg", "jpeg", "bmp"])
        if img_file is not None:
            file_bytes = np.frombuffer(img_file.read(), dtype=np.uint8)
            grayscale = preprocessing.get("grayscale", False)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
            size = preprocessing.get("image_size", (64, 64))
            img_resized = cv2.resize(img, size)
            if not grayscale:
                img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

            disp = img_resized
            st.image(disp, caption="Uploaded image (resized)", width=250)

            X = img_resized.astype(np.float32) / 255.0
            if grayscale:
                X = X[np.newaxis, np.newaxis, :, :]
            else:
                X = np.transpose(X, (2, 0, 1))[np.newaxis, :, :, :]

            preds, probs = trainer.predict(X)
            class_names = preprocessing["class_names"]
            pred_label = class_names[preds[0]]
            st.success(f"Predicted class: **{pred_label}**")

            if probs is not None:
                prob_df = pd.DataFrame({"class": class_names, "probability": probs[0]}).sort_values(
                    "probability", ascending=False)
                st.bar_chart(prob_df.set_index("class"))