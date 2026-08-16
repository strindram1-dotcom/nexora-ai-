import streamlit as st
import numpy as np
import torch
import plotly.graph_objects as go

from core.explainability import shap_explain_ann, gradcam_explain
from config import DEVICE

st.set_page_config(page_title="Explainability", page_icon="🔍", layout="wide")
st.title("🔍 Explainable AI")

if st.session_state.get("model") is None or st.session_state.get("trainer") is None:
    st.warning("Please train a model first.")
    st.stop()

model = st.session_state.model
model_config = st.session_state.model_config
ds = st.session_state.dataset

if model_config["model_type"] == "ann":
    st.subheader("SHAP Feature Attribution")
    st.caption("Shows which input features push a specific prediction up or down, using SHAP's "
               "model-agnostic KernelExplainer.")

    n_explain = st.slider("Number of validation samples to explain", 1, 20, 5)
    n_background = st.slider("Background samples (for the explainer baseline)", 20, 200, 50)

    if st.button("Compute SHAP values", type="primary"):
        with st.spinner("Running SHAP KernelExplainer (this can take a moment)..."):
            X_explain = st.session_state.X_val[:n_explain]
            shap_values, _ = shap_explain_ann(
                model, st.session_state.X_train, X_explain,
                feature_names=ds.feature_columns, device=DEVICE, n_samples=n_background,
            )

        feature_names = ds.feature_columns
        # shap_values: list (per class) of arrays (n_explain, n_features) for classification,
        # or a single array for regression
        if isinstance(shap_values, list):
            class_idx = st.selectbox("Class to explain", list(range(len(shap_values))),
                                      format_func=lambda i: ds.class_names[i] if ds.class_names else str(i))
            values = shap_values[class_idx]
        else:
            values = shap_values

        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]

        fig = go.Figure(go.Bar(
            x=mean_abs[order], y=[feature_names[i] for i in order], orientation="h",
            marker_color="#6C63FF",
        ))
        fig.update_layout(title="Mean |SHAP value| per feature", height=400 + 15 * len(feature_names),
                           xaxis_title="Mean |SHAP value|")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Per-sample attribution")
        sample_idx = st.slider("Sample index", 0, n_explain - 1, 0)
        fig2 = go.Figure(go.Bar(
            x=values[sample_idx][order], y=[feature_names[i] for i in order], orientation="h",
            marker_color=["#FF6584" if v < 0 else "#00C2A8" for v in values[sample_idx][order]],
        ))
        fig2.update_layout(title=f"SHAP values — validation sample #{sample_idx}",
                            height=400 + 15 * len(feature_names))
        st.plotly_chart(fig2, use_container_width=True)

else:
    st.subheader("Grad-CAM Visual Explanation")
    st.caption("Highlights the image regions the CNN relied on most for its prediction.")

    n_samples = min(8, len(st.session_state.X_val))
    idx = st.slider("Validation image index", 0, n_samples - 1, 0)
    img = st.session_state.X_val[idx]

    if st.button("Generate Grad-CAM", type="primary"):
        tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        cam, pred_class = gradcam_explain(model, tensor, device=DEVICE)

        disp_img = img.transpose(1, 2, 0) if img.shape[0] in (1, 3) else img
        if disp_img.ndim == 3 and disp_img.shape[2] == 1:
            disp_img = disp_img[:, :, 0]

        c1, c2 = st.columns(2)
        c1.image(disp_img, caption="Original", use_container_width=True, clamp=True)

        fig = go.Figure(go.Heatmap(z=np.flipud(cam), colorscale="Jet", showscale=True))
        fig.update_layout(title=f"Grad-CAM (predicted class: {ds.class_names[pred_class]})",
                           height=350, xaxis=dict(visible=False), yaxis=dict(visible=False))
        c2.plotly_chart(fig, use_container_width=True)

        true_label = ds.class_names[st.session_state.y_val[idx]]
        st.info(f"True label: **{true_label}** · Predicted: **{ds.class_names[pred_class]}**")