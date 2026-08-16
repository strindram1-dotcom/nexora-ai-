import streamlit as st
import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go

from core.evaluator import classification_report, regression_report

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
st.title("📈 Model Evaluation")

if st.session_state.get("trainer") is None:
    st.warning("Please train a model first (Live Training page).")
    st.stop()

trainer = st.session_state.trainer
ds = st.session_state.dataset
model_config = st.session_state.model_config

val_loss, val_acc, preds, targets = trainer.evaluate((st.session_state.X_val, st.session_state.y_val))

if model_config["task_type"] == "classification":
    _, probs = trainer.predict(st.session_state.X_val)
    class_names = ds.class_names
    report = classification_report(targets, preds, y_probs=probs, class_names=class_names)
    st.session_state.eval_report = report

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{report['accuracy']*100:.2f}%")
    c2.metric("Precision", f"{report['precision']*100:.2f}%")
    c3.metric("Recall", f"{report['recall']*100:.2f}%")
    c4.metric("F1 Score", f"{report['f1_score']*100:.2f}%")

    st.subheader("Confusion Matrix")
    cm = np.array(report["confusion_matrix"])
    fig = ff.create_annotated_heatmap(
        z=cm, x=[str(c) for c in class_names], y=[str(c) for c in class_names],
        colorscale="Blues", showscale=True,
    )
    fig.update_layout(height=450, xaxis_title="Predicted", yaxis_title="Actual")
    st.plotly_chart(fig, use_container_width=True)

    if "roc" in report:
        st.subheader("ROC Curve")
        roc = report["roc"]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], name=f"AUC = {roc['auc']:.3f}"))
        fig2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Random"))
        fig2.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=400)
        st.plotly_chart(fig2, use_container_width=True)

else:
    report = regression_report(targets, preds)
    st.session_state.eval_report = report
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MSE", f"{report['mse']:.4f}")
    c2.metric("RMSE", f"{report['rmse']:.4f}")
    c3.metric("MAE", f"{report['mae']:.4f}")
    c4.metric("R² Score", f"{report['r2_score']:.4f}")

    st.subheader("Predicted vs Actual")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=targets.reshape(-1), y=preds.reshape(-1), mode="markers",
                              marker=dict(color="#6C63FF", opacity=0.6), name="Predictions"))
    lo, hi = float(np.min(targets)), float(np.max(targets))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="Ideal"))
    fig.update_layout(xaxis_title="Actual", yaxis_title="Predicted", height=450)
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.info("Head to **Explainability** to understand *why* the model makes these predictions, "
        "or **Prediction** to run it on new data.")