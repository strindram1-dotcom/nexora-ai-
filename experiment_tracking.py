import json
import streamlit as st
import pandas as pd

from core.database import list_experiments, delete_experiment
from config import MLFLOW_DIR

st.set_page_config(page_title="Experiment Tracking", page_icon="🗂️", layout="wide")
st.title("🗂️ Experiment Tracking")

st.caption(f"All runs are logged locally to SQLite (`nexora.db`) and MLflow (`{MLFLOW_DIR}`). "
           "No external services involved.")

rows = list_experiments()

if not rows:
    st.info("No experiments logged yet. Train a model from the Live Training page.")
    st.stop()

df = pd.DataFrame(rows)
df_display = df[["id", "name", "model_type", "task_type", "dataset_name",
                  "final_train_loss", "final_val_loss", "final_train_acc", "final_val_acc",
                  "created_at"]].copy()
df_display.columns = ["ID", "Name", "Model", "Task", "Dataset",
                       "Train Loss", "Val Loss", "Train Acc", "Val Acc", "Created (UTC)"]

st.dataframe(df_display, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Run details")
exp_id = st.selectbox("Select run ID", df["id"].tolist())
row = next(r for r in rows if r["id"] == exp_id)

c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**Name:** {row['name']}")
    st.markdown(f"**Model type:** {row['model_type']}")
    st.markdown(f"**Task type:** {row['task_type']}")
    st.markdown(f"**Dataset:** {row['dataset_name']}")
    st.markdown(f"**Model path:** `{row['model_path']}`")
with c2:
    st.markdown("**Hyperparameters:**")
    st.json(json.loads(row["hyperparams"]) if row["hyperparams"] else {})

metric_cols = st.columns(4)
metric_cols[0].metric("Final Train Loss", f"{row['final_train_loss']:.4f}" if row['final_train_loss'] is not None else "N/A")
metric_cols[1].metric("Final Val Loss", f"{row['final_val_loss']:.4f}" if row['final_val_loss'] is not None else "N/A")
metric_cols[2].metric("Final Train Acc", f"{row['final_train_acc']*100:.2f}%" if row['final_train_acc'] is not None else "N/A")
metric_cols[3].metric("Final Val Acc", f"{row['final_val_acc']*100:.2f}%" if row['final_val_acc'] is not None else "N/A")

if st.button("🗑️ Delete this run", type="secondary"):
    delete_experiment(exp_id)
    st.success("Deleted. Refresh the page to update the table.")

st.divider()
st.caption("For deeper metric/parameter comparison across runs, launch the MLflow UI locally with:")
st.code(f"mlflow ui --backend-store-uri file:{MLFLOW_DIR}", language="bash")