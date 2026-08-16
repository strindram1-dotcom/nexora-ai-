import streamlit as st

from core.trainer import Trainer
from core.visualizer import build_network_figure, build_training_curves, build_accuracy_curves, build_feature_map_grid
from core.utils import MLflowTracker
from config import DEVICE, DEFAULT_HYPERPARAMS

st.set_page_config(page_title="Live Training", page_icon="⚡", layout="wide")
st.title("⚡ Live Training & Neural Network Visualization")

if st.session_state.get("model") is None:
    st.warning("Please configure a model first (Model Configuration page).")
    st.stop()

model = st.session_state.model
model_config = st.session_state.model_config
ds = st.session_state.dataset

st.sidebar.header("Training Hyperparameters")
epochs = st.sidebar.slider("Epochs", 1, 200, DEFAULT_HYPERPARAMS["epochs"])
batch_size = st.sidebar.selectbox("Batch size", [8, 16, 32, 64, 128], index=2)
lr = st.sidebar.select_slider("Learning rate", options=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03], value=0.001)
optimizer_name = st.sidebar.selectbox("Optimizer", ["adam", "adamw", "sgd", "rmsprop"])
show_live_network = st.sidebar.checkbox("Show live neuron/connection diagram", value=(model_config["model_type"] == "ann"))
run_name = st.sidebar.text_input("Run name", value=f"{model_config['model_type']}_run")

start = st.button("🚀 Start Training", type="primary")

metric_cols = st.columns(4)
epoch_ph = metric_cols[0].empty()
train_loss_ph = metric_cols[1].empty()
val_loss_ph = metric_cols[2].empty()
acc_ph = metric_cols[3].empty()

progress = st.progress(0.0)

if model_config["model_type"] == "ann" and show_live_network:
    net_col, curve_col = st.columns([1.1, 1])
else:
    net_col, curve_col = None, st.container()

if net_col:
    net_ph = net_col.empty()
loss_ph = curve_col.empty()
acc_curve_ph = curve_col.empty()

feature_map_ph = st.empty()

if start:
    trainer = Trainer(model, task_type=model_config["task_type"], device=DEVICE,
                       num_classes=model_config.get("output_dim"))
    st.session_state.trainer = trainer

    tracker = MLflowTracker()
    tracker.start_run(run_name)
    tracker.log_params({
        "model_type": model_config["model_type"], "epochs": epochs, "batch_size": batch_size,
        "lr": lr, "optimizer": optimizer_name, "task_type": model_config["task_type"],
    })

    layer_sizes = None
    if model_config["model_type"] == "ann":
        layer_sizes = [model_config["input_dim"]] + [l["units"] for l in model_config["layers"]] + [model_config["output_dim"]]

    final_state = None
    for state in trainer.fit(
        st.session_state.X_train, st.session_state.y_train,
        st.session_state.X_val, st.session_state.y_val,
        epochs=epochs, batch_size=batch_size, lr=lr, optimizer_name=optimizer_name,
        capture_every_epoch=True,
    ):
        final_state = state
        epoch_ph.metric("Epoch", f"{state['epoch']}/{state['epochs_total']}")
        train_loss_ph.metric("Train Loss", f"{state['train_loss']:.4f}")
        val_loss_ph.metric("Val Loss", f"{state['val_loss']:.4f}")
        if state["val_acc"] is not None:
            acc_ph.metric("Val Accuracy", f"{state['val_acc']*100:.2f}%")
        progress.progress(state["epoch"] / state["epochs_total"])

        tracker.log_metrics({
            "train_loss": state["train_loss"], "val_loss": state["val_loss"],
            "train_acc": state["train_acc"], "val_acc": state["val_acc"],
        }, step=state["epoch"])

        if net_col and layer_sizes:
            fig = build_network_figure(
                layer_sizes,
                weight_matrices=state["weight_snapshot"],
                activations=state["activation_cache"],
                title=f"Live Activity — Epoch {state['epoch']}",
            )
            net_ph.plotly_chart(fig, use_container_width=True, key=f"net_{state['epoch']}")

        loss_ph.plotly_chart(build_training_curves(state["history"]), use_container_width=True, key=f"loss_{state['epoch']}")
        if model_config["task_type"] == "classification":
            acc_curve_ph.plotly_chart(build_accuracy_curves(state["history"]), use_container_width=True, key=f"acc_{state['epoch']}")

        if model_config["model_type"] == "cnn" and state["activation_cache"]:
            conv_keys = [k for k in state["activation_cache"] if k.startswith("conv_")]
            if conv_keys:
                fmap_fig = build_feature_map_grid(state["activation_cache"][conv_keys[-1]],
                                                   title=f"Feature maps — {conv_keys[-1]} (epoch {state['epoch']})")
                feature_map_ph.plotly_chart(fmap_fig, use_container_width=True, key=f"fmap_{state['epoch']}")

    tracker.end_run()
    st.session_state.training_history = final_state["history"]
    st.success("Training complete! Head to **Evaluation** to review model performance.")

    # Persist model to disk + log to local SQLite
    from core.utils import save_model
    from core.database import log_experiment

    preprocessing = {}
    if st.session_state.dataset_kind == "tabular":
        preprocessing = {"scaler": ds.scaler, "label_encoder": ds.label_encoder,
                          "feature_columns": ds.feature_columns, "class_names": ds.class_names}
    else:
        preprocessing = {"class_names": ds.class_names, "image_size": ds.image_size, "grayscale": ds.grayscale}

    run_dir = save_model(model, model_config, preprocessing, run_name)
    st.session_state.last_run_dir = run_dir

    log_experiment(
        name=run_name, model_type=model_config["model_type"], task_type=model_config["task_type"],
        dataset_name=st.session_state.dataset_name,
        hyperparams={"epochs": epochs, "batch_size": batch_size, "lr": lr, "optimizer": optimizer_name},
        final_metrics=final_state, model_path=run_dir,
    )
    st.info(f"Model saved to `{run_dir}` and logged to the local experiment database.")