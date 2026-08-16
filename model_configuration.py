import streamlit as st
import numpy as np

from core.model_builder import build_model, count_parameters
from core.hyperopt import run_ann_study
from config import DEVICE

st.set_page_config(page_title="Model Configuration", page_icon="🧩", layout="wide")
st.title("🧩 Model Configuration")

if st.session_state.get("X_train") is None:
    st.warning("Please load and prepare a dataset first (Dataset Management page).")
    st.stop()

kind = st.session_state.dataset_kind
ds = st.session_state.dataset
X_train = st.session_state.X_train

# ---------------------------------------------------------- ANN
if kind == "tabular":
    st.subheader("Artificial Neural Network (MLP) Architecture")
    input_dim = X_train.shape[1]
    output_dim = len(ds.class_names) if ds.task_type == "classification" else 1
    st.caption(f"Input features: {input_dim} · Task: {ds.task_type} · Output units: {output_dim}")

    n_layers = st.slider("Number of hidden layers", 1, 6, 2)
    layers = []
    cols = st.columns(n_layers)
    for i in range(n_layers):
        with cols[i]:
            st.markdown(f"**Layer {i+1}**")
            units = st.selectbox(f"Units##{i}", [8, 16, 32, 64, 128, 256], index=2, key=f"units_{i}")
            act = st.selectbox(f"Activation##{i}", ["relu", "leaky_relu", "tanh", "sigmoid", "gelu"], key=f"act_{i}")
            dropout = st.slider(f"Dropout##{i}", 0.0, 0.6, 0.1, 0.05, key=f"drop_{i}")
            layers.append({"units": units, "activation": act, "dropout": dropout})

    if st.button("Build ANN model", type="primary"):
        model_config = {
            "model_type": "ann",
            "input_dim": input_dim,
            "output_dim": output_dim,
            "layers": layers,
            "task_type": ds.task_type,
        }
        model = build_model(model_config)
        st.session_state.model = model
        st.session_state.model_config = model_config
        st.success(f"ANN built — {count_parameters(model):,} trainable parameters.")

    st.divider()
    with st.expander("⚙️ Auto-tune with Optuna (searches layers, LR, batch size, optimizer)"):
        n_trials = st.slider("Number of trials", 5, 50, 15)
        max_epochs = st.slider("Epochs per trial", 3, 20, 8)
        if st.button("Run Optuna search"):
            with st.spinner(f"Running {n_trials} trials..."):
                study = run_ann_study(
                    X_train, st.session_state.y_train,
                    st.session_state.X_val, st.session_state.y_val,
                    input_dim=input_dim, output_dim=output_dim,
                    task_type=ds.task_type, n_trials=n_trials,
                    max_epochs=max_epochs, device=DEVICE,
                )
            st.success(f"Best value: {study.best_value:.4f}")
            st.json(study.best_params)
            st.session_state.optuna_best_params = study.best_params

# ---------------------------------------------------------- CNN
else:
    st.subheader("Convolutional Neural Network Architecture")
    in_channels, h, w = X_train.shape[1], X_train.shape[2], X_train.shape[3]
    output_dim = len(ds.class_names)
    st.caption(f"Input shape: {in_channels}×{h}×{w} · Task: classification · Output classes: {output_dim}")

    n_conv = st.slider("Number of convolutional blocks", 1, 4, 2)
    conv_layers = []
    cols = st.columns(n_conv)
    for i in range(n_conv):
        with cols[i]:
            st.markdown(f"**Conv Block {i+1}**")
            filters = st.selectbox(f"Filters##{i}", [8, 16, 32, 64, 128], index=1, key=f"filt_{i}")
            kernel = st.selectbox(f"Kernel##{i}", [3, 5], key=f"kern_{i}")
            act = st.selectbox(f"Activation##{i}", ["relu", "leaky_relu", "gelu"], key=f"cact_{i}")
            pool = st.checkbox(f"MaxPool 2x2##{i}", value=True, key=f"pool_{i}")
            conv_layers.append({"filters": filters, "kernel": kernel, "activation": act, "pool": pool})

    n_dense = st.slider("Number of dense layers after conv", 1, 3, 1)
    dense_layers = []
    dcols = st.columns(n_dense)
    for i in range(n_dense):
        with dcols[i]:
            st.markdown(f"**Dense {i+1}**")
            units = st.selectbox(f"Units##d{i}", [32, 64, 128, 256], index=1, key=f"dunits_{i}")
            dropout = st.slider(f"Dropout##d{i}", 0.0, 0.6, 0.2, 0.05, key=f"ddrop_{i}")
            dense_layers.append({"units": units, "activation": "relu", "dropout": dropout})

    # Guard: too many pooling layers can collapse spatial size to 0
    n_pools = sum(1 for c in conv_layers if c["pool"])
    min_dim = min(h, w) // (2 ** n_pools)
    if min_dim < 1:
        st.error("Too many pooling layers for this image size — reduce blocks or disable pooling on some.")
    elif st.button("Build CNN model", type="primary"):
        model_config = {
            "model_type": "cnn",
            "in_channels": in_channels,
            "input_size": h,
            "output_dim": output_dim,
            "conv_layers": conv_layers,
            "dense_layers": dense_layers,
            "task_type": "classification",
        }
        model = build_model(model_config)
        st.session_state.model = model
        st.session_state.model_config = model_config
        st.success(f"CNN built — {count_parameters(model):,} trainable parameters. "
                    f"Flattened feature size: {model.flat_dim}")

if st.session_state.get("model") is not None:
    st.divider()
    st.subheader("Model Summary")
    st.code(str(st.session_state.model), language="text")
    st.info("Proceed to **Live Training** in the sidebar to train this model.")