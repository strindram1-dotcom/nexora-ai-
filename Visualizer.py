"""
NEXORA AI
Autonomous Deep Learning & Live Neural Network Visualization Platform

Main Streamlit application.

Features
--------
- Neon Violet UI
- Dataset upload: CSV / XLSX
- Automatic feature/target analysis
- Data preprocessing
- Train / validation split
- Real PyTorch neural network
- Live epoch training
- Live loss / accuracy
- Live neural-network visualization
- Evaluation
- Prediction
- Experiment information

Run:
    streamlit run App.py
"""

import io
import time
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="NEXORA AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# OPTIONAL PYTORCH IMPORT
# ============================================================

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "page": "Dashboard",
    "df": None,
    "dataset_name": None,
    "target_column": None,
    "feature_columns": [],
    "X_processed": None,
    "y_processed": None,
    "class_names": [],
    "model": None,
    "model_config": None,
    "training_history": {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    },
    "network_weights": [],
    "network_activations": {},
    "training_complete": False,
    "evaluation": None,
    "prediction_result": None,
    "trained_input_columns": [],
    "scaler_mean": None,
    "scaler_std": None,
    "label_mapping": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# NEON VIOLET UI
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- GLOBAL ---------- */

    .stApp {
        background:
            radial-gradient(
                circle at 80% 0%,
                rgba(126, 34, 206, 0.18),
                transparent 30%
            ),
            radial-gradient(
                circle at 10% 30%,
                rgba(168, 85, 247, 0.08),
                transparent 30%
            ),
            #07050d;
        color: #f7f2ff;
    }

    [data-testid="stHeader"] {
        background: rgba(7,5,13,0.92);
    }

    [data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                #0d0718 0%,
                #11081f 50%,
                #09050f 100%
            );
        border-right: 1px solid rgba(168,85,247,0.35);
    }

    [data-testid="stSidebar"] * {
        color: #eee7fa;
    }

    /* ---------- MAIN WIDTH ---------- */

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    /* ---------- BRAND ---------- */

    .brand {
        padding: 8px 4px 20px 4px;
    }

    .brand-icon {
        font-size: 38px;
        line-height: 1;
        margin-bottom: 8px;
    }

    .brand-name {
        font-size: 25px;
        font-weight: 800;
        letter-spacing: 1px;
        color: #f7ecff;
    }

    .brand-subtitle {
        margin-top: 5px;
        color: #9f8daf;
        font-size: 12px;
        line-height: 1.5;
    }

    .section-label {
        color: #b56cff;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-top: 18px;
        margin-bottom: 8px;
    }

    /* ---------- HERO ---------- */

    .hero {
        border: 1px solid rgba(168,85,247,0.45);
        border-radius: 22px;
        padding: 34px;
        background:
            radial-gradient(
                circle at 90% 20%,
                rgba(168,85,247,0.28),
                transparent 35%
            ),
            linear-gradient(
                135deg,
                rgba(30,13,51,0.96),
                rgba(13,7,23,0.96)
            );
        box-shadow:
            0 0 35px rgba(139,92,246,0.10),
            inset 0 0 35px rgba(168,85,247,0.03);
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: 46px;
        font-weight: 850;
        letter-spacing: -1.5px;
        color: #fbf6ff;
    }

    .hero-subtitle {
        font-size: 18px;
        color: #b9a9c9;
        margin-top: 8px;
        line-height: 1.6;
    }

    .hero-status {
        margin-top: 18px;
        color: #d7c8e4;
        font-size: 14px;
    }

    .violet {
        color: #c084fc;
    }

    /* ---------- CARDS ---------- */

    .card {
        background: rgba(19,14,29,0.82);
        border: 1px solid rgba(168,85,247,0.22);
        border-radius: 17px;
        padding: 22px;
        min-height: 130px;
        box-shadow: 0 0 25px rgba(124,58,237,0.04);
    }

    .card:hover {
        border-color: rgba(192,132,252,0.55);
    }

    .card-number {
        color: #a855f7;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
    }

    .card-icon {
        font-size: 30px;
        margin-top: 10px;
    }

    .card-title {
        color: #f7edff;
        font-size: 17px;
        font-weight: 750;
        margin-top: 8px;
    }

    .card-text {
        color: #9e90aa;
        font-size: 13px;
        margin-top: 6px;
        line-height: 1.5;
    }

    /* ---------- METRICS ---------- */

    .metric-card {
        background: linear-gradient(
            145deg,
            rgba(27,15,43,0.95),
            rgba(13,9,20,0.95)
        );
        border: 1px solid rgba(168,85,247,0.25);
        border-radius: 15px;
        padding: 18px;
    }

    .metric-label {
        color: #9f8daf;
        font-size: 12px;
    }

    .metric-value {
        color: #f6ecff;
        font-size: 25px;
        font-weight: 800;
        margin-top: 5px;
    }

    /* ---------- PAGE TITLE ---------- */

    .page-kicker {
        color: #9b7ab5;
        font-size: 12px;
        margin-bottom: 8px;
    }

    .page-title {
        color: #f7edff;
        font-size: 40px;
        font-weight: 850;
        letter-spacing: -1px;
        margin-bottom: 8px;
    }

    .page-description {
        color: #9e90aa;
        font-size: 15px;
        margin-bottom: 25px;
    }

    /* ---------- STATUS ---------- */

    .status-ready {
        color: #d8b4fe;
    }

    .status-success {
        color: #86efac;
    }

    .status-warning {
        color: #fcd34d;
    }

    /* ---------- BUTTONS ---------- */

    .stButton > button {
        width: 100%;
        border-radius: 10px;
        border: 1px solid rgba(168,85,247,0.38);
        background: rgba(28,15,46,0.85);
        color: #f2e8ff;
        font-weight: 650;
        min-height: 42px;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        border-color: #c084fc;
        background: linear-gradient(
            135deg,
            #5b21b6,
            #7e22ce
        );
        color: white;
        box-shadow: 0 0 18px rgba(168,85,247,0.25);
    }

    /* ---------- INPUTS ---------- */

    .stSelectbox > div > div,
    .stTextInput > div > div,
    .stNumberInput > div > div {
        background: #120b1c;
        border-color: rgba(168,85,247,0.25);
    }

    /* ---------- DIVIDER ---------- */

    hr {
        border-color: rgba(168,85,247,0.18);
    }

    /* ---------- FOOTER ---------- */

    .footer {
        text-align: center;
        color: #75677f;
        font-size: 12px;
        padding: 30px 0 10px 0;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def reset_training_state():
    st.session_state.model = None
    st.session_state.model_config = None
    st.session_state.training_history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    st.session_state.network_weights = []
    st.session_state.network_activations = {}
    st.session_state.training_complete = False
    st.session_state.evaluation = None
    st.session_state.prediction_result = None


def safe_read_dataset(uploaded_file):
    """Read CSV or XLSX into a pandas DataFrame."""

    if uploaded_file is None:
        return None

    name = uploaded_file.name.lower()

    try:
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file)

        if name.endswith(".xlsx"):
            return pd.read_excel(uploaded_file)

        if name.endswith(".xls"):
            return pd.read_excel(uploaded_file)

    except Exception as exc:
        st.error(f"Could not read dataset: {exc}")
        return None

    st.error("Only CSV, XLSX and XLS files are currently supported.")
    return None


def prepare_data(df, target):
    """
    Convert uploaded tabular data into numerical arrays.

    Numeric columns:
        median imputation

    Categorical columns:
        one-hot encoding

    Target:
        classification labels
    """

    data = df.copy()

    if target not in data.columns:
        raise ValueError("Selected target column does not exist.")

    data = data.dropna(axis=0, how="all")
    data = data.dropna(axis=1, how="all")

    y_raw = data[target]
    X_raw = data.drop(columns=[target])

    # Remove obviously useless columns
    useless = []

    for col in X_raw.columns:
        if X_raw[col].nunique(dropna=False) <= 1:
            useless.append(col)

    X_raw = X_raw.drop(columns=useless)

    numeric_cols = X_raw.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_cols = [
        c for c in X_raw.columns
        if c not in numeric_cols
    ]

    # Numeric
    if numeric_cols:
        X_num = X_raw[numeric_cols].copy()

        for col in numeric_cols:
            X_num[col] = pd.to_numeric(
                X_num[col],
                errors="coerce"
            )

            median = X_num[col].median()

            if pd.isna(median):
                median = 0.0

            X_num[col] = X_num[col].fillna(median)

        # Standardization
        means = X_num.mean()
        stds = X_num.std().replace(0, 1).fillna(1)

        X_num = (X_num - means) / stds

    else:
        X_num = pd.DataFrame(index=X_raw.index)

    # Categorical
    if categorical_cols:
        X_cat = X_raw[categorical_cols].copy()

        for col in categorical_cols:
            X_cat[col] = (
                X_cat[col]
                .astype(str)
                .replace("nan", "Unknown")
                .fillna("Unknown")
            )

        X_cat = pd.get_dummies(
            X_cat,
            columns=categorical_cols,
            dtype=float
        )
    else:
        X_cat = pd.DataFrame(index=X_raw.index)

    X_final = pd.concat(
        [X_num, X_cat],
        axis=1
    )

    X_final = X_final.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    # Target conversion
    y_series = y_raw.copy()

    # Drop rows where target is missing
    valid = ~y_series.isna()

    X_final = X_final.loc[valid]
    y_series = y_series.loc[valid]

    classes = pd.unique(y_series)

    if len(classes) < 2:
        raise ValueError(
            "Target column must contain at least 2 classes."
        )

    class_to_id = {
        value: idx for idx, value in enumerate(classes)
    }

    y = y_series.map(class_to_id).astype(int).values

    X = X_final.astype(np.float32).values

    return (
        X,
        y,
        list(X_final.columns),
        list(classes),
        means.to_dict() if numeric_cols else {},
        stds.to_dict() if numeric_cols else {},
        class_to_id,
    )


def train_val_split(X, y, validation_ratio=0.2, seed=42):
    """Simple stratified-ish split without requiring sklearn."""

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    for cls in np.unique(y):

        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)

        if len(cls_indices) <= 1:
            train_indices.extend(cls_indices)
            continue

        val_count = max(
            1,
            int(len(cls_indices) * validation_ratio)
        )

        if val_count >= len(cls_indices):
            val_count = len(cls_indices) - 1

        val_indices.extend(
            cls_indices[:val_count]
        )

        train_indices.extend(
            cls_indices[val_count:]
        )

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return (
        X[train_indices],
        X[val_indices],
        y[train_indices],
        y[val_indices],
    )


# ============================================================
# PYTORCH MODEL
# ============================================================

if TORCH_AVAILABLE:

    class NexoraNetwork(nn.Module):
        def __init__(
            self,
            input_size,
            hidden_layers,
            output_size,
            dropout=0.0,
        ):
            super().__init__()

            layers = []

            previous = input_size

            for units in hidden_layers:

                layers.append(
                    nn.Linear(previous, units)
                )

                layers.append(nn.ReLU())

                if dropout > 0:
                    layers.append(
                        nn.Dropout(dropout)
                    )

                previous = units

            layers.append(
                nn.Linear(previous, output_size)
            )

            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)

        def activation_snapshot(self, x):
            """
            Returns activations after every Linear/ReLU block.
            """

            activations = {}

            current = x

            for index, layer in enumerate(self.network):

                current = layer(current)

                if isinstance(layer, nn.ReLU):
                    activations[
                        f"layer_{index}_out"
                    ] = current.detach().cpu().numpy()

            activations["output"] = current.detach().cpu().numpy()

            return activations


# ============================================================
# NETWORK VISUALIZER
# ============================================================

def build_live_network_figure(
    layer_sizes,
    model=None,
    activations=None,
    max_neurons=10,
    flow_phase=0.0,
):
    """
    True 3D neural-network visualizer.

    - Uses the real trained PyTorch weights.
    - Uses the real activations from the uploaded dataset.
    - Draws the network in 3D.
    - Adds moving electric-flow particles on the strongest connections.
    - flow_phase is changed by the live runner to create continuous motion.
    """
    if not layer_sizes:
        return go.Figure()

    n_layers = len(layer_sizes)
    display_sizes = [min(int(s), max_neurons) for s in layer_sizes]
    x_positions = np.linspace(0.0, 10.0, n_layers)

    # 3D node positions. The small z wave makes the network feel spatial,
    # instead of looking like a flat 2D diagram.
    layer_positions = []
    for li, size in enumerate(display_sizes):
        if size <= 1:
            ys = np.array([0.0])
        else:
            ys = np.linspace(-2.8, 2.8, size)
        zs = 1.0 * np.sin(ys * 0.9 + li * 0.7)
        layer_positions.append(np.column_stack([np.full(size, x_positions[li]), ys, zs]))

    fig = go.Figure()

    # ------------------------------------------------------------
    # Connections + animated electric particles
    # ------------------------------------------------------------
    linear_layers = []
    if model is not None and TORCH_AVAILABLE:
        linear_layers = [
            layer for layer in model.network
            if isinstance(layer, nn.Linear)
        ]

    for li in range(n_layers - 1):
        src_pos = layer_positions[li]
        dst_pos = layer_positions[li + 1]

        weights = None
        if li < len(linear_layers):
            weights = (
                linear_layers[li].weight.detach().cpu().numpy()
            )

        # Calculate a threshold from real weights so the strongest
        # learned paths are emphasized.
        if weights is not None and weights.size:
            abs_w = np.abs(weights)
            max_abs = float(np.max(abs_w)) or 1.0
            threshold = max_abs * 0.10
        else:
            max_abs = 1.0
            threshold = 0.0

        for oi in range(len(dst_pos)):
            for ii in range(len(src_pos)):
                if weights is not None:
                    if oi >= weights.shape[0] or ii >= weights.shape[1]:
                        continue
                    weight = float(weights[oi, ii])
                    if abs(weight) < threshold:
                        continue
                    strength = min(1.0, abs(weight) / max_abs)
                else:
                    weight = 0.5
                    strength = 0.5

                a = src_pos[ii]
                b = dst_pos[oi]

                # Main neural pathway.
                line_color = (
                    "rgba(168,85,247,0.34)"
                    if weight >= 0
                    else "rgba(244,114,182,0.34)"
                )

                fig.add_trace(
                    go.Scatter3d(
                        x=[a[0], b[0]],
                        y=[a[1], b[1]],
                        z=[a[2], b[2]],
                        mode="lines",
                        line=dict(
                            color=line_color,
                            width=1.0 + 4.0 * strength,
                        ),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

                # Moving current/electric packet.
                # The phase is intentionally different for every path.
                path_phase = (
                    float(flow_phase)
                    + li * 0.19
                    + ii * 0.031
                    + oi * 0.047
                ) % 1.0

                # Two bright packets make the flow visually obvious.
                for packet_offset in (0.0, 0.50):
                    t = (path_phase + packet_offset) % 1.0
                    point = a + (b - a) * t

                    fig.add_trace(
                        go.Scatter3d(
                            x=[point[0]],
                            y=[point[1]],
                            z=[point[2]],
                            mode="markers",
                            marker=dict(
                                size=5.5 + 4.0 * strength,
                                color="#f5d0fe",
                                opacity=0.95,
                                line=dict(
                                    color="#ffffff",
                                    width=1,
                                ),
                            ),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )

    # ------------------------------------------------------------
    # Neurons
    # ------------------------------------------------------------
    node_x, node_y, node_z = [], [], []
    node_values, node_text = [], []

    for li, positions in enumerate(layer_positions):
        activation_values = None

        if activations:
            key = (
                "input" if li == 0
                else "output" if li == n_layers - 1
                else f"hidden_{li - 1}"
            )

            arr = activations.get(key)
            if arr is not None:
                arr = np.asarray(arr)
                if arr.ndim == 2:
                    activation_values = np.mean(np.abs(arr), axis=0)

        for ni, pos in enumerate(positions):
            node_x.append(pos[0])
            node_y.append(pos[1])
            node_z.append(pos[2])

            if activation_values is not None and ni < len(activation_values):
                value = float(activation_values[ni])
            else:
                value = 0.15

            node_values.append(value)
            node_text.append(
                f"Layer {li + 1}<br>"
                f"Neuron {ni + 1}<br>"
                f"Activation: {value:.4f}"
            )

    fig.add_trace(
        go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode="markers",
            marker=dict(
                size=9,
                color=node_values,
                colorscale=[
                    [0.0, "#160b27"],
                    [0.25, "#6d28d9"],
                    [0.55, "#a855f7"],
                    [0.8, "#e879f9"],
                    [1.0, "#ffffff"],
                ],
                opacity=0.98,
                line=dict(color="#f5d0fe", width=2),
                showscale=True,
                colorbar=dict(
                    title="Activation",
                    tickfont=dict(color="#d8b4fe"),
                    titlefont=dict(color="#d8b4fe"),
                ),
            ),
            text=node_text,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Layer labels floating above the 3D network.
    layer_labels = []
    for li, positions in enumerate(layer_positions):
        layer_labels.append(
            f"Input" if li == 0
            else "Output" if li == n_layers - 1
            else f"Hidden {li}"
        )

    fig.add_trace(
        go.Scatter3d(
            x=x_positions,
            y=[3.65] * n_layers,
            z=[1.8] * n_layers,
            mode="text",
            text=layer_labels,
            textfont=dict(color="#e9d5ff", size=12),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="⚡ 3D LIVE NEURAL FLOW  •  REAL DATA + REAL WEIGHTS",
            font=dict(color="#f3e8ff", size=18),
        ),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="#05030a",
            camera=dict(
                eye=dict(x=1.65, y=1.55, z=1.25)
            ),
            aspectmode="manual",
            aspectratio=dict(x=2.35, y=1.25, z=1.05),
        ),
        paper_bgcolor="#05030a",
        plot_bgcolor="#05030a",
        font=dict(color="#f3e8ff"),
        height=650,
        margin=dict(l=0, r=0, t=55, b=0),
        showlegend=False,
    )

    return fig


def build_loss_chart(history):

    fig = go.Figure()

    epochs = list(
        range(
            1,
            len(
                history["train_loss"]
            ) + 1
        )
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["train_loss"],
            name="Train Loss",
            mode="lines+markers",
            line=dict(
                color="#c084fc",
                width=3,
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_loss"],
            name="Validation Loss",
            mode="lines+markers",
            line=dict(
                color="#f472b6",
                width=3,
            ),
        )
    )

    fig.update_layout(
        title="Loss",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        height=330,
        paper_bgcolor="#090611",
        plot_bgcolor="#090611",
        font=dict(color="#eee7fa"),
        legend=dict(
            orientation="h"
        ),
    )

    return fig


def build_accuracy_chart(history):

    fig = go.Figure()

    epochs = list(
        range(
            1,
            len(
                history["train_acc"]
            ) + 1
        )
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["train_acc"],
            name="Train Accuracy",
            mode="lines+markers",
            line=dict(
                color="#a855f7",
                width=3,
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_acc"],
            name="Validation Accuracy",
            mode="lines+markers",
            line=dict(
                color="#f0abfc",
                width=3,
            ),
        )
    )

    fig.update_layout(
        title="Accuracy",
        xaxis_title="Epoch",
        yaxis_title="Accuracy",
        height=330,
        yaxis=dict(
            range=[0, 1]
        ),
        paper_bgcolor="#090611",
        plot_bgcolor="#090611",
        font=dict(color="#eee7fa"),
        legend=dict(
            orientation="h"
        ),
    )

    return fig


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">🧠</div>
            <div class="brand-name">NEXORA AI</div>
            <div class="brand-subtitle">
                Autonomous Deep Learning<br>
                & Live Neural Network Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="section-label">MAIN</div>',
        unsafe_allow_html=True,
    )

    if st.button("🏠  Dashboard", key="nav_dashboard"):
        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button("📂  Dataset Management", key="nav_dataset"):
        st.session_state.page = "Dataset Management"
        st.rerun()

    if st.button("🧠  Model Configuration", key="nav_model"):
        st.session_state.page = "Model Configuration"
        st.rerun()

    st.markdown(
        '<div class="section-label">TRAINING</div>',
        unsafe_allow_html=True,
    )

    if st.button("⚡  Live Training", key="nav_training"):
        st.session_state.page = "Live Training"
        st.rerun()

    if st.button("🕸️  Neural Network Visualizer", key="nav_visualizer"):
        st.session_state.page = "Neural Network Visualizer"
        st.rerun()

    st.markdown(
        '<div class="section-label">ANALYSIS</div>',
        unsafe_allow_html=True,
    )

    if st.button("📊  Evaluation", key="nav_evaluation"):
        st.session_state.page = "Evaluation"
        st.rerun()

    if st.button("🔎  Explainability", key="nav_explain"):
        st.session_state.page = "Explainability"
        st.rerun()

    if st.button("🎯  Prediction", key="nav_prediction"):
        st.session_state.page = "Prediction"
        st.rerun()

    st.markdown(
        '<div class="section-label">OPTIMIZATION</div>',
        unsafe_allow_html=True,
    )

    if st.button("⚙️  Hyperparameter Optimization", key="nav_hyper"):
        st.session_state.page = "Hyperparameter Optimization"
        st.rerun()

    if st.button("🧪  Experiment Tracking", key="nav_experiment"):
        st.session_state.page = "Experiment Tracking"
        st.rerun()

    st.divider()

    st.markdown(
        '<div class="section-label">SYSTEM</div>',
        unsafe_allow_html=True,
    )

    device_text = "PyTorch Ready"

    if TORCH_AVAILABLE:
        if torch.cuda.is_available():
            device_text = "CUDA"
        else:
            device_text = "CPU"

    st.caption(f"⚡ Device: {device_text}")

    if st.session_state.df is not None:
        st.caption(
            f"📂 Dataset: {st.session_state.dataset_name}"
        )
    else:
        st.caption("📂 Dataset: Not Loaded")

    if st.session_state.model is not None:
        st.caption("🧠 Model: Ready")
    else:
        st.caption("🧠 Model: Not Built")


# ============================================================
# DASHBOARD
# ============================================================

def render_dashboard():

    st.markdown(
        """
        <div class="hero">

            <div class="hero-title">
                🧠 NEXORA AI
            </div>

            <div class="hero-subtitle">
                Autonomous Deep Learning & Live Neural Network
                Visualization Platform
            </div>

            <div class="hero-status">
                ⚡ Fully Local
                &nbsp; · &nbsp;
                🔥 PyTorch
                &nbsp; · &nbsp;
                🕸️ Live Neural Network
                &nbsp; · &nbsp;
                🔒 No External AI API Keys
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### ⚡ System Overview")

    cols = st.columns(4)

    dataset_status = (
        "Ready"
        if st.session_state.df is not None
        else "Waiting"
    )

    model_status = (
        "Ready"
        if st.session_state.model is not None
        else "Not Configured"
    )

    training_status = (
        "Completed"
        if st.session_state.training_complete
        else "Ready"
    )

    metrics = [
        ("📂 Dataset", dataset_status),
        ("🧠 Model", model_status),
        ("⚡ Training", training_status),
        ("🔒 External APIs", "0"),
    ]

    for col, (label, value) in zip(
        cols,
        metrics
    ):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">
                        {label}
                    </div>
                    <div class="metric-value">
                        {value}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown("### 🔮 Deep Learning Pipeline")

    st.markdown(
        "Upload → Build → Train → Visualize → Evaluate → Predict"
    )

    cards = [
        (
            "STEP 01",
            "📂",
            "Dataset Management",
            "Upload, inspect, clean and preprocess CSV or XLSX datasets.",
        ),
        (
            "STEP 02",
            "🧠",
            "Model Configuration",
            "Design a neural network architecture and configure training.",
        ),
        (
            "STEP 03",
            "⚡",
            "Live Training",
            "Train the real uploaded dataset while monitoring the network.",
        ),
        (
            "STEP 04",
            "🕸️",
            "Neural Visualization",
            "Watch neurons, connections and activations change live.",
        ),
        (
            "STEP 05",
            "📊",
            "Evaluation",
            "Analyze validation performance after training.",
        ),
        (
            "STEP 06",
            "🎯",
            "Prediction",
            "Run the trained model on new input data.",
        ),
    ]

    rows = [
        cards[:3],
        cards[3:],
    ]

    for row in rows:

        cols = st.columns(3)

        for col, card in zip(cols, row):

            number, icon, title, text = card

            with col:

                st.markdown(
                    f"""
                    <div class="card">

                        <div class="card-number">
                            {number}
                        </div>

                        <div class="card-icon">
                            {icon}
                        </div>

                        <div class="card-title">
                            {title}
                        </div>

                        <div class="card-text">
                            {text}
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("### 🔐 Local AI Architecture")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="card">
                <div class="card-icon">🖥️</div>
                <div class="card-title">
                    PyTorch Device
                </div>
                <div class="card-text">
                    Local CPU / CUDA execution.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="card">
                <div class="card-icon">🧠</div>
                <div class="card-title">
                    Neural Engine
                </div>
                <div class="card-text">
                    Real neural network training from uploaded data.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class="card">
                <div class="card-icon">🔒</div>
                <div class="card-title">
                    External APIs
                </div>
                <div class="card-text">
                    None required.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# DATASET MANAGEMENT
# ============================================================

def render_dataset():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / DATA</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">📂 Dataset Management</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="page-description">
            Upload your real dataset. NEXORA AI will analyze,
            preprocess and prepare it for neural-network training.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload Dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload the actual dataset you want the neural network to learn from.",
    )

    if uploaded is not None:

        # Prevent unnecessary reprocessing
        if (
            st.session_state.dataset_name
            != uploaded.name
        ):

            df = safe_read_dataset(uploaded)

            if df is not None:

                st.session_state.df = df
                st.session_state.dataset_name = uploaded.name

                reset_training_state()

                st.success(
                    f"Dataset loaded successfully: {uploaded.name}"
                )

    df = st.session_state.df

    if df is None:

        st.info(
            "Upload a CSV or XLSX dataset to begin."
        )

        return

    st.markdown("### 📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    overview = [
        ("Rows", len(df)),
        ("Columns", len(df.columns)),
        (
            "Numeric",
            len(
                df.select_dtypes(
                    include=np.number
                ).columns
            ),
        ),
        (
            "Missing Values",
            int(df.isna().sum().sum()),
        ),
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4],
        overview,
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">
                        {label}
                    </div>
                    <div class="metric-value">
                        {value}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### 👀 Data Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True,
        height=330,
    )

    st.markdown("### 🎯 Select Target")

    default_target = df.columns[-1]

    target = st.selectbox(
        "Target column",
        df.columns.tolist(),
        index=df.columns.tolist().index(
            default_target
        ),
    )

    if st.button(
        "⚡ Prepare Dataset for Neural Network",
        key="prepare_dataset",
    ):

        try:

            (
                X,
                y,
                feature_columns,
                class_names,
                means,
                stds,
                label_mapping,
            ) = prepare_data(
                df,
                target,
            )

            st.session_state.target_column = target
            st.session_state.feature_columns = feature_columns
            st.session_state.X_processed = X
            st.session_state.y_processed = y
            st.session_state.class_names = class_names
            st.session_state.scaler_mean = means
            st.session_state.scaler_std = stds
            st.session_state.label_mapping = label_mapping
            st.session_state.trained_input_columns = feature_columns

            reset_training_state()

            st.success(
                "Dataset prepared successfully."
            )

        except Exception as exc:

            st.error(
                f"Dataset preparation failed: {exc}"
            )

    if st.session_state.X_processed is not None:

        st.markdown("### 🧠 Neural Network Input")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Input Features",
                st.session_state.X_processed.shape[1],
            )

        with c2:
            st.metric(
                "Samples",
                st.session_state.X_processed.shape[0],
            )

        with c3:
            st.metric(
                "Classes",
                len(
                    st.session_state.class_names
                ),
            )

        with st.expander(
            "View detected features"
        ):
            st.write(
                st.session_state.feature_columns
            )

        with st.expander(
            "View detected target classes"
        ):
            st.write(
                st.session_state.class_names
            )


# ============================================================
# MODEL CONFIGURATION
# ============================================================

def render_model_configuration():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / MODEL</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">🧠 Model Configuration</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-description">Configure the neural network that will learn from your uploaded dataset.</div>',
        unsafe_allow_html=True,
    )

    if not TORCH_AVAILABLE:

        st.error(
            "PyTorch is not installed in the current Python environment."
        )

        st.code(
            "pip install torch"
        )

        return

    if st.session_state.X_processed is None:

        st.warning(
            "Upload and prepare a dataset first."
        )

        return

    input_size = (
        st.session_state.X_processed.shape[1]
    )

    output_size = len(
        st.session_state.class_names
    )

    st.markdown("### ⚙️ Architecture")

    c1, c2, c3 = st.columns(3)

    with c1:

        hidden_1 = st.number_input(
            "Hidden Layer 1",
            min_value=2,
            max_value=512,
            value=64,
            step=2,
        )

    with c2:

        hidden_2 = st.number_input(
            "Hidden Layer 2",
            min_value=2,
            max_value=512,
            value=32,
            step=2,
        )

    with c3:

        dropout = st.slider(
            "Dropout",
            min_value=0.0,
            max_value=0.7,
            value=0.1,
            step=0.05,
        )

    st.markdown("### 🧪 Training Configuration")

    c1, c2, c3 = st.columns(3)

    with c1:

        epochs = st.number_input(
            "Epochs",
            min_value=1,
            max_value=500,
            value=30,
            step=1,
        )

    with c2:

        learning_rate = st.number_input(
            "Learning Rate",
            min_value=0.00001,
            max_value=1.0,
            value=0.001,
            format="%.5f",
        )

    with c3:

        batch_size = st.selectbox(
            "Batch Size",
            [8, 16, 32, 64, 128],
            index=2,
        )

    st.markdown("### 🔗 Network Architecture")

    st.info(
        f"Input: {input_size} → "
        f"Hidden: {hidden_1} → "
        f"Hidden: {hidden_2} → "
        f"Output: {output_size}"
    )

    if st.button(
        "🧠 Build Neural Network",
        key="build_model",
    ):

        model = NexoraNetwork(
            input_size=input_size,
            hidden_layers=[
                int(hidden_1),
                int(hidden_2),
            ],
            output_size=output_size,
            dropout=float(dropout),
        )

        st.session_state.model = model

        st.session_state.model_config = {
            "input_size": input_size,
            "hidden_layers": [
                int(hidden_1),
                int(hidden_2),
            ],
            "output_size": output_size,
            "dropout": float(dropout),
            "epochs": int(epochs),
            "learning_rate": float(
                learning_rate
            ),
            "batch_size": int(batch_size),
        }

        st.session_state.training_history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        st.session_state.training_complete = False

        st.success(
            "Neural network built successfully."
        )

    if st.session_state.model is not None:

        st.markdown("### 🧠 Current Model")

        st.code(
            str(
                st.session_state.model
            ),
            language="text",
        )


# ============================================================
# LIVE TRAINING
# ============================================================

def render_live_training():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / TRAINING</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">⚡ Live Training</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-description">Train the neural network using the real uploaded dataset and watch the learning process live.</div>',
        unsafe_allow_html=True,
    )

    if not TORCH_AVAILABLE:

        st.error(
            "PyTorch is required for real neural-network training."
        )

        st.code(
            "pip install torch"
        )

        return

    if st.session_state.X_processed is None:

        st.warning(
            "Upload and prepare a dataset first."
        )

        return

    if st.session_state.model is None:

        st.warning(
            "Build the neural network first."
        )

        return

    config = st.session_state.model_config

    if config is None:
        st.warning(
            "Model configuration is missing."
        )
        return

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    st.info(
        f"Training device: {device}"
    )

    X = st.session_state.X_processed
    y = st.session_state.y_processed

    try:

        X_train, X_val, y_train, y_val = train_val_split(
            X,
            y,
            validation_ratio=0.2,
        )

    except Exception as exc:

        st.error(
            f"Train/validation split failed: {exc}"
        )

        return

    if len(X_train) == 0 or len(X_val) == 0:

        st.error(
            "Not enough data for training and validation."
        )

        return

    model = st.session_state.model.to(device)

    X_train_tensor = torch.tensor(
        X_train,
        dtype=torch.float32,
        device=device,
    )

    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.long,
        device=device,
    )

    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.float32,
        device=device,
    )

    y_val_tensor = torch.tensor(
        y_val,
        dtype=torch.long,
        device=device,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
    )

    total_epochs = config["epochs"]
    batch_size = config["batch_size"]

    st.markdown("### 🔥 Training Control")

    start_training = st.button(
        "▶️ Start Live Training",
        key="start_live_training",
    )

    if start_training:

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        progress = st.progress(0)

        status = st.empty()

        metric_cols = st.columns(4)

        metric_train_loss = metric_cols[0].empty()
        metric_val_loss = metric_cols[1].empty()
        metric_train_acc = metric_cols[2].empty()
        metric_val_acc = metric_cols[3].empty()

        chart_col1, chart_col2 = st.columns(2)

        loss_placeholder = chart_col1.empty()
        accuracy_placeholder = chart_col2.empty()

        st.markdown("### 🕸️ Live Neural Network")

        network_placeholder = st.empty()

        # -----------------------------------------------
        # TRAINING LOOP
        # -----------------------------------------------

        for epoch in range(
            total_epochs
        ):

            model.train()

            permutation = torch.randperm(
                X_train_tensor.size(0),
                device=device,
            )

            epoch_loss = 0.0
            correct = 0
            total = 0

            for start in range(
                0,
                len(permutation),
                batch_size,
            ):

                indices = permutation[
                    start:
                    start + batch_size
                ]

                batch_x = X_train_tensor[
                    indices
                ]

                batch_y = y_train_tensor[
                    indices
                ]

                optimizer.zero_grad()

                outputs = model(
                    batch_x
                )

                loss = criterion(
                    outputs,
                    batch_y,
                )

                loss.backward()

                optimizer.step()

                epoch_loss += (
                    loss.item()
                    * len(indices)
                )

                predictions = (
                    outputs.argmax(dim=1)
                )

                correct += int(
                    (
                        predictions
                        == batch_y
                    ).sum().item()
                )

                total += len(indices)

            train_loss = (
                epoch_loss
                / max(total, 1)
            )

            train_acc = (
                correct
                / max(total, 1)
            )

            # -------------------------------------------
            # VALIDATION
            # -------------------------------------------

            model.eval()

            with torch.no_grad():

                val_outputs = model(
                    X_val_tensor
                )

                val_loss = criterion(
                    val_outputs,
                    y_val_tensor,
                ).item()

                val_predictions = (
                    val_outputs.argmax(dim=1)
                )

                val_acc = (
                    (
                        val_predictions
                        == y_val_tensor
                    )
                    .float()
                    .mean()
                    .item()
                )

            history[
                "train_loss"
            ].append(train_loss)

            history[
                "val_loss"
            ].append(val_loss)

            history[
                "train_acc"
            ].append(train_acc)

            history[
                "val_acc"
            ].append(val_acc)

            st.session_state.training_history = history

            # -------------------------------------------
            # ACTIVATION SNAPSHOT
            # -------------------------------------------

            try:

                sample_x = X_train_tensor[
                    :min(
                        32,
                        len(X_train_tensor),
                    )
                ]

                activation_data = {}

                current = sample_x

                hidden_index = 0

                for layer in model.network:

                    current = layer(
                        current
                    )

                    if isinstance(
                        layer,
                        nn.ReLU,
                    ):

                        activation_data[
                            f"hidden_{hidden_index}"
                        ] = (
                            current
                            .detach()
                            .cpu()
                            .numpy()
                        )

                        hidden_index += 1

                activation_data[
                    "input"
                ] = (
                    sample_x
                    .detach()
                    .cpu()
                    .numpy()
                )

                activation_data[
                    "output"
                ] = (
                    model(
                        sample_x
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )

                st.session_state.network_activations = (
                    activation_data
                )

            except Exception:
                pass

            # -------------------------------------------
            # LIVE UI UPDATE
            # -------------------------------------------

            progress.progress(
                (epoch + 1)
                / total_epochs
            )

            status.markdown(
                f"""
                **Epoch {epoch + 1} / {total_epochs}**
                """
            )

            metric_train_loss.metric(
                "Train Loss",
                f"{train_loss:.4f}",
            )

            metric_val_loss.metric(
                "Val Loss",
                f"{val_loss:.4f}",
            )

            metric_train_acc.metric(
                "Train Accuracy",
                f"{train_acc * 100:.2f}%",
            )

            metric_val_acc.metric(
                "Val Accuracy",
                f"{val_acc * 100:.2f}%",
            )

            loss_placeholder.plotly_chart(
                build_loss_chart(
                    history
                ),
                use_container_width=True,
                key=f"loss_chart_{epoch}",
            )

            accuracy_placeholder.plotly_chart(
                build_accuracy_chart(
                    history
                ),
                use_container_width=True,
                key=f"acc_chart_{epoch}",
            )

            layer_sizes = [
                config["input_size"],
                *config["hidden_layers"],
                config["output_size"],
            ]

            network_fig = (
                build_live_network_figure(
                    layer_sizes,
                    model=model,
                    activations=(
                        st.session_state
                        .network_activations
                    ),
                )
            )

            network_placeholder.plotly_chart(
                network_fig,
                use_container_width=True,
                key=f"network_chart_{epoch}",
            )

            # Small delay makes live animation visible
            time.sleep(0.08)

        # -----------------------------------------------
        # TRAINING FINISHED
        # -----------------------------------------------

        st.session_state.model = model
        st.session_state.training_complete = True

        st.success(
            "🎉 Training completed successfully."
        )


# ============================================================
# NEURAL NETWORK VISUALIZER
# ============================================================

def render_visualizer():
    st.markdown(
        '<div class="page-kicker">NEXORA AI / 3D LIVE ENGINE</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="page-title">⚡ 3D Live Neural Network</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="page-description">
            Upload your real dataset and press <b>ONE BUTTON</b>.
            NEXORA AI automatically prepares the data, builds the PyTorch model,
            trains it and shows real activations, learned connections and
            moving electric-flow particles in a 3D neural network.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not TORCH_AVAILABLE:
        st.error("PyTorch is required. Install it with: pip install torch")
        return

    # ------------------------------------------------------------
    # Direct upload on the visualizer page
    # ------------------------------------------------------------
    uploaded = st.file_uploader(
        "📂 Upload CSV / XLSX Dataset",
        type=["csv", "xlsx", "xls"],
        key="visualizer_upload",
        help="The last column is automatically used as the target.",
    )

    if uploaded is not None:
        if st.session_state.dataset_name != uploaded.name:
            df = safe_read_dataset(uploaded)
            if df is not None:
                st.session_state.df = df
                st.session_state.dataset_name = uploaded.name
                reset_training_state()
                st.session_state.X_processed = None
                st.session_state.y_processed = None
                st.session_state.feature_columns = []
                st.session_state.class_names = []

    if st.session_state.df is None:
        st.info("Upload a dataset above to start the 3D neural-flow engine.")
        return

    df = st.session_state.df
    target = st.session_state.target_column or df.columns[-1]

    # Target must exist; for a fresh upload automatically use last column.
    if target not in df.columns:
        target = df.columns[-1]

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">LIVE DATA SOURCE</div>
            <div class="metric-value">{st.session_state.dataset_name}</div>
            <div style="color:#9e90aa;margin-top:5px;">
                Rows: {len(df):,} &nbsp;•&nbsp;
                Columns: {len(df.columns)} &nbsp;•&nbsp;
                Target: <b>{target}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🚀 One-Click Live Run")

    run_live = st.button(
        "⚡ RUN 3D LIVE NEURAL FLOW",
        key="run_3d_live",
        type="primary",
        use_container_width=True,
    )

    if not run_live:
        st.info(
            "Ready. Upload your dataset and click the button once. "
            "No separate Build / Train / Visualize steps are required here."
        )
        return

    # ------------------------------------------------------------
    # 1. Prepare the uploaded data automatically
    # ------------------------------------------------------------
    try:
        (
            X,
            y,
            feature_columns,
            class_names,
            means,
            stds,
            label_mapping,
        ) = prepare_data(df, target)

        st.session_state.target_column = target
        st.session_state.feature_columns = feature_columns
        st.session_state.X_processed = X
        st.session_state.y_processed = y
        st.session_state.class_names = class_names
        st.session_state.scaler_mean = means
        st.session_state.scaler_std = stds
        st.session_state.label_mapping = label_mapping
        st.session_state.trained_input_columns = feature_columns
    except Exception as exc:
        st.error(f"Dataset preparation failed: {exc}")
        return

    # ------------------------------------------------------------
    # 2. Automatically build a real PyTorch network
    # ------------------------------------------------------------
    input_size = int(X.shape[1])
    output_size = int(len(class_names))

    hidden_1 = max(16, min(64, input_size * 2))
    hidden_2 = max(8, min(32, hidden_1 // 2))

    model = NexoraNetwork(
        input_size=input_size,
        hidden_layers=[hidden_1, hidden_2],
        output_size=output_size,
        dropout=0.0,
    )

    st.session_state.model = model
    st.session_state.model_config = {
        "input_size": input_size,
        "hidden_layers": [hidden_1, hidden_2],
        "output_size": output_size,
        "dropout": 0.0,
        "epochs": 20,
        "learning_rate": 0.001,
        "batch_size": 32,
    }

    config = st.session_state.model_config

    st.markdown(
        f"""
        **Real architecture:**  
        `{input_size} → {hidden_1} → {hidden_2} → {output_size}`

        **Target:** `{target}` &nbsp; | &nbsp;
        **Classes:** `{class_names}`
        """
    )

    # ------------------------------------------------------------
    # 3. Prepare train / validation data
    # ------------------------------------------------------------
    try:
        X_train, X_val, y_train, y_val = train_val_split(
            X,
            y,
            validation_ratio=0.20,
        )
    except Exception as exc:
        st.error(f"Train/validation split failed: {exc}")
        return

    if len(X_train) == 0:
        st.error("Not enough rows for training.")
        return

    # Very small datasets may not produce a validation split.
    if len(X_val) == 0:
        X_val, y_val = X_train, y_train

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = model.to(device)

    X_train_tensor = torch.tensor(
        X_train, dtype=torch.float32, device=device
    )
    y_train_tensor = torch.tensor(
        y_train, dtype=torch.long, device=device
    )
    X_val_tensor = torch.tensor(
        X_val, dtype=torch.float32, device=device
    )
    y_val_tensor = torch.tensor(
        y_val, dtype=torch.long, device=device
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    # ------------------------------------------------------------
    # 4. LIVE 3D ENGINE
    # ------------------------------------------------------------
    st.markdown("### 🔥 LIVE TRAINING + ELECTRIC FLOW")
    st.caption(
        f"Device: {device}  •  Dataset samples: {len(X)}  •  "
        f"Features: {input_size}"
    )

    progress = st.progress(0)
    status = st.empty()
    metric_cols = st.columns(4)

    metric_train_loss = metric_cols[0].empty()
    metric_val_loss = metric_cols[1].empty()
    metric_train_acc = metric_cols[2].empty()
    metric_val_acc = metric_cols[3].empty()

    network_placeholder = st.empty()

    # Use a small number of flow steps per epoch so the UI stays responsive.
    flow_steps = 3
    total_epochs = int(config["epochs"])

    for epoch in range(total_epochs):
        model.train()

        permutation = torch.randperm(
            X_train_tensor.size(0),
            device=device,
        )

        epoch_loss = 0.0
        correct = 0
        total = 0

        for batch_start in range(
            0,
            len(permutation),
            int(config["batch_size"]),
        ):
            indices = permutation[
                batch_start:batch_start + int(config["batch_size"])
            ]

            batch_x = X_train_tensor[indices]
            batch_y = y_train_tensor[indices]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(indices)
            correct += int(
                (outputs.argmax(dim=1) == batch_y).sum().item()
            )
            total += len(indices)

        train_loss = epoch_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(
                val_outputs, y_val_tensor
            ).item()
            val_predictions = val_outputs.argmax(dim=1)
            val_acc = (
                (val_predictions == y_val_tensor)
                .float()
                .mean()
                .item()
            )

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))

        # --------------------------------------------------------
        # Real activation snapshot from uploaded training data
        # --------------------------------------------------------
        try:
            sample_x = X_train_tensor[
                :min(32, len(X_train_tensor))
            ]

            activation_data = {"input": sample_x.detach().cpu().numpy()}
            current = sample_x
            hidden_index = 0

            for layer in model.network:
                current = layer(current)

                if isinstance(layer, nn.ReLU):
                    activation_data[
                        f"hidden_{hidden_index}"
                    ] = (
                        current.detach()
                        .cpu()
                        .numpy()
                    )
                    hidden_index += 1

            activation_data["output"] = (
                current.detach().cpu().numpy()
            )

            st.session_state.network_activations = activation_data
        except Exception:
            st.session_state.network_activations = {}

        # --------------------------------------------------------
        # Animate the electric current through the real network.
        # --------------------------------------------------------
        for flow_step in range(flow_steps):
            phase = (
                epoch * flow_steps + flow_step
            ) / (flow_steps * total_epochs)

            layer_sizes = [
                config["input_size"],
                *config["hidden_layers"],
                config["output_size"],
            ]

            live_fig = build_live_network_figure(
                layer_sizes,
                model=model,
                activations=st.session_state.network_activations,
                max_neurons=10,
                flow_phase=phase,
            )

            network_placeholder.plotly_chart(
                live_fig,
                use_container_width=True,
                key=f"3d_live_{epoch}_{flow_step}",
            )

            status.markdown(
                f"""
                **⚡ LIVE • Epoch {epoch + 1}/{total_epochs}**
                &nbsp; | &nbsp; Electric flow: **ACTIVE**
                &nbsp; | &nbsp; Real weights: **ACTIVE**
                &nbsp; | &nbsp; Uploaded data: **ACTIVE**
                """
            )

            progress.progress(
                (
                    epoch
                    + (flow_step + 1) / flow_steps
                ) / total_epochs
            )

            metric_train_loss.metric(
                "Train Loss", f"{train_loss:.4f}"
            )
            metric_val_loss.metric(
                "Val Loss", f"{val_loss:.4f}"
            )
            metric_train_acc.metric(
                "Train Accuracy", f"{train_acc * 100:.2f}%"
            )
            metric_val_acc.metric(
                "Val Accuracy", f"{val_acc * 100:.2f}%"
            )

            time.sleep(0.06)

    # ------------------------------------------------------------
    # 5. Save the real trained model/state
    # ------------------------------------------------------------
    st.session_state.model = model
    st.session_state.training_history = history
    st.session_state.training_complete = True

    # Final 3D state with full-strength flow.
    final_fig = build_live_network_figure(
        [
            config["input_size"],
            *config["hidden_layers"],
            config["output_size"],
        ],
        model=model,
        activations=st.session_state.network_activations,
        max_neurons=10,
        flow_phase=0.85,
    )
    network_placeholder.plotly_chart(
        final_fig,
        use_container_width=True,
        key="3d_live_final",
    )

    st.success(
        "🎉 3D LIVE RUN COMPLETE — the network above was trained "
        "from your uploaded dataset using real PyTorch weights and activations."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Final Train Accuracy",
        f"{history['train_acc'][-1] * 100:.2f}%",
    )
    c2.metric(
        "Final Validation Accuracy",
        f"{history['val_acc'][-1] * 100:.2f}%",
    )
    c3.metric(
        "Final Loss",
        f"{history['train_loss'][-1]:.4f}",
    )

    st.markdown("### 📈 Training Curves")
    chart1, chart2 = st.columns(2)
    with chart1:
        st.plotly_chart(
            build_loss_chart(history),
            use_container_width=True,
            key="visualizer_final_loss",
        )
    with chart2:
        st.plotly_chart(
            build_accuracy_chart(history),
            use_container_width=True,
            key="visualizer_final_accuracy",
        )


# ============================================================
# EVALUATION
# ============================================================

def render_evaluation():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / ANALYSIS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">📊 Evaluation</div>',
        unsafe_allow_html=True,
    )

    if not TORCH_AVAILABLE:

        st.error(
            "PyTorch is required."
        )

        return

    if not st.session_state.training_complete:

        st.warning(
            "Train the model before evaluation."
        )

        return

    model = st.session_state.model

    X = st.session_state.X_processed
    y = st.session_state.y_processed

    device = next(
        model.parameters()
    ).device

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=device,
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.long,
        device=device,
    )

    model.eval()

    with torch.no_grad():

        outputs = model(
            X_tensor
        )

        predictions = (
            outputs.argmax(dim=1)
            .cpu()
            .numpy()
        )

    accuracy = float(
        np.mean(
            predictions == y
        )
    )

    classes = np.unique(y)

    precision_values = []
    recall_values = []
    f1_values = []

    for cls in classes:

        tp = np.sum(
            (predictions == cls)
            & (y == cls)
        )

        fp = np.sum(
            (predictions == cls)
            & (y != cls)
        )

        fn = np.sum(
            (predictions != cls)
            & (y == cls)
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0
        )

        precision_values.append(
            precision
        )

        recall_values.append(
            recall
        )

        f1_values.append(
            f1
        )

    precision = float(
        np.mean(
            precision_values
        )
    )

    recall = float(
        np.mean(
            recall_values
        )
    )

    f1 = float(
        np.mean(
            f1_values
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%",
    )

    c2.metric(
        "Precision",
        f"{precision * 100:.2f}%",
    )

    c3.metric(
        "Recall",
        f"{recall * 100:.2f}%",
    )

    c4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%",
    )

    # Confusion matrix
    matrix = np.zeros(
        (
            len(classes),
            len(classes),
        ),
        dtype=int,
    )

    for actual, predicted in zip(
        y,
        predictions,
    ):
        matrix[
            int(actual),
            int(predicted),
        ] += 1

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            colorscale=[
                [0, "#130b20"],
                [0.5, "#7e22ce"],
                [1, "#e879f9"],
            ],
            text=matrix,
            texttemplate="%{text}",
        )
    )

    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        paper_bgcolor="#090611",
        plot_bgcolor="#090611",
        font=dict(
            color="#eee7fa"
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# PREDICTION
# ============================================================

def render_prediction():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / PREDICTION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">🎯 Prediction</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.training_complete:

        st.warning(
            "Train a model before making predictions."
        )

        return

    st.markdown(
        "Enter values for the features used during training."
    )

    feature_columns = (
        st.session_state.feature_columns
    )

    values = {}

    cols = st.columns(
        min(
            3,
            max(
                1,
                len(feature_columns)
            ),
        )
    )

    for index, feature in enumerate(
        feature_columns
    ):

        with cols[
            index % len(cols)
        ]:

            values[feature] = st.number_input(
                feature,
                value=0.0,
                key=f"prediction_{feature}",
            )

    if st.button(
        "🎯 Run Prediction",
        key="run_prediction",
    ):

        model = st.session_state.model

        device = next(
            model.parameters()
        ).device

        input_values = []

        for feature in feature_columns:

            value = values[feature]

            mean = st.session_state.scaler_mean.get(
                feature,
                0
            )

            std = st.session_state.scaler_std.get(
                feature,
                1
            )

            if std == 0:
                std = 1

            input_values.append(
                (value - mean) / std
            )

        X_input = torch.tensor(
            [input_values],
            dtype=torch.float32,
            device=device,
        )

        model.eval()

        with torch.no_grad():

            output = model(
                X_input
            )

            probabilities = torch.softmax(
                output,
                dim=1,
            )

            predicted_id = int(
                output.argmax(
                    dim=1
                ).item()
            )

            confidence = float(
                probabilities[
                    0,
                    predicted_id
                ].item()
            )

        class_names = (
            st.session_state.class_names
        )

        predicted_class = class_names[
            predicted_id
        ]

        st.success(
            f"Prediction: {predicted_class}"
        )

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%",
        )


# ============================================================
# EXPLAINABILITY
# ============================================================

def render_explainability():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / ANALYSIS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">🔎 Explainability</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.training_complete:

        st.warning(
            "Train a model first."
        )

        return

    st.info(
        "NEXORA AI can inspect the trained network's input sensitivity locally."
    )

    model = st.session_state.model

    X = st.session_state.X_processed

    if X is None:
        return

    device = next(
        model.parameters()
    ).device

    sample = torch.tensor(
        X[:min(128, len(X))],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )

    model.eval()

    output = model(sample)

    predicted = output.argmax(
        dim=1
    )

    selected = output[
        torch.arange(
            len(predicted),
            device=device,
        ),
        predicted,
    ].sum()

    model.zero_grad()

    selected.backward()

    importance = (
        sample.grad
        .abs()
        .mean(dim=0)
        .detach()
        .cpu()
        .numpy()
    )

    features = (
        st.session_state
        .feature_columns
    )

    importance_df = pd.DataFrame(
        {
            "Feature": features,
            "Importance": importance,
        }
    ).sort_values(
        "Importance",
        ascending=False,
    )

    st.dataframe(
        importance_df,
        use_container_width=True,
    )

    fig = go.Figure(
        go.Bar(
            x=importance_df[
                "Importance"
            ],
            y=importance_df[
                "Feature"
            ],
            orientation="h",
            marker=dict(
                color="#a855f7"
            ),
        )
    )

    fig.update_layout(
        title="Input Feature Importance",
        paper_bgcolor="#090611",
        plot_bgcolor="#090611",
        font=dict(
            color="#eee7fa"
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# HYPERPARAMETER OPTIMIZATION
# ============================================================

def render_hyperparameter():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / OPTIMIZATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">⚙️ Hyperparameter Optimization</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        Search space for future automated optimization.
        The selected configuration can then be used by the live trainer.
        """
    )

    c1, c2 = st.columns(2)

    with c1:

        st.number_input(
            "Minimum Hidden Units",
            8,
            256,
            32,
        )

        st.number_input(
            "Maximum Hidden Units",
            16,
            512,
            128,
        )

    with c2:

        st.number_input(
            "Minimum Learning Rate",
            0.00001,
            0.1,
            0.0001,
            format="%.5f",
        )

        st.number_input(
            "Maximum Learning Rate",
            0.0001,
            1.0,
            0.01,
            format="%.5f",
        )

    st.info(
        "Optimization engine can be connected to Optuna without changing the training pipeline."
    )


# ============================================================
# EXPERIMENT TRACKING
# ============================================================

def render_experiment():

    st.markdown(
        '<div class="page-kicker">NEXORA AI / EXPERIMENTS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-title">🧪 Experiment Tracking</div>',
        unsafe_allow_html=True,
    )

    history = (
        st.session_state.training_history
    )

    if not history["train_loss"]:

        st.info(
            "No training experiment has been completed yet."
        )

        return

    best_epoch = int(
        np.argmin(
            history["val_loss"]
        )
    ) + 1

    best_val_loss = min(
        history["val_loss"]
    )

    best_val_acc = max(
        history["val_acc"]
    )

    data = {
        "Dataset": [
            st.session_state.dataset_name
        ],
        "Target": [
            st.session_state.target_column
        ],
        "Epochs": [
            len(history["train_loss"])
        ],
        "Best Epoch": [
            best_epoch
        ],
        "Best Val Loss": [
            round(
                best_val_loss,
                5,
            )
        ],
        "Best Val Accuracy": [
            f"{best_val_acc * 100:.2f}%"
        ],
    }

    st.dataframe(
        pd.DataFrame(data),
        use_container_width=True,
    )

    st.download_button(
        "⬇️ Export Experiment JSON",
        data=json.dumps(
            data,
            indent=4,
            default=str,
        ),
        file_name="nexora_experiment.json",
        mime="application/json",
    )


# ============================================================
# PAGE ROUTER
# ============================================================

page = st.session_state.page

if page == "Dashboard":
    render_dashboard()

elif page == "Dataset Management":
    render_dataset()

elif page == "Model Configuration":
    render_model_configuration()

elif page == "Live Training":
    render_live_training()

elif page == "Neural Network Visualizer":
    render_visualizer()

elif page == "Evaluation":
    render_evaluation()

elif page == "Explainability":
    render_explainability()

elif page == "Prediction":
    render_prediction()

elif page == "Hyperparameter Optimization":
    render_hyperparameter()

elif page == "Experiment Tracking":
    render_experiment()

else:
    render_dashboard()


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        🧠 NEXORA AI &nbsp;•&nbsp;
        Autonomous Deep Learning Platform
        <br>
        Built with PyTorch · Python · Streamlit
        <br>
        <span class="violet">
            Fully Local · No External AI API Keys
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)