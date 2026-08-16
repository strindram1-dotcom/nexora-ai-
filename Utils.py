"""
NEXORA AI - Utilities
Model persistence and optional MLflow experiment tracking.
"""
import os
import json
import pickle
import datetime
import torch

from config import MODELS_DIR, MLFLOW_DIR


def save_model(model, model_config: dict, preprocessing: dict, run_name: str) -> str:
    """Saves model weights + architecture config + preprocessing objects
    (scaler/label encoder) into a single directory, returns its path."""
    ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(MODELS_DIR, f"{run_name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(run_dir, "weights.pt"))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(model_config, f, indent=2)
    with open(os.path.join(run_dir, "preprocessing.pkl"), "wb") as f:
        pickle.dump(preprocessing, f)

    return run_dir


def load_model_bundle(run_dir: str):
    with open(os.path.join(run_dir, "config.json")) as f:
        model_config = json.load(f)
    with open(os.path.join(run_dir, "preprocessing.pkl"), "rb") as f:
        preprocessing = pickle.load(f)
    state_dict = torch.load(os.path.join(run_dir, "weights.pt"), map_location="cpu")
    return model_config, preprocessing, state_dict


def list_saved_models():
    if not os.path.isdir(MODELS_DIR):
        return []
    return sorted(
        [d for d in os.listdir(MODELS_DIR) if os.path.isdir(os.path.join(MODELS_DIR, d))],
        reverse=True,
    )


class MLflowTracker:
    """Thin wrapper around MLflow so the rest of the app doesn't need to
    worry about it being unavailable / misconfigured."""

    def __init__(self, experiment_name="NEXORA_AI"):
        self.enabled = True
        try:
            import mlflow
            mlflow.set_tracking_uri(f"file:{MLFLOW_DIR}")
            mlflow.set_experiment(experiment_name)
            self.mlflow = mlflow
        except Exception:
            self.enabled = False
            self.mlflow = None

    def start_run(self, run_name):
        if not self.enabled:
            return None
        return self.mlflow.start_run(run_name=run_name)

    def log_params(self, params: dict):
        if self.enabled:
            self.mlflow.log_params(params)

    def log_metrics(self, metrics: dict, step=None):
        if self.enabled:
            self.mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None}, step=step)

    def end_run(self):
        if self.enabled:
            self.mlflow.end_run()