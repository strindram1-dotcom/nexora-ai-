"""
NEXORA AI - Global Configuration
Central place for paths, constants and default hyperparameters.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "nexora.db")
MLFLOW_DIR = os.path.join(BASE_DIR, "mlruns")

for d in [DATA_DIR, MODELS_DIR, MLFLOW_DIR]:
    os.makedirs(d, exist_ok=True)

# Default training hyperparameters (used as sane defaults in the UI)
DEFAULT_HYPERPARAMS = {
    "learning_rate": 1e-3,
    "batch_size": 32,
    "epochs": 20,
    "optimizer": "adam",
    "test_size": 0.2,
    "random_state": 42,
}

DEVICE = "cuda" if os.environ.get("NEXORA_FORCE_CPU", "0") != "1" else "cpu"

APP_NAME = "NEXORA AI"
APP_TAGLINE = "Autonomous Deep Learning & Live Neural Network Visualization Platform"