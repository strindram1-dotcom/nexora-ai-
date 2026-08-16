"""
NEXORA AI - Local Experiment Database
Lightweight SQLite persistence for experiment runs (config, metrics,
model file path) so past runs can be browsed without any external service.
"""
import sqlite3
import json
import datetime
import os

from config import DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    model_type TEXT NOT NULL,
    task_type TEXT NOT NULL,
    dataset_name TEXT,
    hyperparams TEXT,
    final_train_loss REAL,
    final_val_loss REAL,
    final_train_acc REAL,
    final_val_acc REAL,
    model_path TEXT,
    created_at TEXT NOT NULL
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def log_experiment(name, model_type, task_type, dataset_name, hyperparams: dict,
                    final_metrics: dict, model_path: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO experiments
           (name, model_type, task_type, dataset_name, hyperparams,
            final_train_loss, final_val_loss, final_train_acc, final_val_acc,
            model_path, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            name, model_type, task_type, dataset_name, json.dumps(hyperparams),
            final_metrics.get("train_loss"), final_metrics.get("val_loss"),
            final_metrics.get("train_acc"), final_metrics.get("val_acc"),
            model_path, datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    exp_id = cur.lastrowid
    conn.close()
    return exp_id


def list_experiments():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM experiments ORDER BY id DESC")
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    conn.close()
    return rows


def get_experiment(exp_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return None
    cols = ["id", "name", "model_type", "task_type", "dataset_name", "hyperparams",
            "final_train_loss", "final_val_loss", "final_train_acc", "final_val_acc",
            "model_path", "created_at"]
    return dict(zip(cols, row))


def delete_experiment(exp_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
    conn.commit()
    conn.close()