"""
NEXORA AI - Hyperparameter Optimization
Uses Optuna to search learning rate, batch size, hidden layer width and
dropout for the ANN architecture, optimizing validation loss (regression)
or validation accuracy (classification).
"""
import optuna
from optuna.trial import Trial

from core.model_builder import DynamicANN
from core.trainer import Trainer


def run_ann_study(X_train, y_train, X_val, y_val, input_dim, output_dim,
                   task_type="classification", n_trials=15, max_epochs=10,
                   device="cpu"):

    def objective(trial: Trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        layers = []
        for i in range(n_layers):
            units = trial.suggest_categorical(f"units_l{i}", [16, 32, 64, 128])
            dropout = trial.suggest_float(f"dropout_l{i}", 0.0, 0.5)
            layers.append({"units": units, "activation": "relu", "dropout": dropout})

        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        optimizer_name = trial.suggest_categorical("optimizer", ["adam", "adamw", "sgd"])

        model = DynamicANN(input_dim=input_dim, output_dim=output_dim,
                            layers=layers, task_type=task_type)
        trainer = Trainer(model, task_type=task_type, device=device)

        best_val = None
        for state in trainer.fit(X_train, y_train, X_val, y_val,
                                  epochs=max_epochs, batch_size=batch_size,
                                  lr=lr, optimizer_name=optimizer_name,
                                  capture_every_epoch=False):
            if task_type == "classification":
                best_val = state["val_acc"]
            else:
                best_val = state["val_loss"]

            trial.report(best_val, state["epoch"])
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_val

    direction = "maximize" if task_type == "classification" else "minimize"
    study = optuna.create_study(direction=direction,
                                 pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials)
    return study