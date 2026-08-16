"""
NEXORA AI - Trainer
Runs the training loop as a generator so the Streamlit UI can pull one
epoch (or batch) at a time and update the live visualization / charts
without blocking. Also supports MLflow experiment logging.

Usage:
    trainer = Trainer(model, task_type="classification", device="cpu")
    for state in trainer.fit(X_train, y_train, X_val, y_val, epochs=20):
        # state is a dict with epoch, train_loss, val_loss, metrics,
        # and the model's activation_cache / weight snapshots
        update_ui(state)
"""
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
    "adamw": torch.optim.AdamW,
}


class Trainer:
    def __init__(self, model: nn.Module, task_type: str, device: str = "cpu",
                 num_classes: int = None):
        self.model = model.to(device)
        self.task_type = task_type
        self.device = device
        self.num_classes = num_classes

        if task_type == "classification":
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = nn.MSELoss()

    def _make_loader(self, X, y, batch_size, shuffle):
        X_t = torch.tensor(X, dtype=torch.float32)
        if self.task_type == "classification":
            y_t = torch.tensor(y, dtype=torch.long)
        else:
            y_t = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        ds = TensorDataset(X_t, y_t)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def fit(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32,
            lr=1e-3, optimizer_name="adam", capture_every_epoch=True):
        opt_cls = OPTIMIZERS.get(optimizer_name, torch.optim.Adam)
        optimizer = opt_cls(self.model.parameters(), lr=lr)

        train_loader = self._make_loader(X_train, y_train, batch_size, shuffle=True)
        val_loader = self._make_loader(X_val, y_val, batch_size=max(batch_size, 64), shuffle=False)

        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self.model.train()
            running_loss, running_correct, n_samples = 0.0, 0, 0
            sample_batch = None

            for bi, (xb, yb) in enumerate(train_loader):
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                capture = capture_every_epoch and bi == 0
                out = self.model(xb, capture=capture) if capture else self.model(xb)
                if capture:
                    sample_batch = (xb[:8].detach().cpu().numpy(), yb[:8].detach().cpu().numpy())
                loss = self.criterion(out, yb)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * xb.size(0)
                n_samples += xb.size(0)
                if self.task_type == "classification":
                    preds = out.argmax(dim=1)
                    running_correct += (preds == yb).sum().item()

            train_loss = running_loss / max(n_samples, 1)
            train_acc = running_correct / max(n_samples, 1) if self.task_type == "classification" else None

            val_loss, val_acc, val_preds, val_targets = self.evaluate(val_loader)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            if self.task_type == "classification":
                history["train_acc"].append(train_acc)
                history["val_acc"].append(val_acc)

            weight_snapshot = None
            if hasattr(self.model, "get_weight_matrices"):
                weight_snapshot = self.model.get_weight_matrices()

            yield {
                "epoch": epoch,
                "epochs_total": epochs,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "duration_sec": time.time() - t0,
                "activation_cache": dict(self.model.activation_cache) if hasattr(self.model, "activation_cache") else {},
                "weight_snapshot": weight_snapshot,
                "history": {k: list(v) for k, v in history.items()},
                "sample_batch": sample_batch,
            }

    def evaluate(self, loader_or_XY):
        self.model.eval()
        if isinstance(loader_or_XY, tuple):
            X, y = loader_or_XY
            loader = self._make_loader(X, y, batch_size=128, shuffle=False)
        else:
            loader = loader_or_XY

        total_loss, correct, n = 0.0, 0, 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                out = self.model(xb)
                loss = self.criterion(out, yb)
                total_loss += loss.item() * xb.size(0)
                n += xb.size(0)
                if self.task_type == "classification":
                    preds = out.argmax(dim=1)
                    correct += (preds == yb).sum().item()
                    all_preds.append(preds.cpu().numpy())
                else:
                    all_preds.append(out.cpu().numpy())
                all_targets.append(yb.cpu().numpy())

        avg_loss = total_loss / max(n, 1)
        acc = correct / max(n, 1) if self.task_type == "classification" else None
        all_preds = np.concatenate(all_preds) if all_preds else np.array([])
        all_targets = np.concatenate(all_targets) if all_targets else np.array([])
        return avg_loss, acc, all_preds, all_targets

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            xb = torch.tensor(X, dtype=torch.float32).to(self.device)
            out = self.model(xb)
            if self.task_type == "classification":
                probs = torch.softmax(out, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)
                return preds, probs
            return out.cpu().numpy(), None