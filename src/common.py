"""Shared utilities: seeding, windowing, chronological splits, z-score, metrics, trainer."""
import os
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, mean_squared_error, mean_absolute_error

DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sliding_windows(X, y, L, horizon=0):
    """X: [T, C] float, y: [T] target aligned to the LAST step of each window (+horizon).
    Returns Xw: [N, L, C], yw: [N]."""
    T = len(X)
    Xs, ys = [], []
    for i in range(0, T - L - horizon + 1):
        Xs.append(X[i:i + L])
        ys.append(y[i + L - 1 + horizon])
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys)


def chrono_split(n, frac_train=0.7, frac_val=0.15):
    """Chronological index split -> (train_idx, val_idx, test_idx)."""
    a = int(n * frac_train)
    b = int(n * (frac_train + frac_val))
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


class ZScore:
    """Fit on train only (per-channel). Prevents leakage."""
    def __init__(self):
        self.mu = None
        self.sd = None

    def fit(self, X):  # X: [N, L, C] or [N, C]
        axes = tuple(range(X.ndim - 1))
        self.mu = X.mean(axis=axes)
        self.sd = X.std(axis=axes) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def cls_metrics(y_true, prob):
    """prob: P(class=1). Returns f1, auc, acc."""
    pred = (prob >= 0.5).astype(int)
    f1 = f1_score(y_true, pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    acc = accuracy_score(y_true, pred)
    return {"f1": f1, "auc": auc, "acc": acc}


def reg_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse": rmse, "mae": mae}


def train_model(model, Xtr, ytr, Xva, yva, task, epochs=80, lr=1e-3, batch=128,
                patience=12, pos_weight=None, verbose=False):
    """Generic trainer with early stopping on validation loss. Returns best model (in place)."""
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    if task == "cls":
        pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight else None
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        loss_fn = nn.MSELoss()

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    yva_t = torch.tensor(yva, dtype=torch.float32)

    n = len(Xtr_t)
    best_val = float("inf")
    best_state = None
    bad = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            out = model(Xtr_t[idx]).squeeze(-1)
            loss = loss_fn(out, ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vout = model(Xva_t).squeeze(-1)
            vloss = loss_fn(vout, yva_t).item()
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 10 == 0:
            print(f"    ep{ep} vloss={vloss:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X, task):
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32)
    out = model(Xt).squeeze(-1)
    if task == "cls":
        return torch.sigmoid(out).cpu().numpy()
    return out.cpu().numpy()
