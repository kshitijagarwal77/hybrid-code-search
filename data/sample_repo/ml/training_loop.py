"""Mini-batch optimization, early stopping, and gradient clipping utilities."""

from __future__ import annotations

import numpy as np


def train_logistic_regression_sgd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    l2_reg: float = 1e-4,
    epochs: int = 40,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Fit binary logistic classifier with mini-batch SGD and L2 weight decay."""
    n_samples, n_features = X.shape
    weights = np.zeros(n_features, dtype=np.float64)
    bias = 0.0

    for _ in range(epochs):
        perm = np.random.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X[idx], y[idx]
            logits = np.clip(xb @ weights + bias, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            err = probs - yb
            grad_w = (xb.T @ err) / len(idx) + l2_reg * weights
            grad_b = float(np.mean(err))
            weights -= lr * grad_w
            bias -= lr * grad_b

    return weights, bias


class EarlyStoppingMonitor:
    """Halt training when validation loss stops improving past patience epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.wait = 0

    def step(self, val_loss: float) -> bool:
        """Update monitor and return True when training should terminate."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience
