"""Transfer model from Replogle effects to competition deltas."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ReplogleTransferModel:
    x_mean: np.ndarray
    y_mean: np.ndarray
    v_r: np.ndarray
    coef: np.ndarray


def fit_replogle_transfer(
    X: np.ndarray,
    Y: np.ndarray,
    rank: int = 20,
    alpha: float = 5.0,
) -> ReplogleTransferModel:
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError('X and Y must be 2D arrays')
    if X.shape[0] != Y.shape[0]:
        raise ValueError('X and Y row count mismatch')
    if X.shape[0] < 3:
        raise ValueError('need at least 3 rows')

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)
    Xc = X - x_mean
    Yc = Y - y_mean

    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    r = min(max(int(rank), 1), vt.shape[0])
    v_r = vt[:r].astype(np.float32)
    z = Xc @ v_r.T

    a = z.T @ z
    a.flat[:: a.shape[0] + 1] += float(max(alpha, 1e-8))
    coef = np.linalg.solve(a, z.T @ Yc).astype(np.float32)

    return ReplogleTransferModel(
        x_mean=x_mean.astype(np.float32),
        y_mean=y_mean.astype(np.float32),
        v_r=v_r,
        coef=coef,
    )


def predict_replogle_transfer(model: ReplogleTransferModel, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    single = X.ndim == 1
    if single:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError('X must be 1D or 2D')
    z = (X - model.x_mean) @ model.v_r.T
    out = z @ model.coef + model.y_mean
    return out[0] if single else out
