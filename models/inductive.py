"""Inductive low-rank regression for perturbation-to-expression mapping."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class InductiveLowRankRegressor:
    x_mean: np.ndarray
    y_mean: np.ndarray
    v_r: np.ndarray
    coef_latent: np.ndarray
    coef_direct: np.ndarray | None
    direct_blend: float


def _ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    d = X.shape[1]
    xtx = X.T @ X
    xtx.flat[:: d + 1] += float(max(alpha, 1e-8))
    xty = X.T @ Y
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def fit_inductive_low_rank(
    X: np.ndarray,
    Y: np.ndarray,
    rank: int = 24,
    alpha_latent: float = 8.0,
    alpha_direct: float = 24.0,
    direct_blend: float = 0.2,
) -> InductiveLowRankRegressor:
    """Fit an inductive low-rank regressor.

    X: (n_pert, d_embed), perturbation features (e.g., target-gene embeddings)
    Y: (n_pert, n_genes), perturbation deltas
    """
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError('X and Y must be 2D arrays')
    if X.shape[0] != Y.shape[0]:
        raise ValueError('X and Y row count mismatch')
    if X.shape[0] < 2:
        raise ValueError('need at least 2 samples to fit inductive regressor')

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)
    Xc = X - x_mean
    Yc = Y - y_mean

    max_rank = min(max(int(rank), 1), Y.shape[0] - 1, Y.shape[1])
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    v_r = vt[:max_rank].astype(np.float32)
    latent_targets = Yc @ v_r.T

    coef_latent = _ridge_fit(Xc, latent_targets, alpha_latent).astype(np.float32)

    blend = float(np.clip(direct_blend, 0.0, 1.0))
    coef_direct = None
    if blend > 0:
        coef_direct = _ridge_fit(Xc, Yc, alpha_direct).astype(np.float32)

    return InductiveLowRankRegressor(
        x_mean=x_mean.astype(np.float32),
        y_mean=y_mean.astype(np.float32),
        v_r=v_r,
        coef_latent=coef_latent,
        coef_direct=coef_direct,
        direct_blend=blend,
    )


def predict_inductive(model: InductiveLowRankRegressor, X: np.ndarray) -> np.ndarray:
    """Predict expression deltas from perturbation features."""
    X = np.asarray(X, dtype=np.float32)
    single = X.ndim == 1
    if single:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError('X must be 1D or 2D')

    Xc = X - model.x_mean
    latent = Xc @ model.coef_latent
    y_low_rank = latent @ model.v_r + model.y_mean

    if model.coef_direct is None or model.direct_blend <= 0:
        out = y_low_rank
    else:
        y_direct = Xc @ model.coef_direct + model.y_mean
        w = float(model.direct_blend)
        out = (1.0 - w) * y_low_rank + w * y_direct

    return out[0] if single else out
