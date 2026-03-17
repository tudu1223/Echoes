"""Stacking ensemble and risk-stratified gating."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

try:
    from sklearn.linear_model import Ridge
except Exception:  # pragma: no cover
    Ridge = None


def fit_stacker(X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    if Ridge is None:
        # fallback: closed-form ridge
        XtX = X.T @ X
        XtX += alpha * np.eye(X.shape[1])
        w = np.linalg.solve(XtX, X.T @ y)
        return w
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X, y)
    return model


def predict_stacker(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, 'predict'):
        return model.predict(X)
    return X @ model


def apply_gating(
    pred: np.ndarray,
    baseline: np.ndarray,
    confidence: np.ndarray,
    safe_mask: np.ndarray,
    volatile_mask: np.ndarray,
    tau: float,
    lam: float,
    amplify: float = 1.1,
    disable_gating_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Risk-stratified gating with conservative fallback."""
    out = pred.copy()

    # Volatile genes: slight amplification
    out[volatile_mask] = out[volatile_mask] * amplify

    # General fallback
    low_conf = (~safe_mask) & (confidence < tau)
    if disable_gating_mask is not None:
        low_conf = low_conf & (~disable_gating_mask)
    out[low_conf] = lam * out[low_conf] + (1.0 - lam) * baseline[low_conf]

    return out


def apply_sparsity(pred: np.ndarray, threshold: float, eps: float = 0.01, sign_mask: np.ndarray | None = None) -> np.ndarray:
    """Zero-inflation with optional direction boosting."""
    out = pred.copy()
    small = np.abs(out) < threshold
    if sign_mask is not None:
        boost = small & sign_mask
        out[small & ~boost] = 0.0
        out[boost] = np.sign(out[boost]) * eps
    else:
        out[small] = 0.0
    return out


def predict_ensemble(
    pred: np.ndarray,
    baseline: np.ndarray,
    confidence: np.ndarray,
    risk_masks: Tuple[np.ndarray, np.ndarray],
    thresholds: Dict[str, float],
) -> np.ndarray:
    """Convenience wrapper for gating + sparsity post-processing."""
    safe_mask, volatile_mask = risk_masks
    gated = apply_gating(
        pred,
        baseline,
        confidence,
        safe_mask,
        volatile_mask,
        tau=thresholds.get('confidence_tau', 0.55),
        lam=thresholds.get('fallback_lambda', 0.6),
        amplify=thresholds.get('amplify', 1.1),
    )
    sign_mask = confidence > 0.5
    return apply_sparsity(gated, thresholds.get('sparsity_threshold', 0.02), sign_mask=sign_mask)
