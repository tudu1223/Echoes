"""Metric implementation aligned with competition definitions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# Metric Deep Dive specifies smoothstep gates at 0.3 and 0.7.
# Override via args if official constants differ.
GATE_A: Optional[float] = 0.3
GATE_B: Optional[float] = 0.7


def smoothstep(x: np.ndarray, a: float, b: float) -> np.ndarray:
    if a >= b:
        raise ValueError('smoothstep requires a < b')
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_wmae(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    if y_true.shape != y_pred.shape or y_true.shape != w.shape:
        raise ValueError('shape mismatch for WMAE')
    n = y_true.shape[0]
    return float(np.sum(w * np.abs(y_true - y_pred)) / n)


def compute_wmae_ratio(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray, baseline_wmae: float) -> float:
    model_wmae = compute_wmae(y_true, y_pred, w)
    if model_wmae <= 0:
        return 5.0
    return float(min(baseline_wmae / model_wmae, 5.0))


def compute_wcos(y_true_concat: np.ndarray, y_pred_concat: np.ndarray, gate_a: Optional[float] = None, gate_b: Optional[float] = None) -> float:
    if y_true_concat.shape != y_pred_concat.shape:
        raise ValueError('shape mismatch for Wcos')
    a = GATE_A if gate_a is None else gate_a
    b = GATE_B if gate_b is None else gate_b
    if a is None or b is None:
        raise ValueError('GATE_A and GATE_B must be set to official constants')

    g = smoothstep(np.abs(y_true_concat), a, b)
    w = g

    num = float(np.sum(w * y_true_concat * y_pred_concat))
    den = float(np.sqrt(np.sum(w * y_true_concat * y_true_concat)) * np.sqrt(np.sum(w * y_pred_concat * y_pred_concat)))
    if den == 0:
        return 0.0
    return num / den


def compute_score(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray, baseline_wmae: np.ndarray, gate_a: Optional[float] = None, gate_b: Optional[float] = None) -> float:
    if y_true.shape != y_pred.shape or y_true.shape != w.shape:
        raise ValueError('shape mismatch in compute_score')
    ratios = [compute_wmae_ratio(y_true[i], y_pred[i], w[i], float(baseline_wmae[i])) for i in range(y_true.shape[0])]
    wcos = compute_wcos(y_true.reshape(-1), y_pred.reshape(-1), gate_a=gate_a, gate_b=gate_b)
    return float(np.mean(ratios) * wcos)
