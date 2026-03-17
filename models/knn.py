"""KNN model using functional distance and embeddings."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

ExternalEffects = Dict[str, np.ndarray]


def build_gene_embedding(features: Dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate feature blocks into a single embedding matrix.

    features: mapping of feature_name -> (n_genes, d_i)
    """
    blocks = [v for _, v in features.items()]
    if not blocks:
        raise ValueError('no feature blocks provided')
    return np.concatenate(blocks, axis=1)


def _pearson_distance_matrix(target_vec: np.ndarray, ref_mat: np.ndarray) -> np.ndarray:
    """Compute 1 - Pearson correlation between target and each row in ref_mat."""
    target = target_vec - target_vec.mean()
    ref = ref_mat - ref_mat.mean(axis=1, keepdims=True)
    num = ref @ target
    den = np.linalg.norm(ref, axis=1) * np.linalg.norm(target)
    den[den == 0] = 1.0
    corr = num / den
    return 1.0 - corr


def predict_knn(
    gene_idx: int,
    train_gene_idxs: np.ndarray,
    train_deltas: np.ndarray,
    embedding: np.ndarray,
    k: int = 10,
    dist: str = 'cosine',
    external_effects: Optional[ExternalEffects] = None,
) -> np.ndarray:
    """Predict delta using top-K nearest training perturbations.

    external_effects: optional dict with:
      - matrix: (n_fp, n_genes) fingerprint matrix
      - index: (n_genes,) mapping from gene_idx -> row in matrix, -1 if missing
    used to compute Pearson-based functional distance.
    """
    d = None
    if dist == 'pearson' and external_effects is not None:
        fp_matrix = external_effects['matrix']
        fp_index = external_effects['index']
        target_row = int(fp_index[gene_idx])
        if target_row >= 0:
            target_vec = fp_matrix[target_row]
            if np.std(target_vec) > 1e-6:
                ref_rows = fp_index[train_gene_idxs]
                valid_mask = ref_rows >= 0
                if np.any(valid_mask):
                    d = np.ones(len(train_gene_idxs), dtype=np.float32)
                    ref_mat = fp_matrix[ref_rows[valid_mask]]
                    d[valid_mask] = _pearson_distance_matrix(target_vec, ref_mat)

    if d is None:
        # cosine distance on embedding
        target = embedding[gene_idx]
        ref = embedding[train_gene_idxs]
        num = ref @ target
        den = np.linalg.norm(ref, axis=1) * np.linalg.norm(target)
        den[den == 0] = 1.0
        cos = num / den
        d = 1.0 - cos

    k = min(k, len(train_gene_idxs))
    idx = np.argpartition(d, k - 1)[:k]
    weights = np.exp(-d[idx])
    weights = weights / weights.sum()
    return np.average(train_deltas[idx], axis=0, weights=weights)
