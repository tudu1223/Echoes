"""Analytic diffusion model (RWR) with context-aware pruning."""
from __future__ import annotations

from typing import Iterable, Tuple, Optional

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla


def build_grn_adjacency(
    prior_edges: Optional[Iterable[Tuple[int, int, float]]],
    n_genes: int,
    expr_mask: np.ndarray | None = None,
    corr_mask: np.ndarray | None = None,
    dense_adj: np.ndarray | None = None,
) -> sparse.csr_matrix:
    """Build a weighted adjacency matrix with optional pruning masks.

    prior_edges: (src_idx, tgt_idx, weight)
    expr_mask: optional multiplicative mask per edge (n_genes x n_genes) or per gene.
    corr_mask: optional multiplicative mask per edge (n_genes x n_genes).
    dense_adj: optional dense adjacency; if provided, prior_edges are ignored.
    """
    if dense_adj is not None:
        A = sparse.csr_matrix(dense_adj)
    else:
        rows, cols, data = [], [], []
        if prior_edges is None:
            raise ValueError('either dense_adj or prior_edges must be provided')
        for src, tgt, w in prior_edges:
            rows.append(src)
            cols.append(tgt)
            data.append(w)
        A = sparse.csr_matrix((data, (rows, cols)), shape=(n_genes, n_genes))

    if expr_mask is not None:
        if expr_mask.ndim == 1:
            A = A.multiply(expr_mask[:, None])
            A = A.multiply(expr_mask[None, :])
        else:
            A = A.multiply(expr_mask)

    if corr_mask is not None:
        A = A.multiply(corr_mask)

    # Row-normalize to stochastic
    row_sum = np.array(A.sum(axis=1)).flatten()
    row_sum[row_sum == 0] = 1.0
    inv = 1.0 / row_sum
    A = sparse.diags(inv) @ A
    return A.tocsr()


def diffuse(A: sparse.csr_matrix, y_init: np.ndarray, alpha: float) -> np.ndarray:
    """Random Walk with Restart diffusion.

    F = (1 - alpha) * (I - alpha A)^(-1) * y_init
    """
    n = A.shape[0]
    I = sparse.identity(n, format='csr')
    M = I - (alpha * A)
    f = spla.spsolve(M, y_init)
    return (1.0 - alpha) * f
