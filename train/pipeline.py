"""Training/prediction pipeline utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import logging

import numpy as np
from scipy import sparse

from data.loaders import (
    load_training_table,
    load_baseline,
    load_prior_edges,
    load_replogle_fingerprints,
    load_expression_mask,
    load_corr_mask,
    TrainingTable,
)
from models.diffusion import build_grn_adjacency, diffuse
from models.knn import predict_knn
from models.ensemble import fit_stacker, predict_stacker, apply_gating, apply_sparsity


def load_gmt(path: str) -> dict:
    pathways = {}
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            for line in fh:
                parts = line.strip().split('\t')
                if len(parts) < 3:
                    continue
                name = parts[0]
                genes = [g for g in parts[2:] if g]
                pathways[name] = genes
    except FileNotFoundError:
        return {}
    return pathways


def build_gene_path_members(pathways: dict) -> dict:
    gene_to_members = {}
    for genes in pathways.values():
        gset = set(genes)
        for g in gset:
            if g not in gene_to_members:
                gene_to_members[g] = set()
            gene_to_members[g].update(gset)
    return gene_to_members


def pathway_prior(
    pert_gene: str,
    gene_to_members: dict,
    gene_map: dict,
    external_effects: dict | None,
) -> np.ndarray | None:
    if external_effects is None:
        return None
    members = gene_to_members.get(pert_gene)
    if not members:
        return None
    fp = external_effects['matrix']
    fp_index = external_effects['index']
    rows = []
    for g in members:
        gi = gene_map.get(g)
        if gi is None:
            continue
        row = int(fp_index[gi])
        if row >= 0:
            vec = fp[row]
            if np.isfinite(vec).any():
                rows.append(vec)
    if not rows:
        return None
    prior = np.nanmean(np.stack(rows, axis=0), axis=0)
    if not np.isfinite(prior).any():
        return None
    return np.nan_to_num(prior, nan=0.0)


def apply_direction_prior(
    pred: np.ndarray,
    prior: np.ndarray | None,
    strength: float = 0.0,
    min_abs: float = 0.0,
) -> np.ndarray:
    if prior is None or strength <= 0:
        return pred
    strength = float(np.clip(strength, 0.0, 1.0))
    sign = np.sign(prior)
    if min_abs > 0:
        mag = np.maximum(np.abs(pred), float(min_abs))
    else:
        mag = np.abs(pred)
    adjusted = np.where(sign == 0, pred, mag * sign)
    return (1.0 - strength) * pred + strength * adjusted


def compute_confidence(pred_a: np.ndarray, pred_b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Continuous confidence in [0, 1] based on sign agreement and magnitude similarity."""
    same_sign = (np.sign(pred_a) == np.sign(pred_b)).astype(np.float32)
    mag_min = np.minimum(np.abs(pred_a), np.abs(pred_b))
    mag_max = np.maximum(np.abs(pred_a), np.abs(pred_b))
    return same_sign * (mag_min / (mag_max + float(eps)))

logger = logging.getLogger(__name__)


@dataclass
class PipelineArtifacts:
    genes: list
    baseline: np.ndarray
    safe_mask: np.ndarray
    volatile_mask: np.ndarray
    embedding: np.ndarray
    adjacency: sparse.csr_matrix
    external_effects: Optional[dict]


def _compute_embedding(y: np.ndarray, n_components: int = 64) -> np.ndarray:
    """PCA on gene x perturbation matrix (simple, no external dependencies)."""
    # y: (n_pert, n_genes) -> transpose to (n_genes, n_pert)
    X = y.T
    X = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    k = min(n_components, U.shape[1])
    return U[:, :k] * S[:k]


def _compute_corr_adjacency(y: np.ndarray, corr_threshold: float = 0.2) -> np.ndarray:
    y_centered = y - y.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(y_centered, axis=0)
    denom[denom == 0] = 1.0
    corr = (y_centered.T @ y_centered) / (denom[:, None] * denom[None, :])
    adj = (np.abs(corr) >= corr_threshold).astype(np.float32) * np.abs(corr)
    np.fill_diagonal(adj, 0.0)
    return adj


def _risk_masks(y: np.ndarray, w: np.ndarray, baseline: np.ndarray, safe_q: float = 0.25, vol_q: float = 0.75) -> Tuple[np.ndarray, np.ndarray]:
    baseline_err = np.mean(w * np.abs(y - baseline[None, :]), axis=0)
    safe_thresh = float(np.quantile(baseline_err, safe_q))
    vol_thresh = float(np.quantile(baseline_err, vol_q))
    safe_mask = baseline_err <= safe_thresh
    volatile_mask = baseline_err >= vol_thresh
    return safe_mask, volatile_mask


def prepare_artifacts(
    corr_threshold: float = 0.2,
    n_components: int = 64,
    train_table: Optional[TrainingTable] = None,
    baseline_genes: Optional[list] = None,
    baseline: Optional[np.ndarray] = None,
    prior_edges: Optional[np.ndarray] = None,
    replogle_fingerprints_path: str | None = 'data/external/tier1/replogle_fingerprints.npz',
    external_embedding_path: str | None = None,
    concat_external_embedding: bool = False,
) -> PipelineArtifacts:
    train = train_table if train_table is not None else load_training_table()
    if baseline is None or baseline_genes is None:
        baseline_genes, baseline = load_baseline()
    genes = baseline_genes
    if genes != train.genes:
        raise ValueError('Gene order mismatch between training and baseline')

    logger.info('Preparing artifacts: embedding, adjacency, risk masks')
    embedding = _compute_embedding(train.y_delta, n_components=n_components)
    if external_embedding_path:
        from data.embeddings import load_embedding_file, align_embeddings, concat_embeddings
        try:
            ext_genes, ext_emb = load_embedding_file(external_embedding_path)
            ext_aligned = align_embeddings(genes, ext_genes, ext_emb, fill=0.0)
            if concat_external_embedding:
                embedding = concat_embeddings([embedding, ext_aligned])
            else:
                embedding = ext_aligned
            logger.info('Loaded external embedding: %s', external_embedding_path)
        except FileNotFoundError:
            logger.warning('External embedding not found: %s', external_embedding_path)
    corr_adj = _compute_corr_adjacency(train.y_delta, corr_threshold=corr_threshold)
    expr_mask = load_expression_mask(genes)
    corr_mask = load_corr_mask()
    if corr_mask is None:
        corr_mask = (corr_adj > 0).astype(np.float32)
    if prior_edges is None:
        prior_edges = load_prior_edges()
    if prior_edges is not None and len(prior_edges) > 0:
        adjacency = build_grn_adjacency(
            prior_edges=prior_edges,
            n_genes=len(genes),
            expr_mask=expr_mask,
            corr_mask=corr_mask,
        )
    else:
        adjacency = build_grn_adjacency(
            prior_edges=None,
            n_genes=len(genes),
            dense_adj=corr_adj,
        )
    safe_mask, volatile_mask = _risk_masks(train.y_delta, train.w, baseline)

    external_effects = None
    if replogle_fingerprints_path:
        candidates = [replogle_fingerprints_path, 'reports/replogle_fingerprints.npz']
        for path in candidates:
            loaded = load_replogle_fingerprints(genes, path)
            if loaded is not None:
                external_effects = loaded
                break

    return PipelineArtifacts(
        genes=genes,
        baseline=baseline,
        safe_mask=safe_mask,
        volatile_mask=volatile_mask,
        embedding=embedding,
        adjacency=adjacency,
        external_effects=external_effects,
    )


def gene_index_map(genes: list) -> dict:
    return {g: i for i, g in enumerate(genes)}


def predict_for_gene(
    gene_idx: int,
    train_gene_idxs: np.ndarray,
    train_deltas: np.ndarray,
    artifacts: PipelineArtifacts,
    alpha: float = 0.7,
    knn_k: int = 10,
    knn_dist: str = 'cosine',
    use_diffusion: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_genes = len(artifacts.genes)
    y_init = np.zeros(n_genes, dtype=np.float32)
    if 0 <= gene_idx < n_genes:
        y_init[gene_idx] = -1.0

    alpha = float(np.clip(alpha, 0.3, 0.9))

    # Diffusion using prebuilt GRN adjacency
    pred_diff = diffuse(artifacts.adjacency, y_init, alpha=alpha)

    # KNN
    pred_knn = predict_knn(
        gene_idx,
        train_gene_idxs,
        train_deltas,
        artifacts.embedding,
        k=knn_k,
        dist=knn_dist,
        external_effects=artifacts.external_effects,
    )

    # Baseline
    pred_base = artifacts.baseline

    return pred_diff, pred_knn, pred_base


def fit_global_stacker(preds: np.ndarray, y_true: np.ndarray):
    return fit_stacker(preds, y_true, alpha=1.0)


def predict_with_gating(
    pred_stack: np.ndarray,
    baseline: np.ndarray,
    ref: np.ndarray,
    confidence: np.ndarray,
    safe_mask: np.ndarray,
    volatile_mask: np.ndarray,
    tau: float = 0.55,
    lam: float = 0.6,
    amplify: float = 1.1,
    sparsity: float = 0.02,
    sparsity_eps: float = 0.01,
    sparsity_confidence_tau: float | None = None,
    sign_mask_tau: float = 0.5,
    disable_sparsity: bool = False,
    disable_gating_mask: np.ndarray | None = None,
    low_conf_ref_sign: bool = False,
    low_conf_min_abs: float = 0.0,
) -> np.ndarray:
    gated = apply_gating(
        pred_stack,
        baseline,
        confidence,
        safe_mask,
        volatile_mask,
        tau,
        lam,
        amplify,
        disable_gating_mask=disable_gating_mask,
    )
    if low_conf_ref_sign:
        low_conf = (~safe_mask) & (confidence < tau)
        if disable_gating_mask is not None:
            low_conf = low_conf & (~disable_gating_mask)
        if np.any(low_conf):
            ref_sign = np.sign(ref)
            mag = np.maximum(np.abs(gated), float(low_conf_min_abs))
            gated = gated.copy()
            gated[low_conf] = np.where(ref_sign[low_conf] == 0, gated[low_conf], mag[low_conf] * ref_sign[low_conf])
    sign_mask = confidence >= float(sign_mask_tau)
    if disable_sparsity:
        return gated
    if sparsity_confidence_tau is None:
        return apply_sparsity(gated, sparsity, eps=sparsity_eps, sign_mask=sign_mask)
    out = gated.copy()
    low = confidence < sparsity_confidence_tau
    if np.any(low):
        out[low] = apply_sparsity(out[low], sparsity, eps=sparsity_eps, sign_mask=sign_mask[low])
    return out


def blend_gears_low_conf(
    pred: np.ndarray,
    gears: np.ndarray | None,
    confidence: np.ndarray,
    tau: float,
    weight: float = 0.5,
) -> np.ndarray:
    if gears is None:
        return pred
    w = np.clip((tau - confidence) / max(tau, 1e-6), 0.0, 1.0) * float(weight)
    return (1.0 - w) * pred + w * gears
