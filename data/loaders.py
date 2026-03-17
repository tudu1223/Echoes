"""Data loading utilities for Echoes of Silenced Genes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass
class TrainingTable:
    pert_ids: List[str]
    genes: List[str]
    y_delta: np.ndarray
    w: np.ndarray
    baseline_wmae: np.ndarray


@dataclass
class MeansTable:
    pert_symbols: List[str]
    genes: List[str]
    means: np.ndarray


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return pd.read_csv(path)


def load_training_table(path: str | Path = 'training_data_ground_truth_table.csv') -> TrainingTable:
    df = _read_csv(Path(path))
    if 'pert_id' not in df.columns:
        raise ValueError('pert_id column missing')
    if 'baseline_wmae' not in df.columns:
        raise ValueError('baseline_wmae column missing')

    pert_ids = df['pert_id'].astype(str).tolist()

    w_cols = [c for c in df.columns if c.startswith('w_')]
    gene_cols = [c for c in df.columns if c not in w_cols and c not in ['pert_id', 'baseline_wmae']]

    # Ensure weight columns match gene columns order
    w_map = {c[2:]: c for c in w_cols}  # strip 'w_'
    missing_w = [g for g in gene_cols if g not in w_map]
    if missing_w:
        raise ValueError(f'missing weight columns for genes: {missing_w[:5]}')

    w_cols_ordered = [w_map[g] for g in gene_cols]

    y_delta = df[gene_cols].to_numpy(dtype=np.float32)
    w = df[w_cols_ordered].to_numpy(dtype=np.float32)
    baseline_wmae = df['baseline_wmae'].to_numpy(dtype=np.float32)

    return TrainingTable(pert_ids=pert_ids, genes=gene_cols, y_delta=y_delta, w=w, baseline_wmae=baseline_wmae)


def load_means(path: str | Path = 'training_data_means.csv') -> MeansTable:
    df = _read_csv(Path(path))
    if 'pert_symbol' not in df.columns:
        raise ValueError('pert_symbol column missing')

    pert_symbols = df['pert_symbol'].astype(str).tolist()
    gene_cols = [c for c in df.columns if c != 'pert_symbol']
    means = df[gene_cols].to_numpy(dtype=np.float32)

    return MeansTable(pert_symbols=pert_symbols, genes=gene_cols, means=means)


def load_validation_ids(path: str | Path = 'pert_ids_val.csv') -> Tuple[List[str], List[str]]:
    df = _read_csv(Path(path))
    for col in ['pert_id', 'pert']:
        if col not in df.columns:
            raise ValueError(f'{col} column missing')
    return df['pert_id'].astype(str).tolist(), df['pert'].astype(str).tolist()


def load_baseline(path: str | Path = 'sample_submission.csv') -> Tuple[List[str], np.ndarray]:
    df = _read_csv(Path(path))
    if 'pert_id' not in df.columns:
        raise ValueError('pert_id column missing')

    gene_cols = [c for c in df.columns if c != 'pert_id']
    # Baseline is identical for all rows; take the first row
    baseline = df.loc[0, gene_cols].to_numpy(dtype=np.float32)
    return gene_cols, baseline


def load_replogle_fingerprints(
    genes: List[str],
    path: str | Path = 'data/external/tier1/replogle_fingerprints.npz',
) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None

    data = np.load(p, allow_pickle=True)
    replogle_genes = list(data['genes'])

    if 'fp_matrix' in data and 'fp_gene_idxs' in data:
        fp_matrix = data['fp_matrix'].astype(np.float32)
        fp_gene_idxs = data['fp_gene_idxs'].astype(np.int32)
        fp_index = np.full(len(genes), -1, dtype=np.int32)
        for i, gi in enumerate(fp_gene_idxs):
            fp_index[int(gi)] = i
        return {'matrix': fp_matrix, 'index': fp_index}

    effects = data['effects'].astype(np.float32)
    avail = data.get('avail_mask')

    if replogle_genes != list(genes):
        gmap = {g: i for i, g in enumerate(replogle_genes)}
        n = len(genes)
        aligned = np.full((n, n), np.nan, dtype=np.float32)
        aligned_avail = np.zeros(n, dtype=bool)
        for i, g in enumerate(genes):
            if g in gmap:
                aligned[i] = effects[gmap[g]]
                if avail is not None:
                    aligned_avail[i] = bool(avail[gmap[g]])
        effects = aligned
        avail = aligned_avail

    if avail is None:
        avail = np.ones(effects.shape[0], dtype=bool)

    fp_index = np.full(len(genes), -1, dtype=np.int32)
    for i, ok in enumerate(avail):
        if ok:
            fp_index[i] = i

    return {'matrix': effects, 'index': fp_index}


def load_prior_edges(path: str | Path = 'reports/prior_edges.npy') -> Optional[np.ndarray]:
    p = Path(path)
    if not p.exists():
        return None
    edges = np.load(p)
    if edges.ndim != 2 or edges.shape[1] != 3:
        raise ValueError(f'Invalid prior edges shape: {edges.shape}')
    return edges.astype(np.float32)


def load_expression_mask(genes: List[str],
                         expr_csv: str | Path = 'reports/gene_expression.csv',
                         mask_npy: str | Path = 'reports/expression_mask.npy') -> Optional[np.ndarray]:
    """Load and align expression mask to the provided gene list.

    Prefer gene_expression.csv (with gene names) to ensure alignment.
    Falls back to expression_mask.npy only if its length matches genes.
    """
    expr_csv = Path(expr_csv)
    if expr_csv.exists():
        df = pd.read_csv(expr_csv)
        if 'gene' not in df.columns or 'expressed' not in df.columns:
            raise ValueError('gene_expression.csv missing required columns')
        gene_to_expr = dict(zip(df['gene'].astype(str), df['expressed'].astype(int)))
        return np.array([gene_to_expr.get(g, 0) for g in genes], dtype=np.float32)

    mask_npy = Path(mask_npy)
    if not mask_npy.exists():
        return None
    mask = np.load(mask_npy)
    if mask.ndim != 1:
        raise ValueError(f'Invalid expression mask shape: {mask.shape}')
    if mask.shape[0] != len(genes):
        raise ValueError('expression_mask.npy length does not match provided genes')
    return mask.astype(np.float32)


def load_corr_mask(path: str | Path = 'reports/corr_mask.npy') -> Optional[np.ndarray]:
    p = Path(path)
    if not p.exists():
        return None
    mask = np.load(p)
    if mask.ndim != 2:
        raise ValueError(f'Invalid corr mask shape: {mask.shape}')
    return mask.astype(np.float32)
