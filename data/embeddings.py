"""Embedding loading and alignment utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


def load_competition_genes(path: str = 'training_data_means.csv') -> List[str]:
    df = pd.read_csv(path)
    return [c for c in df.columns if c != 'pert_symbol']


def _load_npz(path: Path) -> Tuple[List[str], np.ndarray]:
    data = np.load(path, allow_pickle=True)
    genes = [str(g) for g in data['genes']]
    if 'embedding' in data:
        emb = data['embedding']
    elif 'matrix' in data:
        emb = data['matrix']
    else:
        raise ValueError(f'NPZ missing embedding/matrix: {path}')
    return genes, emb.astype(np.float32)


def _load_csv(path: Path) -> Tuple[List[str], np.ndarray]:
    df = pd.read_csv(path)
    if 'gene' in df.columns:
        genes = df['gene'].astype(str).tolist()
        emb = df.drop(columns=['gene']).to_numpy(dtype=np.float32)
        return genes, emb
    if df.shape[1] < 2:
        raise ValueError(f'CSV missing embedding columns: {path}')
    genes = df.iloc[:, 0].astype(str).tolist()
    emb = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    return genes, emb


def load_embedding_file(path: str | Path) -> Tuple[List[str], np.ndarray]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if p.suffix == '.npz':
        return _load_npz(p)
    if p.suffix == '.csv':
        return _load_csv(p)
    raise ValueError(f'Unsupported embedding file type: {p.suffix}')


def align_embeddings(
    genes: List[str],
    emb_genes: List[str],
    emb: np.ndarray,
    fill: float = 0.0,
) -> np.ndarray:
    dim = int(emb.shape[1])
    out = np.full((len(genes), dim), fill, dtype=np.float32)
    gmap = {g: i for i, g in enumerate(emb_genes)}
    for i, g in enumerate(genes):
        j = gmap.get(g)
        if j is not None:
            out[i] = emb[j]
    return out


def concat_embeddings(blocks: List[np.ndarray]) -> np.ndarray:
    blocks = [b for b in blocks if b is not None and b.size > 0]
    if not blocks:
        raise ValueError('No embedding blocks to concatenate')
    return np.concatenate(blocks, axis=1).astype(np.float32)


def save_embedding(path: str | Path, genes: List[str], embedding: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, genes=np.array(genes), embedding=embedding.astype(np.float32))

