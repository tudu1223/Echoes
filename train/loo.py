"""Leave-one-out evaluation with diffusion + KNN + stacking."""
from __future__ import annotations

from typing import Dict

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data.loaders import load_training_table, load_baseline, TrainingTable
from metrics.score import compute_score, compute_wmae_ratio, compute_wcos
from models.inductive import fit_inductive_low_rank, predict_inductive
from models.replogle_transfer import fit_replogle_transfer, predict_replogle_transfer
from train.pipeline import (
    prepare_artifacts,
    predict_for_gene,
    fit_global_stacker,
    gene_index_map,
    predict_with_gating,
    load_gmt,
    build_gene_path_members,
    pathway_prior,
    apply_direction_prior,
    blend_gears_low_conf,
    compute_confidence,
)

logger = logging.getLogger(__name__)

def _load_gears_predictions(path: str):
    data = np.load(path, allow_pickle=True)
    genes = [str(g) for g in data['genes']]
    train_ids = [str(p) for p in data.get('train_pert_ids', [])]
    train_pred = data.get('train_pred')
    if train_pred is not None:
        train_pred = train_pred.astype(np.float32)
    return {
        'genes': genes,
        'train_ids': train_ids,
        'train_pred': train_pred,
    }

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.dot(a, b))
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0.0:
        return 0.0
    return num / den


def _blend_with_inductive(
    pred: np.ndarray,
    inductive: np.ndarray | None,
    ref: np.ndarray,
    base_weight: float,
    min_ref_cos: float,
) -> np.ndarray:
    if inductive is None or base_weight <= 0:
        return pred
    cos_ref = _cosine(inductive, ref)
    if cos_ref <= min_ref_cos:
        return pred
    if min_ref_cos >= 0.999:
        trust = base_weight
    else:
        trust = base_weight * min((cos_ref - min_ref_cos) / (1.0 - min_ref_cos), 1.0)
    trust = float(np.clip(trust, 0.0, 1.0))
    return (1.0 - trust) * pred + trust * inductive

def run_loo(config: Dict) -> Dict:
    if not isinstance(config, dict):
        raise TypeError('config must be a dict')
    data = load_training_table()
    baseline_genes, baseline = load_baseline()
    if baseline_genes != data.genes:
        raise ValueError('Gene order mismatch between training and baseline')

    n_pert, _ = data.y_delta.shape
    gene_map = gene_index_map(data.genes)
    pert_gene_idx = np.array([gene_map.get(pid, 0) for pid in data.pert_ids], dtype=np.int32)

    eval_indices: np.ndarray
    eval_pert_ids = [str(pid) for pid in config.get('eval_pert_ids', [])]
    if eval_pert_ids:
        id_to_idx = {pid: i for i, pid in enumerate(data.pert_ids)}
        missing = [pid for pid in eval_pert_ids if pid not in id_to_idx]
        if missing:
            logger.warning('Ignoring %s unknown eval_pert_ids, e.g. %s', len(missing), missing[:3])
        eval_idx_list = []
        seen_idx = set()
        for pid in eval_pert_ids:
            idx = id_to_idx.get(pid)
            if idx is None or idx in seen_idx:
                continue
            seen_idx.add(idx)
            eval_idx_list.append(int(idx))
        eval_indices = np.array(eval_idx_list, dtype=np.int32)
    else:
        max_eval_folds = config.get('max_eval_folds')
        if max_eval_folds is not None and 0 < int(max_eval_folds) < n_pert:
            rng = np.random.default_rng(int(config.get('eval_seed', 42)))
            eval_indices = np.sort(rng.choice(n_pert, size=int(max_eval_folds), replace=False)).astype(np.int32)
        else:
            eval_indices = np.arange(n_pert, dtype=np.int32)
    if eval_indices.size == 0:
        raise ValueError('No valid folds selected for evaluation')

    preds = np.zeros((int(eval_indices.size), data.y_delta.shape[1]), dtype=np.float32)
    records = []
    alpha = config.get('alpha', 0.7)
    knn_k = config.get('knn_k', 10)
    knn_dist = config.get('knn_dist')
    replogle_path = config.get('replogle_fingerprints', 'data/external/tier1/replogle_fingerprints.npz')
    external_embedding_path = config.get('external_embedding_path')
    concat_external_embedding = bool(config.get('concat_external_embedding', False))
    gears_predictions_path = config.get('gears_predictions_path')
    force_lock_perts = set(config.get('force_lock_perts', []))
    force_ref_perts = set(config.get('force_ref_perts', []))
    ref_mix_perts = config.get('ref_mix_perts', {})
    force_output_ref_perts = set(config.get('force_output_ref_perts', []))
    force_output_mode_perts = config.get('force_output_mode_perts', {})
    force_output_pathway_perts = set(config.get('force_output_pathway_perts', []))
    pathway_gmt = config.get('pathway_gmt', 'data/external/tier2/msigdb/h.all.v2026.1.Hs.symbols.gmt')
    pathways = load_gmt(pathway_gmt)
    gene_path_members = build_gene_path_members(pathways) if pathways else {}
    disable_sparsity_perts = set(config.get('disable_sparsity_perts', []))
    disable_direction_lock_perts = set(config.get('disable_direction_lock_perts', []))
    direction_lock_mix_weight = float(config.get('direction_lock_mix_weight', 0.8))
    disable_gating_genes = set(config.get('disable_gating_genes', []))
    auto_disable_gating_genes = bool(config.get('auto_disable_gating_genes', True))
    direction_prior_mode = config.get('direction_prior_mode', 'none')
    direction_prior_strength = float(config.get('direction_prior_strength', 0.0))
    direction_prior_min_abs = float(config.get('direction_prior_min_abs', 0.0))
    direction_prior_perts = set(config.get('direction_prior_perts', []))
    direction_prior_exclude_perts = set(config.get('direction_prior_exclude_perts', []))
    direction_prior_strength_perts = config.get('direction_prior_strength_perts', {})
    gene_scale_enabled = bool(config.get('gene_scale', False))
    gene_scale_clip = float(config.get('gene_scale_clip', 2.0))
    gears_blend_low_conf = bool(config.get('gears_blend_low_conf', False))
    gears_blend_weight = float(config.get('gears_blend_weight', 0.5))
    clip_pred = bool(config.get('clip_pred', False))
    clip_expand = float(config.get('clip_expand', 1.0))
    inductive_enabled = bool(config.get('inductive_enabled', False))
    inductive_rank = int(config.get('inductive_rank', 24))
    inductive_alpha_latent = float(config.get('inductive_alpha_latent', 8.0))
    inductive_alpha_direct = float(config.get('inductive_alpha_direct', 24.0))
    inductive_direct_blend = float(config.get('inductive_direct_blend', 0.2))
    inductive_blend = float(config.get('inductive_blend', 0.15))
    inductive_min_ref_cos = float(config.get('inductive_min_ref_cos', 0.05))
    replogle_transfer_enabled = bool(config.get('replogle_transfer_enabled', False))
    replogle_transfer_rank = int(config.get('replogle_transfer_rank', 20))
    replogle_transfer_alpha = float(config.get('replogle_transfer_alpha', 5.0))
    replogle_transfer_min_train = int(config.get('replogle_transfer_min_train', 15))
    replogle_transfer_blend = float(config.get('replogle_transfer_blend', 0.25))
    replogle_transfer_min_ref_cos = float(config.get('replogle_transfer_min_ref_cos', 0.05))

    gears_data = None
    if gears_predictions_path:
        try:
            gears_data = _load_gears_predictions(gears_predictions_path)
            if gears_data['genes'] != data.genes:
                logger.warning('GEARS genes mismatch, skipping GEARS predictions')
                gears_data = None
        except FileNotFoundError:
            logger.warning('GEARS predictions not found: %s', gears_predictions_path)

    gears_map = {}
    if gears_data and gears_data['train_pred'] is not None:
        for idx, pid in enumerate(gears_data['train_ids']):
            gears_map[pid] = gears_data['train_pred'][idx]

    for fold_pos, i in enumerate(eval_indices):
        logger.info('LOO fold %s/%s (pert_idx=%s)', fold_pos + 1, int(eval_indices.size), int(i))
        mask = np.ones(n_pert, dtype=bool)
        mask[i] = False

        train_table = TrainingTable(
            pert_ids=[data.pert_ids[j] for j in range(n_pert) if mask[j]],
            genes=data.genes,
            y_delta=data.y_delta[mask],
            w=data.w[mask],
            baseline_wmae=data.baseline_wmae[mask],
        )
        clip_min = clip_max = None
        if clip_pred:
            min_vals = train_table.y_delta.min(axis=0)
            max_vals = train_table.y_delta.max(axis=0)
            clip_min = min_vals * clip_expand
            clip_max = max_vals * clip_expand

        artifacts = prepare_artifacts(
            corr_threshold=config.get('corr_threshold', 0.2),
            n_components=config.get('embedding_dim', 64),
            train_table=train_table,
            baseline_genes=baseline_genes,
            baseline=baseline,
            replogle_fingerprints_path=replogle_path,
            external_embedding_path=external_embedding_path,
            concat_external_embedding=concat_external_embedding,
        )
        dist_mode = knn_dist or ('pearson' if artifacts.external_effects is not None else 'cosine')

        train_gene_idxs = pert_gene_idx[mask]
        n_train = train_table.y_delta.shape[0]
        inductive_model = None
        if inductive_enabled:
            X_ind = artifacts.embedding[train_gene_idxs]
            inductive_model = fit_inductive_low_rank(
                X_ind,
                train_table.y_delta,
                rank=inductive_rank,
                alpha_latent=inductive_alpha_latent,
                alpha_direct=inductive_alpha_direct,
                direct_blend=inductive_direct_blend,
            )
        replogle_transfer_model = None
        fp_matrix = None
        fp_index = None
        if replogle_transfer_enabled and artifacts.external_effects is not None:
            fp_matrix = artifacts.external_effects['matrix']
            fp_index = artifacts.external_effects['index']
            train_rows = fp_index[train_gene_idxs]
            valid_train = train_rows >= 0
            if int(valid_train.sum()) >= replogle_transfer_min_train:
                X_ext = np.nan_to_num(fp_matrix[train_rows[valid_train]], nan=0.0)
                Y_ext = train_table.y_delta[valid_train]
                replogle_transfer_model = fit_replogle_transfer(
                    X_ext,
                    Y_ext,
                    rank=replogle_transfer_rank,
                    alpha=replogle_transfer_alpha,
                )

        pred_diff = np.zeros_like(train_table.y_delta)
        pred_knn = np.zeros_like(train_table.y_delta)
        pred_base = np.tile(artifacts.baseline, (n_train, 1))
        pred_gears = np.zeros_like(train_table.y_delta)

        for j in range(n_train):
            gene_idx = int(train_gene_idxs[j])
            if n_train > 1:
                knn_train_idxs = np.delete(train_gene_idxs, j)
                knn_deltas = np.delete(train_table.y_delta, j, axis=0)
            else:
                knn_train_idxs = train_gene_idxs
                knn_deltas = train_table.y_delta

            d, k, _ = predict_for_gene(
                gene_idx,
                knn_train_idxs,
                knn_deltas,
                artifacts,
                alpha=alpha,
                knn_k=knn_k,
                knn_dist=dist_mode,
            )
            pred_diff[j] = d
            pred_knn[j] = k
            if gears_map:
                pred_gears[j] = gears_map.get(train_table.pert_ids[j], 0.0)

        disable_gating_mask = None
        if auto_disable_gating_genes:
            confidence_mat = compute_confidence(pred_diff, pred_knn)
            low_conf = (~artifacts.safe_mask) & (confidence_mat < config.get('confidence_tau', 0.55))
            disable_gating_mask = low_conf.all(axis=0)
        if disable_gating_genes:
            gene_mask = np.array([g in disable_gating_genes for g in data.genes], dtype=bool)
            disable_gating_mask = gene_mask if disable_gating_mask is None else (disable_gating_mask | gene_mask)

        if gears_map:
            X = np.stack([
                pred_diff.reshape(-1),
                pred_knn.reshape(-1),
                pred_base.reshape(-1),
                pred_gears.reshape(-1),
            ], axis=1)
        else:
            X = np.stack([pred_diff.reshape(-1), pred_knn.reshape(-1), pred_base.reshape(-1)], axis=1)
        y = train_table.y_delta.reshape(-1)
        stacker = fit_global_stacker(X, y)
        gene_scale = None
        if gene_scale_enabled:
            pred_stack_train = stacker.predict(X) if hasattr(stacker, 'predict') else X @ stacker
            pred_stack_train = pred_stack_train.reshape(train_table.y_delta.shape)
            scales = []
            for g in range(pred_stack_train.shape[1]):
                denom = pred_stack_train[:, g]
                mask = np.abs(denom) > 1e-6
                if not np.any(mask):
                    scales.append(1.0)
                    continue
                ratio = train_table.y_delta[mask, g] / denom[mask]
                s = float(np.median(ratio))
                scales.append(s)
            gene_scale = np.clip(np.array(scales, dtype=np.float32), 1.0 / gene_scale_clip, gene_scale_clip)

        gene_idx = int(pert_gene_idx[i])
        d, k, _ = predict_for_gene(
            gene_idx,
            train_gene_idxs,
            train_table.y_delta,
            artifacts,
            alpha=alpha,
            knn_k=knn_k,
            knn_dist=dist_mode,
        )
        gears_vec = None
        if gears_map:
            gears_vec = gears_map.get(data.pert_ids[i], 0.0)
            Xp = np.stack([d, k, artifacts.baseline, gears_vec], axis=1)
        else:
            Xp = np.stack([d, k, artifacts.baseline], axis=1)
        pred_stack = stacker.predict(Xp) if hasattr(stacker, 'predict') else Xp @ stacker
        if gene_scale is not None:
            pred_stack = pred_stack * gene_scale

        ref = d + k
        if inductive_model is not None:
            pred_inductive = predict_inductive(inductive_model, artifacts.embedding[gene_idx]).astype(np.float32)
            pred_stack = _blend_with_inductive(
                pred_stack,
                pred_inductive,
                ref,
                base_weight=inductive_blend,
                min_ref_cos=inductive_min_ref_cos,
            )
        if replogle_transfer_model is not None and fp_index is not None and fp_matrix is not None:
            row = int(fp_index[gene_idx])
            if row >= 0:
                x_ext = np.nan_to_num(fp_matrix[row], nan=0.0)
                pred_transfer = predict_replogle_transfer(replogle_transfer_model, x_ext).astype(np.float32)
                pred_stack = _blend_with_inductive(
                    pred_stack,
                    pred_transfer,
                    ref,
                    base_weight=replogle_transfer_blend,
                    min_ref_cos=replogle_transfer_min_ref_cos,
                )
        if data.pert_ids[i] in ref_mix_perts:
            w = float(ref_mix_perts[data.pert_ids[i]])
            w = min(max(w, 0.0), 1.0)
            pred_stack = w * ref + (1.0 - w) * pred_stack
        elif data.pert_ids[i] in force_ref_perts:
            pred_stack = ref
        elif data.pert_ids[i] in force_lock_perts:
            ref_sign = np.sign(ref)
            pred_stack = np.abs(pred_stack) * ref_sign

        if config.get('direction_lock', True) and (data.pert_ids[i] not in disable_direction_lock_perts):
            cos_ref = _cosine(pred_stack, ref)
            if cos_ref < 0:
                mode = config.get('direction_lock_mode_perts', {}).get(
                    data.pert_ids[i],
                    config.get('direction_lock_mode', 'blend'),
                )
                if mode == 'flip':
                    pred_stack = -pred_stack
                elif mode == 'ref':
                    pred_stack = ref
                elif mode == 'mix':
                    w = min(max(direction_lock_mix_weight, 0.0), 1.0)
                    pred_stack = w * ref + (1.0 - w) * pred_stack
                else:
                    pred_stack = 0.5 * pred_stack + 0.5 * ref

        pathway_ref = None
        if data.pert_ids[i] in force_output_pathway_perts or direction_prior_mode == 'pathway':
            pathway_ref = pathway_prior(data.pert_ids[i], gene_path_members, gene_map, artifacts.external_effects)

        confidence = compute_confidence(d, k)
        if gears_blend_low_conf:
            pred_stack = blend_gears_low_conf(
                pred_stack,
                gears_vec,
                confidence,
                tau=float(config.get('confidence_tau', 0.55)),
                weight=gears_blend_weight,
            )

        if direction_prior_mode != 'none' and direction_prior_strength > 0:
            if (not direction_prior_perts or data.pert_ids[i] in direction_prior_perts) and (
                data.pert_ids[i] not in direction_prior_exclude_perts
            ):
                per_strength = direction_prior_strength_perts.get(data.pert_ids[i], direction_prior_strength)
                prior = ref if direction_prior_mode == 'ref' else pathway_ref
                pred_stack = apply_direction_prior(
                    pred_stack,
                    prior,
                    strength=float(per_strength),
                    min_abs=direction_prior_min_abs,
                )

        mode = force_output_mode_perts.get(data.pert_ids[i])
        if data.pert_ids[i] in force_output_pathway_perts and pathway_ref is None:
            pathway_ref = pathway_prior(data.pert_ids[i], gene_path_members, gene_map, artifacts.external_effects)
        if mode == 'd':
            y_pred = d
        elif mode == 'k':
            y_pred = k
        elif pathway_ref is not None:
            y_pred = pathway_ref
        elif data.pert_ids[i] in force_output_ref_perts:
            y_pred = ref
        else:
            y_pred = predict_with_gating(
                pred_stack,
                artifacts.baseline,
                ref,
                confidence,
                artifacts.safe_mask,
                artifacts.volatile_mask,
                tau=config.get('confidence_tau', 0.55),
                lam=config.get('fallback_lambda', 0.6),
                amplify=config.get('amplify', 1.1),
                sparsity=config.get('sparsity_threshold', 0.02),
                sparsity_eps=config.get('sparsity_eps', 0.01),
                sign_mask_tau=config.get('sign_mask_tau', 0.5),
                disable_sparsity=(data.pert_ids[i] in disable_sparsity_perts),
                disable_gating_mask=disable_gating_mask,
                low_conf_ref_sign=bool(config.get('low_conf_ref_sign', False)),
                low_conf_min_abs=float(config.get('low_conf_min_abs', 0.0)),
            )
        if clip_min is not None:
            y_pred = np.clip(y_pred, clip_min, clip_max)

        preds[fold_pos] = y_pred

        ratio = compute_wmae_ratio(data.y_delta[i], y_pred, data.w[i], float(data.baseline_wmae[i]))
        wcos = compute_wcos(
            data.y_delta[i].reshape(-1),
            y_pred.reshape(-1),
            gate_a=config.get('gate_a'),
            gate_b=config.get('gate_b'),
        )
        records.append({'pert_id': data.pert_ids[i], 'score': float(ratio * wcos), 'wmae_ratio': ratio, 'wcos': wcos})

    overall_score = compute_score(
        data.y_delta[eval_indices],
        preds,
        data.w[eval_indices],
        data.baseline_wmae[eval_indices],
        gate_a=config.get('gate_a'),
        gate_b=config.get('gate_b'),
    )

    report_path = Path(config.get('report_path', Path('reports') / 'loo_scores.csv'))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(report_path, index=False)

    predictions_path = config.get('predictions_path')
    if predictions_path:
        predictions_path = Path(predictions_path)
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            predictions_path,
            pert_ids=np.array([data.pert_ids[int(i)] for i in eval_indices], dtype=object),
            genes=np.array(data.genes, dtype=object),
            preds=preds.astype(np.float32),
            y_true=data.y_delta[eval_indices].astype(np.float32),
            w=data.w[eval_indices].astype(np.float32),
            baseline_wmae=data.baseline_wmae[eval_indices].astype(np.float32),
        )

    return {
        'score': float(df['score'].mean()),
        'score_variance': float(df['score'].var(ddof=0)),
        'overall_score': float(overall_score),
        'n_pert': int(eval_indices.size),
        'n_pert_total': int(n_pert),
        'report': str(report_path),
    }
