"""Submission generation using pipeline artifacts.

Fills 120-row sample submission; overwrites val rows with predictions.
"""
from __future__ import annotations

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loaders import load_validation_ids, load_training_table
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


def _parse_value(raw: str):
    val = raw.strip()
    if not val:
        return None
    low = val.lower()
    if low in ('true', 'false'):
        return low == 'true'
    if val[0] in '[{':
        return json.loads(val)
    try:
        if '.' in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _load_config(path: str) -> dict:
    cfg = {}
    p = Path(path)
    if not p.exists():
        return cfg
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or ':' not in line:
            continue
        key, raw = line.split(':', 1)
        cfg[key.strip()] = _parse_value(raw)
    return cfg


def _load_gears_predictions(path: str):
    data = np.load(path, allow_pickle=True)
    genes = [str(g) for g in data['genes']]
    train_ids = [str(p) for p in data.get('train_pert_ids', [])]
    train_pred = data.get('train_pred')
    if train_pred is not None:
        train_pred = train_pred.astype(np.float32)
    val_ids = [str(p) for p in data.get('val_pert_ids', [])]
    val_pred = data.get('val_pred')
    if val_pred is not None:
        val_pred = val_pred.astype(np.float32)
    return {
        'genes': genes,
        'train_ids': train_ids,
        'train_pred': train_pred,
        'val_ids': val_ids,
        'val_pred': val_pred,
    }


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'configs/flip_best.yaml'
    pert_ids_path = sys.argv[2] if len(sys.argv) > 2 else None
    sample_submission_path = sys.argv[3] if len(sys.argv) > 3 else None
    training_table_path = sys.argv[4] if len(sys.argv) > 4 else None
    missing_proxy_path = sys.argv[5] if len(sys.argv) > 5 else None
    cfg = _load_config(config_path)
    pert_ids_path = pert_ids_path or cfg.get('pert_ids_path', 'pert_ids_val.csv')
    sample_submission_path = sample_submission_path or cfg.get('sample_submission_path', 'sample_submission.csv')
    training_table_path = training_table_path or cfg.get('training_table_path', 'training_data_ground_truth_table.csv')

    sample = pd.read_csv(sample_submission_path)
    pert_ids, pert_symbols = load_validation_ids(pert_ids_path)
    train = load_training_table(training_table_path)
    replogle_path = cfg.get('replogle_fingerprints', 'data/external/tier1/replogle_fingerprints.npz')
    artifacts = prepare_artifacts(
        replogle_fingerprints_path=replogle_path,
        external_embedding_path=cfg.get('external_embedding_path'),
        concat_external_embedding=bool(cfg.get('concat_external_embedding', False)),
    )

    knn_dist = cfg.get('knn_dist') or ('pearson' if artifacts.external_effects is not None else 'cosine')
    alpha = float(cfg.get('alpha', 0.7))
    knn_k = int(cfg.get('knn_k', 10))
    confidence_tau = float(cfg.get('confidence_tau', 0.45))
    sparsity_threshold = float(cfg.get('sparsity_threshold', 0.01))
    sparsity_eps = float(cfg.get('sparsity_eps', 0.01))
    sparsity_confidence_tau = cfg.get('sparsity_confidence_tau')
    if sparsity_confidence_tau is not None:
        sparsity_confidence_tau = float(sparsity_confidence_tau)
    sign_mask_tau = float(cfg.get('sign_mask_tau', 0.5))
    direction_lock = bool(cfg.get('direction_lock', True))
    direction_lock_mode = cfg.get('direction_lock_mode', 'flip')
    direction_lock_mix_weight = float(cfg.get('direction_lock_mix_weight', 0.8))
    force_lock_perts = set(cfg.get('force_lock_perts', []))
    ref_mix_perts = cfg.get('ref_mix_perts', {})
    force_ref_perts = set(cfg.get('force_ref_perts', []))
    force_output_ref_perts = set(cfg.get('force_output_ref_perts', []))
    force_output_mode_perts = cfg.get('force_output_mode_perts', {})
    force_output_pathway_perts = set(cfg.get('force_output_pathway_perts', []))
    disable_sparsity_perts = set(cfg.get('disable_sparsity_perts', []))
    disable_direction_lock_perts = set(cfg.get('disable_direction_lock_perts', []))
    disable_gating_genes = set(cfg.get('disable_gating_genes', []))
    auto_disable_gating_genes = bool(cfg.get('auto_disable_gating_genes', True))
    direction_prior_mode = cfg.get('direction_prior_mode', 'none')
    direction_prior_strength = float(cfg.get('direction_prior_strength', 0.0))
    direction_prior_min_abs = float(cfg.get('direction_prior_min_abs', 0.0))
    direction_prior_perts = set(cfg.get('direction_prior_perts', []))
    direction_prior_exclude_perts = set(cfg.get('direction_prior_exclude_perts', []))
    direction_prior_strength_perts = cfg.get('direction_prior_strength_perts', {})
    pathway_gmt = cfg.get('pathway_gmt', 'data/external/tier2/msigdb/h.all.v2026.1.Hs.symbols.gmt')
    pathways = load_gmt(pathway_gmt)
    gene_path_members = build_gene_path_members(pathways) if pathways else {}
    gears_predictions_path = cfg.get('gears_predictions_path')
    gene_scale_enabled = bool(cfg.get('gene_scale', False))
    gene_scale_clip = float(cfg.get('gene_scale_clip', 2.0))
    gears_blend_low_conf = bool(cfg.get('gears_blend_low_conf', False))
    gears_blend_weight = float(cfg.get('gears_blend_weight', 0.5))
    clip_pred = bool(cfg.get('clip_pred', False))
    clip_expand = float(cfg.get('clip_expand', 1.0))
    inductive_enabled = bool(cfg.get('inductive_enabled', False))
    inductive_rank = int(cfg.get('inductive_rank', 24))
    inductive_alpha_latent = float(cfg.get('inductive_alpha_latent', 8.0))
    inductive_alpha_direct = float(cfg.get('inductive_alpha_direct', 24.0))
    inductive_direct_blend = float(cfg.get('inductive_direct_blend', 0.2))
    inductive_blend = float(cfg.get('inductive_blend', 0.15))
    inductive_min_ref_cos = float(cfg.get('inductive_min_ref_cos', 0.05))
    replogle_transfer_enabled = bool(cfg.get('replogle_transfer_enabled', False))
    replogle_transfer_rank = int(cfg.get('replogle_transfer_rank', 20))
    replogle_transfer_alpha = float(cfg.get('replogle_transfer_alpha', 5.0))
    replogle_transfer_min_train = int(cfg.get('replogle_transfer_min_train', 15))
    replogle_transfer_blend = float(cfg.get('replogle_transfer_blend', 0.25))
    replogle_transfer_min_ref_cos = float(cfg.get('replogle_transfer_min_ref_cos', 0.05))

    n_genes = len(artifacts.genes)
    gene_map = gene_index_map(artifacts.genes)

    train_gene_idxs = np.array([gene_map.get(pid, 0) for pid in train.pert_ids], dtype=np.int32)
    clip_min = clip_max = None
    if clip_pred:
        min_vals = train.y_delta.min(axis=0)
        max_vals = train.y_delta.max(axis=0)
        clip_min = min_vals * clip_expand
        clip_max = max_vals * clip_expand
    missing_val = [sym for sym in pert_symbols if sym not in gene_map]
    proxy_map = {}
    proxy_path = Path(missing_proxy_path or cfg.get('missing_proxy_path', 'reports/missing_pert_proxy.csv'))
    if proxy_path.exists():
        df_proxy = pd.read_csv(proxy_path)
        proxy_map = {r['missing_gene']: r['proxy_gene'] for _, r in df_proxy.iterrows() if isinstance(r['proxy_gene'], str)}
    if missing_val:
        print(f'WARN: {len(missing_val)} validation symbols missing from gene map. Using proxy where available: {missing_val[:5]}')

    gears_data = None
    gears_map = {}
    gears_val_map = {}
    if gears_predictions_path:
        try:
            gears_data = _load_gears_predictions(gears_predictions_path)
            if gears_data['genes'] != artifacts.genes:
                print('WARN: GEARS genes mismatch, skipping GEARS predictions')
                gears_data = None
            else:
                if gears_data['train_pred'] is not None:
                    for idx, pid in enumerate(gears_data['train_ids']):
                        gears_map[pid] = gears_data['train_pred'][idx]
                if gears_data['val_pred'] is not None:
                    for idx, pid in enumerate(gears_data['val_ids']):
                        gears_val_map[pid] = gears_data['val_pred'][idx]
        except FileNotFoundError:
            print(f'WARN: GEARS predictions not found: {gears_predictions_path}')

    inductive_model = None
    if inductive_enabled:
        X_ind = artifacts.embedding[train_gene_idxs]
        inductive_model = fit_inductive_low_rank(
            X_ind,
            train.y_delta,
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
            Y_ext = train.y_delta[valid_train]
            replogle_transfer_model = fit_replogle_transfer(
                X_ext,
                Y_ext,
                rank=replogle_transfer_rank,
                alpha=replogle_transfer_alpha,
            )

    # Fit stacker on training data
    pred_diff = np.zeros_like(train.y_delta)
    pred_knn = np.zeros_like(train.y_delta)
    pred_base = np.tile(artifacts.baseline, (train.y_delta.shape[0], 1))
    pred_gears = np.zeros_like(train.y_delta)

    for i in range(train.y_delta.shape[0]):
        if train.y_delta.shape[0] > 1:
            knn_train_idxs = np.delete(train_gene_idxs, i)
            knn_deltas = np.delete(train.y_delta, i, axis=0)
        else:
            knn_train_idxs = train_gene_idxs
            knn_deltas = train.y_delta
        d, k, _ = predict_for_gene(
            train_gene_idxs[i],
            knn_train_idxs,
            knn_deltas,
            artifacts,
            alpha=alpha,
            knn_k=knn_k,
            knn_dist=knn_dist,
        )
        pred_diff[i] = d
        pred_knn[i] = k
        if gears_map:
            pred_gears[i] = gears_map.get(train.pert_ids[i], 0.0)

    disable_gating_mask = None
    if auto_disable_gating_genes:
        confidence_mat = compute_confidence(pred_diff, pred_knn)
        low_conf = (~artifacts.safe_mask) & (confidence_mat < confidence_tau)
        disable_gating_mask = low_conf.all(axis=0)
    if disable_gating_genes:
        gene_mask = np.array([g in disable_gating_genes for g in artifacts.genes], dtype=bool)
        disable_gating_mask = gene_mask if disable_gating_mask is None else (disable_gating_mask | gene_mask)

    if gears_map:
        X = np.stack(
            [pred_diff.reshape(-1), pred_knn.reshape(-1), pred_base.reshape(-1), pred_gears.reshape(-1)],
            axis=1,
        )
    else:
        X = np.stack([pred_diff.reshape(-1), pred_knn.reshape(-1), pred_base.reshape(-1)], axis=1)
    y = train.y_delta.reshape(-1)
    stacker = fit_global_stacker(X, y)
    gene_scale = None
    if gene_scale_enabled:
        pred_stack_train = stacker.predict(X) if hasattr(stacker, 'predict') else X @ stacker
        pred_stack_train = pred_stack_train.reshape(train.y_delta.shape)
        scales = []
        for g in range(pred_stack_train.shape[1]):
            denom = pred_stack_train[:, g]
            mask = np.abs(denom) > 1e-6
            if not mask.any():
                scales.append(1.0)
                continue
            ratio = train.y_delta[mask, g] / denom[mask]
            scales.append(float(np.median(ratio)))
        gene_scale = np.clip(np.array(scales, dtype=np.float32), 1.0 / gene_scale_clip, gene_scale_clip)

    # Predict for validation perturbations
    preds = np.zeros((len(pert_ids), n_genes), dtype=np.float32)

    for i, sym in enumerate(pert_symbols):
        proxy = proxy_map.get(sym)
        gene_idx = gene_map.get(proxy or sym, 0)
        if sym in missing_val and proxy is None:
            preds[i] = artifacts.baseline
            continue
        d, k, _ = predict_for_gene(
            gene_idx,
            train_gene_idxs,
            train.y_delta,
            artifacts,
            alpha=alpha,
            knn_k=knn_k,
            knn_dist=knn_dist,
        )
        gears_vec = None
        if gears_map:
            gears_vec = gears_val_map.get(pert_ids[i])
            if gears_vec is None:
                gears_vec = np.zeros(n_genes, dtype=np.float32)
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
        if sym in ref_mix_perts:
            w = float(ref_mix_perts[sym])
            w = min(max(w, 0.0), 1.0)
            pred_stack = w * ref + (1.0 - w) * pred_stack
        if sym in force_ref_perts:
            pred_stack = ref
        if sym in force_lock_perts:
            ref_sign = np.sign(ref)
            pred_stack = np.abs(pred_stack) * ref_sign
        if direction_lock and (sym not in disable_direction_lock_perts):
            if _cosine(pred_stack, ref) < 0:
                mode = cfg.get('direction_lock_mode_perts', {}).get(sym, direction_lock_mode)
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
        if sym in force_output_pathway_perts or direction_prior_mode == 'pathway':
            pathway_ref = pathway_prior(sym, gene_path_members, gene_map, artifacts.external_effects)

        if direction_prior_mode != 'none' and direction_prior_strength > 0:
            if (not direction_prior_perts or sym in direction_prior_perts) and (sym not in direction_prior_exclude_perts):
                per_strength = direction_prior_strength_perts.get(sym, direction_prior_strength)
                prior = ref if direction_prior_mode == 'ref' else pathway_ref
                pred_stack = apply_direction_prior(
                    pred_stack,
                    prior,
                    strength=float(per_strength),
                    min_abs=direction_prior_min_abs,
                )
        confidence = compute_confidence(d, k)
        if gears_blend_low_conf:
            pred_stack = blend_gears_low_conf(
                pred_stack,
                gears_vec,
                confidence,
                tau=confidence_tau,
                weight=gears_blend_weight,
            )
        mode = force_output_mode_perts.get(sym)
        if mode == 'd':
            preds[i] = d
        elif mode == 'k':
            preds[i] = k
        elif sym in force_output_ref_perts:
            preds[i] = ref
        elif sym in force_output_pathway_perts and pathway_ref is not None:
            preds[i] = pathway_ref
        else:
            preds[i] = predict_with_gating(
                pred_stack,
                artifacts.baseline,
                ref,
                confidence,
                artifacts.safe_mask,
                artifacts.volatile_mask,
                tau=confidence_tau,
                sparsity=sparsity_threshold,
                sparsity_eps=sparsity_eps,
                sparsity_confidence_tau=sparsity_confidence_tau,
                sign_mask_tau=sign_mask_tau,
                disable_sparsity=(sym in disable_sparsity_perts),
                disable_gating_mask=disable_gating_mask,
                low_conf_ref_sign=bool(cfg.get('low_conf_ref_sign', False)),
                low_conf_min_abs=float(cfg.get('low_conf_min_abs', 0.0)),
            )
        if clip_min is not None:
            preds[i] = np.clip(preds[i], clip_min, clip_max)

    # Fill sample submission rows (only replace known val rows)
    pred_df = pd.DataFrame(preds, columns=artifacts.genes)
    pred_df.insert(0, 'pert_id', pert_ids)

    # Merge: overwrite matching pert_id rows
    sample.set_index('pert_id', inplace=True)
    pred_df.set_index('pert_id', inplace=True)
    sample.update(pred_df)
    sample.reset_index(inplace=True)

    # enforce column order exactly as sample_submission
    sample = sample.reindex(columns=sample.columns)
    # Fill any remaining all-zero rows (typically test rows) with baseline
    gene_cols = sample.columns[1:]
    zero_rows = (sample[gene_cols] == 0).all(axis=1)
    if zero_rows.any():
        sample.loc[zero_rows, gene_cols] = artifacts.baseline
        print(f'WARN: Filled {int(zero_rows.sum())} all-zero rows with baseline')

    out_suffix = cfg.get('output_suffix')
    if out_suffix is None:
        pert_stem = Path(pert_ids_path).stem
        if pert_stem == 'pert_ids_val':
            out_suffix = Path(config_path).stem
        else:
            out_suffix = f"{Path(config_path).stem}_{pert_stem}"
    out_name = f"submit_{out_suffix}.csv"
    out_path = Path('submissions') / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_path, index=False)


if __name__ == '__main__':
    main()
