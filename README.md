# Echoes Core (Cleaned)

> **Kaggle Competition**: [Myllia | Echoes of Silenced Genes: A Cell Challenge](https://www.kaggle.com/competitions/myllia-echoes-of-silenced-genes)  
> **Final Ranking**: 52nd place (Top 23%)

## Project Overview

This project tackles the **Echoes of Silenced Genes** Kaggle competition, which focuses on predicting gene expression changes in cells after genetic perturbations. The challenge involves understanding how silencing specific genes affects the expression of other genes in the cellular network.

The core task is to predict post-perturbation gene expression profiles given:
- Baseline (unperturbed) gene expression vectors
- Perturbation identifiers (which genes are silenced)
- Prior knowledge about gene-gene relationships

Our solution combines multiple approaches:
- **Diffusion-based prediction**: Propagating expression changes through a gene interaction graph
- **KNN-based prediction**: Leveraging similar perturbations from training data
- **Transfer learning**: Using external knowledge from Replogle dataset
- **Ensemble stacking**: Blending predictions with confidence gating

This repository keeps only the files needed to:
- run local validation (LOO),
- generate competition submissions,
- iterate on core modeling code and configs.

## What Is Included

Top-level layout:

```text
Echoes/
|- configs/                 # model and inference configs
|- data/                    # data loading and embedding alignment
|- metrics/                 # competition metric implementation
|- models/                  # diffusion / knn / transfer / stacking blocks
|- train/                   # LOO and training pipeline helpers
|- submit/                  # submission generation entrypoint
|- reports/                 # required precomputed artifacts
|- submissions/             # generated submission csv files
|- training_data_ground_truth_table.csv
|- training_data_means.csv
|- sample_submission.csv
|- pert_ids_val.csv
```

## Core Pipeline Summary

Main inference path:
1. Load training table and baseline vectors.
2. Build graph and embedding artifacts in `train/pipeline.py`.
3. Produce per-perturbation predictions using:
   - diffusion prediction,
   - KNN prediction,
   - optional transfer/inductive components.
4. Blend with stacker + confidence gating.
5. Write final CSV under `submissions/`.

Primary script:
- `submit/predict.py`

Primary tuned config:
- `configs/breakthrough_dual_best_v2.yaml`

## Quick Start

Recommended environment:
- Python 3.10+ (tested with Python 3.12)
- `numpy`, `pandas`, `scipy`

Install dependencies:

```bash
pip install numpy pandas scipy
```

Generate a submission:

```bash
python submit/predict.py configs/breakthrough_dual_best_v2.yaml
```

Output file:
- `submissions/submit_breakthrough_dual_best_v2.csv`

## Running LOO Evaluation

`train/loo.py` exposes `run_loo(config: dict)`.

Example:

```python
from train.loo import run_loo

cfg = {
    "alpha": 0.7,
    "knn_k": 10,
    "report_path": "reports/loo_scores.csv",
}

result = run_loo(cfg)
print(result)
```

## Notes On Data And Artifacts

This cleaned core intentionally keeps several large artifacts in `reports/`,
for example:
- `corr_mask.npy`
- `replogle_fingerprints*.npz`
- `external_gene_embedding.npz`
- `gears_predictions.npz`

These are required by the current pipeline and configs.

## Git LFS Requirement

`reports/corr_mask.npy` is tracked with Git LFS to satisfy GitHub file-size limits.

If cloning this repository, run:

```bash
git lfs install
git lfs pull
```

## Reproducibility Tips

- Keep `sample_submission.csv` column order unchanged.
- Keep training and baseline gene order aligned.
- When changing configs, record LOO score and variance together.
- Save generated submissions with explicit suffixes for traceability.

