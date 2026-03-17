# Echoes Core (Cleaned)

该目录已精简为“可持续冲榜”的核心子集，仅保留训练/推理/提交所需文件。

## 目录结构

```text
Echoes/
├── configs/                  # 核心配置
├── data/                     # 数据加载与嵌入对齐代码
├── metrics/                  # 评分函数
├── models/                   # 扩散 / KNN / 迁移 / 集成模型
├── train/                    # LOO 与训练管线
├── submit/                   # 提交生成入口
├── reports/                  # 运行所需核心中间产物
├── submissions/              # 精选候选提交文件
├── training_data_ground_truth_table.csv
├── training_data_means.csv
├── sample_submission.csv
└── pert_ids_val.csv
```

## 核心命令

```bash
# 生成提交（使用当前 tuned 配置）
python submit/predict.py configs/breakthrough_dual_best_v2.yaml
```

输出文件会写入 `submissions/submit_breakthrough_dual_best_v2.csv`。

## 当前保留的关键产物

- `reports/prior_edges.npy`
- `reports/expression_mask.npy`
- `reports/gene_expression.csv`
- `reports/corr_mask.npy`
- `reports/external_gene_embedding.npz`
- `reports/gears_predictions.npz`
- `reports/replogle_fingerprints.npz`
- `reports/replogle_fingerprints_k50_r50.npz`
- `reports/missing_pert_proxy.csv`

## 说明

- 已删除历史大体积原始数据、实验日志、网格搜索产物、冗余提交与文档。
- 当前版本以“核心可运行 + 低冗余 + 可继续迭代”为目标。
│   ├── metrics/
│   ├── training/
│   └── utils/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── experiments/
├── reports/
├── submissions/
├── tests/
├── config/
├── cache/
└── [training data files]
```

---

## 🎯 Success Metrics

### Minimum Success
- LOU score > 1.1 (10% improvement over baseline)
- Public leaderboard: Top 25%

### Target Success
- LOO score > 1.2 (20% improvement over baseline)
- Public leaderboard: Top 10%

### Stretch Goal
- LOO score > 1.5 (50% improvement over baseline)
- Public leaderboard: Top 5%

---

## 🔑 Key Resources

### Competition
- **Kaggle Page**: https://kaggle.com/competitions/echoes-of-silenced-genes
- **Discussion Forum**: [Kaggle discussions]

### External Data
- **DoRothEA**: https://github.com/saezlab/DoRothEA
- **Replogle 2022**: https://doi.org/10.6084/m9.figshare.19397915
- **STRING**: https://string-db.org
- **MSigDB**: https://www.gsea-msigdb.org

### Community
- **Virtual Cell Research Community**: [Discord]
- **Myllia Biotechnology**: https://myllia.com

---

## 📝 Documentation Summary

| Category | Documents | Purpose |
|----------|-----------|---------|
| **Getting Started** | 2 | Quick launch, main plan |
| **Comprehensive Guides** | 4 | Full strategy, metric, data, ensemble |
| **Reference** | 6 | Specs, protocols, pipeline |
| **Quality & Safety** | 2 | Risk control, submissions |
| **Standards** | 4 | Code style, interfaces, data, metric |
| **Tracking** | 3 | Summary, experiments, history, extended plan |
| **Total** | **21** | Complete documentation set |

---

## ✅ Status

- ✅ **Phase 1 Complete**: Comprehensive documentation created
- ⬜ **Phase 2 In Progress**: Implementation setup
- ⬜ **Phase 3 Pending**: Model development
- ⬜ **Phase 4 Pending**: Optimization and submission

---

## 🎯 Next Steps

1. **Read QUICK_START.md** for immediate action plan
2. **Set up environment** following the quick start guide
3. **Implement metric** (src/metrics/score.py) - CRITICAL FIRST STEP
4. **Run baseline audit** to understand the data
5. **Start with KNN model** for quick wins
6. **Iterate and improve** using LOO validation

---

## 📞 Support

For questions or issues:
- Review the relevant documentation above
- Check Kaggle discussion forum
- Join Virtual Cell Research Community Discord

---

**Good luck with the competition! 🚀**
