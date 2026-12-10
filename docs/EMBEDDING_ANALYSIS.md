# Embedding and probe diagnostics

This analysis compares representations on exactly the same deterministic
sample IDs. It is diagnostic only: the script never uses OOD-test metrics to
select a checkpoint or hyperparameter.

## Recommended comparisons

Run on `ood_val` first, using the original pretrained DINOv3 checkpoint as
the reference and one adapted checkpoint at a time:

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src python scripts/plot_embedding_analysis.py \
  --dataset-root /nfs/bigpupil/add_disk0/vineeth/datasets/camelyon17_v1.0 \
  --repo ~/dinov3 \
  --backbone-checkpoint ~/checkpoints/dinov3-vits16/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --adapted-checkpoint output/ssl_final_20/checkpoints/latest.pt \
  --adapted-mode shared \
  --device cuda --split ood_val --limit 2000 \
  --resolution 128 --batch-size 64 --workers 4 --seed 42 \
  --output-dir output/embedding_oodval_frozen_shared
```

Repeat with `output/ssl_last2_dropout_20/checkpoints/latest.pt` and, if
needed, `--adapted-mode disabled`. Use a new output directory for every
condition. After all decisions are frozen, repeat on `ood_test`; never use
that run to choose a model or setting.

## Saved artifacts

- `records.json`: exact sample IDs, labels, hospitals, and split used.
- `embeddings.npz`: baseline and adapted 384-dimensional CLS features.
- `*_pca_label.png`, `*_pca_hospital.png`.
- `*_tsne_label.png`, `*_tsne_hospital.png`.
- `cluster_metrics.json`: PCA variance, label/domain silhouette, and
  label-clustering ARI/NMI.

## Interpretation

- Label-colored plots show whether normal and tumor patches separate.
- Hospital-colored plots show whether features cluster by acquisition domain.
- Better domain mixing together with label separation is evidence of improved
  domain generalization, but is not a substitute for OOD accuracy/AUC.
- t-SNE geometry is qualitative and seed-dependent; compare with the saved
  PCA and numeric metrics and keep the same sample list across conditions.
- Confusion matrices, ROC, and precision-recall curves require predictions
  from the selected linear probe. Generate them from the same probe run, with
  OOD-test evaluated only after OOD-validation selection.

## Probe diagnostics

Use `scripts/run_probe_diagnostics.py` to train the standard mini-batch probe
and save confusion matrices, ROC curves, precision-recall curves, and
`diagnostics.json`. Pass `--adapted-checkpoint` for an adapted condition, or
omit it for original DINOv3. Use separate output directories for every
experiment and prompt mode.
