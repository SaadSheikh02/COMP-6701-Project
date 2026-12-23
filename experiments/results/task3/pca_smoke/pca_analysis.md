# Task 3 Part A — PCA feature-space analysis

New measurements: PCA fit on 20 real + 20 fake **training** images;
all models transformed/classified the identical 20 real + 20 fake
validation subset, seed42. The configured analysis is bounded; it is not a
claim that every training/validation image was used. No test data or model training.
Train membership follows the Task2 per-class shuffled prefix; validation follows
legacy balanced seed sampling (matching the earlier4000-image evaluation at default settings).
All image identifiers, labels, content hashes and ordering are saved in sample_manifest.csv.

| Checkpoint | Validation accuracy | ROC-AUC |
|---|---:|---:|
| default | 95.00% | 0.9950 |
| train_500 | 77.50% | 0.8750 |
| train_500_loa | 75.00% | 0.8525 |
| task2_quick_size_000050_seed_42 | 70.00% | 0.7175 |
| task2_quick_size_000100_seed_42 | 72.50% | 0.7075 |
| task2_quick_size_000500_seed_42 | 65.00% | 0.7275 |

## What optimization changes

One frozen ResNet50 V2 produces the same raw2048-D vectors for every head. All shared
backbone plots reuse ONE training-fitted PCA and bitwise-identical validation
coordinates. **LOA does not move backbone features or these PCA coordinates.**
Predicted colours, confidence and error markers change because the heads differ.
The historical 500/class baseline and LOA heads disagree on 1 of 40 validation decisions; mean absolute P(real) change is 0.071072.
Historical baseline and LOA output-input activations have dimensions256 and128,
respectively. Their separately learned transformations differ; separate training-fitted
PCA is required. Axes, signs, orientations, scales and variance percentages in those
panels are model-specific and must not be compared as aligned coordinates. Task2
heads likewise receive separate hidden PCA, even where dimensions match.
These observations show differences between saved heads, not a causal isolated LOA
benefit: architectures, optimizer settings and update counts differ historically.
Task2 quick heads are short-budget, size-specific checkpoints, not the historical runs.

## Representations and interpretation

Raw features are the exact unnormalized output after frozen ResNet50 global pooling
and fc=Identity, with pinned ImageNet V2 preprocessing (resize232, center-crop224,
RGB/ImageNet normalization; no stochastic augmentation). Compatible Task2 cached
vectors were reused for 40 rows; 40 missing vectors were extracted.
Metadata checks actual backbone hash, preprocessing, versions, backend and image
content; cache SHA256 and sampled direct-feature parity are checked.
Hidden activations are after the final LeakyReLU(0.2), immediately BEFORE the final
scalar Linear/Sigmoid. Splitting the head at this point exactly reproduces its
ordinary forward scores. Original backbone/hidden arrays are retained in features/;
PCA estimators and all transformed coordinates are saved, not substituted for originals.
Confidence=max(P(real),1-P(real)); it is uncalibrated model certainty, not probability
of correctness. Real=blue, fake=orange; x markers identify incorrect predictions.

PCA centers using training means only; there is no validation-fitted scaling,
standardization, whitening or label-aware projection. Complete training covariance
spectra use sklearn covariance_eigh PCA in float64. Scree shows first30 components;
cumulative CSV/plot cover all fitted components. Shared backbone PC1+PC2 retain
27.05% of training variance. Top components maximize variance,
not classification accuracy. Projected overlap does not imply high-dimensional
inseparability, and visual separation is not the actual classifier decision boundary.
No boundary is inferred from these plots.

## Quantitative separability

All quantitative rows use ground-truth classes on the SAME validation images.
Original dimensions, 2D PCA, and enough PCs for 95% **training** variance are reported.
Silhouette uses a fixed balanced subset of 20 validation images (Euclidean);
Davies-Bouldin, centroids and scatter use all 40 validation rows. These different sample
scopes are explicit; do not compare a sampled silhouette to a fictitious full score.

Within scatter SW=sum_c sum_i||x_i-mu_c||²; between scatter
SB=sum_c n_c||mu_c-mu||². Fisher-style ratio=SB/SW (trace ratio, not inverse-covariance
LDA). Centroid distance=||mu_real-mu_fake||₂. Per-sample scatters and SB/(SW+SB)
are also saved. Higher silhouette/trace ratio and lower Davies-Bouldin generally
indicate stronger Euclidean class separation. Raw distances/scatters depend on
scale and dimension; a128-D versus256-D hidden-space distance is not directly an
optimization score. PCA is orthogonal, but2D discards components and can remove
both class differences and within-class variability. These metrics are descriptive,
not hypothesis tests, classifier margins or causal LOA estimates.

| Representation | Space | Silhouette | Centroid distance | SB/SW |
|---|---|---:|---:|---:|
| backbone | original | -0.0008 | 3.4096 | 0.0281 |
| backbone | pca_2d | 0.0121 | 1.3679 | 0.0245 |
| backbone | pca_95%_train_variance | -0.0068 | 2.5723 | 0.0325 |
| default_hidden | original | 0.5241 | 7.2930 | 1.6311 |
| default_hidden | pca_2d | 0.5692 | 7.2848 | 1.8815 |
| default_hidden | pca_95%_train_variance | 0.5692 | 7.2848 | 1.8815 |
| train_500_hidden | original | 0.1293 | 12.6430 | 0.6345 |
| train_500_hidden | pca_2d | 0.1313 | 12.6381 | 0.6449 |
| train_500_hidden | pca_95%_train_variance | 0.1313 | 12.6381 | 0.6449 |
| train_500_loa_hidden | original | 0.1005 | 3.4404 | 0.3940 |
| train_500_loa_hidden | pca_2d | 0.1248 | 3.4123 | 0.5264 |
| train_500_loa_hidden | pca_95%_train_variance | 0.1130 | 3.4202 | 0.4621 |
| task2_quick_size_000050_seed_42_hidden | original | 0.0546 | 1.0489 | 0.0879 |
| task2_quick_size_000050_seed_42_hidden | pca_2d | 0.1496 | 0.9313 | 0.1430 |
| task2_quick_size_000050_seed_42_hidden | pca_95%_train_variance | 0.0740 | 0.9856 | 0.1092 |
| task2_quick_size_000100_seed_42_hidden | original | 0.0491 | 0.9171 | 0.0835 |
| task2_quick_size_000100_seed_42_hidden | pca_2d | 0.1633 | 0.7897 | 0.1503 |
| task2_quick_size_000100_seed_42_hidden | pca_95%_train_variance | 0.0684 | 0.8565 | 0.1062 |
| task2_quick_size_000500_seed_42_hidden | original | 0.0526 | 1.0049 | 0.0916 |
| task2_quick_size_000500_seed_42_hidden | pca_2d | 0.1438 | 0.8692 | 0.1470 |
| task2_quick_size_000500_seed_42_hidden | pca_95%_train_variance | 0.0727 | 0.9531 | 0.1153 |

## Limits and reproducibility

The PCA training sample is a representation-fit sample, not proven historical training
membership of every head. Validation was already used for LOA/checkpoint selection;
these are not independent test findings. Selected train/valid byte hashes are disjoint,
but identities/perceptual duplicates and ImageNet overlap remain unassessed. Seed42
is one visualization/sample choice; no repeated-seed uncertainty is claimed.
Unsupervised training-only fitting avoids projection leakage but cannot undo earlier
selection bias. Historical backbone identity is inferred from source, not stored in
head-only checkpoints. All states loaded strictly with weights_only=True; frozen eval
models run under inference_mode(). See analysis_contract.json and verification.json.

Reproduce default configured analysis from workspace root:

```bash
.venv-comp6701/bin/python COMP-6701-Project-main/experiments/task3_pca_analysis.py --include-task2 --resume
```

Additional raw Task2 head: --checkpoint NAME=PATH (repeatable); wrapped latest.pt is
intentionally rejected. --train-per-class/--valid-per-class accept positive counts or
full; full image extraction can take substantial time. --silhouette-per-class controls
only the pairwise metric sample, not projection membership. --output selects a fresh
result directory; --resume verifies the contract and reuses committed features.
All figures are300-DPI PNG and vector PDF. No missing checkpoint results are fabricated.
