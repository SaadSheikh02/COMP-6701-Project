# Task 3 Part A — PCA feature-space analysis

New measurements: PCA fit on 2,000 real + 2,000 fake **training** images;
all models transformed/classified the identical 2,000 real + 2,000 fake
validation subset, seed42. The configured analysis is bounded; it is not a
claim that every training/validation image was used. No test data or model training.
Train membership follows the Task2 per-class shuffled prefix; validation follows
legacy balanced seed sampling (matching the earlier4000-image evaluation at default settings).
All image identifiers, labels, content hashes and ordering are saved in sample_manifest.csv.

| Checkpoint | Validation accuracy | ROC-AUC |
|---|---:|---:|
| default | 93.23% | 0.9824 |
| train_500 | 81.92% | 0.8977 |
| train_500_loa | 82.30% | 0.8984 |
| task2_quick_size_000050_seed_42 | 69.35% | 0.7680 |
| task2_quick_size_000100_seed_42 | 70.12% | 0.7822 |
| task2_quick_size_000500_seed_42 | 73.52% | 0.8161 |

## What optimization changes

One frozen ResNet50 V2 produces the same raw2048-D vectors for every head. All shared
backbone plots reuse ONE training-fitted PCA and bitwise-identical validation
coordinates. **LOA does not move backbone features or these PCA coordinates.**
Predicted colours, confidence and error markers change because the heads differ.
The historical 500/class baseline and LOA heads disagree on 93 of 4000 validation decisions; mean absolute P(real) change is 0.058240.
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
vectors were reused for 1036 rows; 6964 missing vectors were extracted.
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
21.86% of training variance. Top components maximize variance,
not classification accuracy. Projected overlap does not imply high-dimensional
inseparability, and visual separation is not the actual classifier decision boundary.
No boundary is inferred from these plots.

## Quantitative separability

All quantitative rows use ground-truth classes on the SAME validation images.
Original dimensions, 2D PCA, and enough PCs for 95% **training** variance are reported.
Silhouette uses a fixed balanced subset of 1000 validation images (Euclidean);
Davies-Bouldin, centroids and scatter use all 4000 validation rows. These different sample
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
| backbone | original | 0.0128 | 2.0558 | 0.0096 |
| backbone | pca_2d | 0.0113 | 0.7243 | 0.0054 |
| backbone | pca_95%_train_variance | 0.0136 | 2.0520 | 0.0103 |
| default_hidden | original | 0.4802 | 7.7351 | 1.3530 |
| default_hidden | pca_2d | 0.5156 | 7.7345 | 1.5012 |
| default_hidden | pca_95%_train_variance | 0.5156 | 7.7345 | 1.5012 |
| train_500_hidden | original | 0.3310 | 14.4898 | 0.7018 |
| train_500_hidden | pca_2d | 0.3363 | 14.4896 | 0.7118 |
| train_500_hidden | pca_95%_train_variance | 0.3363 | 14.4896 | 0.7118 |
| train_500_loa_hidden | original | 0.2520 | 3.9452 | 0.4815 |
| train_500_loa_hidden | pca_2d | 0.3096 | 3.9439 | 0.6332 |
| train_500_loa_hidden | pca_95%_train_variance | 0.2663 | 3.9451 | 0.5205 |
| task2_quick_size_000050_seed_42_hidden | original | 0.0661 | 0.9987 | 0.0828 |
| task2_quick_size_000050_seed_42_hidden | pca_2d | 0.1302 | 0.9911 | 0.1841 |
| task2_quick_size_000050_seed_42_hidden | pca_95%_train_variance | 0.0694 | 0.9984 | 0.0880 |
| task2_quick_size_000100_seed_42_hidden | original | 0.0623 | 0.8871 | 0.0791 |
| task2_quick_size_000100_seed_42_hidden | pca_2d | 0.1328 | 0.8793 | 0.2043 |
| task2_quick_size_000100_seed_42_hidden | pca_95%_train_variance | 0.0654 | 0.8868 | 0.0839 |
| task2_quick_size_000500_seed_42_hidden | original | 0.0932 | 1.1014 | 0.1142 |
| task2_quick_size_000500_seed_42_hidden | pca_2d | 0.1855 | 1.0948 | 0.2648 |
| task2_quick_size_000500_seed_42_hidden | pca_95%_train_variance | 0.0978 | 1.1012 | 0.1214 |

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

## Observed findings on the configured larger analysis

The shared backbone's original-space silhouette is 0.01276,
versus0.01130 in2D; the original centroid distance is 2.0558
and trace ratio is 0.00958. Two PCs retain21.86% of training
variance;424 PCs are needed for95%. Weak global Euclidean separation in raw features
therefore coexists with93.225% accuracy for the full-data head. The head can use
high-dimensional, nonlinear information that this2D view and global summaries miss.

Hidden original-space silhouette is 0.3310 for the historical
500/class baseline and 0.2520 for LOA. Davies-Bouldin is
0.9829 versus 1.3083; trace
ratio is 0.7018 versus 0.4815.
None of those measurements supports universally improved Euclidean clustering after
LOA in this comparison. Yet classification accuracy is81.925% versus82.300%, and
BCE is1.131262 versus0.513325. They disagree on93 decisions (2.325% of validation
images), with only15 additional correct decisions net. Classification quality and
global feature-space clustering are different quantities.

The baseline hidden2D projection retains99.17% of its training variance; LOA retains
83.92% and needs25 PCs for95%. Separate128-D/256-D spaces and learned feature scales
prevent aligned-coordinate or raw-distance causal comparisons. The observed changes
are in **hidden activations, probabilities and some decisions**, never in the frozen
backbone vectors or shared PCA coordinates. Architecture, budget and optimizer
changes are confounded historically, so the differences cannot be isolated as an
LOA-only causal effect.

Task2 quick heads have original hidden silhouettes0.0661,0.0623 and0.0932 for50,100
and500 images/class: this trend is not monotonic. Their accuracies here use4000
validation images, whereas Task2 quick summaries used200; do not mix those denominators.
The three historical checkpoints reproduce their earlier validation accuracy,
ROC-AUC and BCE on the exact same4000-image manifest. See independent_verification.json
for checks of PCA training means, transform replay, variance sums, predictions and
publication files. These findings are descriptive for this sample, not test results.
