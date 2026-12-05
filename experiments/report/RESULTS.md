# Verified results

## Evidence policy

Only existing verified experiment files supply measured numbers. Every table/figure
has source paths and hashes in experiment_manifest.csv, source_manifest.csv and
figure_sources.csv. Historical console scores are not promoted to reproduced results.
Paper percentages, simulated learning-curve extensions, scientific ablation estimates
and Model D scores are absent. Configuration values and planned budgets are labelled
as such. No new training, feature extraction or test inference is run by report generation.

## Dataset and task scope

| Split | Real | Fake | Total |
|---|---|---|---|
| train | 50000 | 50000 | 100000 |
| valid | 10000 | 10000 | 20000 |
| test | 10000 | 10000 | 20000 |

Inventory: `../dataset_audit.json`. Final exact-byte train/valid–test overlap was zero;
identity/perceptual overlap remains unknown. The supplied baseline paper uses a
not-established-equivalent dataset and GAN protocol; no direct percentage ranking
against its published performance is justified.

## Task 2 — only the completed quick study

| Train/class | Train total | Train acc (%) | Valid acc (%) | ROC-AUC | F1 | Epochs | Across-seed SD |
|---|---|---|---|---|---|---|---|
| 50 | 100 | 95.00 | 69.00 | 0.7651 | 0.6353 | 50.000 | NA (one seed) |
| 100 | 200 | 89.00 | 69.50 | 0.7707 | 0.6738 | 25.000 | NA (one seed) |
| 500 | 1000 | 77.10 | 73.00 | 0.7854 | 0.7128 | 6.256 | NA (one seed) |

Source: `../results/task2/quick/steps/completed_runs.csv`. These are three LOA-configured
fresh heads, seed 42, 100 matched optimizer updates and a fixed 200-image validation set.
They are NOT the historical A/B/C checkpoints. Validation accuracy was 69.00% → 69.50% → 73.00%;
ROC-AUC 0.7651 → 0.7707 → 0.7854; F1 0.6353 → 0.6738 → 0.7128. Training accuracy decreased 95.00% → 89.00% → 77.10%.
Accuracy gaps narrowed 26.00 → 19.50 → 4.10 percentage points. Training exposure was
50.000 / 25.000 / 6.256 epochs/passes, reflecting the matched-update protocol. Validation BCE
was 0.6088 → 0.6186 → 0.6054 and therefore non-monotonic. Accuracy did improve in these three
runs, but neither universal monotonicity nor an asymptotic law is established.

One completed seed means the mean equals the observation and sample SD is undefined.
No zero error bars or fabricated three-seed means are plotted. The full-size grid,
three-seed uncertainty and longer epoch sensitivity remain unexecuted. Training-time
plots include startup/resume/kernel overhead; they do not establish intrinsic size scaling.
Figures: [accuracy](figures/learning_accuracy.pdf), [losses](figures/learning_losses.pdf),
[ROC-AUC](figures/learning_auc.pdf), [F1](figures/learning_f1.pdf),
[gap](figures/learning_gap.pdf), [time](figures/learning_time.pdf),
[marginal changes](figures/learning_marginal.pdf).

## PCA/hidden representations — validation, not final test

| Representation | Dimensions | Silhouette | Davies-Bouldin | Centroid distance | SB/SW |
|---|---|---|---|---|---|
| backbone | 2048 | 0.0128 | 10.0620 | 2.0558 | 0.0096 |
| default_hidden | 256 | 0.4802 | 0.7215 | 7.7351 | 1.3530 |
| train_500_hidden | 256 | 0.3310 | 0.9829 | 14.4898 | 0.7018 |
| train_500_loa_hidden | 128 | 0.2520 | 1.3083 | 3.9452 | 0.4815 |

Source: `../results/task3/pca/pca_metrics.csv`. PCA fits 4000 training images and
transforms4000 shared validation images. The first two backbone PCs explain 21.86%
of training variance; 424 PCs retain 95%. Shared backbone coordinates are identical
for all heads. Separate hidden PCA is required for256-D baseline and128-D LOA activations;
axes/scales are not aligned. Original hidden silhouette is 0.3310 versus
0.2520, so stronger global Euclidean clustering after LOA is not supported
by this historical comparison. Different dimensions/scales also prevent naive raw-distance
causal claims. Silhouette uses 1000 balanced samples; other metrics use 4000.
Figures: [shared backbone](figures/pca_backbone.pdf), [variance](figures/pca_variance.pdf),
[hidden spaces](figures/hidden_pca.pdf).

## t-SNE sensitivity and actual decision restrictions

The completed study has12 fits: six shared-backbone combinations (perplexities15/30/50,
seeds 42/123) and six separate hidden fits at 30/42. Pre-PCA50 retains 74.60% of backbone
training variance. Backbone trustworthiness spans 0.9196–0.9291
on a fixed 500-image sample, not the full4000-image neighbourhood population.
No global geometry, inverse, boundary or classifier-ranking claim follows from it.
The [six-panel sensitivity figure](figures/tsne_sensitivity.pdf) shows existing coordinates;
no synthetic points or model-specific backbone embeddings were generated.

| Model | Agreement (%) | Probability MAE | Original acc (%) | 2D slice acc (%) |
|---|---|---|---|---|
| A | 53.100 | 0.4538 | 81.925 | 54.325 |
| B | 53.125 | 0.4037 | 82.300 | 54.375 |
| C | 49.600 | 0.4760 | 93.225 | 51.225 |

Source: `../results/task3/decision_boundary/boundary_fidelity.csv`. Only 21.86%
training variance lies in the plane. Mean feature MSE is 0.042523 and mean L2 error
9.1506. Historical original/reconstructed agreement is only about half, despite
much stronger original classification. Reconstructed probability differences are large.
Thus the [actual-head slice](figures/pca_classifier_slice.pdf) is a restricted function,
not a valid replacement for the full decision boundary. Some inverse-PCA features lie
off the nonnegative pooled-feature manifold. Crosses mark original high-D errors.

| Model | Negative margin (%) | Low confidence (%) | Median margin | Confidence on errors |
|---|---|---|---|---|
| A | 18.075 | 2.800 | 8.4174 | 0.9036 |
| B | 17.700 | 5.325 | 3.5067 | 0.8160 |
| C | 6.775 | 2.375 | 6.5834 | 0.8079 |

Source: `../results/task3/margin_analysis/margin_metrics.csv`. These are original-logit
validation margins; confidence is uncalibrated. The [margin/confidence distributions](figures/margin_confidence.pdf)
show different scales and error confidence, not causal effects or new test margins.

## Final held-out historical comparison

| Model | Accuracy (%) | 95% CI (%) | F1 | ROC-AUC | PR-AUC | BCE |
|---|---|---|---|---|---|---|
| A | 80.890 | [80.340, 81.415] | 0.8055 | 0.8883 | 0.8875 | 1.2555 |
| B | 81.040 | [80.485, 81.565] | 0.8069 | 0.8892 | 0.8890 | 0.5436 |
| C | 93.735 | [93.405, 94.065] | 0.9362 | 0.9850 | 0.9861 | 0.1723 |

A=default nominal 500/class, B=LOA nominal 500/class, C=default nominal full split.
C was chosen by validation before test and achieved 93.735% test accuracy and
0.984959 ROC-AUC. These results do not reproduce the paper's GAN experiment.
Model D has no verified trained checkpoint and no result. Detailed precision, recall,
specificity, balanced accuracy, confusion counts, PR-AUC/BCE, timing and parameter counts
are in [the full table](tables/final_metrics_full.csv). All models used identical20,000
images with real-positive threshold 0.5; the predeclared19998-image exposure sensitivity
is retained in the original outputs.

| Contrast | Accuracy delta (pp) | Paired 95% CI (pp) | Error reduction (%) | Holm McNemar p |
|---|---|---|---|---|
| B - A | +0.150 | [-0.080, +0.365] | +0.785 | 0.201679 |
| C - A | +12.845 | [+12.280, +13.415] | +67.216 | Underflow; see log-p CSV |
| C - B | +12.695 | [+12.150, +13.265] | +66.957 | Underflow; see log-p CSV |

B−A is +0.150pp,95% paired CI[-0.080,+0.365]pp, with 0.785% relative
error reduction and Holm McNemar p=0.201679. The interval includes zero: no accuracy
improvement is established at.05, and no formal equivalence/non-inferiority test was
registered. Ranking/BCE differences have separate pointwise intervals; these do not
constitute a global multiple-metric significance claim. B's legacy BCE is 0.5436,
versus A's 1.2555. Numerical saturation/log-clamping is explicitly part of that metric.
Statistical contrasts are historical, not causal ablation or pure dataset-size effects.
Figures: [accuracy intervals](figures/final_accuracy.pdf), [confusions](figures/final_confusions.pdf),
[ROC](figures/final_roc.pdf), [PR](figures/final_pr.pdf).

| Model | Head parameters | Shared backbone (s) | Head-only (s) | Standalone estimate (s) |
|---|---|---|---|---|
| A | 1180673 | 250.82 | 1.720 | 252.54 |
| B | 262401 | 250.82 | 0.951 | 251.77 |
| C | 1180673 | 250.82 | 1.178 | 252.00 |

B has 77.78% fewer head parameters, but the shared frozen backbone
dominates full inference time. Timing is a single M1/MPS run, not an A100 benchmark.
No scientific OFAT ablation effects were measured; see the planned configuration table
in METHODOLOGY.md and the budget-gated launcher. Grad-CAM/Kepeng findings are missing,
so no spatial facial-region explanation is invented.
