# Task 3 — Feature visualizations, restricted decision functions and margins

New measured analysis on 4,000 deterministic balanced validation images
(2,000/class), with 6 verified historical/Task2 heads.
All heads share the same cached2048-D frozen ResNet50 V2 input vectors and image IDs.
No training, threshold tuning, new checkpoint selection, test access or image extraction
was performed in Part B. Part-A training-only PCA/hidden features and predictions were reused.
These findings are distinct from the paper and historical team claims.

## t-SNE methodology and sensitivity

High-D conditional affinities are p(j|i) ∝ exp(−||x_i−x_j||²/(2σ_i²)); symmetrized
p_ij are compared with Student-t affinities q_ij ∝ (1+||v_i−v_j||²)^−1 in2D.
t-SNE minimizes KL(P||Q)=Σp_ij log(p_ij/q_ij). Perplexity is an effective-neighbourhood
parameter derived from conditional entropy, not a number of classes/clusters.

Backbone inputs were reduced to 50 PCs using the
existing **training-fitted**, unwhitened PCA (retaining
74.60% of training variance), then t-SNE was
fitted to validation inputs. Backbone perplexities are [15.0, 30.0, 50.0]
and seeds [42, 123]. Maximum iterations=1000;
actual sklearn iteration counters, KL, time and all coordinates are stored. ONE embedding
per backbone setting is reused unchanged for every model's truth/prediction/confidence/
error-colour views. The frozen backbone does not move under LOA. Hidden spaces have
separate PCA/t-SNE fits, default perplexity30/seed42; they are not coordinate-aligned.
Use --hidden-sweep for the full hidden setting grid, at additional computational cost.

Backbone trustworthiness(k=10) spans 0.9196–
0.9291, measured on the same fixed balanced
500-image subset (or all if fewer). This describes local neighbourhood preservation
against pre-PCA inputs, not class accuracy or global geometry. Settings were not selected
by classifier performance. KL values across different perplexities or hidden spaces
must not be used to rank classifiers. Inspect all sensitivity panels rather than
choosing only a visually attractive layout. Fits took 183.8s
in total (cached fit timings, excluding figure generation). sklearn t-SNE runs on CPU;
selecting CUDA does not turn it into a GPU implementation.

t-SNE does **not** reliably preserve global inter-cluster geometry, areas or densities.
Rotation, reflection, distances and apparent empty spaces can change across settings.
It does not provide an ordinary inverse or general out-of-sample transform. No artificial
t-SNE boundary, interpolated decision surface or purported inverse was constructed.
Class colours are real=blue/fake=orange; x marks indicate original-head errors.
Confidence=max(p,1−p) is uncalibrated. A separated-looking plot is not proof of the
classifier's high-dimensional separation or generalization.

## Actual discriminator restricted to a PCA plane

For feature z, training mean μ, and first-two principal axes U₂ (columns), let
u=U₂ᵀ(z−μ). Reconstruct ẑ=μ+U₂u, setting every omitted centered PCA coordinate to
zero, its training mean. The plotted function is **f(u)=D(μ+U₂u)** and the contour
is f(u)=0.5, evaluated through the actual trained discriminator. Implementation calls
PCA.inverse_transform on the existing first-two-component estimator. This equals a
full inverse coordinate vector [u₁,u₂,0,…,0] without allocating huge zero arrays.

The complete boundary is {z:D(z)=0.5} in2048 dimensions. The plot is only its
restriction/intersection with one affine plane. It is not the entire decision boundary
or a separately trained surrogate. All comparisons use identical PCA, mean, grid limits,
200×200 grid, samples, and probability
scale0–1. Regions classify reconstructed points, not the original high-D samples.
Overlay x markers denote original high-D errors; a sample can disagree with the
background region simply because its omitted coordinates matter.

Two PCs explain 21.86% of training variance.
Mean feature-coordinate MSE is 0.042523; mean L2 error
is 9.1506. These errors are feature-space units, not
pixel/image reconstruction errors. PCA inverse reconstruction does not generate a
face image. Some reconstructed/grid pooled coordinates are negative (rates saved),
which the original final-ReLU pooled features cannot produce. Even nonnegative grid
points need not lie on the face-feature manifold.

| Model | Original/reconstructed decision agreement | Mean probability difference | Original accuracy | Reconstructed accuracy |
|---|---:|---:|---:|---:|
| default | 49.60% | 0.4760 | 93.23% | 51.23% |
| train_500 | 53.10% | 0.4538 | 81.92% | 54.33% |
| train_500_loa | 53.12% | 0.4037 | 82.30% | 54.37% |
| task2_quick_size_000050_seed_42 | 57.75% | 0.1064 | 69.35% | 50.65% |
| task2_quick_size_000100_seed_42 | 57.40% | 0.0864 | 70.12% | 49.98% |
| task2_quick_size_000500_seed_42 | 55.90% | 0.0944 | 73.52% | 53.92% |

Agreement=mean[1(argmax original = argmax reconstructed)] at threshold0.5.
Probability difference=mean|D(z)−D(ẑ)|; per-image reconstruction MSE=||z−ẑ||²/2048.
Feature reconstruction error is model-independent; decision/probability distortion is
model-dependent. Training variance explained is not a guarantee of classifier fidelity.
The measured agreement and probability changes show why this slice should be interpreted
as a restriction, never as a replacement for the high-D classifier. No surrogate was
needed; consequently there is no surrogate fidelity mixed into these scores.

## Original logit classification margins

The actual last Linear output s(z), before Sigmoid, is used directly; logits are NOT
recovered by inverse-sigmoid of clipped/saturated probabilities. With real y=1 and
fake y=0, t=2y−1∈{−1,+1} and signed margin **m=t·s(z)**. Negative m means a strict
wrong-side decision, positive m means the correct side. Exact m=0 ties are counted
separately because p>=0.5 predicts real. Low confidence means max(p,1−p)<
0.6, equivalent to |s|<log(.6/.4)≈0.4055
at the default threshold. This is a predefined descriptive cutoff, not an optimized threshold.

| Model | Negative-margin fraction | Low-confidence fraction | Median signed margin | Mean confidence on errors |
|---|---:|---:|---:|---:|
| default | 6.78% | 2.38% | 6.5834 | 0.8079 |
| train_500 | 18.07% | 2.80% | 8.4174 | 0.9036 |
| train_500_loa | 17.70% | 5.33% | 3.5067 | 0.8160 |
| task2_quick_size_000050_seed_42 | 30.65% | 50.35% | 0.2765 | 0.5806 |
| task2_quick_size_000100_seed_42 | 29.88% | 62.45% | 0.2235 | 0.5608 |
| task2_quick_size_000500_seed_42 | 26.47% | 56.30% | 0.2722 | 0.5644 |

The historical500/class baseline has 18.07% negative margins,
versus 17.70% for LOA. Low-confidence fractions (<0.6) are
2.80% versus 5.33%. Median signed
logit margins are 8.4174 versus 3.5067.
Mean confidence on errors is 0.9036 versus
0.8160. These are descriptive score-scale differences:
a more extreme logit is not a more reliable or calibrated prediction. The heads
have different architectures and historical update budgets; do not attribute every
difference causally to LOA. Paired per-image margin/confidence differences are saved.
Their PCA-slice agreement with original decisions is 53.10%
versus 53.12%, so the common2D slice cannot be substituted
for either full high-D classifier when reporting classification performance.

Full signed-margin histograms retain the full range. A separate CDF explicitly zooms
−5 to+5; it does not replace the full distribution. Correct/incorrect confidence
histograms are conditional densities with sample counts. Raw margin magnitudes reflect
head/logit scale and should not be treated as universally comparable calibrated certainty.

## Part A context and limitations

Part A already showed identical backbone coordinates, only21.86% training variance
in two PCs, and different model-specific256-D/128-D hidden representations. Its historical
baseline/LOA hidden silhouette did not improve uniformly with optimization, despite
similar accuracy. Part B complements that descriptive result with actual-head fidelity
and margin measurements; it does not establish a causal LOA improvement or monotonic
training-size effect. Short-budget Task2 quick heads are not matched to the historical
training durations. Validation influenced both past hyperparameters and checkpoint
selection; this is not an independent test evaluation. Selected byte-identical
train/validation images were checked in Part A, but identities/perceptual duplicates
and ImageNet overlap remain unassessed. No repeated-seed classifier uncertainty or
statistical significance is claimed from embedding seeds.

## Saved artifacts and reproducibility

- tsne/: every embedding NPZ, all coordinates/labels/IDs CSV, parameter/timing/local-
  fidelity tables, and truth/prediction/confidence/error plots. Existing input hashes
  and output contracts prevent silently mixing changed sources/features/checkpoints.
- decision_boundary/: shared grid/probabilities NPZ, per-image reconstructed predictions
  and errors CSV/NPZ, actual probability contours/regions and slice-fidelity tables.
- margin_analysis/: original logits, signed labels/margins, confidence/correctness CSV,
  paired baseline/LOA differences and distribution figures.
- notebooks/COMP6701_Task3_Decision_Analysis.ipynb: configurable Drive/local paths,
  dependencies, cache/checkpoint reuse, smoke/full execution and result presentation.

All plots are300-DPI PNG and PDF. No image dataset copies, test predictions, synthetic
results or fabricated t-SNE boundaries were produced. --resume reuses compatible saved
embeddings and recomputes derived views; changed contracts require a new output path.
