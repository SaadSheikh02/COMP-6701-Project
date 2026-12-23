# Contribution summary: assigned Tasks 2 and 3

This statement describes artifacts implemented in the shared workspace. It does not
assert sole authorship of the teammates' model/search code, paper or dataset. Human
contributors should review names/attribution before submission. The original scripts,
checkpoints and data were preserved. These are engineering/research-assistance tasks,
not a claimed novel optimizer or architecture.

## Task 2 — completed implementation and bounded experiment

Implemented deterministic balanced nested class prefixes, fresh same-seed head
initialization, configurable size/seed grids, matched-step/epoch protocols, fixed
validation selection, cached exact ResNet50 vectors, checksum/recipe invalidation,
CPU/MPS/CUDA selection, disk-backed arrays and resumable extraction/optimizer state.
Verified cache/direct scores, labels, membership separation, initialization and metrics.
Executed only quick sizes 50/100/500, seed 42, 100 updates, fixed 200 validation images;
produced measured curves, losses, gaps, timing/marginal tables and a portable notebook.
Observed accuracy 69.00% → 69.50% → 73.00% and non-monotonic loss 0.6088 → 0.6186 → 0.6054; one-seed
SD is undefined. The full grid/three-seed scientific experiment was NOT completed.

## Task 3 Part A — completed configured PCA analysis

Reused frozen features, exact output-input hidden activations and strict-compatible
historical plus Task 2 heads. Fitted PCA on 4000 training images and transformed 4000
fixed validation images; shared backbone coordinates are identical across models.
Saved original arrays/IDs/predictions/confidence and model-specific hidden projections,
full variance spectra, centroid/scatter and sampled silhouette metrics. Two backbone
PCs retain 21.86%; 424 retain 95%. Explained why2D separation is not the
actual high-dimensional classifier and why separate hidden axes cannot be aligned.

## Task 3 Part B — completed configured decision analysis

Ran 12 t-SNE embeddings (six backbone settings plus six default hidden views), reusing
each shared embedding for all prediction/confidence/error overlays. Implemented the
actual discriminator on a common two-PC affine grid, evaluated reconstruction fidelity,
and extracted original pre-Sigmoid signed margins. The configured4000-image slice has
poor agreement with the original historical models; no t-SNE boundary, inverse or
unlabelled surrogate is presented as the actual classifier. Saved all numeric evidence
and publication figures, with an executed portable notebook and focused tests.

## Supporting final evaluation and reporting

Prepared a validation-only protocol freeze, fixed historical A/B/C test inference,
paired class-stratified confidence intervals, exact McNemar/Holm contrasts, parameter
counts/timing and an exact-byte audit. Registered but did not scientifically train
controlled OFAT models. Organized a verifiable report package from existing outputs.
The reporting task performs no new model fitting, test inference or data copying.

## Incomplete work and missing dependencies

- Full-size/three-seed Task 2 learning curves and scientific epoch sensitivity.
- Controlled LR/batch/decay/architecture effects; only tiny pipeline smoke checks exist.
- A verified full-training LOA Model D and any claim about its performance.
- Remote Colab/A100/Drive execution tests (local notebook execution was verified).
- Kepeng's gradcam.py/validated spatial findings; identity/fairness/domain-shift audits.
- Exact historical optimizer/seed/membership/backbone provenance beyond what raw states
  and supplied logs establish. Do not substitute source defaults for missing facts.
