# Task 2 measured learning-curve analysis

Mode: quick; protocol: steps. Completed runs: 3.
These are new measurements, distinct from the paper and historical team checkpoints.
All runs use a fresh frozen-feature LOA-configured [128] head; training membership is
nested by seed; validation membership is fixed. Test data was not accessed.

| Images/class | Validation accuracy | ROC-AUC | F1 | Training accuracy | Validation BCE |
|---:|---:|---:|---:|---:|---:|
| 50 | 69.00% | 0.7651 | 0.6353 | 95.00% | 0.6088 |
| 100 | 69.50% | 0.7707 | 0.6738 | 89.00% | 0.6186 |
| 500 | 73.00% | 0.7854 | 0.7128 | 77.10% | 0.6054 |

The observed validation accuracy increased monotonically across these measured sizes. Adjacent measured changes: 50→100: +0.50 percentage points; 100→500: +3.50 percentage points.
This describes these runs only; increasing training size is not guaranteed to improve
accuracy. Validation BCE is non-monotonic; accuracy and probabilistic loss do not
have to improve together. Completed training exposure was 50 images/class: 50.000 passes; 100 images/class: 25.000 passes; 500 images/class: 6.256 passes. The
short matched-update quick budget is not a convergence study. Marginal changes are paired by seed and normalized per1,000 additional
images/class in figure7; negative changes are retained. Three short-budget points
cannot establish an asymptote or a reliable law of diminishing returns. A short fixed
update budget also changes the number of passes over each subset.

Training/validation BCE and accuracy gaps are measured on the *same validation-selected
checkpoint*, not from the last training mini-batch. Measured gaps: 50 images/class: 26.00 percentage points; 100 images/class: 19.50 percentage points; 500 images/class: 4.10 percentage points. Measured normalized marginal changes: 50→100: +10.00 points per1,000 additional images/class; 100→500: +8.75 points per1,000 additional images/class.
Positive accuracy gaps are consistent
with overfitting but cannot alone diagnose its cause; loss differences also reflect
confidence/calibration. Consult the saved loss/gap tables and figures rather than
assuming a larger dataset removes overfitting.

Only seed42 completed. Mean equals that one observation, sample SD is undefined and is saved as null/blank; error bars are omitted rather than fabricated as zero. Across-seed variance and statistical significance cannot be inferred.
Validation is small in quick mode (100/class); changes can reflect sampling variability.
The same validation split was used historically for LOA and now for checkpoint selection;
these are not independent test/generalization estimates. Hyperparameters are fixed here,
not reoptimized per size. Byte-identical selected train/valid samples were checked and
none overlap, but shared identities/perceptual duplicates remain unassessed.

## Compute benchmark and execution decision

Measured extraction: 1200 images in 18.11s
(66.25 images/s), including decode/preprocess/cache writes.
Measured synchronized optimizer work: 4.36s for
300 updates (68.79 updates/s).
Total measured run wall time: 4.92s, including validation and
checkpoint overhead (feature extraction is separate). Timing is hardware-specific.

Linear projection for120,000 full-cache images: 30.2 minutes;
270,000 optimizer updates: 65.4 minutes. Combined **partial-work estimate** (not a runtime bound):
1.59 hours, before full-validation scoring,
checkpoint I/O, hashing and possible sustained thermal slowdown. These are estimates,
not measured full-experiment times. Short runs include cold-start and resume/kernel
setup overhead, especially the first size; extrapolating that overhead per update can
overestimate sustained optimizer cost. Conversely omitted validation/I/O/thermal
costs can increase total time. The training-time curve is not a clean size-scaling benchmark. No A100 speedup is claimed without measurement.
The cache is about937.5 MiB; bounded batches make it memory-feasible locally, but the
27-run full study is a sustained workload. No numeric long-run budget was supplied;
full mode was not launched. Use the tested self-contained Colab notebook and explicit
full-mode gate for that study, preferably with a GPU. Quick results are not substitutes
for full-size/three-seed measurements.

## Reproducibility

verification.json checks array checksum/shape, class mapping, balance/nesting,
train/valid path and byte-hash separation, seeded initialization, actual Adam settings,
strict head compatibility, checkpoint selection, saved metric recomputation and CPU
score replay. Resume is tested by deliberately pausing quick extraction/training,
and by exact CPU unit tests. Checkpoints and predictions are retained per run.
Figures are PNG300 DPI plus vector PDF. All tables are CSV and JSON.

Source artifacts: quick/steps.
