# Final evaluation and controlled-ablation status

Protocol frozen at 2026-11-28T20:31:41.205725+00:00 before current test inference. Threshold0.5,
real=positive. A/B/C checkpoint hashes, cohort, metrics, bootstrap and contrasts were
fixed using training/validation only. C was preselected by validation BCE; no test
score changed the model/threshold/checkpoint. Primary cohort:all20000 test images.
The initial audit inspected two images only for pipeline sanity; no aggregate test
selection occurred. A separately predeclared19998-image sensitivity excludes those
first-per-class examples. See frozen_protocol.json/.md/.sha256 and test_manifest.csv.

| Model | Test accuracy, paired-bootstrap95% CI | ROC-AUC | F1 | BCE |
|---|---:|---:|---:|---:|
| A | 80.89% [80.34%, 81.42%] | 0.8883 | 0.8055 | 1.2555 |
| B | 81.04% [80.48%, 81.57%] | 0.8892 | 0.8069 | 0.5436 |
| C | 93.73% [93.41%, 94.07%] | 0.9850 | 0.9362 | 0.1723 |

A=historical default nominal500/class; B=historical LOA nominal500/class;
C=historical default nominal full50000/class. D has **no verified trained checkpoint**
and no result is invented. The full available training split was balanced50000/class,
but historical head files do not prove exact membership, seeds or optimizer arguments.
Models used different inferred update counts1401/3001/6001. These are HISTORICAL
comparisons, not controlled causal effects of LOA or data size.

B−A accuracy difference: +0.150
percentage points, paired95% CI[-0.080,
+0.365]. Relative error reduction:
+0.78% (negative means increased error).
Exact McNemar p=0.201679; Holm-adjusted p=
0.201679. Numerical p=0, if present, denotes floating underflow,
not mathematical zero. Do not assume optimization improves test accuracy, and do not
interpret historical significance as causal attribution to a hyperparameter.

## Statistical definitions and limits

All models use IDENTICAL test rows. 2000 paired bootstrap replicates
resample images within true class (seed2026) and share the resampling
weights across all models. Percentile95% intervals are pointwise; they condition on
fixed trained models and balanced prevalence, not training-seed variability. The predeclared exact-byte audit hashed all120000 train/validation files and all20000
test files, finding 0 overlapping pairs; no test rows were dropped based on this
diagnostic. Shared identities/near duplicates can violate image independence; cluster IDs were unavailable.
Exact two-sided McNemar tests paired correctness discordances. Holm correction covers
the three predeclared accuracy contrasts; no McNemar p-value is claimed for AUC/BCE.
Accuracy/F1 etc use real positive; PR-AUC is trapezoidal, distinct from saved average
precision. BCE matches legacy CPU float64 Sigmoid-probability BCE with log clamp−100,
including saturated scores. Relative error reduction=(error_reference−error_new)/
error_reference; it is undefined if reference error is0. Saved paired differences
for all nine metrics retain signs and their appropriate natural units.

Inference time is synchronized transfer+backbone plus individual head forward. All
heads reused identical frozen features, so shared backbone time is included in each
standalone estimate, not summed as three independent measurements. Warmup, image
decode, hashing, disk flush, metrics/bootstrap are excluded. Head parameter counts
refer to parameters trainable DURING training; inference gradients are disabled.
Frozen backbone parameters are separately counted. This is a single local timing
measurement, not a hardware-independent latency comparison.

## Controlled OFAT ablation — registered, not scientifically executed

Six configurations are prepared: verified source baseline; learning-rate-only change;
batch-size-only change; weight-decay-only change; architecture-only change; complete
LOA. Values are exactly baseline lr2e-4,batch64,classifier[512,256],decay0 versus LOA
lr6.558e-5,batch32,classifier[128],decay1e-5, with Adam betas(.5,.999) fixed. These
are the actual search_supervised.py groups; no extra LOA mechanism is invented.

The preregistered controlled study uses500 real/fake per seed42/123/2026, identical
seeded per-class training prefixes, frozen V2 features, a fixed validation cohort,
fresh paired initialization within architecture,5000 matched optimizer updates,
validation every250, earliest minimum-validation-BCE checkpoint and threshold0.5.
Matched-epoch sensitivity is separate because batch size inherently changes exposure
under matched steps. OFAT does not identify interactions or additive causal shares.
All future models must be compared on validation before a separately frozen test
cohort; current test results cannot change this predeclared plan.

No numeric long-run retraining budget was supplied, so scientific ablation values
are **pending**, not fabricated from historical checkpoints. Tiny smoke runs only
verify configuration/sampler/resume behavior; they are not hyperparameter findings.
See ../ablation/ablation_plan.json, configurations.csv, colab_config.yaml and README.md.
The budget-gated Colab workflow is runnable. Future same-test reuse must remain
non-adaptive to these already-reported test results.

## PCA, margins and missing Grad-CAM dependency

Part A showed frozen backbone coordinates are identical across heads, while hidden
spaces and decisions differ; global hidden silhouette did not universally improve
after LOA. Part B's actual2D PCA restrictions retained21.86% training variance and
agreed with original historical decisions only49.6–53.125%. They are not the full
classifier boundary, and t-SNE has no ordinary inverse or genuine classifier boundary.
Original-logit margins/confidence describe historical validation predictions, not
an explanation of causal test improvements. Classifier decision/score differences
can coexist with similar accuracy and different overconfidence on errors.

No gradcam.py or identifiable Kepeng results were available in the workspace.
Consequently no spatial facial-region findings are inferred or recreated. Those
files/results are the missing dependency for Grad-CAM integration; PCA/margins alone
cannot identify what facial region the network attends to.

All probabilities, manifest/image hashes, bootstrap replicates, model/statistical
CSV tables, confusion matrices and sensitivity outputs are retained. No retraining,
new model selection, threshold tuning, invented D result or test-driven ablation
configuration choice occurred after the freeze.



## Detailed interpretation of the measured final contrasts

B has +30 net additional correct decisions relative to A out of20000:
+0.150 percentage points,
paired95% CI[-0.080, +0.365].
Holm-adjusted exact McNemar p=0.2017. The paired interval includes zero and the Holm-adjusted test does not reject an accuracy difference at0.05. This is NOT a formal
equivalence or non-inferiority finding (no such margin was preregistered).

B−A ROC-AUC difference is +0.000925, with pointwise
paired95% CI[+0.000223, +0.001618]. BCE difference
is -0.711914, CI[-0.776517, -0.649133].
These score-based differences are not the same question as accuracy. AUC/BCE intervals
are pointwise across multiple reported metrics, not family-wise adjusted tests.
B uses 77.78% fewer head parameters. Its lower test BCE is consistent
with the more moderate confidence on historical validation errors seen in Task3 margins,
but no formal calibration study or isolated hyperparameter attribution is established.

C was selected BEFORE test by validation BCE. Its test performance cannot isolate
the effect of more data because historical budgets, IDs/seeds and potentially optimizer
arguments are unmatched. The validation-to-test accuracy changes are A: -1.035pp; B: -1.260pp; C: +0.510pp; sampling differences/selection bias are possible, not proved
causes. Controlled ablation contributions remain unmeasured until the registered
matched reruns are completed within an approved budget. No effect is assigned to LR,
batch size, decay or architecture from these historical differences alone.

For the very large C contrasts, raw SciPy exact p-values underflow to floating zero.
mcnemar_numerical_precision.csv evaluates the SAME symmetric binomial tails in log
space, with scientific-notation strings and Holm adjustment; no new statistical test
or comparison was selected. Primary numeric tables/protocol/bootstrap remain unchanged.

## Exploratory numerical diagnostic (not a new selection criterion)

probability_saturation_diagnostic.csv counts exact0/1 sigmoid outputs and errors.
The frozen legacy probability-BCE clamps log terms at−100; an incorrect saturated
probability contributes100/N to mean BCE. Thus the BCE gap reflects both scoring
confidence and finite-precision saturation, not a standalone formal calibration
result. No retrospective switch to logit-space BCE or change of the frozen metric
was made. This descriptive diagnostic does not alter the primary statistical family.
