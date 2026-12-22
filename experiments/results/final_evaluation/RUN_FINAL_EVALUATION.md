# Final evaluation reproduction and scope

The historical A/B/C test evaluation has completed. Its frozen protocol JSON/SHA256,
checkpoint/source hashes, predictions, features, image hashes, bootstrap replicates,
metrics, paired statistics and verification evidence are retained here. D has no
verified trained full-data LOA checkpoint; unavailable_models.csv has no invented
numeric results. Controlled scientific ablations are preregistered but pending an
approved training budget; see ../ablation/README.md and colab_config.yaml.

From project/ with the isolated environment:

```bash
source .venv-comp6701/bin/activate
python COMP-6701-Project-main/experiments/verify_final_evaluation.py
python COMP-6701-Project-main/experiments/summarize_final_evaluation.py
```

The initial prospective sequence was:

```bash
python COMP-6701-Project-main/experiments/task4_ablation.py
python COMP-6701-Project-main/experiments/final_evaluation.py --freeze
python COMP-6701-Project-main/experiments/final_evaluation.py --evaluate-test
```

Do not refreeze or change thresholds/models based on reported test scores. A freeze
file is never overwritten. The source/checkpoint/protocol hashes are checked before
any test inference; initial freeze reads training/validation evidence only. The
current cohort is not an adaptive search across all historical epochs.

For an interrupted evaluation only, resume the SAME frozen protocol and backend:

```bash
python COMP-6701-Project-main/experiments/final_evaluation.py --evaluate-test --resume
python COMP-6701-Project-main/experiments/summarize_final_evaluation.py
```

This reuses committed test feature/probability batches. If already complete, it checks
hashes and recomputes descriptive statistics, without new model fitting/selection.
The verifier alone avoids image re-extraction and checks saved metrics/CIs/paired
contrasts/parameter counts, source/state hashes and selected CPU head replay.
Scientific training is NOT launched by final_evaluation.py.

Primary test sample is all20000 official images. The initial audit inspected two
examples solely for pipeline sanity; no aggregate selection used them. The frozen
strict-unseen sensitivity excludes those two first-per-class files (19998 images).
The full exact-byte diagnostic checks120000 train/validation files against all test
files, without adapting/filtering the primary cohort. Identity/perceptual overlaps
remain unassessed; image-level CIs are conditional on fixed trained models.

model_comparison.csv has all requested point metrics,95% intervals, confusion counts,
head trainable-parameter counts and local inference timing. The timing includes the
shared backbone in each standalone estimate; do not sum them as independent runs.
statistical_comparison.csv reports paired differences for all nine metrics, percentage-
point accuracy changes and relative error reduction, exact McNemar and Holm for the
three predeclared accuracy contrasts. Pointwise bootstrap intervals are not a global
multiple-metric significance claim. Small same-model differences do not establish
formal equivalence/non-inferiority. For extreme p-values, mcnemar_numerical_precision.csv
retains log10/scientific-notation exact tails rather than interpreting floating0 as
mathematical0. All primary data/protocol tables remain unchanged by that supplement.

BCE deliberately uses the legacy sigmoid-probability evaluation convention. Numerical
saturation is diagnosed separately, not silently changed after protocol freeze.
No gradcam.py/Kepeng results were found; no spatial attention findings were recreated.
PCA/margins are integrated only as descriptive validation analyses, not causal spatial
or hyperparameter explanations. See final_analysis.md for measured conclusions/limits.
