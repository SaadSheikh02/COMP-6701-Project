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
