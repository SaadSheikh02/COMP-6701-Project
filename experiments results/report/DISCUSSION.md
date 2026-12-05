# Discussion, validity and future work

## Interpretation supported by completed measurements

The defensible contribution is an auditable supervised adaptation and an experimental
pipeline, not a novel GAN or optimizer. The quick learning curve increases in accuracy
(69.00% → 69.50% → 73.00%) while its BCE is non-monotonic (0.6088 → 0.6186 → 0.6054). More data can
change exposure, optimization, confidence and sampling difficulty under fixed updates.
These three single-seed points support a limited observed trend, not a general rule,
a reliable saturation curve, or variance estimates across training seeds. Marginal
per-added-image changes do not establish diminishing returns from this small grid.

Frozen backbone vectors and their common projections cannot move under LOA. The heads
change high-dimensional activations, probabilities and some decisions. Global hidden
silhouette changes from 0.3310 to 0.2520 while small accuracy
changes can go the other way. Local/global geometry summaries do not define the learned
classifier or calibrated uncertainty. PCA retains only 21.86% variance in 2D; actual
classifier restrictions show poor fidelity. t-SNE can preserve neighbourhoods reasonably
without preserving global class geometry or providing an inverse. A visually attractive
embedding is not a decision-boundary or generalization proof.

The final test comparison is strongest as a **fixed historical checkpoint evaluation**.
B−A accuracy is +0.150pp with CI[-0.080,+0.365]pp and p=0.201679.
The small descriptive 0.785% relative error reduction does not establish an accuracy
benefit. No-effect, equivalence and non-inferiority are different claims; the latter two
were not tested. Lower BCE and slightly different rank metrics ask different questions,
with pointwise—not simultaneous—intervals. The baseline's exact-probability saturation
amplifies legacy BCE; stable logit BCE was not retroactively substituted.

C's 93.735% accuracy does not isolate training size: historical seeds, membership,
optimizer settings and update counts are unmatched/unrecoverable. No hyperparameter's
causal contribution can be estimated from A/B alone. Model D and controlled OFAT results
are absent, not negative findings. The preregistered reruns, not narrative assumptions,
are needed to distinguish LR/batch/decay/architecture effects and interactions.

## Threats to validity

1. **Internal validity:** legacy provenance is incomplete; different architectures and
   budgets confound historical comparisons. Source default hyperparameters do not prove
   the exact CLI arguments used to train a checkpoint. Head-only states omit the backbone.
2. **Selection bias:** prior LOA repeatedly used a small validation subset; later checkpoint
   selection also uses validation. PCA fitting is train-only, but that cannot undo prior
   selection bias. Only the final fixed cohort is evaluated prospectively on test.
3. **Prior exposure:** two test examples were inspected during initial pipeline checks.
   This is disclosed and a prespecified exclusion sensitivity is supplied; the test is
   not falsely described as wholly unseen at every prior moment.
4. **Statistical validity:** paired image bootstrap assumes adequate image independence,
   fixes balanced prevalence and excludes training-seed variation. Exact byte overlap is
   absent, but identity/perceptual correlation and pretrained ImageNet overlap are unknown.
   Holm covers three accuracy tests only; other metric intervals are pointwise. Extremely
   small exact p-values require log-space representation, not literal mathematical zero.
5. **Measurement validity:** sigmoid saturation/log-clamping affects BCE; raw logit scales
   and confidence are uncalibrated. Timing includes specified components, warmup/resume
   effects and local hardware, so complexity/speed conclusions are limited.
6. **Construct validity:** generated-versus-real labels are dataset-provided. There is no
   identity recognition, demographic fairness audit, fraud-risk estimate or validation
   on arbitrary modern generators/compression pipelines.
7. **Visualization validity:** different hidden PCA/t-SNE fits are not aligned. PCA favours
   variance rather than class signal; pre-PCA discards dimensions before t-SNE. t-SNE
   cluster distances/areas are unreliable. Inverse-PCA features can be off-manifold.
   The plane is not the complete classifier boundary; no t-SNE boundary or surrogate was used.
8. **External validity:** the paper's dataset/GAN protocol differs, so no direct percentage
   competition or reproduction claim is defensible. Single-dataset, balanced-test scores
   do not determine performance under changing prevalence or distribution shift.
9. **Completion validity:** full Task 2 sizes/three seeds/longer sensitivity, scientific
   controlled ablations, Model D and remote A100 execution remain incomplete. Smoke
   outcomes, registered budgets and bootstrap/embedding seeds are not completed training
   replications. No figures interpolate fictitious full experiments.
10. **Missing explanation dependency:** no gradcam.py or identifiable Kepeng results exist
    locally. Global features/margins cannot substitute for validated spatial heat maps;
    no claims about eye/mouth/background attention are made.

## Conclusions and prioritized future work

A frozen ResNet50/MLP adaptation can be measured reproducibly with strict state loading,
verified labels, nested training subsets, reusable feature caches and predeclared test
statistics. The completed quick study and geometric analysis reveal budget dependence,
projection information loss and the danger of attributing fixed-backbone changes to LOA.
Historical Model C is strong on this test cohort; B's small accuracy difference from A
is inconclusive. These are project findings, not a new state-of-the-art claim.

Next: obtain an explicit execution budget; complete the registered size grid and three
training seeds; compare matched-update with matched-epoch budgets; execute all fixed
OFAT configurations on identical IDs/seeds, report all validation results, and freeze
any future non-adaptive confirmation before test use. Train/validate a genuine full-data
LOA Model D only if budgeted. If redesigning after inspecting current test results,
prefer a fresh independent corpus. Then evaluate generator/domain shift, image corruption,
identity-aware uncertainty and calibration (including stable logit losses in a newly
specified protocol). Obtain Kepeng's actual Grad-CAM code/results before integrating
spatial explanations. No missing experiment or dependency is silently filled in.
