# Project progress — 2026-11-28

- [x] Read baseline paper and both original Python source files; preserve original artifacts.
- [x] Audit all split/class counts and metadata; inspect LOA summary and missing trial logs.
- [x] Configure isolated native Apple Silicon environment and automatic CUDA → MPS → CPU.
- [x] Implement common.py and evaluate_checkpoints.py with architecture inspection,
      strict state-dict loading, frozen V2 ResNet50, real-positive labels, deterministic
      balanced manifests, saved scores, all requested metrics, plots and provenance.
- [x] Pass 20 real + 20 fake validation smoke evaluation for all three candidates.
- [x] Evaluate all three supplied candidates on the same seed42 validation subset:
      2,000 real + 2,000 fake images. Select among candidates by minimum validation BCE.
- [x] Verify known metrics, incompatible-checkpoint rejection, deterministic balanced
      sampling, and rejection of test evaluation without explicit final-protocol opt-in.
- [x] Repeat the 4000-image evaluation: identical scores; recompute every metric from saved CSVs.
- [x] Inspect confusion/ROC plots and quantify reconstructed prior-LOA validation overlap (64 images).
- [ ] Evaluate full 20,000-image validation only if later needed; not required for this step.
- [x] Implement Task 2 size grid, seeded per-class shuffled orders, nested balanced
      subsets and configurable seeds42/123/2026.
- [x] Implement fixed-LOA matched-step training plus matched-epoch sensitivity;
      keep validation membership and checkpoint criterion fixed within each mode.
- [ ] Run the controlled size experiments before drawing conclusions; implementation
      and smoke tests alone do not establish a dataset-size effect.
- [ ] Recover historical run commands/backbone identity if possible; optimizer settings
      cannot be proven from raw head state dictionaries.
- [ ] Hash all dataset images across splits; assess perceptual duplicates/shared identities.
- [ ] Complete full image decode/integrity scan before larger experiments.
- [x] Freeze historical A/B/C final-test protocol/checkpoints/threshold using validation,
      then complete the official test evaluation (Task4 below). The earlier evaluation
      stages used validation; the initial audit exposed only two pipeline-check images.
- [x] Implement resumable, content-addressed float32 memory-mapped feature caches,
      image/feature hashes, deterministic V2 preprocessing and direct/cached parity checks.
- [ ] Run authorized controlled dataset-size experiments, preferably on Colab A100.
- [x] Task 3 Part A: train-fitted PCA, full variance spectra, shared-backbone coordinates
      and model-specific hidden-layer projections on fixed validation images.
- [x] Bounded seeded t-SNE with documented perplexity/PCA preprocessing (Part B below).
- [x] Explain actual PCA restriction versus full/surrogate boundaries; analyze original logits/errors/margins.
- [ ] Validate actual CUDA/A100 execution; code includes deterministic cuBLAS configuration,
      but only MPS was available here.

Evaluation artifacts: results/checkpoint_evaluation/ (relative to this directory).
Smoke artifacts: results/checkpoint_evaluation_smoke/.
The main summary documents model selection, all measured scores, comparison limitations,
reference values and timing conventions. The full-data baseline and 500/class baseline
are observational size comparisons; the 500/class baseline/LOA pair shares nominal size
and evaluation data but has different architecture and training budgets.

The earlier checkpoint-evaluation step performed no training or independent test
evaluation. Task 2 implementation below adds only bounded smoke training.


## Task 2 implementation and bounded smoke tests

- [x] Add extract_features.py, task2_learning_curve.py, task2_support.py,
      configs/task2.yaml, tests/test_learning_curve.py and TASK2_README.md.
- [x] Confirm original weights.transforms() has no stochastic augmentation; cache
      exact 2048-D frozen ResNet50 V2 vectors without extra feature normalization.
- [x] Pass unit tests covering nested balance/no replacement, deterministic tails,
      fixed validation/train-only planning, stale/corrupt/unverified cache rejection,
      exact CPU resume before/after validation, fresh initialization and contract rejection.
- [x] Smoke cache: 16 training +16 validation images; pause after8 rows and resume.
      Sampled direct/cache feature and score differences were zero on MPS.
- [x] Matched-step smoke:4 and8 images/class, seed42,4 updates/run; deliberately
      interrupt/resume after validation to exercise MPS model/optimizer/RNG restoration.
- [x] Matched-epoch smoke: same tiny subsets,2 epochs/run.
- [x] Document exact macOS and Colab quick/full/epoch-sensitivity commands, resumption,
      resource expectations, output provenance and scientific interpretation limits.
- [x] Execute QUICK mode (50/100/500 per class, seed42,100 updates/run,
      100 validation/class); complete and independently verified.
- [ ] Execute FULL matched-step mode explicitly when requested (nine sizes, three
      seeds,10000 updates/run, full validation); NOT run during implementation.
- [ ] Execute FULL matched-epoch sensitivity (100 epochs); NOT run during implementation.
- [ ] Inspect convergence/budget sensitivity and report seed variability before interpreting curves.

Quick results now exist under results/task2/quick/steps/; full results do not.
The implementation-stage smoke artifacts live under
results/task2/smoke/; the initial smoke before the large-manifest progress-write
optimization is preserved separately under results/task2/smoke_initial/.
No existing teammate script, checkpoint, dataset or checkpoint-evaluation result was
modified. No test images were accessed. CUDA/A100 execution remains unverified.
See TASK2_README.md for commands; stop after implementation/testing.


## Task 2 quick execution, benchmark and notebook

- [x] Inspect existing implementation/config/smoke evidence before quick execution.
- [x] Instrument synchronized optimizer timing and cache extraction timing.
- [x] Save whole-training-set BCE/accuracy on the validation-selected checkpoint,
      model config, lr/batch/decay, epochs/updates, elapsed/optimizer time and checkpoint path.
- [x] Complete all three quick runs; pause/resume extraction after32 rows and first
      training run after25 updates. Completed-run resume skips verified checkpoints.
- [x] Independently verify quick cache checksum/parity, labels, balanced nested
      membership, train/valid path and byte-hash disjointness, seeded initialization,
      Adam groups/LOA settings, minimum-validation-BCE selection, saved metrics and CPU replay.
- [x] Create task2_report.py; save run and aggregate CSV/JSON, paired marginal changes,
      benchmarks, seven publication PNG300-DPI/PDF plots and task2_analysis.md.
- [x] Create self-contained notebooks/COMP6701_Task2_Learning_Curve.ipynb with embedded
      code/config, Drive mounting, configurable paths, dependencies, device selection,
      persistent caching/checkpoints, resume and full-run time-budget gate.
- [x] Execute all12 notebook cells locally using the completed quick cache/runs;
      validate notebook format and generated outputs. Colab/A100 itself remains untested.
- [x] Rerun all five Task2 unit tests successfully; preserve execution logs under results/task2/logs/.
- [ ] Full27-run, three-seed study not started: measured partial-work projection is
      about1.6 hours locally, excluding full-validation and other overheads. No numeric
      long-run execution budget was supplied. Use the notebook/commands with an approved budget.

Quick measured validation accuracy:69.0%,69.5%,73.0%; ROC-AUC:0.7651,0.7707,0.7854.
This is a short-budget, small-validation, single-seed trend, not proof of monotonic
improvement in general or reliable diminishing returns. Sample SD over one seed is
undefined and saved blank/null; no missing full/seed results were fabricated.
Training/validation identities and perceptual duplicates remain unassessed, despite
zero byte-identical selected train/valid overlap. Independent test data was untouched.
The old smoke evidence is preserved; its prior 'quick not run' status describes the
implementation stage only. Current execution status is recorded here and in quick/steps/.


## Task 3 Part A — PCA feature-space analysis

- [x] Implement task3_pca_analysis.py using strict common.py checkpoint loaders and
      frozen ResNet50 V2 inputs; support additional Task2 raw heads via --checkpoint.
- [x] Smoke test20 train/class and20 valid/class across all six available heads.
- [x] Pass four focused tests: train-only fit, analytical scatter definitions,
      exact output-input hidden activations, balanced deterministic silhouette sampling.
- [x] Complete the configured larger analysis:2000 train/class for PCA fitting and
      2000 valid/class for all six model comparisons. This is8000 selected images,
      not the full100k training/20k validation dataset.
- [x] Reuse1036 compatible Task2 cached vectors; extract6964 missing vectors on MPS.
      Sampled direct/cache parity is exact; original and hidden arrays are retained.
- [x] Use one shared backbone PCA and separate PCA for each model's hidden space.
      Verify means against training-only rows and replay validation transforms.
- [x] Save predictions/confidence/errors, relative IDs/hashes, PCA estimators and
      coordinate arrays, explained/cumulative variance, centroids and all requested
      original/2D/95%-variance separability metrics.
- [x] Generate eight publication figure pairs (300-DPI PNG/PDF), consistent class
      colours (real blue/fake orange), and error x markers.
- [x] Independently verify24000 predictions,21 quantitative metric rows, variance
      sums, shared coordinates and reproduction of the earlier historical metrics.
- [x] Write results/task3/pca/pca_analysis.md with methods, actual observations and limits.
- [x] Part A completed first; Part B t-SNE/restricted-boundary/margin analyses subsequently
      completed below. No surrogate was fitted.

Observed shared-backbone PC1+PC2 explain21.86% of training variance;424 PCs retain95%.
The historical500/class baseline and LOA heads change93/4000 decisions and have
separate256-D/128-D hidden spaces. Original hidden silhouette is0.3310 versus0.2520,
so improved Euclidean class separation after LOA is not established. The frozen
backbone vectors/coordinates are identical across all models. Classifier accuracy,
hidden clustering metrics and2D visual separation must not be conflated.
No model training, test-split access, checkpoint changes or Task2 rerun occurred.
Part A stopped at its requested scope; the later explicit Part B request is completed below.


## Task 3 Part B — t-SNE, actual decision restrictions and margins

- [x] Inspect and reuse verified Part-A PCA/feature/prediction assets and six raw heads.
- [x] Add task3_tsne_analysis.py, task3_decision_boundary.py,
      task3_decision_common.py and task3_decision_report.py.
- [x] Pass boundary smoke (20/class,20×20 grid) and t-SNE smoke
      (30/class,perplexity30,seed42,300 iterations).
- [x] Pass four focused tests: exact inverse-slice equivalence, signed labels,
      saturated true logits/threshold ties and resume-contract rejection.
- [x] Complete4000-image analyses: backbone3 perplexities×2 seeds; six separate
      hidden embeddings atperplexity30/seed42 (12 fits total). Optional full hidden
      sweep is supported but was not run. Pre-PCA uses up to50 training-fitted PCs.
- [x] Evaluate actual classifier probability regions/0.5 contours on one shared
      200×200 training-PCA plane, with the same limits/samples/colour scale for all heads.
- [x] Save original/reconstructed predictions, agreement, probability MAE, reconstruction
      MSE/L2 and training explained variance. No surrogate/t-SNE boundary was drawn.
- [x] Save actual original pre-Sigmoid logits, signed margins, negative-margin fractions,
      predefined low-confidence fractions, paired baseline/LOA changes and confidence/error plots.
- [x] Independently replay grid probabilities on CPU; recompute margin/fidelity summaries,
      verify all12 embeddings/sample IDs and all publication figures (300-DPI PNG/PDF).
- [x] Create notebooks/COMP6701_Task3_Decision_Analysis.ipynb with embedded code,
      configurable Drive/local inputs, dependency/device setup, smoke/full stages and resume.
- [x] Execute all10 notebook cells locally against real cached assets; verify embedded
      source parity. Drive mounting/A100 execution remain untested remotely.
- [x] Write results/task3/task3_analysis.md, task3_summary.json and RUN_TASK3.md;
      archive unit/smoke/full/notebook logs and independent verification.

Measured original/reconstructed agreement:default49.60%,500/class baseline53.10%,
LOA53.125%. The2D PCA slice retains21.86% training variance and is a poor substitute
for the full classifier. Original negative-margin fractions:6.775%,18.075%,17.70%.
Baseline/LOA mean confidence on errors:0.9036/0.8160; raw logit scales differ and are
not calibrated confidence or isolated causal LOA effects. Shared backbone t-SNE
coordinates are identical across model-colour comparisons, not moved by LOA.
No classifier training, new image extraction, test access or original artifact changes
occurred in Part B. All requested configured analyses are complete; stop here.


## Task 4 — Frozen historical final evaluation and controlled-ablation preparation

- [x] Inspect sources/logs/verified results; establish that A/B/C are historical,
      with unverified IDs/seeds/optimizer arguments and different inferred update counts.
- [x] Confirm no verified full-data LOA Model D; do not assign it numerical results.
- [x] Confirm gradcam.py/Kepeng results unavailable locally; record missing dependency
      rather than inventing spatial interpretations from PCA/margins.
- [x] Add task4_ablation.py, final_evaluation.py, final_statistics.py,
      verify_final_evaluation.py, summarize_final_evaluation.py and run_ablation_colab.py.
- [x] Register six OFAT configurations BEFORE test: baseline,LR-only,batch-only,
      decay-only,architecture-only,complete LOA. Fixed500/class,seeds42/123/2026,
      matched5000 updates, fixed validation cohort and earliest minimum-BCE selection;
      separately support matched100-epoch sensitivity. No new LOA mechanisms.
- [x] Tiny validation-only smoke: six configurations×4 updates, not scientific
      ablation results. Fresh same-architecture initializations/membership verified.
- [x] Five tests passed: weighted bootstrap vs literal resampling with ties/saturation,
      paired identical-model CIs/exact McNemar, OFAT/Holm, unapproved-budget rejection
      and hard timeout termination of the process session (including nested workers).
- [x] Freeze immutable protocol/hash/source/checkpoint identities before current test
      access. Select primary C using existing validation BCE; retain all A/B/C for comparison.
- [x] Score all20000 official test images with identical frozen V2 features,threshold0.5,
      real positive; save60000 predictions and resumable feature/probability caches.
- [x] Disclose initial two-image smoke exposure; report the prospectively fixed19998-
      image strict-unseen sensitivity without retuning or cohort cherry-picking.
- [x] Full exact-byte leakage audit:120000 train/valid vs20000 test images,zero overlaps.
      Identities/perceptual duplicates remain unassessed.
- [x] Calculate all requested metrics,confusions,head parameter counts and synchronized
      inference timing. Perform2000 paired class-stratified bootstrap replicates,
      exact two-sided McNemar and Holm over three planned accuracy contrasts.
- [x] Independently recompute all metrics/CIs/paired contrasts/error reductions and
      replay actual saved test features through CPU heads; verify source/state hashes.
- [x] Preserve extreme McNemar tails in log/scientific notation (avoid interpreting
      floating0 as mathematical0), and diagnose legacy-BCE probability saturation.
- [x] Write final_analysis.md,model_comparison.csv,statistical_comparison.csv,
      confidence-interval/ROC/PR/confusion figures,interpretation and reproducibility docs.
- [x] Provide budget-gated runnable Colab YAML/launcher with persistent extraction/
      training resume and validation-only partial/full summaries; dry-run checked.
- [ ] Scientific controlled ablations remain untrained: no numeric long-run budget
      was approved. No hyperparameter contribution or Model D score is fabricated.
- [ ] Future controlled models require completing preregistered validation runs and
      a separately frozen non-adaptive final cohort; do not tune using current test results.

Final test accuracy:A80.890%,B81.040%,C93.735%. B−A:+0.150pp,paired95% CI
[−0.080,+0.365]pp,relative error reduction0.785%,exact/Holm McNemar p0.201679:
insufficient evidence of an accuracy difference, not formal equivalence. B has much
lower legacy BCE(0.5436 vs1.2555); A has46 saturated-probability errors, making the
numerical convention relevant. C's historical advantage cannot isolate dataset size
from budget/seed/member/optimizer confounding. Results are newly measured, not paper
results or controlled causal effects. All frozen primary numeric tables are verified.
No expensive retraining or unregistered new-model test evaluation was launched.
Stop after this final historical evaluation and controlled-study preparation.

## Final research materials — 2026-11-28

- [x] Read the supplied baseline paper, preserved implementation/search log and verified
      Task 2/3/final outputs; distinguish paper methods, historical reports, newly
      verified measurements, tiny smoke checks and unexecuted experiments.
- [x] Correct LOA terminology: actual source calls Lyrebird (`loa_lyrebird`), not Lion.
      Cite primary method publications; do not invent optimizer mechanics or novelty.
- [x] Create `report/METHODOLOGY.md`, `RESULTS.md`, `DISCUSSION.md`,
      `CONTRIBUTION_TASK2_TASK3.md`, `latex_tables.tex`, `progress_report.tex`,
      bibliographic references and evidence/figure/source manifests.
- [x] Generate 17 figure pairs (PNG300/PDF) from saved numeric outputs or exact copies
      of verified publication panels. Supply nine formatted tables and full CSV evidence.
      No unmeasured sizes, zero one-seed SD bars, Model D or causal ablation scores.
- [x] Compile `report/progress_report.pdf` (11 pages), with resolved references/citations
      and no overfull boxes. Author names/contribution attribution require team review.
- [x] Add a deterministic evidence-driven report builder and report verifier; verify
      70 input hashes, including actual selected checkpoints and unchanged model sources.
- [x] Run all 26 available tests (23 discovery + 3 evaluation), recompute final metrics
      from saved predictions, check 32 Python files' syntax, both notebook schemas and
      embedded source parity, and dependency consistency. No notebook training rerun
      or new test-image inference was needed for final packaging.
- [x] Append reproducible setup/cache/training/evaluation/report/Colab instructions to
      README, preserving its original content. Extend root/repository ignore rules
      for datasets, venvs, large derived features and LaTeX intermediates; preserve
      original team checkpoints and research tables/figures. No Git initialization,
      deletion/untracking of checkpoints or GitHub push.
- [ ] Full-size, three-seed scientific learning curves and matched-epoch sensitivity.
- [ ] Controlled scientific hyperparameter ablations, genuine full-training LOA Model D.
- [ ] Remote Colab/A100/Drive execution validation and Kepeng's actual Grad-CAM dependency.

Final materials report the measured quick accuracy trend 69.0/69.5/73.0%, explicitly
non-monotonic validation loss and undefined across-seed SD. Historical test accuracies
A80.890/B81.040/C93.735% and B−A +0.150pp (paired CI includes zero) do not establish a
causal LOA accuracy benefit. The two-PC slice has poor fidelity and is not the complete
decision boundary. Scientific completion claims stop at the existing verified evidence.

The builder additionally refuses changed quick/final/PCA/t-SNE study scopes rather
than reusing sample-count or budget prose for an incompatible future experiment.

## Requested results location correction — 2026-11-28

- [x] Organize suitable report, Task 2/3, historical checkpoint evaluation, final
      evaluation and ablation-plan outputs under workspace-root `project/experiments/`.
- [x] Include notebooks, configurations, audit/setup documentation, historical logs
      and a folder index; map every copied artifact to its original path and SHA256.
- [x] Preserve original outputs and exclude dataset, feature-cache and checkpoint
      duplication. Packaging performs no training or new evaluation.
