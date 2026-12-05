# COMP 6701 project audit

Audit date: 2026-11-28 (America/Toronto). Scope: paper, all existing Python
sources (`supervised.py`, `search_supervised.py`), README, UTF-16 environment
export, LOA summary, all 105 checkpoint heads, dataset inventory and lightweight
inference. No training or aggregate performance evaluation was run.

## Evidence and provenance

- Paper: `s11760-024-03440-6.pdf`, Kalaimani et al., *Optimally configured
  generative adversarial networks to distinguish real and AI-generated human faces*,
  Signal, Image and Video Processing 18:7921–7938 (2024),
  DOI 10.1007/s11760-024-03440-6. Page references below refer to PDF pages.
- Historical results: `COMP-6701-Project-main/supervised_search_train_500_and_valid_50/experiment_resullts.txt`.
  This is a console summary, not a newly reproduced experiment. No `train.log`
  or `validation.log` files accompany the saved trials, despite code generating them.
- Newly verified: `experiments/dataset_audit.json`, `experiments/smoke_results.json`
  and `experiments/environment-macos.lock.txt` under the implementation directory.
- `experiments/paper_extracted.txt` is a local text extraction for inspection;
  equations can have extraction artifacts, so the PDF remains authoritative.

## Paper methodology, equations and results

The paper's pipeline standardizes images, extracts pretrained ResNet50 features,
uses a generator/discriminator GAN, and applies Lyrebird Optimization Algorithm
(LOA) to improve configuration. Section 3.1 (p.3) specifies 500 real images from
Kaggle plus additional Runway-generated faces; it does not establish that the
current 140k-image dataset is its dataset. Section 3.3 (pp.4–5) describes residual
blocks, global average pooling, and transfer learning, without fully specifying a
reproducible feature-extractor training configuration.

Relevant mathematical statements (notation simplified):

- Eq. (1), p.6: discriminator loss
  `LD = -0.5 E_real[log D(x)] -0.5 E_z[log(1-D(G(z)))]`.
  The current code substitutes existing fake images for `G(z)`.
- Eq. (2), p.6: non-saturating generator loss
  `LG = -0.5 E_z[log D(G(z))]`; Eq. (18), p.10 uses the batch mean
  `-mean(log D(G(z)))`. Neither is used in the current supervised project.
- Eqs. (3–4), p.6: alternating discriminator ascent on real/fake log likelihood
  and generator descent on the minimax objective. Eq. (4) prints a discriminator
  parameter subscript for the generator update; the text and notation disagree.
- Eqs. (5–7), p.8: population matrix `X` (N candidates × m variables), bounded
  initialization `x_id = lb_d + r(ub_d-lb_d)`, and objective vector `F(X_i)`.
- Eq. (8), p.8: hyperparameter vector includes learning rate, batch size,
  generator/discriminator depths and widths, and regularization.
- Eq. (9), p.8: `FD = -[E_real log D(x) + E_generated log(1-D(G(z)))]`.
  This is a positive BCE-type loss (twice the balanced mean convention in Eq.1),
  although the surrounding text calls it negative BCE. Current search minimizes
  the mean validation BCE directly.
- Eq. (10), p.8: choose escape/exploration when a uniform random draw is <=0.5,
  otherwise hiding/exploitation.
- Eqs. (11–13), p.9: choose a safe candidate with `F_k < F_i`, propose
  `x'_ij = x_ij + r_ij(SSA_ij - I_ij*x_ij)`, with `I_ij` randomly 1 or 2,
  and accept when `F'_i <= F_i`.
- Eqs. (14–15), p.9: hiding adds a randomized local perturbation involving
  the current coordinate and `(ub_j-lb_j)/t`, then accepts non-worsening fitness.
  Extracted Eq.14 reads `x'_ij = x_ij + (1-2*r_ij*x_ij)*(ub_j-lb_j)/t`;
  verify the PDF layout before implementing this expression independently.
- Eq. (16), p.9 prints `argmax F(theta)` despite earlier minimization/acceptance
  rules. Do not maximize BCE based on that equation.
- Eq. (17), p.10 prints `log(1 + D(G(z)))` in the discriminator loss, conflicting
  with the correct fake term `log(1-D(G(z)))` in Eq.1. The project uses standard BCE.

The paper alternates GAN training and describes evaluation on separate data, but
provides insufficient exact split membership, random seeds, architecture widths,
search bounds/population/budget and final numerical hyperparameters to reproduce
its experiment exactly. Its optimization discussion alternates between directly
optimizing discriminator weights and tuning hyperparameters; the current team
code clearly performs outer hyperparameter search and inner Adam weight updates.

The paper reports eight metrics and ROC/confusion matrices (pp.10–16). With
**real as positive**, the standard definitions for future project evaluation are:
accuracy `(TP+TN)/N`; sensitivity/recall `TP/(TP+FN)`; specificity `TN/(TN+FP)`;
PPV/precision `TP/(TP+FP)`; NPV `TN/(TN+FN)`; FPR `FP/(FP+TN)`;
FNR `FN/(FN+TP)`; FDR `FP/(FP+TP)`. These are standard definitions, not eight
numbered equations in the paper. Specify handling of zero denominators. ROC plots
TPR versus FPR over thresholds; ROC-AUC requires continuous scores.

**Paper-reported results, not project results:** ResNet50 88% accuracy (Table 1),
unoptimized GAN 89% (Table 2), GAN-LOA 95%, GAN-CSO 93%, GAN-GWO 91%, GAN-PSO
90% (Table 3). GAN-LOA has TP=48, TN=47, FP=3, FN=2 on 100 images: sensitivity
96%, specificity 94%. The 100 evaluation images do not define the complete
training/validation protocol. No comparable project test accuracy has been
verified here; do not present 95% as reproduced.

## Existing model and data flow

`supervised.py` parses arguments and executes at import time: it is not a reusable
model module. It uses `ResNet50_Weights.DEFAULT` (V2 in the installed compatible
Torchvision), replaces `fc` with Identity, freezes all parameters, sets eval mode,
and extracts **2048-dimensional** global pooled features under `no_grad`.
BatchNorm running statistics therefore stay fixed. No backbone fine-tuning occurs.

V2 preprocessing: RGB images via ImageFolder/PIL; bilinear resize shorter edge to
232; center crop 224×224; convert to float tensor in [0,1]; normalize channels by
ImageNet mean [0.485,0.456,0.406] and std [0.229,0.224,0.225]. No random augmentation.
Pin V2 explicitly for old checkpoints rather than relying on a future DEFAULT alias.

Default head: `2048 → Linear(512) → LeakyReLU(0.2) → Linear(256) →
LeakyReLU(0.2) → Linear(1) → Sigmoid`. No dropout, BatchNorm, or generator.
ImageFolder alphabetically assigns **fake=0, real=1**. Training ignores folder
labels after making separate class loaders and explicitly uses real targets 1,
fake targets 0. Validation converts folder labels to `is_real`, so encoding is
consistent. Sigmoid output is P(real); threshold >=0.5 is real.

Training uses separate shuffled real/fake batches and
`loss = (BCE(real_scores,1) + BCE(fake_scores,0))/2`. Batch size is **per class**:
a step normally processes twice the configured batch size, in two backbone
forwards. Adam updates only the head. Fake batches cycle if exhausted. Validation
uses a mixed sequential loader and image-mean BCE in float64 on CPU scores.
On balanced subsets this matches the balanced loss convention, though it is
not a training-mode batch-loss average.

Subset selection recreates `random.Random(42)`, samples real first then fake,
and depends on ImageFolder's sorted inventory. Training seed only sets Torch's
seed when provided. Across sizes, independently sampled sets are not guaranteed
to be nested; consuming a size-dependent number of random draws for real also
changes fake sampling. `n_cpu` is unused: DataLoaders actually use default 0 workers.

Existing device selection is CUDA else CPU, so it misses Apple MPS. Dataset
resolution always calls KaggleHub, ignoring the workspace dataset and CSVs.
The old scripts use os.path; the new utilities use pathlib and configurable paths.

## Hyperparameters from code and historical evidence

| Setting | Source default | Reported LOA winner |
|---|---|---|
| Learning rate | 0.0002 | 0.00006558 |
| Batch size per class | 64 | 32 |
| Hidden widths | [512,256] | [128] |
| Hidden depth | 2 (disc_layers=None means infer widths) | 1 |
| Adam betas | (0.5,0.999) | unchanged in search code |
| Weight decay | 0 | 0.00001 |
| Epoch limit | 200 | search overrides to 1000 |
| Step limit | None | 1000 in reported search |
| Train images/class | all (50,000) | 500 |
| Validation images/class | 10,000 | 50 |
| Torch seed | None | 42 for search training |
| Checkpoint interval | 200 updates | 1000 in reported search |

`search_supervised.py` defaults to 200 training steps and 2 LOA steps. Its baseline
is evaluated before the search. The recorded command overrides to
`--train_steps 1000 --loa_steps 5 --train_per_class 500 --valid_per_class 50`.
LOA population=4, seed=42; algorithm name `loa_lyrebird`. Search space:
log10 learning rate in [log10(5e-5),log10(1.6e-3)]; batch sizes {32,64,128,256};
depths {1,2,3,4}; width profile [512,256,128,64] truncated to depth and scaled by
{0.25,0.5,1,2}; decay {0,1e-5,1e-4,1e-3,1e-2}. Discrete variables are rounded;
lr is rounded to four significant figures. Identical decoded settings are cached.
Validation always uses batch=64, regardless of training batch size. The objective
is validation BCE, not accuracy or AUC.

**Historical team report:** 25 configurations including baseline trial_000 and
trial_001–024. Default BCE=2.020834; best trial_024 BCE=0.554614. Other relatively
low reported BCEs: trial_010 0.566677, trial_018 0.567919, trial_022 0.568542,
trial_014 0.603964. The complete supplied summary was read. These numbers were
not recalculated. The stored trial_024 head shape matches the reported [128]
architecture; weights cannot prove its learning rate, decay, dataset or score.

## Checkpoint format and verified inventory

All 105 files loaded sequentially on CPU with `torch.load(weights_only=True)`
and strict state-dict loading. They contain only head tensors such as
`model.0.weight`, `model.0.bias`, `model.2.weight`, etc. Linear weight shapes
recover depth and widths; activations and backbone provenance are not serialized.
No optimizer state, feature extractor, RNG state, CLI arguments or metrics are saved.

| Directory | Count | Verified hidden widths |
|---|---:|---|
| checkpoints_model5_default | 31 | [512,256] |
| checkpoints_model5_train_per_class_500 | 8 | [512,256] |
| checkpoints_model5_train_per_class_500_after_loa | 16 | [128] |
| supervised_search_train_500_and_valid_50 | 50 | 25 trials × initial/final, varied widths |

Regular checkpoint suffix is a zero-based batch counter saved **after** an update:
`discriminator_0.pt` is after update 1, not initialization. `discriminator_1400.pt`
is after update 1401. Search `discriminator_final.pt` is saved at the requested
step limit. Normal epoch completion has no unconditional final save; the newest
periodic file can precede the true final weights. Shapes confirm architectural
compatibility but directory names alone do not prove training size or schedule.

## Newly verified dataset inventory

Dataset base: `dataset/real_vs_fake/real-vs-fake/`.

| Split | Real | Fake | Total | Metadata rows |
|---|---:|---:|---:|---:|
| train | 50,000 | 50,000 | 100,000 | 100,000 |
| valid | 10,000 | 10,000 | 20,000 | 20,000 |
| test | 10,000 | 10,000 | 20,000 | 20,000 |
| Total | 70,000 | 70,000 | 140,000 | 140,000 |

All CSV `path` entries exactly match supported image files relative to that base.
No missing/unlisted images, duplicate CSV paths, label/split inconsistencies, or
cross-split `original_path` overlap were found. CSV labels are fake=0 and real=1.
The CSV unnamed index column is incidental; `original_path` is a historical Kaggle
source reference, not a local filesystem path. IDs must be scoped by class/source.
This audit compares metadata and paths, not pixel content or identities.

## Risks and limitations

1. **Validation selection bias:** LOA repeatedly tunes on the same 100 images;
   its winner's BCE is optimistically selected and uncertain. That subset overlaps
   the full validation set, so evaluating full validation is not independent test
   evidence. Preserve test for the frozen final protocol.
2. **Leakage not ruled out:** no cross-split original-path overlap is reassuring
   but does not establish absence of byte/perceptual duplicates or shared identities.
   No hashes or identity matching were performed. ImageNet pretraining overlap is
   also unassessed. The source code itself does not train on validation or test.
3. **Unequal search exposure:** 1000 steps with 500 images/class gives about 62.5
   epochs at batch32 (16 steps/epoch) versus 500 epochs at batch256 (2 steps/epoch).
   Batch-dependent processed-example counts confound optimization comparisons.
4. **Missing provenance:** full-size and post-LOA folders have no run commands or
   validation records. Do not assume their optimizer settings equal the named
   defaults/winner. Old CUDA environment export is UTF-16 with CUDA-specific pins
   and many unrelated dependencies; it is not a portable Mac configuration.
5. **Metrics:** old validation reports per-class recall labeled accuracy, overall
   accuracy, real-positive ROC-AUC, BCE. It lacks explicit confusion matrix,
   precision/F1, uncertainty, repeated seeds and a test-mode evaluation option.
6. **Runtime:** import-time execution, unconditional KaggleHub resolution, missing
   MPS branch, repeated backbone extraction per trial/epoch, no feature cache,
   incomplete resume support, and no best-checkpoint selection limit reuse.
7. **Reproducibility/numerics:** Torch seed alone does not enforce deterministic
   accelerator kernels. Sigmoid+BCELoss can saturate; BCEWithLogitsLoss is more
   stable for future training, but changes must be documented while preserving
   historical checkpoint inference. No evidence of class-label reversal was found.
8. **Task 3 interpretation:** a 2D projection is not the actual 2048-D decision
   boundary. Fit PCA/scalers on train only; declare any inverse-PCA slice or 2D
   surrogate. t-SNE distorts global geometry and cannot supply a faithful boundary.
9. **Mac capacity:** 140k × 2048 float32 features alone occupy about 1.15 GB
   (decimal), excluding tensors, images and intermediate copies. Use chunked
   disk storage and bounded visualization samples. Avoid loading all images.

## Environment, smoke tests and readiness

Created `.venv-comp6701` using native arm64 Python 3.11.9, separate from all
existing environments. Installed requirements-macos.txt; `pip check` passed.
Core installed versions: torch 2.6.0, torchvision 0.21.0, numpy 2.2.6,
scikit-learn 1.7.2. All installed transitive versions are recorded in the lock file.
This environment intentionally excludes KaggleHub and LOA: new evaluation utilities
use local data and do not import the side-effectful original scripts. The original
scripts are preserved and are not directly ready to run in this environment.

`experiments/smoke_check.py` implements CUDA → MPS → CPU selection, supports
`--data-root`, `--checkpoint`, `--output`, and infers head widths from the checkpoint.
It explicitly loads pretrained ImageNet ResNet50 V2, freezes it, and uses its own
transforms. The approximately 98 MB backbone was downloaded into the normal Torch
cache; it was absent before this audit. No dataset download occurred.

Verified on this Mac: MPS selected, all 105 head checkpoints strictly loaded on CPU,
and one fake plus one real image from each split decoded and passed through the
pretrained backbone and trial_024 head. All three batches had image shape
[2,3,224,224], feature shape [2,2048], and finite scores in [0,1]. Two test images
were used only for pipeline sanity; no test metric or model selection was computed.
These six predictions are smoke evidence, not classification-performance results.

From workspace root:

```bash
source .venv-comp6701/bin/activate
python COMP-6701-Project-main/experiments/audit_dataset.py
python COMP-6701-Project-main/experiments/smoke_check.py
```

To recreate: `python3.11 -m venv .venv-comp6701`, then
`.venv-comp6701/bin/python -m pip install -r requirements-macos.txt`.
Default data/checkpoint paths are derived from each script's location, so commands
also work from other directories. Explicit relative CLI paths resolve from cwd.

For Colab A100, preserve Colab's matched CUDA torch/torchvision rather than forcing
the Mac lock file; install the non-Torch scientific dependencies as needed, set
`--data-root` and `--checkpoint`, and run the same utility. No code path requires
MPS; CUDA is preferred automatically. Actual CUDA/A100 execution was not tested.
No full training or search dependency stack is claimed as configured.

**Readiness:** local checkpoint loading and pretrained inference are ready and
verified on MPS. There is no technical blocker for implementing bounded checkpoint
evaluation next. A full evaluation driver and the protocol in PROJECT_PROGRESS.md
remain future work; historical training provenance and independent generalization
claims remain unresolved. No accuracy or LOA result has been newly reproduced.
Existing teammate scripts, environment export, checkpoints and dataset were unchanged.
