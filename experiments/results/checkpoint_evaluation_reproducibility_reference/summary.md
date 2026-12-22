# Checkpoint evaluation

Newly measured on **valid**, 2,000 real + 2,000 fake images,
seed 42, device mps, threshold 0.5. All candidates used exactly the same
ordered manifest, transforms and shared frozen features. No training occurred.

| Model | BCE | Accuracy | ROC-AUC | PR-AUC (trapezoidal) | Inference seconds |
|---|---:|---:|---:|---:|---:|
| default | 0.187935 | 93.23% | 0.9824 | 0.9843 | 49.44 |
| train_500 | 1.131262 | 81.92% | 0.8977 | 0.8977 | 49.37 |
| train_500_loa | 0.513325 | 82.30% | 0.8984 | 0.8976 | 49.31 |

Positive class is **real=1**, fake=0; sigmoid estimates P(real). Confusion matrices
are [[TN,FP],[FN,TP]], rows actual and columns predicted, both ordered [fake,real].
Real-class accuracy equals recall; fake-class accuracy equals specificity.
Precision/F1 use zero_division=0. BCE uses the saved sigmoid scores in CPU float64,
matching legacy validation; saturated probabilities use PyTorch BCE's log clamp.
PR-AUC is trapezoidal area, while average precision is also recorded separately.
All classification rates are fractions in metrics.csv.

Selection rule fixed before evaluation: minimum **validation BCE**, with model-name
tie-break. Selected among these supplied candidates: **default**.
This does not search other epochs or establish the globally best checkpoint.
Validation already used during LOA remains selection data, not an independent test.
The test directory was not loaded in this run when split=valid.

## Configuration recovery

Raw checkpoint head state dictionaries were inspected before construction, then
loaded with strict=True. Hidden widths: {"default": [512, 256], "train_500": [512, 256], "train_500_loa": [128]}.
The topology matches supervised.py: 2048-D ResNet50 → Linear/LeakyReLU(0.2) layers →
scalar Linear/Sigmoid. model.eval() and torch.inference_mode() are used; all weights
are frozen. Preprocessing is pinned ImageNet1K V2: resize 232 bilinear, center crop
224, RGB → float [0,1], ImageNet channel normalization. No augmentation or scaling
was fitted. Labels are checked against ImageFolder's fake=0, real=1 mapping.

Code defaults are lr=0.0002, per-class batch=64, widths=[512,256], Adam betas=(0.5,0.999),
weight_decay=0. The LOA summary reports lr=6.558e-5, per-class batch=32, widths=[128],
weight_decay=1e-5; 500 train/class, 50 validation/class, 1000 updates, seed42.
These are search winner settings, not proven training arguments for the post-LOA
candidate. Checkpoints store no optimizer, metadata, backbone or training manifest.
Architecture is verified; historical optimizer settings cannot be recovered from
head weights. Checkpoint suffixes 6000,1400,3000 mean updates 6001,1401,3001 under
the current saving code, not equal training budgets.

## Interpretation and historical reference

Current LOA candidate differs from the user-reported 82.30% / 0.8984 reference by +0.00 percentage points accuracy and +0.0000 ROC-AUC.
The 82.30% accuracy and 0.8984 ROC-AUC are historical reference values supplied by
the user; their exact checkpoint, image membership and runtime are unavailable.
The supplied experiment_resullts.txt instead reports search-winner BCE=0.554614
on 50 validation images/class, not a guaranteed score for this 3000-suffix file.
Different checkpoint/update count, sample size/membership and device/library
numerics can change results. Sampling here matches the legacy real-first RNG
procedure for the requested size, but fake samples change when per-class count
changes. V2 transforms and pretrained weights are explicit; historical DEFAULT
weights are inferred from code, not stored. No label reversal was observed.
Do not change labels, transforms or thresholds to match a reference number.

The full-data versus 500/class baseline comparison is an observational dataset-size
comparison: architecture matches, but training duration, seeds and exact membership
are not controlled. The 500/class baseline versus 500/class LOA comparison holds
nominal training size and evaluation images fixed, but changes architecture,
hyperparameters and checkpoint update count. It is not a controlled causal estimate
of LOA improvement. Controlled experiments need matched manifests, budgets and
repeated seeds. These results are not a reproduction of the paper's GAN accuracy.

## Reproducibility and timing

subset_manifest.csv records relative paths, labels, order and SHA256 for every
selected image. predictions.csv stores each model's score and decision per image;
metrics can be recomputed without inference. run_config.json records checkpoint
hashes/shapes, backbone tensor hash, source hashes, versions, seed and command.
Deterministic algorithms are required; exact cross-device equality is not promised.
Output directories must be empty to prevent mixing runs.

Inference timing excludes model loading, warm-up, decoding/preprocessing, plots and
metric calculation. It includes synchronized image transfer + backbone forward and
head forward. Backbone features are computed once per batch and reused identically
for all heads. Each model's inference_seconds is the shared measured backbone time
plus its measured head time; times must not be summed across models. Head order is
fixed and times are approximate throughput measures, not independent benchmarks.
Shared loop wall time (including loading and score transfer): 57.41s.
Batch size 16 is total evaluation images, not training images/class.

Re-run from workspace root using the isolated environment and the same arguments,
with a fresh --output directory. Defaults evaluate these three candidates on valid
with 2000/class, seed42, batch16 and automatic CUDA→MPS→CPU selection. --checkpoint
NAME=PATH can override candidates. --split test requires explicit --final-test after
the final protocol is fixed; selection is disabled on train/test. This run does not
fix or execute the independent final-test protocol.
