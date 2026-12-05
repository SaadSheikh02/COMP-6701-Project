# Task 2: training-size learning curves

Quick mode has now completed (sizes50/100/500, seed42,100 updates/run). Full mode
has not run. See results/task2/task2_analysis.md and results/task2/RUN_TASK2.md for
measured results, benchmark decisions, the tested self-contained notebook and current
commands. Smoke metrics remain pipeline checks, not research results.
All commands below start in the parent `project/` workspace.

## Protocol

The proposed per-class sizes are 50, 100, 250, 500, 1000, 2000, 5000, 10000 and
`full` (currently 50,000). Full mode uses seeds 42, 123, 2026. Each seed creates a
separate deterministic shuffled ordering per class; every size takes a prefix.
Thus sampling is balanced without replacement, and subsets are nested within seed.
Different seeds can overlap, as expected. The full balanced condition uses the
smaller class count if the original split ever becomes imbalanced.

Only train and valid are enumerated. There is no test option. Validation uses one
fixed, deterministic class ordering with seed42, independent of the training seed.
Full mode uses all 20,000 validation images; quick uses 100/class; smoke uses 8/class.
Comparisons are within one mode, not between these different validation sets.
No validation features, labels or statistics enter gradient updates.

Every run initializes a fresh 2048→128→1 MLP, with LeakyReLU(0.2) and Sigmoid.
Within a seed, initial weights are identical across sizes to reduce initialization
confounding; no historical discriminator is used to initialize training. Adam uses
lr=6.558e-5, betas=(0.5,0.999), weight_decay=1e-5, batch_size=32 **per class**.
These settings are fixed across all modes, seeds, sizes and budget protocols.
They are the search winner reported in experiment_resullts.txt, not retrospectively
proven optimizer settings for the old post-LOA checkpoint. No new LOA search occurs.

Loss matches supervised.py: mean of real BCE-to-one and fake BCE-to-zero.
Labels are fake=0, real=1; sigmoid predicts P(real); threshold >=0.5 predicts real.
The frozen ImageNet ResNet50 V2 features have dimension 2048. Original preprocessing
is resize232/center-crop224 and ImageNet normalization, with no stochastic
augmentation. A single deterministic feature vector therefore preserves the input
procedure. If future augmentation is introduced, this one-vector cache must not
silently stand in for stochastic views; change the cache scheme and protocol.
The new epoch shuffle uses explicit NumPy permutations instead of opaque Torch
DataLoader state; this is a reproducibility change, not an exact historical replay.

**Primary matched steps:** full defaults to 10,000 optimizer updates per run,
validation every250 updates. Quick uses100/every25; smoke uses4/every2. A final
validation is always included. Every run completes its budget; there is no early
stopping, dropout, scheduler or backbone fine-tuning. Checkpoint selection uses
minimum validation BCE, keeping the earliest checkpoint on ties. The same validation
schedule gives equal selection opportunities across sizes in the primary protocol.

**Matched-epoch sensitivity:** full defaults to100 epochs and validation every5
epochs; quick5/every1; smoke2/every1. This matches data passes but changes optimizer
updates with size. The primary protocol matches updates but changes passes. Partial
class batches are retained, as in supervised.py: size50 yields class batches32 then18.
Thus matched steps do not exactly match processed-example counts. Record and report
both updates and epochs, plus examples seen per class. A 10,000-step run corresponds
to about6.4 passes over the full 50k/class split versus5000 passes at50/class; this is
precisely why the epoch sensitivity is provided. The proposed full budget is not a
claim of convergence; use histories to assess it without selecting settings on test.

Validation already influenced historical LOA settings. These are validation-selected
learning curves, not independent test estimates or a causal comparison of LOA versus
a baseline. The previously evaluated historical checkpoints had unmatched budgets;
this task starts new matched-step runs instead. Three-seed means/sample SD are
reported; a one-seed SD is missing, not zero uncertainty or a confidence interval.

## Feature cache and resource use

`extract_features.py` first plans the union of required training subsets plus the
fixed validation set. It caches only that union: smoke32 images, quick1200 images,
full120,000 images for current defaults. It never implicitly starts in the trainer.

The cache uses an N×2048 float32 `.npy` memory map. Full arrays occupy about937.5 MiB,
plus manifests and checkpoints. Only extraction and training batches are materialized
in memory. Default extraction batch16 and workers0 suit an 8 GB Mac; A100 can use128.
Training always uses32/class regardless of extraction batch size. Validation on
cached features uses512 total examples per head batch.

A content-addressed cache key includes image-content SHA256, ordered relative paths,
labels and splits, weight enum, preprocessing text, Torch/Torchvision/Pillow versions
and feature-pipeline source hashes. Source or preprocessing changes select a new
cache directory rather than mixing old vectors. The actual official V2 weight file
SHA256 prefix is checked, and the loaded backbone tensor hash is stored. All backbone
modules are asserted eval and all parameters frozen. Cached arrays have a full-file
checksum; incomplete, corrupted, unverified and stale caches are rejected by training.

Eight direct images (two/class/split) are compared against cached feature vectors and
against predictions from a strictly loaded historical head. Feature tolerance is
rtol1e-4/atol2e-5; score tolerance rtol1e-5/atol2e-6. Verification must pass before
training. This samples parity, not an exhaustive per-image inference comparison.

Extraction commits a contiguous row prefix after flushing each batch and atomically
replacing a small progress.json (the large manifest is not rewritten per batch).
An interrupted extraction resumes that prefix. A completed
`--resume` verifies checksum/backbone/parity. Extraction resumption requires the
original backend; caches with different library recipes need separate extraction.
Completed caches can be used for head training on another device with a compatible
recipe. Exact cross-device equality is not promised.

Training saves latest.pt atomically at every validation and explicit smoke pause.
After an unexpected stop, at most the uncommitted interval is repeated. latest.pt
contains model/Adam state, RNG state, update count, examples seen, best checkpoint,
history and an experiment signature. Resume rejects changed source/config/selection
contracts rather than silently mixing runs. Use the same directory layout and
versions for resume; use a new --output-root when changing budget or code. One writer
per cache and one writer per mode/protocol experiment are enforced with OS locks.
Atomic files protect process interruption, not arbitrary hardware/power failures.

## macOS commands

One-time setup (the existing isolated environment has been updated):

```bash
source .venv-comp6701/bin/activate
python -m pip install -r requirements-macos.txt
```

Quick mode, explicitly invoked by you:

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode quick --device auto --batch-size 16 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --protocol steps --device auto --resume
```

Full mode (all nine sizes × three seeds; not run automatically):

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode full --device auto --batch-size 16 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol steps --device auto --resume
```

Matched-epoch sensitivity reuses the same completed cache and creates separate results:

```bash
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --protocol epochs --device auto --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol epochs --device auto --resume
```

## Google Colab A100 commands

Select an A100 GPU runtime first. Place this workspace layout at `/content/project/`
(including dataset and implementation/checkpoint files), then run these commands in
Colab's terminal, or prefix shell commands with `!` in a notebook. Preserve the
runtime's matched CUDA torch/torchvision installation; do not install the Mac lock.

```bash
cd /content/project
python -m pip install PyYAML==6.0.3 tqdm==4.67.1 scikit-learn==1.7.2 matplotlib==3.10.8
```

Quick:

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode quick --device cuda --batch-size 128 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --protocol steps --device cuda --resume
```

Full:

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode full --device cuda --batch-size 128 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol steps --device cuda --resume
```

Epoch sensitivity:

```bash
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --protocol epochs --device cuda --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol epochs --device cuda --resume
```

For persistence across Colab runtime resets, mount Drive first using the notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then append the **same** persistent overrides to both extraction and training commands:

```bash
--cache-root /content/drive/MyDrive/COMP6701/task2_cache --output-root /content/drive/MyDrive/COMP6701/task2_results
```

For example, the complete persistent full-mode commands are:

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode full --device cuda --batch-size 128 --resume --cache-root /content/drive/MyDrive/COMP6701/task2_cache --output-root /content/drive/MyDrive/COMP6701/task2_results
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol steps --device cuda --resume --cache-root /content/drive/MyDrive/COMP6701/task2_cache --output-root /content/drive/MyDrive/COMP6701/task2_results
```

A100 execution has not been verified on this Mac. Locking and atomic rename guarantees
on remote mounted filesystems depend on that filesystem; for maximal throughput use
local cache storage, then preserve completed files on persistent storage. Colab's
`/content` alone does not survive a runtime reset.

## Configuration, outputs and tests

Edit configs/task2.yaml to configure sizes, seeds, validation membership and budgets.
Model settings are intentionally checked against the verified LOA constants.
CLI --sizes, --seeds, --validation-per-class override selection; pass identical values
to extraction and training. --steps/--epochs override training budgets. Relative paths
in YAML are anchored at workspace root; explicit relative CLI paths use current cwd.
--data-root points to the directory containing train/valid/test, not to dataset/.

For example, a custom quick selection (new cache and output root):

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode quick --sizes 50 250 1000 --seeds 42 123 --validation-per-class 200 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --sizes 50 250 1000 --seeds 42 123 --validation-per-class 200 --steps 500 --output-root COMP-6701-Project-main/experiments/results/task2_custom --resume
```

Defaults write to experiments/cache/task2/<mode>/<cache-key>/ and
experiments/results/task2/<mode>/<steps-or-epochs>/. Every result directory has the
fixed validation manifest and experiment contract. Per-run directories contain the
training manifest, history.csv, latest.pt, best_head.pt, result.json and selected-head
validation_predictions.csv. Top-level metrics.csv, learning_curve.csv,
learning_curve.png, summary.json and summary.md summarize completed runs only.
Raw best_head.pt files remain strict-load compatible with common.py; latest.pt is a
separate resumable-training wrapper, not a legacy raw-head checkpoint.

Run tests:

```bash
python -m unittest discover -s COMP-6701-Project-main/experiments/tests -v
```

Reproduce the small smoke workflow (not quick/full):

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode smoke --batch-size 8 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode smoke --protocol steps --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode smoke --protocol epochs --resume
```

For deliberate resume checks, a fresh extraction can use --max-batches 1 and a fresh
training run can use --stop-after-updates 2. Remove the pause flag and add --resume
to continue. Do not change config between interruption and resumption.

Compatibility change: the earlier experiments/smoke_check.py now limits its checkpoint
inventory to the four original groups. New Task 2 latest.pt files are training-state
wrappers and must not be interpreted as legacy raw heads. Teammate scripts and
original checkpoint files are unchanged. requirements-macos.txt adds only PyYAML
and tqdm; environment-macos-task2.lock.txt records the updated installed environment.

Execution/reporting update: new runs now save selected-checkpoint whole-training-set
BCE/accuracy and explicit hyperparameters, epochs/updates, synchronized optimizer
seconds and checkpoint locations. task2_report.py independently verifies completed
runs and produces all seven publication figures (300-DPI PNG/vector PDF), aggregate
CSV/JSON and analysis. notebooks/COMP6701_Task2_Learning_Curve.ipynb embeds all code
and config; it was executed locally using the completed quick cache/checkpoints.
Use notebooks/build_task2_notebook.py to refresh embedded code after source changes,
and notebooks/validate_notebook.py --execute to test it (requirements-notebook.txt
is provided). Refreshing drops saved outputs until re-executed. CUDA/Drive execution
remains unverified remotely. Existing prior smoke contracts are preserved; a changed
source contract requires a fresh output root rather than silently mixing runs.
