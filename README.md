# Face Classification Project

## Setup

### 1. Install Conda

Download and install [Miniconda](https://www.anaconda.com/download/success?reg=skipped-miniconda&path=miniconda).

### 2. Import the Conda Environment

Open a Conda-enabled terminal in the project root directory and run:

```bash
conda env create -f environment.yml
```

### 3. Activate the Environment

```bash
conda activate comp-6701-project
```

## Running the Project

### Train the Supervised Model

```bash
python supervised.py
```

### Run LOA Hyperparameter Optimization

```bash
python search_supervised.py
```

## Additional Options

To view the available command-line arguments for each script:

```bash
python supervised.py --help
python search_supervised.py --help
```

## Audited research workflow (Tasks 2–4 and final report)

The original instructions above are preserved for the teammate implementation. The
portable experiment workflow below is separate. This project adapts the paper to
**supervised classification**, with a frozen ImageNet ResNet50 V2 and a learned MLP;
it does not reproduce alternating adversarial GAN training. In the actual search,
LOA means **Lyrebird Optimization Algorithm** (`loa_lyrebird`), not Lion. See
[methodology](experiments/report/METHODOLOGY.md), [verified results](experiments/report/RESULTS.md),
[limitations](experiments/report/DISCUSSION.md) and [progress](experiments/PROJECT_PROGRESS.md).

### Setup and paths

Run the following commands from the **parent `project/` folder**, which contains
this repository directory, the paper and `dataset/`. Python 3.11 is recommended;
use native arm64 Python on Apple Silicon.

```bash
python3.11 -m venv .venv-comp6701
source .venv-comp6701/bin/activate
python -m pip install -r requirements-macos.txt
# Only needed to validate/execute notebooks locally:
python -m pip install -r COMP-6701-Project-main/experiments/notebooks/requirements-notebook.txt
```

The pinned macOS environment was tested locally. The original CUDA-oriented Conda
export and KaggleHub-dependent legacy scripts are retained as historical artifacts;
those scripts do not inherit the modern device/path handling. Modern experiments
select CUDA, then MPS, then CPU with `--device auto`. Labels are fake=0, real=1;
the probability is P(real), threshold 0.5. Preprocessing is RGB, resize232,
center-crop224 and ImageNet normalization, without stochastic augmentation.

Expected image layout is `dataset/real_vs_fake/real-vs-fake/{train,valid,test}/{fake,real}/`.
Keep the existing data in place. CLI `--data-root`, `--cache-root`, `--output-root`
(or analysis `--output`) override locations; Task 2 config paths are relative to
parent `project/`, independently of shell cwd. Checkpoints are strictly loaded by
inferred architecture; a missing official backbone weight is never silently replaced
with random weights. Its first use may require downloading the official weight file.

### Training and cache resume

These commands are opt-in: report generation never launches training.

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode quick --device auto --batch-size 16 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --protocol steps --device auto --resume
```

Quick mode is 50/100/500 images per class, seed42, 100 updates and 100 validation
images per class. The completed outputs are a pilot, not a full multi-seed study.
Feature caching is persistent, checksum/configuration-keyed and resumable. Changing
preprocessing/backbone invalidates reuse. Training resumes optimizer/RNG/update
states; `--resume` refuses incompatible runs instead of silently mixing protocols.

The full grid in `experiments/configs/task2.yaml` is **not yet executed**. These are
long-running commands to use only after allocating compute/time:

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode full --device auto --batch-size 16 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol steps --device auto --resume
# Separate matched-epoch sensitivity; separate output protocol directory:
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol epochs --device auto --resume
```

For Colab A100, open
[Task 2 notebook](experiments/notebooks/COMP6701_Task2_Learning_Curve.ipynb), mount
Drive and set its project/data/cache/output paths. It embeds source, installs
analysis dependencies, keeps the existing Colab CUDA torch, and supports persistent
caches/checkpoints. Point to an existing dataset; do not upload a duplicate full
copy. Use local `/content` storage only for optional staging when Drive I/O is the
bottleneck. Select full mode explicitly and keep output/cache on Drive. GPU feature
extraction is accelerated; sklearn PCA/t-SNE remain CPU operations. Remote A100
execution has not been benchmarked/validated here; notebook execution was tested locally.

### Reproduce validation analyses and inspect frozen final evaluation

```bash
python COMP-6701-Project-main/experiments/task3_pca_analysis.py --include-task2 --device auto --resume
python COMP-6701-Project-main/experiments/task3_tsne_analysis.py --help
python COMP-6701-Project-main/experiments/task3_decision_boundary.py --help
```

The PCA command uses 2,000 training and validation images per class. Existing
[Task 3 notebook](experiments/notebooks/COMP6701_Task3_Decision_Analysis.ipynb) and
`experiments/results/task3/task3_analysis.md` document exact analysis commands,
shared subsets, train-fitted projections, the perplexity/seed sweep and actual-head
PCA restrictions. The t-SNE/decision scripts default to saved PCA artifacts; inspect
`--help` before changing their input/output locations. A 2D restriction is not a full
classifier boundary. Frozen backbone coordinates do not change under LOA.

The final protocol is already frozen in
`experiments/results/final_evaluation/frozen_protocol.json`. A/B/C are **historical**
checkpoints with unmatched training provenance. Existing test metrics must not be
used for tuning or choosing new models. This checks saved predictions/statistics,
feature/checkpoint hashes and a small saved-feature replay without new image inference:

```bash
python COMP-6701-Project-main/experiments/verify_final_evaluation.py
```

To reproduce the *same frozen* evaluation, where all matching data/checkpoints are
available, use the following; this is not permission to tune on its test outputs:

```bash
python COMP-6701-Project-main/experiments/final_evaluation.py --evaluate-test --resume --device auto --batch-size 16
```

Do not refreeze an adjusted protocol after observing these results. Scientific
controlled ablations have not been trained, and Model D has no verified checkpoint.
For a budget-gated Colab plan, edit the paths and positive `budget_seconds` in a
copy of `experiments/results/ablation/colab_config.yaml`:

```bash
python COMP-6701-Project-main/experiments/run_ablation_colab.py --config path/to/edited-colab-config.yaml
# Only after explicitly allocating the budget:
python COMP-6701-Project-main/experiments/run_ablation_colab.py --config path/to/edited-colab-config.yaml --execute
```

The first command prints a plan only. The launcher rejects execution without a
positive budget, resumes persistent state, and terminates the worker process group
on timeout. Ablation comparison is validation-only; a future independent confirmation
must be fixed before new-model test evaluation. No Grad-CAM/Kepeng results were found.

### Build report and run checks

```bash
python COMP-6701-Project-main/experiments/build_research_report.py
python -m unittest discover -s COMP-6701-Project-main/experiments/tests -v
python COMP-6701-Project-main/experiments/test_evaluation.py
python COMP-6701-Project-main/experiments/notebooks/validate_notebook.py
python COMP-6701-Project-main/experiments/notebooks/validate_task3_notebook.py
cd COMP-6701-Project-main/experiments/report
pdflatex -interaction=nonstopmode -halt-on-error progress_report.tex
pdflatex -interaction=nonstopmode -halt-on-error progress_report.tex
```

Report generation reads verified CSV/JSON/NPZ files only. It writes the requested
Markdown sections, LaTeX tables/report, PNG300/PDF figures and relative-path provenance
manifests. It does not train, download the dataset or re-evaluate the test split.
Preserve external result/cache paths if moving the checkout; source hashes identify
exact versions rather than promising bitwise agreement across GPU backends.

Datasets, virtual environments, large derived features and build intermediates are
ignored; research tables/figures and original team checkpoints are not blanket-excluded.
No checkpoint is deleted or untracked by the ignore rules. This workspace currently
has no Git repository metadata; Git initialization/publishing is left to the team.

After compilation, run `python ../verify_research_report.py` from the report directory
to save `report_validation.json`. This checks source hashes, notebook source parity,
Python syntax, PDF references and test logs. Archived full CSV copies deliberately
retain original metadata strings, including old absolute checkpoint locations; those
strings are provenance records, not portable input paths. Current scripts resolve
checkpoints through configured paths/current project roots and verify their hashes.

### Organized final results location

The final research package is also available in the **parent workspace** at
[`../experiments/README.md`](../experiments/README.md), with the compiled report at
[`../experiments/report/progress_report.pdf`](../experiments/report/progress_report.pdf).
This follows the requested `project/experiments/` destination. The original implementation
and outputs here remain intact; a package manifest verifies copied artifact hashes.
