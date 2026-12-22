# Reproduce or continue Task 2

Quick mode has completed on MPS. Full mode has not run. Numerical results and seven
publication figure pairs are in quick/steps/. task2_analysis.md discusses measurements
and limitations. Source/versions/cache/checkpoint integrity checks are saved there.

## Tested self-contained notebook

Open `experiments/notebooks/COMP6701_Task2_Learning_Curve.ipynb` in Colab. It embeds
all scripts/configuration and does not require cloning or uploading the dataset.
Set PROJECT_ROOT and DATA_ROOT to your existing storage. Set CACHE_ROOT/OUTPUT_ROOT
to Drive locations to retain features and checkpoints across runtime resets.
Select a GPU runtime. The notebook detects CUDA → MPS → CPU automatically.
Leave MODE='quick' to reproduce the completed quick protocol. For full mode, set
MODE='full', ALLOW_FULL=True and FULL_TIME_BUDGET_HOURS to a positive **approved**
number of hours. The notebook enforces that wall budget with subprocess timeouts;
interrupted cache batches and training checkpoints can be resumed. Full mode cannot
run under the defaults. The notebook was fully executed locally on quick artifacts;
Drive mounting and actual A100 execution are implemented but not remotely tested.

The notebook never uploads, copies, downloads or extracts the face dataset. It reads
train/valid in place. It can use a seeded architecture-identical parity reference
head when the old historical checkpoint is unavailable; that head never initializes
training or supplies measured results. The only model download is ImageNet ResNet50
weights if absent. Dependency installation preserves Colab's matched torch/torchvision.

## Exact terminal commands from project/

These commands resume compatible outputs. They are manual commands; unlike the
notebook's full gate, the CLI commands themselves do not enforce a wall-time budget.

macOS quick:

```bash
source .venv-comp6701/bin/activate
python COMP-6701-Project-main/experiments/extract_features.py --mode quick --device auto --batch-size 16 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode quick --protocol steps --device auto --resume
python COMP-6701-Project-main/experiments/task2_report.py --mode quick --protocol steps
```

macOS full (only with sufficient sustained-run budget):

```bash
python COMP-6701-Project-main/experiments/extract_features.py --mode full --device auto --batch-size 16 --resume
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol steps --device auto --resume
python COMP-6701-Project-main/experiments/task2_report.py --mode full --protocol steps
```

Colab terminal full, assuming the project/data already exists at /content/project:

```bash
cd /content/project
python -m pip install PyYAML==6.0.3 tqdm==4.67.1 scikit-learn==1.7.2 matplotlib==3.10.8 pandas==2.3.3
python COMP-6701-Project-main/experiments/extract_features.py --mode full --device cuda --batch-size 128 --resume --cache-root /content/drive/MyDrive/COMP6701/task2_cache --output-root /content/drive/MyDrive/COMP6701/task2_results
python COMP-6701-Project-main/experiments/task2_learning_curve.py --mode full --protocol steps --device cuda --resume --cache-root /content/drive/MyDrive/COMP6701/task2_cache --output-root /content/drive/MyDrive/COMP6701/task2_results
python COMP-6701-Project-main/experiments/task2_report.py --mode full --protocol steps --cache-root /content/drive/MyDrive/COMP6701/task2_cache --output-root /content/drive/MyDrive/COMP6701/task2_results
```

Mount Drive first in Colab with `from google.colab import drive; drive.mount('/content/drive')`.
For quick on Colab, substitute --mode quick in all three commands. Set --data-root
on extraction/training if the dataset already resides elsewhere; use the same paths
and flags for extraction/training. No full dataset transfer is needed when it is
already available in mounted storage. If code files are absent, use the self-contained
notebook instead. For sensitivity use --protocol epochs on training/report only.

Source/config changes intentionally reject incompatible resume contracts; preserve
versions and paths, or use a new output root. Changes to feature recipe/library
versions create a different cache identity. Prior smoke artifacts remain archived;
they predate the expanded training-metric instrumentation and are not included in
scientific aggregation.
