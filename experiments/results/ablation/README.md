# Controlled LOA ablation: preregistered; scientific results pending

Existing A/B/C checkpoints are historical: exact training IDs/seeds/optimizer arguments
are missing and inferred updates differ1401/3001/6001. Their test comparison cannot
identify causal hyperparameter contributions. No full-data LOA checkpoint (Model D)
was verified. Do not infer Model D from a128-wide head or fabricate its result.

The plan was created BEFORE the current historical test evaluation. Six configurations:

| Variant | LR | Batch/class | Decay | Hidden widths |
|---|---:|---:|---:|---|
| baseline | 0.0002 | 64 | 0 | 512,256 |
| learning_rate_only | 0.00006558 | 64 | 0 | 512,256 |
| batch_size_only | 0.0002 | 32 | 0 | 512,256 |
| weight_decay_only | 0.0002 | 64 | 0.00001 | 512,256 |
| architecture_only | 0.0002 | 64 | 0 | 128 |
| complete_LOA | 0.00006558 | 32 | 0.00001 | 128 |

Adam betas(.5,.999), frozen ResNet50 V2 features/transforms, threshold0.5 and original
train split are fixed. Each seed42/123/2026 uses the same500 real+500 fake IDs across
all six variants. Each head is fresh; matching architectures have identical initial
weights within seed, while different architectures necessarily have different shapes.
Validation uses one fixed2000/class Task2 shuffled-prefix cohort for every run. It is
not necessarily the historical validation subset: do not mix their denominators/IDs.
Primary5000 matched updates, validation every250, minimum BCE/earliest tie; no early
stopping. Report each one-group change vs baseline and full LOA. OFAT does not identify
interactions or additive causal shares. Batch changes processed examples per update;
matched100-epoch sensitivity is separate, not simultaneous matching of both budgets.

No new scientific ablation weights were trained during this task because no numeric
long-run budget was approved. smoke/ contains six tiny4-update runs on8/class with
20 validation/class solely to check code/settings. Their metrics are NOT scientific
ablation findings and are excluded from the final A/B/C test cohort.

## Colab, explicit approved budget

Use a GPU runtime. Keep Colab's matched torch/torchvision, install the non-Torch
requirements if absent. Place the source workspace under /content/project, including
the small preregistration JSON. Point data_root at an existing dataset location;
no full-dataset upload/copy is performed by the launcher. Mount Drive first for
persistent caches and checkpoints:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Edit colab_config.yaml: project_root, existing data_root, persistent cache_root and
output_root, and budget_seconds. budget_seconds=null intentionally prevents execution.
Set it only to a numeric budget you approve. Leave the registered settings unchanged.
Then in the Colab terminal:

```bash
cd /content/project
python -m pip install PyYAML==6.0.3 tqdm==4.67.1 scikit-learn==1.7.2 matplotlib==3.10.8 pandas==2.3.3
python COMP-6701-Project-main/experiments/run_ablation_colab.py --config COMP-6701-Project-main/experiments/results/ablation/colab_config.yaml
python COMP-6701-Project-main/experiments/run_ablation_colab.py --config COMP-6701-Project-main/experiments/results/ablation/colab_config.yaml --execute
```

First command prints the plan only. Execution requires both --execute and the positive
approved YAML budget. One aggregate wall timeout covers feature extraction and training; the entire process
session is killed on timeout, including nested training workers, so no orphan run
continues beyond the approved budget.
The feature stage uses the existing Task2 memory-mapped/cache/resume implementation;
scientific training reuses Task2's matched sampler/trainer with explicitly varied
configuration. State/checkpoints are saved at validation intervals; interruption can
repeat at most the uncommitted interval. Full-feature extraction is never implicit in
training. Compatible caches/complete runs resume; changed contracts need fresh outputs.
The original registered plan is copied intact to the persistent destination.

All configuration/seed comparisons first produce validation_results.csv/JSON and a
seed-mean/sample-SD table. New models are NOT automatically tested. Before a future
controlled final test, freeze all settings/checkpoints/thresholds using only those
validation results; no adaptive changes based on the historical test scores reported
here. Report all preregistered seeds/configurations, including negative effects.
Current final_evaluation.py deliberately fixes only historical A/B/C, not new ablation
models. A separately frozen cohort is required for those future checkpoints.

## Local checks

```bash
.venv-comp6701/bin/python COMP-6701-Project-main/experiments/task4_ablation.py
.venv-comp6701/bin/python COMP-6701-Project-main/experiments/task4_ablation.py --smoke --resume
.venv-comp6701/bin/python -m unittest discover -s COMP-6701-Project-main/experiments/tests -p test_final_evaluation.py -v
```

No additional LOA mechanisms were invented: only the actual search script's LR,
batch, regularization and architecture groups are varied. gradcam.py/Kepeng outputs
are unavailable, so no spatial explanations are synthesized from assumptions.
