# Task 3 Part B reproduction

From project/, using the existing isolated environment:

```bash
source .venv-comp6701/bin/activate
python COMP-6701-Project-main/experiments/task3_tsne_analysis.py --resume
python COMP-6701-Project-main/experiments/task3_decision_boundary.py --resume
python COMP-6701-Project-main/experiments/task3_decision_report.py
```

Defaults use the same4000 Part-A validation images, backbone perplexities15/30/50,
seeds42/123 and1000 max iterations, hidden perplexity30/seed42, six compatible heads,
a200×200 grid and low-confidence threshold0.6. --hidden-sweep runs all settings for
all hidden representations (not performed by default). Changing settings/source/input
hashes requires fresh output directories, not mixing existing runs. Resume reuses
saved embeddings and regenerates figures/tables; boundary inference is inexpensive
and repeated. No model training or image extraction occurs in Part B.

Fresh small smoke commands:

```bash
python COMP-6701-Project-main/experiments/task3_tsne_analysis.py --per-class 30 --perplexities 30 --seeds 42 --max-iter 300 --output COMP-6701-Project-main/experiments/results/task3/smoke_cli/tsne --resume
python COMP-6701-Project-main/experiments/task3_decision_boundary.py --per-class 30 --grid-size 20 --output COMP-6701-Project-main/experiments/results/task3/smoke_cli/decision_boundary --margin-output COMP-6701-Project-main/experiments/results/task3/smoke_cli/margin_analysis --resume
```

Tests:

```bash
python -m unittest discover -s COMP-6701-Project-main/experiments/tests -p test_decision_analysis.py -v
python COMP-6701-Project-main/experiments/notebooks/validate_task3_notebook.py
```

The portable notebook experiments/notebooks/COMP6701_Task3_Decision_Analysis.ipynb
embeds all Part-B code. It mounts Drive when in Colab, installs non-Torch dependencies,
detects CUDA/MPS/CPU, runs smoke checks, reuses cached full analyses and displays results.
Set PROJECT_ROOT/PCA_ROOT/OUTPUT_ROOT and checkpoint overrides to existing locations.
Only Part-A feature/PCA/prediction files and small raw-head checkpoints are needed:
no image dataset upload/copy, Kaggle download, backbone extraction or training.
Source parity and all10 notebook cells were tested locally; actual Drive/A100 execution
was not available. sklearn t-SNE remains CPU based; CUDA helps actual-head inference.
When moving from MPS to CUDA, use a fresh OUTPUT_ROOT (e.g. task3/colab) to keep distinct
backend contracts. Do not silently overwrite the local measured run.

Outputs: tsne/embeddings and figures; decision_boundary/ grids/fidelity/projections;
margin_analysis/ original logits and distributions; task3_analysis.md and
 task3_summary.json. CSV/NPZ store coordinates/probabilities/errors/logits. PNG files
are300 DPI, with matching PDF. Original states and Part-A assets are unchanged.

The final boundary is an actual classifier restriction on the training PCA plane,
not its full2048-D boundary. The background scores are reconstructed-feature scores;
overlaid crosses indicate ORIGINAL high-D errors. The large measured disagreement
prevents substituting these slices for original classification performance. No t-SNE
inverse, artificial t-SNE boundary or two-dimensional surrogate was constructed.
