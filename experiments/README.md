# COMP 6701 — organized research results

This is the requested results folder at **`project/experiments/`**.
Start with [the compiled report](report/progress_report.pdf) or [verified results](report/RESULTS.md).
All included result files are verified copies of existing outputs; no new experiments
were run to assemble this folder. Originals remain in `COMP-6701-Project-main/experiments/`.

## Contents

| Folder | Contents and status |
|---|---|
| `report/` | Final PDF/LaTeX, methodology, results, discussion, Task 2/3 contributions, publication figures, numerical tables and evidence manifests. |
| `results/checkpoint_evaluation/` | Shared validation evaluation of the three historical checkpoints. |
| `results/task2/quick/steps/` | Completed 50/100/500-per-class, one-seed learning curves; predictions, metrics, plots and verification. Full multi-seed experiments remain unrun. |
| `results/task3/pca/` | PCA statistics, coordinates, predictions, class separation and publication plots. |
| `results/task3/tsne/` | Saved embeddings, sensitivity metrics and class/prediction/confidence/error figures. |
| `results/task3/decision_boundary/` | Actual-head PCA-plane probabilities, reconstruction fidelity and comparisons. |
| `results/task3/margin_analysis/` | Original-logit margins, confidence distributions and numerical evidence. |
| `results/final_evaluation/` | Frozen protocol, test predictions, model comparisons, paired statistics, sensitivity checks and final analysis. |
| `results/ablation/` | Registered controlled study and runnable Colab configuration; scientific ablations are not trained. Smoke checks are not research results. |
| `results/*smoke*/`, `results/task2/smoke/`, `results/task3/smoke/` | Lightweight implementation checks, where present; excluded from scientific conclusions. |
| `results/checkpoint_evaluation_reproducibility_reference/` | Archived reproducibility reference; not an additional independent experiment. |
| `notebooks/` | Self-contained Task 2/Task 3 notebooks and notebook dependencies. |
| `configs/` | Task 2 configuration; ablation Colab configuration is under `results/ablation/`. |
| `documentation/` | Project audit, development rules and pinned macOS requirements. |
| `provenance/team_logs/` | Preserved historical LOA logs; console scores are historical reports, not newly verified measurements. |
| `scripts/organize_results.py` | Rebuild this organized copy and verify every copied file by SHA256. |

`package_manifest.csv` maps every copied file to its original workspace-relative path
and hash. `package_validation.json` records copy verification. The report's original
`source_manifest.csv` paths remain relative to the parent `project/` workspace;
its `experiment_manifest.csv` evidence paths retain their original implementation
experiment-root convention. Use `package_manifest.csv` to locate the organized copies.

Large cached feature arrays, model/optimizer checkpoints, datasets, runtime source
copies and LaTeX build intermediates are deliberately left in their original locations.
No source data or checkpoints were moved, removed or duplicated. Small saved numerical
NPZ embeddings/grids are included. Archived absolute path strings in historical metadata
are provenance; they are not required portable input paths.

## Reproduce packaging

From the parent `project/` folder:

```bash
.venv-comp6701/bin/python experiments/scripts/organize_results.py
```

To rebuild the report here directly from the original verified evidence, without
training or new image inference:

```bash
.venv-comp6701/bin/python COMP-6701-Project-main/experiments/build_research_report.py --output experiments/report
cd experiments/report
pdflatex -interaction=nonstopmode -halt-on-error progress_report.tex
pdflatex -interaction=nonstopmode -halt-on-error progress_report.tex
cd ../..
.venv-comp6701/bin/python COMP-6701-Project-main/experiments/verify_research_report.py --report experiments/report
```

The implementation remains in `COMP-6701-Project-main/experiments/`; its README contains
training, evaluation, environment and Colab instructions. The notebooks can use existing
data/cache locations without duplicating the dataset. No expensive run is launched by
packaging. LOA is **Lyrebird**, matching `loa_lyrebird`. Historical A/B/C comparisons are
not controlled ablations; Model D, Grad-CAM and full multi-seed findings are unavailable.
