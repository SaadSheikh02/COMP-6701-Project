# COMP 6701 project context and development rules

The workspace root is `project/`; teammate implementation is in `COMP-6701-Project-main/`.
The baseline is Kalaimani et al. (2024), DOI 10.1007/s11760-024-03440-6.
Following professor guidance, the project uses supervised real/fake classification:
frozen ImageNet ResNet50 features plus an MLP discriminator, tuned using Lyrebird
Optimization Algorithm (LOA). This is an adaptation, not a full GAN reproduction.
Assigned work: Task 2 dataset-size effects; Task 3 PCA/t-SNE feature and boundary analysis.

- Preserve existing dataset, checkpoints, `supervised.py`, `search_supervised.py`, and team logs.
  Make only necessary, documented compatibility edits; prefer separate experiment utilities.
- Keep new experiment code and outputs under `COMP-6701-Project-main/experiments/`.
- Use pathlib, defaults derived from script location, and CLI-configurable paths. Never embed
  personal absolute paths or automatically download the already available dataset.
- Device priority: CUDA, MPS, CPU. Mac defaults: float32, small batches, num_workers=0;
  never require CUDA packages on macOS. Preserve compatibility with Colab CUDA/A100.
- Use the isolated `.venv-comp6701` environment and `requirements-macos.txt`.
- Labels: fake=0, real=1; sigmoid output is P(real); threshold >=0.5 means real.
  Pin ImageNet ResNet50 V2 preprocessing and weights for old checkpoint evaluation.
- Treat checkpoint files as head-only state dictionaries. Infer/record architecture and use
  strict loading with weights_only=True. Never silently evaluate a random backbone.
- No expensive training, LOA searches, full-dataset feature extraction, or full evaluation
  during the initial audit. The initial audit stops after lightweight smoke tests.
- Distinguish paper claims, historical team reports, and newly measured results.
  Never infer historical hyperparameters from a folder name alone.
- Keep test data sealed from tuning and checkpoint selection. Fix seeded nested training
  subsets across size conditions; record exact membership and training budgets.
- Fit PCA and any feature preprocessing on training data only. Explain that t-SNE cannot
  provide a faithful global classifier boundary or an ordinary out-of-sample transform.
- Future runs must record seeds, split manifests, versions, backbone/transform, head
  architecture, optimizer, training budget, device, metrics and selection criterion.

## Results location correction

The user explicitly requested final organized materials at workspace-root
`project/experiments/`. Store the report and suitable result copies there, with
provenance mapping to authoritative original outputs. Keep existing implementation
scripts/checkpoints and source outputs in `COMP-6701-Project-main/experiments/` intact.
Do not duplicate datasets, large feature caches or model checkpoints for packaging.
