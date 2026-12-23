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

### macOS

`environment.yml` pins the CUDA build of PyTorch (`+cu126`), which is not
available on macOS. Create the environment by hand instead:

```bash
conda create -n comp-6701-project python=3.10 -y
conda activate comp-6701-project
pip install torch torchvision numpy pillow scikit-learn matplotlib kagglehub pymetaheuristic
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

### Evaluate on the Test Split

After selecting the model and hyperparameters using validation data, compare both
checkpoints on the same held-out test images:

```powershell
python .\baseline.py --validate .\checkpoints_baseline_train_per_class_500\discriminator_final.pt --eval_split test --disc_layers 1 --disc_widths 128
python .\supervised.py --validate .\checkpoints_model5_train_per_class_500_after_loa\discriminator_3000.pt --eval_split test --disc_layers 1 --disc_widths 128
```

Both commands evaluate 10,000 images per class by default. Use
`--valid_per_class` to select the same smaller number per class for either
evaluation split. `--eval_split` defaults to `valid` for existing commands.

### Run the Interpretation Analysis

`gradcam.py` loads a trained checkpoint and does not train anything. It uses 100
real and 100 fake validation images by default.

ResNet50 + LOA model (Grad-CAM, top features and mask test):

```bash
python gradcam.py --checkpoint checkpoints_model5_train_per_class_500_after_loa/discriminator_3000.pt --widths 128 --n_per_class 100 --out_dir gradcam_after_loa
```

Raw-pixel baseline (gradient x input saliency and mask test, selected automatically):

```bash
python gradcam.py --checkpoint checkpoints_baseline_train_per_class_500/discriminator_final.pt --n_per_class 100 --out_dir gradcam_baseline
```

Each run writes `examples.png`, `avg_cam.png`, `avg_cam.npz` and `results.txt` to
the output folder. The ResNet50 + LOA run also writes `top_features.png`.

## Training-Size and Decision-Boundary Analysis

The `experiments/` folder holds the training-size study, the PCA and t-SNE
analysis, the decision-boundary analysis and the final test evaluation:

- `experiments/notebooks/`: notebooks
- `experiments/results/`: saved predictions and measurements
- `experiments/report/`: figures, tables and written results

See `experiments/README.md` for details.

## Additional Options

To view the available command-line arguments for each script:

```bash
python supervised.py --help
python baseline.py --help
python search_supervised.py --help
python gradcam.py --help
```
