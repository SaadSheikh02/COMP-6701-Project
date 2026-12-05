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

## Additional Options

To view the available command-line arguments for each script:

```bash
python supervised.py --help
python baseline.py --help
python search_supervised.py --help
```