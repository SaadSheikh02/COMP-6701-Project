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