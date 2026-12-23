# Task 2 learning curve (steps)

Completed 3 / 3 planned runs. Measured selected-validation results; not independent test estimates.
Each run uses a fresh [128] discriminator and fixed LOA Adam settings; no pretrained
head initialization. Training subsets are balanced, nested per seed, and drawn only
from train. Validation membership is fixed across every seed/size in this mode.
Minimum validation BCE selects the checkpoint, with earliest-update tie breaking.
The test split is never loaded. No early stopping is applied: all runs finish their
budget unless explicitly interrupted and resumed.

Primary steps protocol matches optimizer updates and validation opportunities;
it does not match epochs or exactly match processed examples because partial epoch
batches are retained. Epoch sensitivity matches full passes and validation epochs,
but update counts grow with dataset size. Full-mode defaults are a proposed budget,
not evidence of convergence. Inspect validation histories and report any budget
sensitivity without tuning on test. The LOA hyperparameters were themselves tuned
on validation in prior work: these curves describe validation selection performance.

metrics.csv contains one row per completed run, learning_curve.csv contains means
and sample SD (ddof=1). A single-seed SD is missing, not a confidence interval or
measured zero variance; single-seed plots omit visible error bars. The best raw head,
full resumable optimizer/RNG state, membership manifests, predictions and validation
history are stored under size_*/seed_*/. No result is fabricated for an incomplete run.
