# Task 2 smoke verification — 2026-11-28

Implementation checks only; these are not research-quality learning-curve results.

- Five unit tests passed: nested stratification, batch tails/budgets, train/valid-only
  planning, cache integrity and exact CPU interrupted/resumed training.
- Final cache contains16 train and16 validation images. Extraction paused after8
  committed rows, then resumed to32. Eight direct/cached feature and head-score
  comparisons had maximum absolute difference0.0 on MPS.
- Two matched-step runs completed4 updates each (sizes4/8 per class, seed42), with
  the first intentionally paused/resumed after validation at update2.
- Two matched-epoch runs completed2 epochs/updates each. Validation manifests match
  byte-for-byte across protocols and all selected prediction paths match them.
- Training subsets are nested. Every selected raw best_head.pt strictly loads with
  widths[128]. Latest wrapper states load safely with weights_only=True.
- The original scripts and all three historical candidate checkpoint hashes match
  the prior checkpoint-evaluation provenance.
- No quick/full mode, test access or scientific dataset-size conclusion occurred.
  Initial smoke artifacts before the progress-write optimization were preserved
  under ../smoke_initial/. CUDA/A100 remains untested.

See verification.json, unit_tests.log, steps/ and epochs/ for saved evidence.
