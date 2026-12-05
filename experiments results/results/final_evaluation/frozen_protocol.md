# Frozen final evaluation protocol

Frozen UTC:2026-11-28T20:31:41.205725+00:00. Protocol SHA256:e6e518eb21f1f54dca233804927dd8e5f232d14d488ef1a11ac3aeba83f240d4.
This document and frozen_protocol.json were written BEFORE current test inference.

A=default500/class discriminator_1400.pt; B=LOA500/class discriminator_3000.pt;
C=default nominal full split discriminator_6000.pt. D has no verified full-LOA run.
All three candidates were evaluated on the same4000 validation images. C is the
predeclared primary model by minimum validation BCE; all A/B/C are compared without
new epoch search. Checkpoint identities/hashes/architectures and validation results
are fixed in JSON. Threshold0.5, real positive. No threshold/model changes after test.

Primary test cohort:all10000 real+10000 fake images, sorted ImageFolder order. Two
samples were inspected in the initial audit for pipeline checks; disclose that prior
exposure and also report a prospectively fixed sensitivity excluding the first image
in each class. Those checks did not select models/hyperparameters. Paired class-
stratified bootstrap:2000 replicates,seed2026,percentile95% CIs.
Exact two-sided McNemar, Holm over the three predeclared accuracy contrasts. Image-
level uncertainty does not include training-seed variability or identity clustering.

Historical training IDs/seeds and optimizer arguments cannot be verified. Filename
update counts1401/3001/6001 differ. These are HISTORICAL, not controlled causal LOA
or dataset-size effects. The separate six-configuration, three-seed controlled
ablation plan is registered before test but not scientifically trained without an
approved budget. All future new-model configuration/checkpoint comparisons must use
validation before a separately frozen, non-adaptive test plan. No test feedback may
alter the registered ablations. Grad-CAM/Kepeng files are absent; no assumptions are
substituted. See the JSON for all definitions, hashes and exclusions.
