# Methodology: supervised real versus AI-generated faces

## Problem statement, objectives and scope

We study binary classification of an input face image as dataset-labelled real or fake.
This is not identity recognition, demographic inference, or universal deepfake detection.
The objectives are (i) measure how available labelled training size affects a fixed
supervised head under a declared budget; (ii) inspect representations, original scores,
PCA restrictions and margins without mistaking plots for the complete classifier;
and (iii) evaluate validation-frozen historical checkpoints on a held-out test cohort.
No novel optimizer, architecture or state-of-the-art performance claim is made.

**Terminology correction:** this project implements **Lyrebird Optimization Algorithm**
(LOA), not Lion Optimization Algorithm. `search_supervised.py` explicitly calls
`pymetaheuristic.optimize(algorithm="loa_lyrebird", ...)`; the baseline paper also names
Lyrebird. Lion operators were neither implemented nor studied. The canonical algorithm
reference is [Dehghani et al.](https://doi.org/10.3390/biomimetics8060507).

## Baseline research paper and the professor-approved adaptation

Kalaimani, Kavitha, Chinnaiyan and Mylapalli (2024), *Optimally configured generative
adversarial networks to distinguish real and AI-generated human faces*, Signal, Image
and Video Processing 18:7921–7938, DOI [10.1007/s11760-024-03440-6](https://doi.org/10.1007/s11760-024-03440-6),
is supplied at the workspace root. Its methodology standardizes faces, extracts
ResNet50 features and describes alternating generator/discriminator training, with
LOA-based configuration. Its Kaggle/Runway data and evaluation protocol are not
established as the current dataset/protocol. The paper alternates language about
weight optimization and hyperparameter optimization; the current code unambiguously
uses outer hyperparameter search and inner Adam weight updates. Paper equations also
contain sign/objective inconsistencies documented in PROJECT_AUDIT.md. We use standard
BCE rather than copying inconsistent expressions. Paper performance percentages are
not inserted into our measured-result tables or directly ranked against our scores.

The professor-approved project removes the trainable generator and adversarial game.
Pre-existing fake images are ordinary supervised negatives. A frozen ImageNet ResNet50
maps an image to a feature vector and a trainable MLP estimates P(real). Thus this is
an adaptation, not an exact GAN reproduction. The paper's conceptual GAN objective,
$\min_G\max_D E_{x\sim p_r}\log D(x)+E_z\log(1-D(G(z)))$, includes a generator distribution
that our supervised objective does not optimize. Neither GAN convergence nor generator
quality is an experimental outcome here. See REFERENCES.md for verified bibliographic sources.

## Dataset and label provenance

| Split | Real | Fake | Total |
|---|---|---|---|
| train | 50000 | 50000 | 100000 |
| valid | 10000 | 10000 | 20000 |
| test | 10000 | 10000 | 20000 |

Source: `../dataset_audit.json`. Directory counts agree with train/valid/test CSV paths
and labels; the audit found no missing/unlisted paths, duplicate CSV paths or
cross-split original-source-path overlap. Fake=0, real=1; every prediction means P(real).
The supplied metadata points to historical FFHQ/Flickr and generated-face source paths;
those external origins were not independently revalidated here. Dataset labels are
accepted as supplied, not forensic proof for individual images. There is no demographic
annotation audit, identity-disjointness guarantee or cross-generator test.

Final evaluation's SHA256 audit compared all train/validation files with the official
test files and found no exact-byte overlaps (see `../results/final_evaluation/leakage_audit.json`).
This does not rule out near duplicates or repeated identities. Two test examples had
been inspected during the original pipeline smoke check; this is disclosed, not erased.
A prospectively fixed sensitivity excludes those examples. Later training, selection
and representation fitting used train/validation, not test.

## Frozen feature extractor and exact classifier representations

Let $x$ be RGB image data and $z=\phi(x)\in\mathbb R^{2048}$. We use
`ResNet50_Weights.IMAGENET1K_V2`: bilinear resize to shorter side 232, centre crop to
224×224, conversion to [0,1] and ImageNet channel normalization. ResNet50's classifier
is replaced with Identity, yielding global-average-pooled features. All extractor
parameters are frozen and every module is eval; BatchNorm statistics do not adapt.
No stochastic augmentation appears in the original source. One float32 vector/image
therefore preserves this deterministic input procedure. Cached features are not
standardized/whitened before the original discriminator. Source: `common.py`,
`supervised.py`, cache metadata and parity checks. [He et al.](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
provides the underlying residual-network architecture, not our measured results.

For layers $h_0=z$, $h_l=\max(a_l,0)+0.2\min(a_l,0)$ with
$a_l=W_lh_{l-1}+b_l$, the output logit is $s=w^Th_L+b$ and
$D(z)=\sigma(s)=1/(1+e^{-s})$. Real is predicted iff $D(z)\ge0.5$, equivalently
$s\ge0$ in exact arithmetic. Original/default heads use widths [512,256]; the
LOA winner uses [128]. Hidden analysis takes $h_L$, **after** the last LeakyReLU and
**before** the scalar output Linear layer. Split-forward tests reproduce the ordinary
head output. Raw state dictionaries are loaded strictly; hidden widths are recovered
from tensor shapes, not assumed identical. Head-only checkpoints do not encode the
historical backbone, optimizer, membership or random seed.

## Binary cross-entropy and optimization

For $y\in\{0,1\}$ and $p=D(\phi(x))$, the Bernoulli likelihood is
$p^y(1-p)^{1-y}$. Its negative logarithm is
$\ell(y,p)=-y\log p-(1-y)\log(1-p)$.
The original supervised loop uses separate real/fake batches and
$L=\tfrac12[\operatorname{mean}_{r}(-\log p)+\operatorname{mean}_{f}(-\log(1-p))]$.
This equals ordinary image-mean BCE on a balanced combined batch. With a logit,
$\ell(y,s)=\log(1+e^s)-ys=\max(s,0)-ys+\log(1+e^{-|s|})$.
Differentiation gives $\partial\ell/\partial s=\sigma(s)-y$.
Only head parameters receive Adam updates; the feature extractor is not fine-tuned.

For compatibility, the actual training/evaluation pipeline retains Sigmoid+BCELoss;
it does not retroactively replace historical evaluation with logit BCE. Final BCE
uses float64 CPU values of the saved float32 probabilities and the legacy log clamp
at −100. Incorrect exact 0/1 probabilities therefore make large finite contributions.
This numerical convention must accompany BCE comparisons. Stable logit BCE is a
mathematical explanation/future improvement, not a secretly substituted metric.

## LOA as actually called, and evidence limits

The wrapper maps a continuous candidate $(\log_{10}\eta,b,d,a,\lambda)$ to a learning
rate and rounded indices for batch, depth, width scale and decay. Bounds/categories:
LR [5e-5,1.6e-3]; batch/class {32,64,128,256}; depths {1,2,3,4}; width scales
{0.25,0.5,1,2} applied to the truncated profile [512,256,128,64]; decay
{0,1e-5,1e-4,1e-3,1e-2}. LR is rounded to four significant figures. Duplicate decoded
configurations are cached. The objective is $\hat\theta=\arg\min_\theta L_{val}(\theta)$,
not maximum accuracy or a direct search of every neural-network weight. A default
configuration is evaluated first. The call fixes population 4 and seed 42. The
historical console command used 5 LOA steps and 1,000 inner optimizer updates with
500 train/class and 50 validation/class; validation inference batch is separately 64.
The recorded winner is LR 6.558e-5, batch/class 32, widths [128], decay 1e-5;
Adam betas remain (0.5,0.999). Baseline source defaults are LR 2e-4, batch/class 64,
widths [512,256], decay 0. The historical environment export lists pymetaheuristic7.4.3;
that engine was not installed/re-executed in the Mac environment. Library-internal
escape/hiding updates are delegated, not locally reimplemented or independently
verified. No Lion mechanism or added optimizer mechanism is inferred.

Legacy console score values are historical reports and are deliberately excluded
from verified numerical-result tables. The log verifies which flags were reported;
checkpoint shapes verify architecture, not every training argument. A fixed update
budget with different batch sizes also changes processed-example counts. The planned
matched ablations address this transparently, with a separate epoch sensitivity.

## Task 2: nested learning curves

For class $c$ and seed $r$, generate one shuffled ordering $\pi_{c,r}$ of original
training IDs. Set $S_{n,r}=\pi_{0,r}[1:n]\cup\pi_{1,r}[1:n]$; then
$S_{n,r}\subseteq S_{m,r}$ for $n<m$ and sampling is balanced without replacement.
A fresh head is initialized for every size/seed; matching architectures share the
same seeded initialization across sizes. The frozen extractor, LR, optimizer, widths,
batch/class and decay remain fixed to the LOA configuration. Validation membership
is fixed across all quick runs. The learning curve at budget $T$ is
$\hat g_T(n)=R_{val}(A(S_{n,r};T))$, not a curve assuming every model has converged.
Across completed seeds, report $\bar g(n)=R^{-1}\sum_rg_r(n)$ and sample SD
$\sqrt{\sum_r(g_r-\bar g)^2/(R-1)}$; with one seed SD is undefined.

Only quick sizes 50/100/500, seed 42, 100 updates, 200 validation images have scientific
results. Validation checks every 25 updates choose minimum BCE, earliest tie. Epochs
and examples are also recorded; retained partial batches mean matched updates do not
exactly match processed examples. Full sizes through the available balanced split,
three seeds and longer matched-step/matched-epoch budgets are implemented but unrun.
Memmapped float32 features are content/version/weight/transform keyed; direct-vs-cache
parity and resumable states were tested. Timings include cold/resume overhead and are
not clean complexity scaling measurements.

## PCA, separability and t-SNE

For training matrix $X$, centre with $\mu=N_{tr}^{-1}\sum_iX_i$ and form
$\Sigma=(X-\mu)^T(X-\mu)/(N_{tr}-1)$. The eigendecomposition
$\Sigma=V\Lambda V^T$ orders $\lambda_1\ge\cdots\ge0$. Maximizing projected variance
under $v^Tv=1$ yields $\Sigma v=\lambda v$ via a Lagrange multiplier. Coordinates
are $u_k=V_k^T(z-\mu)$; explained variance is
$EVR_j=\lambda_j/\sum_l\lambda_l$, with cumulative sum over retained components.
PCA means/axes are fitted on training only; validation is transformed. Backbone
comparisons share one PCA and bitwise-identical coordinates. Different hidden spaces
receive separate PCA and are not coordinate-aligned, even when dimensions match.
Raw features are retained for quantitative analysis, not replaced by two PCs.

For class means $\mu_c$ and global mean $\mu$, $S_W=\sum_c\sum_{i:y_i=c}\|z_i-\mu_c\|^2$,
$S_B=\sum_cn_c\|\mu_c-\mu\|^2$, and the Fisher-style trace ratio is $S_B/S_W$.
Centroid distance is $\|\mu_1-\mu_0\|$. Silhouette is
$(b_i-a_i)/\max(a_i,b_i)$, using within-class and nearest-other-class mean distances;
Davies–Bouldin averages the worst $(s_c+s_d)/\|\mu_c-\mu_d\|$ ratio. These are descriptive
Euclidean summaries, not classifier margins or causal optimizer scores. Raw distances
across different dimensions/scales cannot be ranked as isolated LOA benefits.

In t-SNE, neighbourhood affinities $p_{j|i}\propto\exp(-\|x_i-x_j\|^2/(2\sigma_i^2))$
and symmetric $p_{ij}$ are matched to $q_{ij}\propto(1+\|u_i-u_j\|^2)^{-1}$ by minimizing
$\sum_{ij}p_{ij}\log(p_{ij}/q_{ij})$. Perplexity controls effective neighbourhood size.
Our implementation uses up to50 training-fitted PCs and fits t-SNE only on the fixed
validation subset. Backbone perplexities15/30/50 and seeds 42/123 are examined; each
setting is shared across model-colour comparisons. Six hidden views use 30/42 by
default. No classifier is selected using visual appearance. sklearn t-SNE runs on CPU.
Global distances, densities and orientations are unreliable, and there is no ordinary
inverse or out-of-sample transform. See [van der Maaten and Hinton](https://www.jmlr.org/papers/v9/vandermaaten08a.html).

## Actual decision restrictions and signed margins

The complete decision boundary is $\{z:D(z)=0.5\}$. Define
$\hat z=\mu+V_2u$ with omitted centred coordinates zero. We evaluate
$f(u)=D(\mu+V_2u)$ using the **actual trained head** and PCA.inverse_transform, on a
common grid with common limits and probability scale. The 0.5 contour is a genuine
restriction to one affine plane, not the complete high-dimensional boundary or a
surrogate. Overlaid crosses denote original high-D errors, not necessarily slice
errors. Fidelity is measured by prediction agreement and mean $|D(z)-D(\hat z)|$;
reconstruction MSE is $\|z-\hat z\|^2/d$. Inverse PCA does not reconstruct a face image
or guarantee on-manifold/nonnegative pooled features. No t-SNE boundary is drawn.

With $t=2y-1\in\{-1,+1\}$, the signed logit margin is $m=t\,s(z)$. Negative margins
are strict wrong-side predictions; exact zero ties are counted separately because
p≥0.5 predicts real. Original output logits are extracted before Sigmoid, never by
inverting clipped probabilities. Confidence is $\max(p,1-p)$; low confidence means
less than 0.6, equivalently $|s|<\log(0.6/0.4)$ at that cutoff. This is uncalibrated
model certainty; raw logit scales differ between heads.

## Frozen final evaluation and metrics

The protocol was frozen at 2026-11-28T20:31:41.205725+00:00 using training/validation evidence only.
A/B/C are the three pre-reviewed historical candidates; C is primary by minimum
validation BCE. There was no unreviewed per-epoch sweep or test-driven threshold change.
A/B have nominal 500/class and C nominal full training, but IDs/seeds/optimizer arguments
are not recoverable from their head-only states. Inferred updates differ. Model D is
not available. The official20,000-image test set is used identically for every head;
the predeclared sensitivity excludes the two early pipeline examples.

Real is positive. Accuracy=(TP+TN)/N; recall=TP/(TP+FN); specificity=TN/(TN+FP);
precision=TP/(TP+FP); F1=2TP/(2TP+FP+FN); balanced accuracy=(recall+specificity)/2.
ROC-AUC is the probability a positive score exceeds a negative, with half-credit ties.
PR-AUC is trapezoidal precision–recall area, distinct from separately saved average
precision and dependent on class prevalence. Undefined precision uses the implemented
zero-division convention0. Confusion order is [fake,real] for rows(actual)/columns(predicted).

The paired class-stratified bootstrap resamples image IDs within each true class,
using identical weights for every model. Percentile quantiles at.025/.975 give
pointwise95% intervals for metrics and paired differences. This conditions on fixed
models/prevalence, not training-seed variation. With discordant correctness counts
$b,c$, exact two-sided McNemar is $\min[1,2P\{Bin(b+c,1/2)\le\min(b,c)\}]$ (including
zero-discordance handling). Holm adjusts three predeclared accuracy tests: for ordered
p-values, adjusted $p_{(i)}=\min[1,\max_{j\le i}(m-j+1)p_{(j)}]$. It does not convert
all reported metric intervals into simultaneous intervals. Log-space binomial tails
avoid representing extremely small p-values as mathematical zero.

An accuracy change is $100(a_{new}-a_{ref})$ percentage points. Relative error reduction
is $100[(1-a_{ref})-(1-a_{new})]/(1-a_{ref})$, undefined for a perfect reference.
Non-significance is not equivalence/non-inferiority. Inference timing includes shared
backbone plus head per standalone estimate and excludes decoding/warmup/statistics;
head parameters count those trainable during training, not enabled inference gradients.

## Controlled ablation status

| Configuration | LR | Batch/class | Decay | Hidden widths | Result |
|---|---|---|---|---|---|
| baseline | 0.0002 | 64 | 0 | 512,256 | Pending; not measured |
| learning rate only | 6.558e-05 | 64 | 0 | 512,256 | Pending; not measured |
| batch size only | 0.0002 | 32 | 0 | 512,256 | Pending; not measured |
| weight decay only | 0.0002 | 64 | 1e-05 | 512,256 | Pending; not measured |
| architecture only | 0.0002 | 64 | 0 | 128 | Pending; not measured |
| complete LOA | 6.558e-05 | 32 | 1e-05 | 128 | Pending; not measured |

This is a **plan**, not an ablation result. The six variants and seeds are registered
before the current historical test, with 500/class, matched 5000 updates, fixed validation
membership, same-seed initialization within architecture, and minimum-BCE checkpoints.
A matched 100-epoch sensitivity is separate. OFAT cannot identify interactions/additive
causal shares. Tiny 4-update smoke runs verify code only and are excluded from measured
findings. Scientific training requires an explicit approved budget; Colab YAML/launcher
is supplied. New configuration comparisons must first use validation, then a separately
frozen non-adaptive test protocol. Existing test scores must not redesign the plan.
