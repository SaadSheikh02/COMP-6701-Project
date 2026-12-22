# t-SNE methodology and limits

The same deterministic balanced Part-A validation subset and one shared frozen-backbone
embedding per perplexity/seed are reused for every classifier-colour comparison. Inputs
are the first50 unwhitened PCs (or available count) of training-fitted PCA, not a PCA
fit on validation. t-SNE is then fit to the validation inputs without class labels.
Perplexities15/30/50 and seeds42/123 are visualization sensitivity settings, not tuned
classifier hyperparameters. Default hidden plots use perplexity30,seed42 to bound cost;
--hidden-sweep enables the full grid separately for every model-specific hidden space.
No independent test images are used. Paths/labels and every coordinate are CSV/NPZ.

For high-D affinities p_ij and low-D Student-t affinities q_ij, t-SNE minimizes
KL(P||Q)=sum_ij p_ij log(p_ij/q_ij). It emphasizes local neighbourhoods. Distances between
clusters, their areas, orientation and global positions are not reliable global feature
geometry. Different runs or hidden spaces are not coordinate-aligned. No ordinary inverse
transformation or out-of-sample transform is provided by sklearn t-SNE. Trustworthiness
is a descriptive local-neighbour check on a fixed balanced subsample against pre-PCA
inputs, not classifier accuracy or a global fidelity guarantee. KL values across different
perplexities/representations are not a valid classifier-ranking objective.

Confidence is max(p,1-p), not calibrated correctness. Real blue/fake orange apply to
class-coloured views; confidence has a separate colour bar. Crosses mark original-head
errors. NO t-SNE decision boundary, inverse reconstruction, or surrogate is drawn.
