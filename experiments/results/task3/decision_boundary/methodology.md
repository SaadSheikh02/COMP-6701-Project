# PCA-restricted actual decision function

Let z be the 2048-D frozen feature, μ the training mean and U₂ the first two training
PCA axes. The plotted function is f(u)=D(μ+uU₂), evaluated by PCA.inverse_transform
using the existing first-two-component estimator, not by training a surrogate.
All omitted centered coordinates equal zero (their training mean). Its 0.5 contour
is only the intersection/restriction of D(z)=0.5 with this affine plane, not the full
high-dimensional boundary. There is no claim of valid-image generation or on-manifold
feature vectors. Reconstructed/grid pooled features can even become negative.
Overlay x markers denote ORIGINAL high-dimensional classifier errors. A projected
point's location does not imply its original score equals the background slice score.
Fidelity CSV/NPZ explicitly quantifies this discrepancy; original and reconstructed
accuracy differ. Full-feature logits, not 2D scores, define margins.

With y=real:1/fake:0, signed label t=2y−1 and signed margin m=t*s(z), where s is
original pre-Sigmoid output. Negative margins indicate strict misclassification;
exact zero ties need separate accounting because P(real)>=0.5 predicts real.
Low confidence means max(p,1-p)<the saved threshold (default0.6), not calibrated error
probability. Raw logit scales differ between heads; magnitudes are not comparable
calibrated certainty or causal LOA effects. No surrogate or t-SNE boundary is fitted.
