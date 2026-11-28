"""
gradcam.py  --  Grad-CAM analysis for the COMP 6701 real-vs-fake face classifier.

Pipeline analysed:  image -> frozen ResNet50 (layer4 = target layer) -> Discriminator MLP -> P(real)
No training happens here: it only loads an existing discriminator checkpoint.

Examples (run from the project root, inside the conda env):
  # LOA-optimised model (1 layer, width 128)
  python gradcam.py --checkpoint checkpoints_model5_train_per_class_500_after_loa/discriminator_3000.pt \
                    --widths 128 --n_per_class 100 --out_dir gradcam_after_loa

  # Default model (before LOA)
  python gradcam.py --checkpoint checkpoints_model5_train_per_class_500/discriminator_1400.pt \
                    --widths 512 256 --n_per_class 100 --out_dir gradcam_before_loa

Outputs (in --out_dir):
  examples.png     per-image heatmaps (real-evidence and fake-evidence)
  avg_cam.png      average heatmap over all real images / all fake images
  results.txt      accuracy on the sample + occlusion experiment numbers
  avg_cam.npz      the raw average heatmaps
"""
import argparse
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.models import ResNet50_Weights, resnet50

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, help="path to a discriminator_*.pt file")
parser.add_argument("--widths", type=int, nargs="+", default=[128],
                    help="discriminator hidden widths; must match the checkpoint "
                         "(after_loa: 128   |   default model: 512 256)")
parser.add_argument("--n_per_class", type=int, default=100, help="validation images per class to analyse")
parser.add_argument("--n_examples", type=int, default=4, help="images per class shown in examples.png")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--occlusion_frac", type=float, default=0.2, help="fraction of pixels masked in occlusion test")
parser.add_argument("--data_dir", default=None,
                    help="folder that contains real/ and fake/ (e.g. .../real-vs-fake/valid). "
                         "If omitted, the Kaggle dataset is located/downloaded with kagglehub.")
parser.add_argument("--out_dir", default="gradcam_out")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available else cpu)")
opt = parser.parse_args()

os.makedirs(opt.out_dir, exist_ok=True)
device = torch.device(opt.device or ("cuda" if torch.cuda.is_available() else "cpu"))
torch.manual_seed(opt.seed)
np.random.seed(opt.seed)

# ----------------------------------------------------------------------------- models
weights = ResNet50_Weights.DEFAULT
preprocess = weights.transforms()
MEAN = torch.tensor(preprocess.mean).view(1, 3, 1, 1)
STD = torch.tensor(preprocess.std).view(1, 3, 1, 1)

resnet = resnet50(weights=weights)
resnet.fc = nn.Identity()
resnet.requires_grad_(False)          # frozen, exactly as in supervised.py
resnet.to(device).eval()


class Discriminator(nn.Module):
    """Same layout / parameter names as supervised.py so the checkpoint loads directly."""

    def __init__(self, widths, feature_dim=2048):
        super().__init__()
        layers, d = [], feature_dim
        for w in widths:
            layers += [nn.Linear(d, w), nn.LeakyReLU(0.2)]
            d = w
        self.model = nn.Sequential(*layers, nn.Linear(d, 1), nn.Sigmoid())

    def forward(self, features):
        return self.model(features)


disc = Discriminator(opt.widths).to(device)
disc.load_state_dict(torch.load(opt.checkpoint, map_location=device, weights_only=True))
disc.eval()
print(f"Loaded {opt.checkpoint}  (widths={opt.widths}, device={device})")

# ----------------------------------------------------------------------------- data
if opt.data_dir is None:
    import kagglehub

    root = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
    valid_dir = os.path.join(root, "real_vs_fake", "real-vs-fake", "valid")
else:
    valid_dir = opt.data_dir

folder = datasets.ImageFolder(valid_dir, transform=preprocess)
REAL_IDX = folder.class_to_idx["real"]          # real = 1, fake = 0 (alphabetical)
rng = random.Random(opt.seed)
indices = []
for cname in ("real", "fake"):
    cidx = folder.class_to_idx[cname]
    pool = [i for i, t in enumerate(folder.targets) if t == cidx]
    indices += rng.sample(pool, opt.n_per_class)
loader = DataLoader(Subset(folder, indices), batch_size=opt.batch_size, shuffle=False)
print(f"Analysing {len(indices)} validation images ({opt.n_per_class} real + {opt.n_per_class} fake)")


# ----------------------------------------------------------------------------- Grad-CAM
def compute_cams(x):
    """
    x: (B,3,224,224) preprocessed images.
    Returns  cam_real (B,224,224), cam_fake (B,224,224), p_real (B,)
      cam_real = regions that push the score towards "real"
      cam_fake = regions that push the score towards "fake"
    Uses the pre-sigmoid logit so the gradient does not vanish when the model is very confident.
    """
    x = x.to(device).clone().requires_grad_(True)   # needed: ResNet params are frozen

    store = {}
    handle = resnet.layer4.register_forward_hook(lambda m, i, o: store.update(act=o))
    feats = resnet(x)
    handle.remove()

    logit = disc.model[:-1](feats).squeeze(1)       # drop the final Sigmoid
    act = store["act"]                              # (B,2048,7,7)
    grad,g_feat = torch.autograd.grad(logit.sum(), [act,feats]) # samples are independent in eval mode
    contrib = (g_feat * feats).detach().cpu()

    cams = []
    for sign in (1.0, -1.0):                        # +logit -> "real", -logit -> "fake"
        w = (sign * grad).mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mn = cam.amin(dim=(1, 2), keepdim=True)
        mx = cam.amax(dim=(1, 2), keepdim=True)
        cams.append(((cam - mn) / (mx - mn + 1e-8)).detach().cpu())
    return cams[0], cams[1], torch.sigmoid(logit).detach().cpu(),contrib


@torch.no_grad()
def predict_p_real(x):
    return disc(resnet(x.to(device))).squeeze(1).cpu()


X, IS_REAL, CAM_REAL, CAM_FAKE, P_REAL, CONTRIB = [], [], [], [], [], []
for imgs, labels in loader:
    cr, cf, p, contrib = compute_cams(imgs)
    X.append(imgs)
    IS_REAL.append(labels == REAL_IDX)
    CAM_REAL.append(cr)
    CAM_FAKE.append(cf)
    P_REAL.append(p)
    CONTRIB.append(contrib)
X = torch.cat(X)
IS_REAL = torch.cat(IS_REAL)
CAM_REAL = torch.cat(CAM_REAL)
CAM_FAKE = torch.cat(CAM_FAKE)
P_REAL = torch.cat(P_REAL)
CONTRIB = torch.cat(CONTRIB)

pred_real = P_REAL >= 0.5
acc_real = (pred_real & IS_REAL).sum().item() / IS_REAL.sum().item()
acc_fake = (~pred_real & ~IS_REAL).sum().item() / (~IS_REAL).sum().item()
acc_all = (pred_real == IS_REAL).float().mean().item()
print(f"Sample accuracy: real {acc_real:.2%} | fake {acc_fake:.2%} | overall {acc_all:.2%}")


def to_display(x):
    """undo normalisation -> (H,W,3) numpy in [0,1]"""
    return (x[None] * STD + MEAN)[0].clamp(0, 1).permute(1, 2, 0).numpy()


# ----------------------------------------------------------------------------- figure 1: examples
real_ids = torch.where(IS_REAL)[0][: opt.n_examples].tolist()
fake_ids = torch.where(~IS_REAL)[0][: opt.n_examples].tolist()
rows = [(i, "real") for i in real_ids] + [(i, "fake") for i in fake_ids]
fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)))
for r, (i, kind) in enumerate(rows):
    img = to_display(X[i])
    axes[r, 0].imshow(img)
    axes[r, 0].set_title(f"true: {kind} | P(real)={P_REAL[i]:.3f}", fontsize=9)
    axes[r, 1].imshow(img)
    axes[r, 1].imshow(CAM_REAL[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[r, 1].set_title("evidence for REAL", fontsize=9)
    axes[r, 2].imshow(img)
    axes[r, 2].imshow(CAM_FAKE[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[r, 2].set_title("evidence for FAKE", fontsize=9)
    for a in axes[r]:
        a.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(opt.out_dir, "examples.png"), dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------------- figure 2: average heatmaps
avg = {
    ("real images", "evidence for REAL"): CAM_REAL[IS_REAL].mean(0).numpy(),
    ("real images", "evidence for FAKE"): CAM_FAKE[IS_REAL].mean(0).numpy(),
    ("fake images", "evidence for REAL"): CAM_REAL[~IS_REAL].mean(0).numpy(),
    ("fake images", "evidence for FAKE"): CAM_FAKE[~IS_REAL].mean(0).numpy(),
}
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for ax, ((imgs_kind, ev), m) in zip(axes.ravel(), avg.items()):
    im = ax.imshow(m, cmap="jet")
    ax.set_title(f"{imgs_kind} - {ev}", fontsize=10)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(opt.out_dir, "avg_cam.png"), dpi=150)
plt.close(fig)
np.savez(os.path.join(opt.out_dir, "avg_cam.npz"),
         real_real=avg[("real images", "evidence for REAL")],
         real_fake=avg[("real images", "evidence for FAKE")],
         fake_real=avg[("fake images", "evidence for REAL")],
         fake_fake=avg[("fake images", "evidence for FAKE")])
# ----------------------------------------------------------------------------- figure 2: average heatmaps
def top_feat(contrib, k=10, sign=+1.0):
    """Return a boolean mask of the top-k features (channels) that contribute to the logit."""
    c = sign * contrib
    mean = c.mean(0)
    top = mean.topk(k)                        
    idx = top.indices                         
    sem = c[:, idx].std(0) / (len(c) ** 0.5)  
    return idx.tolist(), top.values.numpy(), sem.numpy()

case = [
    ("Real images – evidence for REAL", CONTRIB[IS_REAL],  +1, "#2a78d6"),
    ("Real images – evidence for FAKE", CONTRIB[IS_REAL],  -1, "#eb6834"),
    ("Fake images – evidence for REAL", CONTRIB[~IS_REAL], +1, "#2a78d6"),
    ("Fake images – evidence for FAKE", CONTRIB[~IS_REAL], -1, "#eb6834"),
]
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (title, c, sign, color) in zip(axes.ravel(), case):
    idx, vals, sem = top_feat(c, k=10, sign=sign)
    ypos = np.arange(len(idx))
    ax.barh(ypos, vals, xerr=sem, color=color, capsize=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"#{i}" for i in idx])
    ax.invert_yaxis()
    ax.set_xlabel("Mean contribution to logit")
    ax.set_ylabel("Feature index")
    ax.set_title(title)
plt.tight_layout()
plt.savefig(os.path.join(opt.out_dir, "top_features.png"), dpi=150)
plt.close(fig)


# ----------------------------------------------------------------------------- occlusion test
def top_frac_mask(maps, frac):
    """maps: (N,H,W) -> boolean mask of the top `frac` pixels of each map."""
    flat = maps.flatten(1)
    thr = torch.quantile(flat, 1 - frac, dim=1, keepdim=True)
    return (flat >= thr).view_as(maps)


def occlude_and_score(x_all, mask_all):
    """Replace masked pixels with the dataset mean colour (= 0 after normalisation)."""
    out = []
    for s in range(0, len(x_all), opt.batch_size):
        xb = x_all[s: s + opt.batch_size].clone()
        mb = mask_all[s: s + opt.batch_size].unsqueeze(1).expand_as(xb)
        xb[mb] = 0.0
        out.append(predict_p_real(xb))
    return torch.cat(out)


# For each image use the heatmap of its TRUE class: real image -> evidence for REAL, fake -> FAKE
true_cam = torch.where(IS_REAL.view(-1, 1, 1), CAM_REAL, CAM_FAKE)
# Control: random smooth maps with the same mask size
rand_cam = F.interpolate(torch.rand(len(X), 1, 7, 7), size=X.shape[-2:], mode="bilinear",
                         align_corners=False)[:, 0]

p_cam = occlude_and_score(X, top_frac_mask(true_cam, opt.occlusion_frac))
p_rand = occlude_and_score(X, top_frac_mask(rand_cam, opt.occlusion_frac))

m = top_frac_mask(true_cam, opt.occlusion_frac)
print(m.float().mean(dim=(1, 2))) 

def summarise(p_real_vec):
    pred = p_real_vec >= 0.5
    acc = (pred == IS_REAL).float().mean().item()
    p_true = torch.where(IS_REAL, p_real_vec, 1 - p_real_vec).mean().item()
    return acc, p_true


base_acc, base_ptrue = summarise(P_REAL)
cam_acc, cam_ptrue = summarise(p_cam)
rand_acc, rand_ptrue = summarise(p_rand)

lines = [
    f"checkpoint: {opt.checkpoint}",
    f"widths: {opt.widths}",
    f"images: {opt.n_per_class} real + {opt.n_per_class} fake (validation split, seed {opt.seed})",
    "",
    f"Accuracy on this sample: real {acc_real:.2%} | fake {acc_fake:.2%} | overall {acc_all:.2%}",
    "",
    f"Occlusion test (mask top {opt.occlusion_frac:.0%} pixels with mean colour):",
    f"  no occlusion         : accuracy {base_acc:.2%} | mean P(true class) {base_ptrue:.4f}",
    f"  mask Grad-CAM region : accuracy {cam_acc:.2%} | mean P(true class) {cam_ptrue:.4f}",
    f"  mask random region   : accuracy {rand_acc:.2%} | mean P(true class) {rand_ptrue:.4f}",
    "  -> if Grad-CAM masking hurts much more than random masking, the highlighted regions really matter.",
]
for title, c, sign, _ in case:
    idx, vals, sem = top_feat(c, k=10, sign=sign)
    lines.append(f"{title}: " + ", ".join(f"#{i}({v:.4f})" for i, v in zip(idx, vals)))
with open(os.path.join(opt.out_dir, "results.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nSaved examples.png, avg_cam.png, avg_cam.npz, results.txt to {opt.out_dir}/")
