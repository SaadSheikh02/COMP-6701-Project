# baseline.py
# Raw-pixel baseline for supervised.py. Everything (data sampling, preprocessing,
# MLP discriminator, loss, optimizer, checkpoints, validation metrics) is identical,
# except that the discriminator sees the whole preprocessed image, flattened,
# instead of the frozen ResNet50 feature vector.
import argparse
import os
import random

import kagglehub
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.models import ResNet50_Weights

parser = argparse.ArgumentParser()
parser.add_argument("--n_epochs", type=int, default=200, help="number of epochs of training")
parser.add_argument("--batch_size", type=int, default=64, help="size of each class batch")
parser.add_argument("--lr", type=float, default=0.0002, help="Adam learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="Adam first moment decay")
parser.add_argument("--b2", type=float, default=0.999, help="Adam second moment decay")
parser.add_argument("--n_cpu", type=int, default=8, help="retained for compatibility with Model 4")
parser.add_argument("--sample_interval", type=int, default=200, help="batches between discriminator checkpoints")
parser.add_argument("--validate", metavar="MODEL_PATH", help="evaluate a saved discriminator and exit")
parser.add_argument("--eval_split", choices=("valid", "test"), default="valid", help="dataset split to evaluate")

parser.add_argument("--disc_layers", type=int, default=None)
parser.add_argument("--disc_widths", type=int, nargs="+", default=[512, 256])
parser.add_argument("--weight_decay", type=float, default=0.0)
parser.add_argument("--checkpoint_dir", default="checkpoints_baseline")
parser.add_argument("--max_steps", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument(
    "--train_per_class", type=int, default=None,
    help="training images per class (default: use the full training split)",
)
parser.add_argument("--valid_per_class", type=int, default=10_000, help="evaluation images per class")

opt = parser.parse_args()

if any(width < 1 for width in opt.disc_widths):
    parser.error("--disc_widths must contain positive integers")
if opt.disc_layers is not None and opt.disc_layers != len(opt.disc_widths):
    parser.error("--disc_layers must match the number of values in --disc_widths")
if opt.max_steps is not None and opt.max_steps < 1:
    parser.error("--max_steps must be positive")
if opt.train_per_class is not None and opt.train_per_class < 1:
    parser.error("--train_per_class must be positive")
if opt.valid_per_class < 1:
    parser.error("--valid_per_class must be positive")
if opt.seed is not None:
    torch.manual_seed(opt.seed)

print(opt)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Only the ResNet50 preprocessing (resize, center crop, ImageNet normalization) is
# used, so both models receive exactly the same input tensors.
weights = ResNet50_Weights.DEFAULT
IMAGE_SHAPE = (3, 224, 224)

# The "feature vector" is the whole image: 3 * 224 * 224 = 150,528 values.
feature_extractor = nn.Flatten().to(device)
feature_dim = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * IMAGE_SHAPE[2]


def select_class_indices(folder, per_class):
    # Keep the sampled images fixed across LOA trials and model seeds.
    rng = random.Random(42)
    selected = []
    for class_name in ("real", "fake"):
        class_idx = folder.class_to_idx[class_name]
        indices = [i for i, label in enumerate(folder.targets) if label == class_idx]
        if per_class is not None and len(indices) < per_class:
            parser.error(
                f"{folder.root} has {len(indices)} {class_name} images, "
                f"but {per_class} were requested"
            )
        selected.append(indices if per_class is None else rng.sample(indices, per_class))
    return selected


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_features = feature_dim
        for width in opt.disc_widths:
            layers.extend([nn.Linear(in_features, width), nn.LeakyReLU(0.2, inplace=True)])
            in_features = width

        self.model = nn.Sequential(*layers, nn.Linear(in_features, 1), nn.Sigmoid())

    def forward(self, features):
        return self.model(features)


discriminator = Discriminator().to(device)
print(
    f"Input=raw pixels ({feature_dim:,} values), "
    f"Discriminator={next(discriminator.parameters()).device}"
)

if opt.validate:
    print("Locating or downloading the dataset...", flush=True)
dataset_root = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
train_dir = os.path.join(dataset_root, "real_vs_fake", "real-vs-fake", "train")

if opt.validate:
    discriminator.load_state_dict(
        torch.load(opt.validate, map_location=device, weights_only=True)
    )
    discriminator.eval()

    valid_dir = os.path.join(os.path.dirname(train_dir), opt.eval_split)
    valid_folder = datasets.ImageFolder(valid_dir, transform=weights.transforms())
    real_indices, fake_indices = select_class_indices(valid_folder, opt.valid_per_class)
    valid_subset = torch.utils.data.Subset(valid_folder, real_indices + fake_indices)
    valid_loader = DataLoader(valid_subset, batch_size=opt.batch_size, shuffle=False)
    real_idx = valid_folder.class_to_idx["real"]

    correct_real = correct_fake = total_real = total_fake = 0
    total_batches = len(valid_loader)
    split_label = "Validation" if opt.eval_split == "valid" else "Test"
    print(
        f"Evaluating {opt.eval_split}: {len(valid_subset):,} images in {total_batches:,} batches...",
        flush=True,
    )

    auc_labels = []
    auc_scores = []
    with torch.no_grad():
        for batch_idx, (imgs, labels) in enumerate(valid_loader, start=1):
            is_real = labels.to(device) == real_idx
            features = feature_extractor(imgs.to(device))
            real_scores = discriminator(features).squeeze(1)
            predicted_real = real_scores >= 0.5

            auc_labels.extend(is_real.cpu().tolist())
            auc_scores.extend(real_scores.cpu().tolist())
            correct_real += (predicted_real & is_real).sum().item()
            correct_fake += (~predicted_real & ~is_real).sum().item()
            total_real += is_real.sum().item()
            total_fake += (~is_real).sum().item()

            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches:
                print(
                    f"\r{split_label}: {batch_idx:,}/{total_batches:,} batches "
                    f"({batch_idx / total_batches:.1%})",
                    end="\n" if batch_idx == total_batches else "",
                    flush=True,
                )

    print(f"Real accuracy: {correct_real / total_real:.2%} ({correct_real}/{total_real})")
    print(f"Fake accuracy: {correct_fake / total_fake:.2%} ({correct_fake}/{total_fake})")
    print(f"Overall accuracy: {(correct_real + correct_fake) / (total_real + total_fake):.2%}")
    print(f"ROC-AUC (real positive): {roc_auc_score(auc_labels, auc_scores):.4f}")
    scores = torch.tensor(auc_scores, dtype=torch.float64)
    labels = torch.tensor(auc_labels, dtype=torch.float64)
    validation_bce = nn.functional.binary_cross_entropy(scores, labels).item()
    print(f"{split_label} BCE: {validation_bce:.10f}")
    raise SystemExit(0)

os.makedirs(opt.checkpoint_dir, exist_ok=True)

train_folder = datasets.ImageFolder(train_dir, transform=weights.transforms())
real_indices, fake_indices = select_class_indices(train_folder, opt.train_per_class)
print(f"Training on {len(real_indices):,} real and {len(fake_indices):,} fake images.", flush=True)

dataloader = DataLoader(
    torch.utils.data.Subset(train_folder, real_indices),
    batch_size=opt.batch_size,
    shuffle=True,
)

fake_dataloader = DataLoader(
    torch.utils.data.Subset(train_folder, fake_indices),
    batch_size=opt.batch_size,
    shuffle=True,
)

adversarial_loss = nn.BCELoss()
optimizer_D = torch.optim.Adam(
    discriminator.parameters(),
    lr=opt.lr,
    betas=(opt.b1, opt.b2),
    weight_decay=opt.weight_decay,
)

for epoch in range(opt.n_epochs):
    fake_batches = iter(fake_dataloader)
    for i, (imgs, _) in enumerate(dataloader):
        dataset_fake_imgs, _ = next(fake_batches, (None, None))
        if dataset_fake_imgs is None:
            fake_batches = iter(fake_dataloader)
            dataset_fake_imgs, _ = next(fake_batches)

        with torch.no_grad():
            real_features = feature_extractor(imgs.to(device))
            dataset_fake_features = feature_extractor(dataset_fake_imgs.to(device))

        optimizer_D.zero_grad()
        real_scores = discriminator(real_features)
        dataset_fake_scores = discriminator(dataset_fake_features)

        real_loss = adversarial_loss(real_scores, torch.ones_like(real_scores))
        dataset_fake_loss = adversarial_loss(
            dataset_fake_scores, torch.zeros_like(dataset_fake_scores)
        )
        d_loss = (real_loss + dataset_fake_loss) / 2

        d_loss.backward()
        optimizer_D.step()

        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), d_loss.item())
        )

        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            torch.save(
                discriminator.state_dict(),
                os.path.join(opt.checkpoint_dir, f"discriminator_{batches_done}.pt")
            )
        if batches_done + 1 == opt.max_steps:
            torch.save(
                discriminator.state_dict(),
                os.path.join(opt.checkpoint_dir, "discriminator_final.pt"),
            )
            raise SystemExit(0)