"""Bounded checkpoint/data inference smoke test. Never trains or reports accuracy."""
import argparse
import json
import platform
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent

def select_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def load_head(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    linear_keys = sorted((k for k,v in state.items() if k.endswith('.weight') and v.ndim == 2),
                         key=lambda k: int(k.split('.')[1]))
    widths = [state[k].shape[0] for k in linear_keys[:-1]]
    layers = []
    dim = 2048
    for width in widths:
        layers.extend([nn.Linear(dim, width), nn.LeakyReLU(0.2, inplace=True)])
        dim = width
    layers.extend([nn.Linear(dim, 1), nn.Sigmoid()])
    head = nn.Module()
    head.model = nn.Sequential(*layers)
    head.load_state_dict(state, strict=True)
    return head.model.eval(), widths

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'dataset/real_vs_fake/real-vs-fake')
    parser.add_argument('--checkpoint', type=Path, default=PROJECT/'supervised_search_train_500_and_valid_50/trial_024/discriminator_final.pt')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('smoke_results.json'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = select_device()
    inventory = []
    # Inventory the original raw-head groups only: experiments also contain resume wrappers.
    original_groups = ('checkpoints_model5_default', 'checkpoints_model5_train_per_class_500',
                       'checkpoints_model5_train_per_class_500_after_loa',
                       'supervised_search_train_500_and_valid_50')
    for path in sorted(path for group in original_groups for path in (PROJECT/group).rglob('*.pt')):
        head, widths = load_head(path)
        inventory.append({'path':path.relative_to(PROJECT).as_posix(), 'widths':widths})
        del head
    weights = ResNet50_Weights.IMAGENET1K_V2
    backbone = resnet50(weights=weights).eval().requires_grad_(False)
    backbone.fc = nn.Identity()
    backbone.to(device)
    head, widths = load_head(args.checkpoint)
    head.to(device)
    batches = []
    for split in ('train', 'valid', 'test'):
        folder = ImageFolder(args.data_root/split, transform=weights.transforms())
        indices = [next(i for i,y in enumerate(folder.targets) if y == c) for c in (0,1)]
        images, labels = next(iter(DataLoader(Subset(folder,indices), batch_size=2, num_workers=0)))
        with torch.inference_mode():
            features = backbone(images.to(device))
            scores = head(features).flatten()
        assert features.shape == (2,2048) and torch.isfinite(scores).all()
        assert ((scores>=0)&(scores<=1)).all()
        batches.append(dict(split=split,class_to_idx=folder.class_to_idx,
                            images=list(images.shape),features=list(features.shape),
                            labels=labels.tolist(),real_scores=scores.cpu().tolist()))
    result = dict(python=platform.python_version(),machine=platform.machine(),torch=torch.__version__,
                  device=str(device),cuda_available=torch.cuda.is_available(),
                  mps_available=torch.backends.mps.is_available(),
                  backbone_weights=str(weights),checkpoint=args.checkpoint.as_posix(),
                  checkpoint_widths=widths,checkpoint_count=len(inventory),inventory=inventory,batches=batches,
                  scope='Six images total; no training, no aggregate evaluation; all checkpoint heads loaded strictly.')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='inventory'},indent=2))

if __name__ == '__main__':
    main()
