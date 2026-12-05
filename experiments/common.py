"""Shared inference primitives matching supervised.py without its import side effects."""
import hashlib
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
CANDIDATES = {
    'default': PROJECT/'checkpoints_model5_default/discriminator_6000.pt',
    'train_500': PROJECT/'checkpoints_model5_train_per_class_500/discriminator_1400.pt',
    'train_500_loa': PROJECT/'checkpoints_model5_train_per_class_500_after_loa/discriminator_3000.pt',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_device(requested='auto'):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(requested)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS requested but unavailable')
    if device.type not in ('cuda', 'mps', 'cpu'):
        raise ValueError('Supported devices: auto, cuda[:index], mps, cpu')
    return device


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def seed_everything(seed):
    # Required by deterministic CUDA matrix multiplication; set before CUDA initialization.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Discriminator(nn.Module):
    def __init__(self, widths):
        super().__init__()
        layers = []
        dim = 2048
        for width in widths:
            layers.extend([nn.Linear(dim, width), nn.LeakyReLU(0.2, inplace=True)])
            dim = width
        self.model = nn.Sequential(*layers, nn.Linear(dim, 1), nn.Sigmoid())

    def forward(self, features):
        return self.model(features)


def load_discriminator(path, device):
    """Accept only the documented raw head state_dict; reject wrappers/unknown keys."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f'{path}: expected nonempty raw state_dict')
    for key, tensor in state.items():
        if not re.fullmatch(r'model\.\d+\.(weight|bias)', key) or not isinstance(tensor, torch.Tensor):
            raise ValueError(f'{path}: unsupported key/metadata {key}')
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f'{path}: invalid parameter {key}')
    keys = sorted((k for k in state if k.endswith('.weight')), key=lambda k: int(k.split('.')[1]))
    if not keys:
        raise ValueError('No linear weights')
    dim = 2048
    widths = []
    for index, key in enumerate(keys):
        weight = state[key]
        if key != f'model.{2*index}.weight' or weight.ndim != 2 or weight.shape[1] != dim:
            raise ValueError(f'{path}: incompatible linear topology at {key}')
        dim = weight.shape[0]
        if dim < 1:
            raise ValueError('Empty linear layer')
        widths.append(dim)
    if widths[-1] != 1:
        raise ValueError('Expected scalar sigmoid output')
    head = Discriminator(widths[:-1])
    head.load_state_dict(state, strict=True)
    head.requires_grad_(False).eval().to(device)
    return head, {'format': 'raw_head_state_dict', 'hidden_widths': widths[:-1],
                  'input_dim': 2048, 'output_dim': 1, 'activation': 'LeakyReLU(0.2), Sigmoid',
                  'sha256': sha256(path), 'parameter_shapes': {k:list(v.shape) for k,v in state.items()}}


def load_backbone(device):
    model = resnet50(weights=WEIGHTS)
    model.fc = nn.Identity()
    return model.requires_grad_(False).eval().to(device)


def balanced_indices(folder, per_class, seed):
    """Match legacy real-first sampling with random.Random(seed), then fake."""
    if folder.class_to_idx != {'fake': 0, 'real': 1}:
        raise ValueError(f'Unexpected classes: {folder.class_to_idx}')
    rng = random.Random(seed)
    indices = []
    for name in ('real', 'fake'):
        pool = [i for i,y in enumerate(folder.targets) if y == folder.class_to_idx[name]]
        if len(pool) < per_class:
            raise ValueError(f'Requested {per_class} {name}, only {len(pool)} available')
        indices.extend(rng.sample(pool, per_class))
    return indices
