"""Task 2 configuration, nested selection, manifests, and atomic state files."""
import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import random

import numpy as np
import PIL
import torch
import torchvision
from torchvision.datasets import ImageFolder
import yaml
from tqdm import tqdm

from common import WORKSPACE, WEIGHTS, sha256

LOGGER = logging.getLogger('task2')
DEFAULT_CONFIG = Path(__file__).with_name('configs')/'task2.yaml'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


def add_arguments(parser):
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--mode',choices=['smoke','quick','full'],default='quick')
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--cache-root',type=Path)
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--sizes',nargs='+',help='Per-class counts or full')
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--validation-per-class',help='Positive count or full')
    parser.add_argument('--device',default='auto')
    parser.add_argument('--resume',action='store_true')


def settings(args):
    with args.config.open() as stream:
        config = yaml.safe_load(stream)
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported config schema')
    config['mode'] = args.mode
    config['experiment'] = dict(config['modes'][args.mode])
    for flag,key in [('sizes','sizes_per_class'),('seeds','seeds'),('validation_per_class','validation_per_class')]:
        value = getattr(args,flag,None)
        if value is not None:
            config['experiment'][key] = value
    for key,value in config['paths'].items():
        override = getattr(args,key,None)
        path = override if override is not None else Path(value)
        config['paths'][key] = str(path.resolve() if override is not None or path.is_absolute() else WORKSPACE/path)
    model = config['model']
    if model['hidden_widths'] != [128] or model['learning_rate'] != 6.558e-5 or model['weight_decay'] != 1e-5 or model['batch_size_per_class'] != 32 or model['betas'] != [.5,.999]:
        raise ValueError('Task 2 holds the verified LOA configuration fixed: [128], lr=6.558e-5, batch/class=32, betas=(.5,.999), decay=1e-5')
    if config['validation']['criterion'] != 'minimum_bce_earliest_tie':
        raise ValueError('Unsupported validation selection criterion')
    return config


def shuffled_order(indices, seed, label):
    order = list(indices)
    random.Random(f'task2:{seed}:{label}').shuffle(order)
    return order


def nested_subsets(labels, sizes, seed):
    labels = np.asarray(labels)
    orders = {label:shuffled_order(np.flatnonzero(labels==label).tolist(),seed,label) for label in (0,1)}
    subsets = {}
    for size in sizes:
        if size<1 or any(size>len(pool) for pool in orders.values()):
            raise ValueError('Balanced subset exceeds class availability or is empty')
        subsets[size] = orders[1][:size]+orders[0][:size]
    return subsets


def resolve_count(value, maximum):
    count = maximum if str(value).lower()=='full' else int(value)
    if count<1 or count>maximum:
        raise ValueError(f'Requested count {count}; balanced maximum is {maximum}')
    return count


def build_plan(config):
    """Inspect only train and valid; image bytes are hashed only for selected cache rows."""
    root = Path(config['paths']['data_root'])
    folders = {split:ImageFolder(root/split) for split in ('train','valid')}
    for folder in folders.values():
        if folder.class_to_idx != {'fake':0,'real':1}:
            raise ValueError(f'Unexpected classes in {folder.root}')
    experiment = config['experiment']
    maximum = min(folders['train'].targets.count(label) for label in (0,1))
    sizes = sorted(set(resolve_count(value,maximum) for value in experiment['sizes_per_class']))
    seeds = list(dict.fromkeys(int(value) for value in experiment['seeds']))
    if not sizes or not seeds or min(seeds)<0:
        raise ValueError('Nonempty sizes and nonnegative seeds are required')
    train_subsets = {str(seed):nested_subsets(folders['train'].targets,sizes,seed) for seed in seeds}
    selected_train = sorted({index for subsets in train_subsets.values() for indices in subsets.values() for index in indices})
    valid_max = min(folders['valid'].targets.count(label) for label in (0,1))
    valid_count = resolve_count(experiment['validation_per_class'],valid_max)
    valid_indices = nested_subsets(folders['valid'].targets,[valid_count],config['validation']['seed'])[valid_count]
    manifest = []
    for split,indices in [('train',selected_train),('valid',valid_indices)]:
        folder = folders[split]
        for index in tqdm(indices,desc=f'Hash {split} manifest',unit='image'):
            path,label = folder.samples[index]
            manifest.append(dict(row=len(manifest),path=Path(path).relative_to(root).as_posix(),
                                 label=label,split=split,image_sha256=sha256(path)))
    row_lookup = {row['path']:row['row'] for row in manifest}
    runs = []
    for seed in seeds:
        for size in sizes:
            rows = [row_lookup[Path(folders['train'].samples[i][0]).relative_to(root).as_posix()]
                    for i in train_subsets[str(seed)][size]]
            runs.append(dict(seed=seed,size_per_class=size,train_rows=rows))
    return dict(manifest=manifest,runs=runs,sizes=sizes,seeds=seeds,full_train_per_class=maximum,
                validation_per_class=valid_count,valid_rows=[row['row'] for row in manifest if row['split']=='valid'])


def cache_recipe():
    here = Path(__file__).parent
    sources = [here/'common.py',here/'extract_features.py',here/'task2_support.py']
    return dict(schema_version=1,feature_dim=2048,dtype='float32',weights=str(WEIGHTS),
                transform=str(WEIGHTS.transforms()),augmentation='none; deterministic original weights.transforms()',
                torch=torch.__version__,torchvision=torchvision.__version__,pillow=PIL.__version__,
                source_hashes={p.name:sha256(p) for p in sources})


def cache_identity(plan):
    recipe = cache_recipe()
    return digest(dict(recipe=recipe,manifest=plan['manifest'])),recipe


def cache_path(config, key):
    return Path(config['paths']['cache_root'])/config['mode']/key


def epoch_batches(rows, labels, size, seed, step, batch_size=32):
    """Pure per-step shuffle: exact epoch-tail behavior, reproducible without iterator state."""
    steps_per_epoch = math.ceil(size/batch_size)
    epoch, offset = divmod(step,steps_per_epoch)
    batches = []
    for label in (1,0):
        pool = np.asarray([row for row in rows if labels[row]==label],dtype=np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([seed,label,epoch,6701]))
        order = rng.permutation(pool)
        batches.append(order[offset*batch_size:(offset+1)*batch_size])
    return batches


def validate_cache(config,plan):
    key,recipe = cache_identity(plan)
    directory = cache_path(config,key)
    if not (directory/'metadata.json').is_file():
        raise FileNotFoundError(f'No compatible cache at {directory}. Run extract_features.py with matching mode/selection first.')
    metadata = json.loads((directory/'metadata.json').read_text())
    if metadata['recipe'] != recipe or metadata['manifest'] != plan['manifest'] or not metadata['complete']:
        raise ValueError('Stale, incomplete or incompatible feature cache; resume extraction or create a new cache')
    if not (directory/'verification.json').is_file():
        raise ValueError('Cache prediction parity verification is missing; resume extraction')
    verification = json.loads((directory/'verification.json').read_text())
    if not verification.get('passed'):
        raise ValueError('Cache parity verification did not pass')
    if sha256(directory/'features.npy') != metadata['features_sha256']:
        raise ValueError('Cached feature array checksum mismatch')
    features = np.load(directory/'features.npy',mmap_mode='r')
    if features.shape != (len(plan['manifest']),2048) or features.dtype != np.float32:
        raise ValueError('Invalid cache shape/dtype')
    labels = np.array([row['label'] for row in plan['manifest']],dtype=np.int64)
    return features,labels,key,directory
