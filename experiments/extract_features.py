"""Resumable float32 feature cache for selected Task 2 train/valid images. Never reads test."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader
from tqdm import tqdm

from common import CANDIDATES, WEIGHTS, load_backbone, load_discriminator, seed_everything, select_device, sha256
from task2_support import (LOGGER, add_arguments, atomic_json, build_plan, cache_identity,
                           cache_path, settings)


@contextmanager
def exclusive_lock(path):
    """One writer per cache/run on macOS and Linux; kernel releases lock after a crash."""
    with Path(path).open('a') as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process owns {path}') from None
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


class ManifestImages(Dataset):
    def __init__(self,root,rows):
        self.root,self.rows = Path(root),rows
        self.transform = WEIGHTS.transforms()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        return self.transform(default_loader(self.root/row['path'])),row['row']


def state_hash(model):
    checksum = hashlib.sha256()
    for name,value in model.state_dict().items():
        checksum.update(name.encode())
        checksum.update(value.cpu().numpy().tobytes())
    return checksum.hexdigest()


def verify_predictions(backbone,features,manifest,root,checkpoint,device):
    """Use held rows from each split/class, compare direct features and saved-head scores."""
    selected = []
    for split in ('train','valid'):
        for label in (0,1):
            selected.extend([row for row in manifest if row['split']==split and row['label']==label][:2])
    images,_ = next(iter(DataLoader(ManifestImages(root,selected),batch_size=len(selected))))
    head,architecture = load_discriminator(checkpoint,device)
    with torch.inference_mode():
        direct = backbone(images.to(device))
        cached = torch.from_numpy(np.array(features[[row['row'] for row in selected]],copy=True)).to(device)
        image_scores = head(direct).flatten().cpu().numpy()
        cache_scores = head(cached).flatten().cpu().numpy()
    direct_values = direct.cpu().numpy()
    cached_values = cached.cpu().numpy()
    np.testing.assert_allclose(cached_values,direct_values,rtol=1e-4,atol=2e-5)
    np.testing.assert_allclose(cache_scores,image_scores,rtol=1e-5,atol=2e-6)
    return dict(passed=True,rows=[row['row'] for row in selected],
                feature_max_abs_difference=float(np.max(np.abs(cached_values-direct_values))),
                score_max_abs_difference=float(np.max(np.abs(cache_scores-image_scores))),
                feature_rtol=1e-4,feature_atol=2e-5,score_rtol=1e-5,score_atol=2e-6,
                checkpoint_sha256=architecture['sha256'],checkpoint=str(checkpoint),
                direct_real_scores=image_scores.tolist(),cached_real_scores=cache_scores.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--batch-size',type=int,default=16,help='Feature extraction images/batch, unrelated to training batch size')
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--max-batches',type=int,help='Pause after this many newly extracted batches; useful for resume testing')
    parser.add_argument('--verification-checkpoint',type=Path,default=CANDIDATES['train_500_loa'])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.batch_size<1 or args.workers<0 or (args.max_batches is not None and args.max_batches<1):
        parser.error('Invalid batch/worker limit')
    config = settings(args)
    seed_everything(42)
    torch.set_num_threads(2)
    device = select_device(args.device)
    plan = build_plan(config)
    key,recipe = cache_identity(plan)
    directory = cache_path(config,key)
    directory.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(directory/'writer.lock'):
        metadata_path = directory/'metadata.json'
        if metadata_path.exists():
            if not args.resume:
                raise FileExistsError('Cache exists; use --resume to verify/continue it')
            metadata = json.loads(metadata_path.read_text())
            if metadata['recipe']!=recipe or metadata['manifest']!=plan['manifest']:
                raise ValueError('Stale metadata: refusing to mix feature recipes or image content')
            progress_path = directory/'progress.json'
            if progress_path.exists():
                progress = json.loads(progress_path.read_text())
                if not 0 <= progress['completed_rows'] <= len(plan['manifest']):
                    raise ValueError('Invalid extraction progress')
                metadata.update(progress)
            features = np.load(directory/'features.npy',mmap_mode='r+')
        else:
            features = np.lib.format.open_memmap(directory/'features.npy',mode='w+',dtype=np.float32,
                                                 shape=(len(plan['manifest']),2048))
            features.flush()
            metadata = dict(cache_key=key,recipe=recipe,manifest=plan['manifest'],completed_rows=0,
                            complete=False,extraction_device=str(device))
            atomic_json(metadata_path,metadata)
        if features.shape!=(len(plan['manifest']),2048) or features.dtype!=np.float32:
            raise ValueError('Incompatible cached array')
        if metadata['extraction_device'] != str(device):
            raise ValueError('Resume extraction on the original device to avoid mixed numerical backends; use another cache root to rebuild')
        if metadata['complete'] and sha256(directory/'features.npy')!=metadata['features_sha256']:
            raise ValueError('Completed cache checksum mismatch')
        backbone = load_backbone(device)
        if backbone.training or any(module.training for module in backbone.modules()) or any(p.requires_grad for p in backbone.parameters()):
            raise RuntimeError('Backbone must be frozen and entirely in evaluation mode')
        weights_path = Path(torch.hub.get_dir())/'checkpoints'/'resnet50-11ad3fa6.pth'
        if not sha256(weights_path).startswith('11ad3fa6'):
            raise ValueError('Pretrained weight file does not match the official V2 SHA256 prefix')
        backbone_hash = state_hash(backbone)
        if 'backbone_state_sha256' in metadata and metadata['backbone_state_sha256']!=backbone_hash:
            raise ValueError('Backbone changed: refusing stale feature cache')
        metadata['backbone_state_sha256'] = backbone_hash
        start = metadata['completed_rows']
        remaining = plan['manifest'][start:]
        loader = DataLoader(ManifestImages(config['paths']['data_root'],remaining),batch_size=args.batch_size,
                            shuffle=False,num_workers=args.workers)
        LOGGER.info('Cache %s; %d/%d rows committed; device=%s',directory,start,len(features),device)
        extraction_seconds = metadata.get('extraction_seconds',0.0)
        rows_before = metadata['completed_rows']
        extraction_started = time.perf_counter()
        with torch.inference_mode():
            for batch,(images,rows) in enumerate(tqdm(loader,desc='Frozen ResNet50 features',unit='batch')):
                values = backbone(images.to(device)).cpu().numpy()
                if values.shape!=(len(rows),2048) or not np.isfinite(values).all():
                    raise ValueError('Invalid backbone features')
                first,last = int(rows[0]),int(rows[-1])+1
                if first!=metadata['completed_rows']:
                    raise ValueError('Extraction rows are not contiguous')
                features[first:last] = values
                features.flush()
                metadata['completed_rows'] = last
                # Do not rewrite the potentially 120k-row manifest for every batch.
                atomic_json(directory/'progress.json',dict(completed_rows=last,backbone_state_sha256=backbone_hash,
                    extraction_seconds=extraction_seconds+time.perf_counter()-extraction_started))
                if args.max_batches is not None and batch+1>=args.max_batches and last<len(features):
                    LOGGER.info('Paused extraction; resume with the same arguments plus --resume')
                    return
        extraction_seconds += time.perf_counter()-extraction_started if remaining else 0.0
        verification = verify_predictions(backbone,features,plan['manifest'],config['paths']['data_root'],
                                          args.verification_checkpoint,device)
        atomic_json(directory/'verification.json',verification)
        metadata.update(complete=True,features_sha256=sha256(directory/'features.npy'),extraction_seconds=extraction_seconds)
        atomic_json(directory/'benchmark.json',dict(images=len(features),seconds=extraction_seconds,
            images_per_second=len(features)/extraction_seconds if extraction_seconds else None,
            scope='Decode, preprocessing, backbone, device transfer, mmap writes/flush and progress commits; excludes setup/hash/verification',
            device=str(device),batch_size=args.batch_size))
        atomic_json(metadata_path,metadata)
        LOGGER.info('Cache complete; direct/cached prediction parity passed: %s',verification)
        LOGGER.info('Cache size %.2f MiB; key=%s',features.nbytes/1024**2,key)


if __name__ == '__main__':
    main()
