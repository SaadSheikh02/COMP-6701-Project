"""Reproducible frozen-ResNet50 checkpoint evaluation; default valid, never tunes on test."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import (accuracy_score, auc, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve)
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision.datasets import ImageFolder

from common import (PROJECT, WORKSPACE, WEIGHTS, CANDIDATES, balanced_indices, load_backbone,
    load_discriminator, seed_everything, select_device, sha256, synchronize)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calculate_metrics(labels, scores):
    predicted = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0,1]).ravel()
    precision, recall, _ = precision_recall_curve(labels, scores)
    return dict(bce=torch.nn.functional.binary_cross_entropy(torch.tensor(scores, dtype=torch.float64),
                torch.tensor(labels, dtype=torch.float64)).item(),
        accuracy=accuracy_score(labels,predicted), real_accuracy=tp/(tp+fn), fake_accuracy=tn/(tn+fp),
        precision=precision_score(labels,predicted,zero_division=0),
        recall=recall_score(labels,predicted,zero_division=0), specificity=tn/(tn+fp),
        f1=f1_score(labels,predicted,zero_division=0), balanced_accuracy=balanced_accuracy_score(labels,predicted),
        roc_auc=roc_auc_score(labels,scores), pr_auc=auc(recall,precision),
        average_precision=average_precision_score(labels,scores),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def plots(output, labels, scores_by_name):
    fig, axes = plt.subplots(1,len(scores_by_name),figsize=(5*len(scores_by_name),4),squeeze=False)
    for ax,(name,scores) in zip(axes[0],scores_by_name.items()):
        cm = confusion_matrix(labels,scores>=0.5,labels=[0,1])
        ax.imshow(cm,cmap='Blues')
        for (i,j),value in np.ndenumerate(cm):
            ax.text(j,i,str(value),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['fake','real'],yticklabels=['fake','real'],
               xlabel='Predicted',ylabel='Actual',title=name)
    fig.tight_layout(); fig.savefig(output/'confusion_matrices.png',dpi=160); plt.close(fig)
    for kind in ('roc','pr'):
        fig, ax = plt.subplots(figsize=(6,5))
        for name,scores in scores_by_name.items():
            if kind == 'roc':
                x,y,_ = roc_curve(labels,scores)
                value = roc_auc_score(labels,scores)
            else:
                y,x,_ = precision_recall_curve(labels,scores)
                value = auc(x,y)
            ax.plot(x,y,label=f'{name} (AUC={value:.4f})')
        if kind == 'roc':
            ax.plot([0,1],[0,1],'k--',alpha=.4)
        else:
            ax.axhline(labels.mean(),color='k',linestyle='--',alpha=.4,label='Prevalence')
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='FPR' if kind=='roc' else 'Recall',
               ylabel='TPR / recall' if kind=='roc' else 'Precision',title=f'{kind.upper()} (real positive)')
        ax.legend(); fig.tight_layout(); fig.savefig(output/f'{kind}_curves.png',dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=WORKSPACE/'dataset/real_vs_fake/real-vs-fake')
    parser.add_argument('--split',choices=['train','valid','test'],default='valid')
    parser.add_argument('--final-test',action='store_true',help='Explicit final-protocol opt-in; never selects on test')
    parser.add_argument('--per-class',type=int,default=2000)
    parser.add_argument('--batch-size',type=int,default=16,help='Total mixed evaluation batch, unlike training per-class batch')
    parser.add_argument('--device',default='auto')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--checkpoint',action='append',metavar='NAME=PATH',help='Override candidates; repeat as needed')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results/checkpoint_evaluation')
    args = parser.parse_args()
    if args.split == 'test' and not args.final_test:
        parser.error('Test is sealed: requires --final-test after fixing the final protocol')
    if args.per_class < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error('Counts must be positive and workers nonnegative')
    candidates = CANDIDATES.copy()
    if args.checkpoint:
        candidates = {}
        for item in args.checkpoint:
            name, sep, path = item.partition('=')
            if not sep or not name or name in candidates:
                parser.error('Checkpoints need unique NAME=PATH')
            candidates[name] = Path(path)
    # Fail early rather than merge different runs into an existing result directory.
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('Output directory must be empty; choose a new --output')
    seed_everything(args.seed)
    torch.set_num_threads(2)
    device = select_device(args.device)
    heads, architecture = {}, {}
    for name,path in candidates.items():
        heads[name], architecture[name] = load_discriminator(path,device)
        print(f'{name}: strict load, widths={architecture[name]["hidden_widths"]}',flush=True)
    folder = ImageFolder(args.data_root/args.split,transform=WEIGHTS.transforms())
    indices = balanced_indices(folder,args.per_class,args.seed)
    manifest = [{'order':order,'path':Path(folder.samples[i][0]).relative_to(args.data_root).as_posix(),
                 'label':folder.targets[i],'image_sha256':sha256(folder.samples[i][0])}
                for order,i in enumerate(indices)]
    write_csv(args.output/'subset_manifest.csv',manifest)
    backbone = load_backbone(device)
    loader = DataLoader(Subset(folder,indices),batch_size=args.batch_size,shuffle=False,num_workers=args.workers)
    # Untimed warm-up using selected validation images only, no synthetic dataset accesses.
    warm_images,_ = next(iter(loader))
    with torch.inference_mode():
        warm_features = backbone(warm_images.to(device))
        for head in heads.values():
            head(warm_features)
    synchronize(device)
    del warm_images, warm_features
    scores_by_name = {name:[] for name in heads}
    head_seconds = dict.fromkeys(heads,0.0)
    backbone_seconds = 0.0
    started = time.perf_counter()
    with torch.inference_mode():
        for batch,(images,_) in enumerate(loader):
            synchronize(device); tick = time.perf_counter()
            features = backbone(images.to(device))
            synchronize(device); backbone_seconds += time.perf_counter()-tick
            for name,head in heads.items():
                tick = time.perf_counter()
                scores = head(features).flatten()
                synchronize(device); head_seconds[name] += time.perf_counter()-tick
                values = scores.cpu().numpy()
                if not np.isfinite(values).all() or not ((values>=0)&(values<=1)).all():
                    raise ValueError(f'Invalid scores: {name}')
                scores_by_name[name].extend(values.tolist())
            if batch % 10 == 0 or batch+1 == len(loader):
                print(f'{min((batch+1)*args.batch_size,len(indices))}/{len(indices)} images, {time.perf_counter()-started:.1f}s',flush=True)
    wall_seconds = time.perf_counter()-started
    labels = np.array([row['label'] for row in manifest])
    rows, predictions = [], []
    for name,values in scores_by_name.items():
        scores = np.array(values)
        if scores.shape != labels.shape:
            raise ValueError('Incomplete prediction array')
        seconds = backbone_seconds+head_seconds[name]
        rows.append(dict(model=name,split=args.split,n=len(labels),per_class=args.per_class,
                         seed=args.seed,threshold=0.5,**calculate_metrics(labels,scores),
                         inference_seconds=seconds,backbone_seconds=backbone_seconds,
                         head_seconds=head_seconds[name],milliseconds_per_image=seconds/len(labels)*1000,
                         device=str(device),checkpoint=candidates[name].as_posix()))
        for sample,score in zip(manifest,scores):
            predictions.append(dict(model=name,**sample,split=args.split,p_real=float(score),
                                    prediction=int(score>=0.5)))
    write_csv(args.output/'metrics.csv',rows)
    write_csv(args.output/'predictions.csv',predictions)
    plots(args.output,labels,{k:np.array(v) for k,v in scores_by_name.items()})
    best = min(rows,key=lambda r:(r['bce'],r['model'])) if args.split=='valid' else None
    source_paths = [PROJECT/'supervised.py',PROJECT/'search_supervised.py',
                    PROJECT/'supervised_search_train_500_and_valid_50/experiment_resullts.txt',
                    Path(__file__),Path(__file__).with_name('common.py')]
    provenance = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=platform.python_version(),platform=platform.platform(),torch=torch.__version__,
        torchvision=torchvision.__version__,sklearn=sklearn.__version__,numpy=np.__version__,
        device=str(device),deterministic_algorithms=True,cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),weights=str(WEIGHTS),transform=str(WEIGHTS.transforms()),
        positive_class='real',class_to_idx=folder.class_to_idx,seed=args.seed,split=args.split,
        per_class=args.per_class,batch_size=args.batch_size,workers=args.workers,architectures=architecture,
        source_hashes={p.name:sha256(p) for p in source_paths},
        manifest_sha256=sha256(args.output/'subset_manifest.csv'),
        backbone_state_sha256=hashlib.sha256(b''.join(v.cpu().numpy().tobytes() for v in backbone.state_dict().values())).hexdigest(),
        shared_pipeline_wall_seconds=wall_seconds,selection_criterion='minimum validation BCE; tie: model name',
        selected_model=best['model'] if best else None)
    (args.output/'run_config.json').write_text(json.dumps(provenance,indent=2)+'\n')
    table = '\n'.join(f"| {r['model']} | {r['bce']:.6f} | {r['accuracy']:.2%} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['inference_seconds']:.2f} |" for r in rows)
    loa = next((r for r in rows if r['model']=='train_500_loa'),None)
    reference = (f"Current LOA candidate differs from the user-reported 82.30% / 0.8984 reference by "
                 f"{100*(loa['accuracy']-.823):+.2f} percentage points accuracy and {loa['roc_auc']-.8984:+.4f} ROC-AUC."
                 if loa else 'No named LOA candidate was evaluated.')
    summary = f'''# Checkpoint evaluation

Newly measured on **{args.split}**, {args.per_class:,} real + {args.per_class:,} fake images,
seed {args.seed}, device {device}, threshold 0.5. All candidates used exactly the same
ordered manifest, transforms and shared frozen features. No training occurred.

| Model | BCE | Accuracy | ROC-AUC | PR-AUC (trapezoidal) | Inference seconds |
|---|---:|---:|---:|---:|---:|
{table}

Positive class is **real=1**, fake=0; sigmoid estimates P(real). Confusion matrices
are [[TN,FP],[FN,TP]], rows actual and columns predicted, both ordered [fake,real].
Real-class accuracy equals recall; fake-class accuracy equals specificity.
Precision/F1 use zero_division=0. BCE uses the saved sigmoid scores in CPU float64,
matching legacy validation; saturated probabilities use PyTorch BCE's log clamp.
PR-AUC is trapezoidal area, while average precision is also recorded separately.
All classification rates are fractions in metrics.csv.

Selection rule fixed before evaluation: minimum **validation BCE**, with model-name
tie-break. Selected among these supplied candidates: **{best['model'] if best else 'none (not validation)'}**.
This does not search other epochs or establish the globally best checkpoint.
Validation already used during LOA remains selection data, not an independent test.
The test directory was not loaded in this run when split=valid.

## Configuration recovery

Raw checkpoint head state dictionaries were inspected before construction, then
loaded with strict=True. Hidden widths: {json.dumps({k:v['hidden_widths'] for k,v in architecture.items()})}.
The topology matches supervised.py: 2048-D ResNet50 → Linear/LeakyReLU(0.2) layers →
scalar Linear/Sigmoid. model.eval() and torch.inference_mode() are used; all weights
are frozen. Preprocessing is pinned ImageNet1K V2: resize 232 bilinear, center crop
224, RGB → float [0,1], ImageNet channel normalization. No augmentation or scaling
was fitted. Labels are checked against ImageFolder's fake=0, real=1 mapping.

Code defaults are lr=0.0002, per-class batch=64, widths=[512,256], Adam betas=(0.5,0.999),
weight_decay=0. The LOA summary reports lr=6.558e-5, per-class batch=32, widths=[128],
weight_decay=1e-5; 500 train/class, 50 validation/class, 1000 updates, seed42.
These are search winner settings, not proven training arguments for the post-LOA
candidate. Checkpoints store no optimizer, metadata, backbone or training manifest.
Architecture is verified; historical optimizer settings cannot be recovered from
head weights. Checkpoint suffixes 6000,1400,3000 mean updates 6001,1401,3001 under
the current saving code, not equal training budgets.

## Interpretation and historical reference

{reference}
The 82.30% accuracy and 0.8984 ROC-AUC are historical reference values supplied by
the user; their exact checkpoint, image membership and runtime are unavailable.
The supplied experiment_resullts.txt instead reports search-winner BCE=0.554614
on 50 validation images/class, not a guaranteed score for this 3000-suffix file.
Different checkpoint/update count, sample size/membership and device/library
numerics can change results. Sampling here matches the legacy real-first RNG
procedure for the requested size, but fake samples change when per-class count
changes. V2 transforms and pretrained weights are explicit; historical DEFAULT
weights are inferred from code, not stored. No label reversal was observed.
Do not change labels, transforms or thresholds to match a reference number.

The full-data versus 500/class baseline comparison is an observational dataset-size
comparison: architecture matches, but training duration, seeds and exact membership
are not controlled. The 500/class baseline versus 500/class LOA comparison holds
nominal training size and evaluation images fixed, but changes architecture,
hyperparameters and checkpoint update count. It is not a controlled causal estimate
of LOA improvement. Controlled experiments need matched manifests, budgets and
repeated seeds. These results are not a reproduction of the paper's GAN accuracy.

## Reproducibility and timing

subset_manifest.csv records relative paths, labels, order and SHA256 for every
selected image. predictions.csv stores each model's score and decision per image;
metrics can be recomputed without inference. run_config.json records checkpoint
hashes/shapes, backbone tensor hash, source hashes, versions, seed and command.
Deterministic algorithms are required; exact cross-device equality is not promised.
Output directories must be empty to prevent mixing runs.

Inference timing excludes model loading, warm-up, decoding/preprocessing, plots and
metric calculation. It includes synchronized image transfer + backbone forward and
head forward. Backbone features are computed once per batch and reused identically
for all heads. Each model's inference_seconds is the shared measured backbone time
plus its measured head time; times must not be summed across models. Head order is
fixed and times are approximate throughput measures, not independent benchmarks.
Shared loop wall time (including loading and score transfer): {wall_seconds:.2f}s.
Batch size {args.batch_size} is total evaluation images, not training images/class.

Re-run from workspace root using the isolated environment and the same arguments,
with a fresh --output directory. Defaults evaluate these three candidates on valid
with 2000/class, seed42, batch16 and automatic CUDA→MPS→CPU selection. --checkpoint
NAME=PATH can override candidates. --split test requires explicit --final-test after
the final protocol is fixed; selection is disabled on train/test. This run does not
fix or execute the independent final-test protocol.
'''
    (args.output/'summary.md').write_text(summary)
    print(table,flush=True)
    print(f'Selected: {provenance["selected_model"]}; output: {args.output}',flush=True)


if __name__ == '__main__':
    main()
