"""Freeze a validation-only historical A/B/C protocol BEFORE independent test inference."""
import argparse
from datetime import datetime,timezone
import itertools
import json
import logging
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve
import torch
from torch.utils.data import DataLoader,Subset
from torchvision.datasets import ImageFolder
import torchvision
from tqdm import tqdm
from common import (PROJECT,WORKSPACE,WEIGHTS,CANDIDATES,load_discriminator,load_backbone,
                    seed_everything,select_device,synchronize,sha256)
from extract_features import state_hash,exclusive_lock
from evaluate_checkpoints import calculate_metrics
from final_statistics import METRICS,paired_bootstrap,mcnemar,holm
from task2_support import atomic_json,digest
from task4_ablation import scientific_plan

OUTPUT=PROJECT/'experiments/results/final_evaluation'
MODEL_KEYS={'A':'train_500','B':'train_500_loa','C':'default'}


def sources():
    return {p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name('final_statistics.py'),
        Path(__file__).with_name('common.py'),Path(__file__).with_name('task4_ablation.py'),
        Path(__file__).with_name('evaluate_checkpoints.py')]}


def freeze(args):
    """This function never enumerates, reads or scores the test split."""
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    path=out/'frozen_protocol.json'
    if path.exists():raise FileExistsError('Protocol already frozen; it will not be overwritten')
    validation_root=PROJECT/'experiments/results/checkpoint_evaluation'
    validation=pd.read_csv(validation_root/'metrics.csv').set_index('model')
    validation_config=json.loads((validation_root/'run_config.json').read_text())
    ablation=scientific_plan(PROJECT/'experiments/results/ablation')
    models={}
    for letter,key in MODEL_KEYS.items():
        checkpoint=CANDIDATES[key];head,architecture=load_discriminator(checkpoint,torch.device('cpu'))
        if architecture['sha256']!=validation_config['architectures'][key]['sha256']:raise ValueError('Changed candidate since validation')
        row=validation.loc[key]
        models[letter]=dict(checkpoint=str(checkpoint.relative_to(WORKSPACE)),sha256=architecture['sha256'],
            hidden_widths=architecture['hidden_widths'],head_parameters=sum(p.numel() for p in head.parameters()),
            nominal_train_per_class=500 if letter in ('A','B') else 50000,
            training_membership_verified=False,training_seed_verified=False,optimizer_settings_verified_for_this_historical_run=False,
            historical_updates_from_filename={'A':1401,'B':3001,'C':6001}[letter],
            validation_accuracy=float(row.accuracy),validation_bce=float(row.bce),validation_roc_auc=float(row.roc_auc),
            scope='historical; training-size labels inferred from group provenance, not encoded in head')
    # Search named code/resources and completed run metadata, never test images.
    resources=[]
    for root in (PROJECT,):
        for p in root.rglob('*'):
            if not p.is_file() or 'notebook_runtime' in p.parts or 'cache' in p.parts:continue
            if 'gradcam' in p.name.lower() or 'grad_cam' in p.name.lower() or 'kepeng' in p.name.lower():resources.append(str(p.relative_to(WORKSPACE)))
    verified_D=[]
    for p in (PROJECT/'experiments/results/task2').glob('full/**/result.json'):
        result=json.loads(p.read_text())
        if result.get('size_per_class')==50000 and '128' in str(result.get('model_configuration','')):verified_D.append(str(p))
    if verified_D:raise ValueError('New possible Model D exists; validate provenance on training/validation BEFORE freezing inclusion')
    backbone_meta=json.loads((PROJECT/'experiments/results/task3/pca/features/backbone_metadata.json').read_text())
    protocol=dict(schema_version=1,frozen_utc=datetime.now(timezone.utc).isoformat(),
        basis='Existing training code/logs and fixed 4000-image validation results only; no current test scores accessed',
        threshold=.5,positive_class='real',class_to_idx={'fake':0,'real':1},models=models,
        model_D=dict(status='not_trained_or_no_verified_checkpoint',results=None),
        selected_primary_model='C',primary_selection_criterion='Minimum validation BCE among the three already reviewed candidate checkpoints; no unreviewed epoch search',
        cohort_selection='User-specified fixed A/B/C group candidates all reported; not selected/reranked by test',
        test_protocol=dict(split='test',sample_count='all',expected_per_class=10000,ordering='ImageFolder sorted paths, fake then real',
            primary='All 20000 official test images',strict_unseen_sensitivity='Also exclude lexically first image/class used in initial audit smoke; no retuning',
            prior_exposure='Initial audit inspected two test images for pipeline sanity (smoke_results.json); no aggregate test metric or checkpoint/hyperparameter selection used them.'),
        data_root=str(args.data_root.resolve()),batch_size=args.batch_size,device=str(select_device(args.device)),
        weights=str(WEIGHTS),transform=str(WEIGHTS.transforms()),backbone_state_sha256=backbone_meta['recipe']['backbone_state_sha256'],
        bootstrap=dict(replicates=args.bootstrap_replicates,seed=2026,confidence=.95,
            method='Paired image bootstrap, stratified within true class at fixed balanced prevalence; same weights across models; percentile intervals'),
        leakage_audit='Post-freeze exact-byte SHA256 comparison of all test files against all train/valid files; diagnostic only, no post-hoc cohort filtering or tuning',
        metrics=METRICS,PR_AUC_definition='Trapezoidal precision-recall area; average precision also reported separately',
        inference_time='Synchronized input transfer + backbone forward plus individual head forward; shared backbone counted once per standalone estimate; excludes decode/warmup/metrics',
        parameter_count='Head parameters trainable during training; evaluation gradients are disabled. Frozen backbone reported separately.',
        comparisons=[dict(reference='A',new='B',scope='primary historical LOA vs default at nominal500/class'),
                     dict(reference='A',new='C',scope='historical nominal size comparison; unmatched budgets/seeds'),
                     dict(reference='B',new='C',scope='exploratory historical comparison; size/architecture/budget confounded')],
        inference='McNemar exact two-sided; Holm correction over three planned accuracy contrasts; bootstrap intervals are pointwise, not multiplicity-adjusted',
        limitations='Image-level CIs condition on fixed fitted models and class prevalence; exclude training-seed variance and may be optimistic for correlated identities/duplicates',
        controlled_ablation_plan_sha256=sha256(PROJECT/'experiments/results/ablation/ablation_plan.json'),
        controlled_ablation_status='Pre-registered only; expensive reruns not authorized by a numeric execution budget; no new models in this final test cohort',
        missing_interpretability_resources=resources,
        GradCAM_Kepeng_status='Unavailable locally; do not recreate or infer spatial findings' if not resources else 'Named resources found; review contents before integration',
        validation_provenance_sha256=sha256(validation_root/'run_config.json'),source_hashes=sources())
    atomic_json(path,protocol)
    (out/'frozen_protocol.sha256').write_text(sha256(path)+'\n')
    (out/'frozen_protocol.md').write_text(f'''# Frozen final evaluation protocol

Frozen UTC:{protocol['frozen_utc']}. Protocol SHA256:{sha256(path)}.
This document and frozen_protocol.json were written BEFORE current test inference.

A=default500/class discriminator_1400.pt; B=LOA500/class discriminator_3000.pt;
C=default nominal full split discriminator_6000.pt. D has no verified full-LOA run.
All three candidates were evaluated on the same4000 validation images. C is the
predeclared primary model by minimum validation BCE; all A/B/C are compared without
new epoch search. Checkpoint identities/hashes/architectures and validation results
are fixed in JSON. Threshold0.5, real positive. No threshold/model changes after test.

Primary test cohort:all10000 real+10000 fake images, sorted ImageFolder order. Two
samples were inspected in the initial audit for pipeline checks; disclose that prior
exposure and also report a prospectively fixed sensitivity excluding the first image
in each class. Those checks did not select models/hyperparameters. Paired class-
stratified bootstrap:{args.bootstrap_replicates} replicates,seed2026,percentile95% CIs.
Exact two-sided McNemar, Holm over the three predeclared accuracy contrasts. Image-
level uncertainty does not include training-seed variability or identity clustering.

Historical training IDs/seeds and optimizer arguments cannot be verified. Filename
update counts1401/3001/6001 differ. These are HISTORICAL, not controlled causal LOA
or dataset-size effects. The separate six-configuration, three-seed controlled
ablation plan is registered before test but not scientifically trained without an
approved budget. All future new-model configuration/checkpoint comparisons must use
validation before a separately frozen, non-adaptive test plan. No test feedback may
alter the registered ablations. Grad-CAM/Kepeng files are absent; no assumptions are
substituted. See the JSON for all definitions, hashes and exclusions.
''')
    print('Protocol frozen:',path,sha256(path))


def verify_protocol(args):
    path=args.output/'frozen_protocol.json'
    if not path.exists():raise FileNotFoundError('Run --freeze on training/validation evidence first')
    if sha256(path)!=(args.output/'frozen_protocol.sha256').read_text().strip():raise ValueError('Frozen protocol changed')
    protocol=json.loads(path.read_text())
    if protocol['source_hashes']!=sources():raise ValueError('Evaluation source changed after freezing')
    if protocol['data_root']!=str(args.data_root.resolve()) or protocol['device']!=str(select_device(args.device)):raise ValueError('Frozen data path/device mismatch')
    return protocol


def infer_test(args,protocol):
    out=args.output;device=select_device(args.device);seed_everything(2026);torch.set_num_threads(2)
    models={};names=list(protocol['models'])
    for name,record in protocol['models'].items():
        path=WORKSPACE/record['checkpoint'];head,architecture=load_discriminator(path,device)
        if architecture['sha256']!=record['sha256']:raise ValueError('Frozen checkpoint changed')
        models[name]=head
    backbone=load_backbone(device)
    if state_hash(backbone)!=protocol['backbone_state_sha256']:raise ValueError('Changed frozen backbone weights')
    if any(p.requires_grad for p in backbone.parameters()) or any(m.training for m in backbone.modules()):raise ValueError('Backbone not frozen/eval')
    # FIRST test enumeration/content access occurs only after all frozen checks above.
    folder=ImageFolder(args.data_root/'test',transform=WEIGHTS.transforms())
    if folder.class_to_idx!={'fake':0,'real':1}:raise ValueError('Test class mapping changed')
    if [folder.targets.count(c) for c in (0,1)]!=[10000,10000]:raise ValueError('Frozen expected balanced test size changed')
    manifest=[dict(row=i,path=Path(path).relative_to(args.data_root).as_posix(),label=label,image_sha256=sha256(path))
              for i,(path,label) in enumerate(tqdm(folder.samples,desc='Hash frozen test manifest'))]
    signature=digest(dict(protocol_sha256=sha256(out/'frozen_protocol.json'),manifest=manifest))
    manifest_path=out/'test_manifest.csv'
    if manifest_path.exists():
        if pd.read_csv(manifest_path).path.tolist()!=[r['path'] for r in manifest]:raise ValueError('Test order changed')
    pd.DataFrame(manifest).to_csv(manifest_path,index=False)
    state_path=out/'inference_progress.json'
    directory=out/'features';directory.mkdir(exist_ok=True)
    if state_path.exists():
        if not args.resume:raise FileExistsError('Test inference exists; use --resume, never overwrite silently')
        state=json.loads(state_path.read_text())
        if state['signature']!=signature:raise ValueError('Test manifest/protocol changed')
        features=np.load(directory/'test_features.npy',mmap_mode='r+')
        scores=np.load(directory/'test_probabilities.npy',mmap_mode='r+')
        if state.get('complete') and (sha256(directory/'test_features.npy')!=state['features_sha256'] or sha256(directory/'test_probabilities.npy')!=state['scores_sha256']):raise ValueError('Completed inference cache corrupted')
    else:
        features=np.lib.format.open_memmap(directory/'test_features.npy',mode='w+',dtype=np.float32,shape=(len(folder),2048))
        scores=np.lib.format.open_memmap(directory/'test_probabilities.npy',mode='w+',dtype=np.float32,shape=(len(folder),len(names)))
        state=dict(signature=signature,completed_rows=0,backbone_seconds=0.,head_seconds={name:0. for name in names},wall_seconds=0.,complete=False)
    warm=torch.zeros(protocol['batch_size'],3,224,224,device=device)
    with torch.inference_mode():
        warm_features=backbone(warm)
        for head in models.values():head(warm_features)
    synchronize(device);del warm,warm_features
    start=state['completed_rows'];loader=DataLoader(Subset(folder,list(range(start,len(folder)))),batch_size=protocol['batch_size'],shuffle=False,num_workers=0)
    run_started=time.perf_counter()
    with torch.inference_mode():
        for batch,(images,_) in enumerate(tqdm(loader,desc='Final shared-backbone test inference')):
            first=start+batch*protocol['batch_size'];last=first+len(images)
            synchronize(device);tick=time.perf_counter();values=backbone(images.to(device));synchronize(device)
            state['backbone_seconds']+=time.perf_counter()-tick
            features[first:last]=values.cpu().numpy()
            for index,(name,head) in enumerate(models.items()):
                tick=time.perf_counter();probabilities=head(values).flatten();synchronize(device)
                state['head_seconds'][name]+=time.perf_counter()-tick
                values_cpu=probabilities.cpu().numpy()
                if not np.isfinite(values_cpu).all() or not ((values_cpu>=0)&(values_cpu<=1)).all():raise ValueError('Invalid final probabilities')
                scores[first:last,index]=values_cpu
            features.flush();scores.flush();state['completed_rows']=last
            committed=dict(state);committed['wall_seconds']=state['wall_seconds']+time.perf_counter()-run_started
            atomic_json(state_path,committed)
    state['wall_seconds']+=time.perf_counter()-run_started
    state.update(complete=True,features_sha256=sha256(directory/'test_features.npy'),scores_sha256=sha256(directory/'test_probabilities.npy'))
    atomic_json(state_path,state)
    labels=np.array(folder.targets);predictions=[]
    for index,name in enumerate(names):
        for row,p in zip(manifest,scores[:,index]):predictions.append(dict(model=name,**row,p_real=float(p),predicted_label=int(p>=.5)))
    pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
    return names,labels,{name:np.array(scores[:,index],dtype=float) for index,name in enumerate(names)},state,sum(p.numel() for p in backbone.parameters())


def leakage_audit(args):
    """Predeclared post-freeze diagnostic. Never filters primary test results."""
    out=args.output
    test=pd.read_csv(out/'test_manifest.csv')
    test_hashes={row.image_sha256:row.path for row in test.itertuples()}
    rows=[];overlaps=[]
    for split in ('train','valid'):
        folder=ImageFolder(args.data_root/split)
        for path,label in tqdm(folder.samples,desc=f'Leakage hash audit {split}'):
            checksum=sha256(path);relative=Path(path).relative_to(args.data_root).as_posix()
            rows.append(dict(path=relative,label=label,image_sha256=checksum))
            if checksum in test_hashes:overlaps.append(dict(source_path=relative,test_path=test_hashes[checksum],image_sha256=checksum))
    pd.DataFrame(rows).to_csv(out/'train_validation_hash_manifest.csv',index=False)
    pd.DataFrame(overlaps,columns=['source_path','test_path','image_sha256']).to_csv(out/'exact_byte_overlaps.csv',index=False)
    result=dict(train_valid_images_hashed=len(rows),test_images_hashed=len(test),exact_byte_overlap_pairs=len(overlaps),
                handling='Diagnostic only; frozen primary cohort unchanged',identity_perceptual_overlap='Not assessed')
    atomic_json(out/'leakage_audit.json',result)
    return result


def report(args,protocol,names,labels,scores,state,frozen_parameters):
    out=args.output
    leakage=leakage_audit(args)
    bootstrap=protocol['bootstrap'];model_names,observed,distribution=paired_bootstrap(labels,scores,bootstrap['replicates'],bootstrap['seed'])
    np.savez_compressed(out/'bootstrap_replicates.npz',values=distribution,models=np.array(names),metrics=np.array(METRICS),seed=bootstrap['seed'])
    rows=[]
    for index,name in enumerate(names):
        metrics=calculate_metrics(labels,scores[name]);record=protocol['models'][name]
        for metric,value in zip(METRICS,observed[index]):
            if not np.isclose(value,metrics[metric],rtol=1e-10,atol=1e-12):raise ValueError(f'Bootstrap metric implementation mismatch: {metric}')
        row=dict(model=name,comparison_type='historical_uncontrolled',test_images=len(labels),nominal_training_images_per_class=record['nominal_train_per_class'],
            threshold=.5,checkpoint=record['checkpoint'],checkpoint_sha256=record['sha256'],hidden_widths=json.dumps(record['hidden_widths']),
            trainable_parameter_count=record['head_parameters'],inference_grad_enabled_parameters=0,frozen_backbone_parameters=frozen_parameters,
            inference_seconds=state['backbone_seconds']+state['head_seconds'][name],head_only_seconds=state['head_seconds'][name],shared_backbone_seconds=state['backbone_seconds'],
            milliseconds_per_image=(state['backbone_seconds']+state['head_seconds'][name])*1000/len(labels),**metrics)
        for k,metric in enumerate(METRICS):row[metric+'_ci95_low'],row[metric+'_ci95_high']=np.quantile(distribution[:,index,k],[.025,.975])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'model_comparison.csv',index=False)
    tests=[mcnemar(labels,scores[c['reference']],scores[c['new']]) for c in protocol['comparisons']]
    adjusted=holm([t['mcnemar_exact_two_sided_p'] for t in tests]);comparisons=[]
    for contrast,test,holm_p in zip(protocol['comparisons'],tests,adjusted):
        reference=names.index(contrast['reference']);new=names.index(contrast['new'])
        for k,metric in enumerate(METRICS):
            delta=distribution[:,new,k]-distribution[:,reference,k];low,high=np.quantile(delta,[.025,.975])
            row=dict(**contrast,metric=metric,difference_new_minus_reference=observed[new,k]-observed[reference,k],
                     paired_ci95_low=low,paired_ci95_high=high,bootstrap_replicates=bootstrap['replicates'])
            if metric=='accuracy':
                error=1-observed[reference,k];den=1-distribution[:,reference,k]
                relative=np.divide(delta,den,out=np.full_like(delta,np.nan),where=den>0)*100
                interval=np.nanquantile(relative,[.025,.975]) if np.isfinite(relative).any() else [np.nan,np.nan]
                row.update(accuracy_improvement_percentage_points=100*(observed[new,k]-observed[reference,k]),
                    accuracy_improvement_ci95_low_pp=100*low,accuracy_improvement_ci95_high_pp=100*high,
                    relative_error_reduction_percent=100*(observed[new,k]-observed[reference,k])/error if error else np.nan,
                    relative_error_reduction_ci95_low=interval[0],relative_error_reduction_ci95_high=interval[1],
                    **test,mcnemar_holm_p=float(holm_p))
            comparisons.append(row)
    pd.DataFrame(comparisons).to_csv(out/'statistical_comparison.csv',index=False)
    # Prospectively fixed sensitivity to the two images exposed in the initial pipeline audit.
    keep=np.ones(len(labels),dtype=bool)
    for label in (0,1):keep[np.flatnonzero(labels==label)[0]]=False
    pd.DataFrame([dict(model=name,n=int(keep.sum()),**calculate_metrics(labels[keep],scores[name][keep])) for name in names]).to_csv(out/'strict_unseen_sensitivity.csv',index=False)
    pd.DataFrame([dict(model='D',status='no_verified_trained_full_data_LOA_checkpoint',measured=False)]).to_csv(out/'unavailable_models.csv',index=False)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,len(names),figsize=(5*len(names),4))
    for ax,name in zip(np.atleast_1d(axes),names):
        cm=confusion_matrix(labels,scores[name]>=.5,labels=[0,1]);ax.imshow(cm,cmap='Blues')
        for (i,j),value in np.ndenumerate(cm):ax.text(j,i,str(value),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Fake','Real'],yticklabels=['Fake','Real'],xlabel='Predicted',ylabel='Actual',title=f'Model {name}')
    fig.tight_layout();fig.savefig(out/'confusion_matrices.png',dpi=300);fig.savefig(out/'confusion_matrices.pdf');plt.close(fig)
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(6,5))
        for name in names:
            if kind=='roc':x,y,_=roc_curve(labels,scores[name])
            else:y,x,_=precision_recall_curve(labels,scores[name])
            ax.plot(x,y,label=name)
        ax.set(xlabel='FPR' if kind=='roc' else 'Recall',ylabel='TPR' if kind=='roc' else 'Precision',xlim=(0,1),ylim=(0,1.02));ax.legend()
        fig.tight_layout();fig.savefig(out/f'{kind}_curves.png',dpi=300);fig.savefig(out/f'{kind}_curves.pdf');plt.close(fig)
    table='\n'.join(f"| {r['model']} | {r['accuracy']:.2%} [{r['accuracy_ci95_low']:.2%}, {r['accuracy_ci95_high']:.2%}] | {r['roc_auc']:.4f} | {r['f1']:.4f} | {r['bce']:.4f} |" for r in rows)
    primary=next(r for r in comparisons if r['reference']=='A' and r['new']=='B' and r['metric']=='accuracy')
    analysis=f'''# Final evaluation and controlled-ablation status

Protocol frozen at {protocol['frozen_utc']} before current test inference. Threshold0.5,
real=positive. A/B/C checkpoint hashes, cohort, metrics, bootstrap and contrasts were
fixed using training/validation only. C was preselected by validation BCE; no test
score changed the model/threshold/checkpoint. Primary cohort:all20000 test images.
The initial audit inspected two images only for pipeline sanity; no aggregate test
selection occurred. A separately predeclared19998-image sensitivity excludes those
first-per-class examples. See frozen_protocol.json/.md/.sha256 and test_manifest.csv.

| Model | Test accuracy, paired-bootstrap95% CI | ROC-AUC | F1 | BCE |
|---|---:|---:|---:|---:|
{table}

A=historical default nominal500/class; B=historical LOA nominal500/class;
C=historical default nominal full50000/class. D has **no verified trained checkpoint**
and no result is invented. The full available training split was balanced50000/class,
but historical head files do not prove exact membership, seeds or optimizer arguments.
Models used different inferred update counts1401/3001/6001. These are HISTORICAL
comparisons, not controlled causal effects of LOA or data size.

B−A accuracy difference: {primary['accuracy_improvement_percentage_points']:+.3f}
percentage points, paired95% CI[{primary['accuracy_improvement_ci95_low_pp']:+.3f},
{primary['accuracy_improvement_ci95_high_pp']:+.3f}]. Relative error reduction:
{primary['relative_error_reduction_percent']:+.2f}% (negative means increased error).
Exact McNemar p={primary['mcnemar_exact_two_sided_p']:.6g}; Holm-adjusted p=
{primary['mcnemar_holm_p']:.6g}. Numerical p=0, if present, denotes floating underflow,
not mathematical zero. Do not assume optimization improves test accuracy, and do not
interpret historical significance as causal attribution to a hyperparameter.

## Statistical definitions and limits

All models use IDENTICAL test rows. {bootstrap['replicates']} paired bootstrap replicates
resample images within true class (seed{bootstrap['seed']}) and share the resampling
weights across all models. Percentile95% intervals are pointwise; they condition on
fixed trained models and balanced prevalence, not training-seed variability. The predeclared exact-byte audit hashed all120000 train/validation files and all20000
test files, finding {leakage['exact_byte_overlap_pairs']} overlapping pairs; no test rows were dropped based on this
diagnostic. Shared identities/near duplicates can violate image independence; cluster IDs were unavailable.
Exact two-sided McNemar tests paired correctness discordances. Holm correction covers
the three predeclared accuracy contrasts; no McNemar p-value is claimed for AUC/BCE.
Accuracy/F1 etc use real positive; PR-AUC is trapezoidal, distinct from saved average
precision. BCE matches legacy CPU float64 Sigmoid-probability BCE with log clamp−100,
including saturated scores. Relative error reduction=(error_reference−error_new)/
error_reference; it is undefined if reference error is0. Saved paired differences
for all nine metrics retain signs and their appropriate natural units.

Inference time is synchronized transfer+backbone plus individual head forward. All
heads reused identical frozen features, so shared backbone time is included in each
standalone estimate, not summed as three independent measurements. Warmup, image
decode, hashing, disk flush, metrics/bootstrap are excluded. Head parameter counts
refer to parameters trainable DURING training; inference gradients are disabled.
Frozen backbone parameters are separately counted. This is a single local timing
measurement, not a hardware-independent latency comparison.

## Controlled OFAT ablation — registered, not scientifically executed

Six configurations are prepared: verified source baseline; learning-rate-only change;
batch-size-only change; weight-decay-only change; architecture-only change; complete
LOA. Values are exactly baseline lr2e-4,batch64,classifier[512,256],decay0 versus LOA
lr6.558e-5,batch32,classifier[128],decay1e-5, with Adam betas(.5,.999) fixed. These
are the actual search_supervised.py groups; no extra LOA mechanism is invented.

The preregistered controlled study uses500 real/fake per seed42/123/2026, identical
seeded per-class training prefixes, frozen V2 features, a fixed validation cohort,
fresh paired initialization within architecture,5000 matched optimizer updates,
validation every250, earliest minimum-validation-BCE checkpoint and threshold0.5.
Matched-epoch sensitivity is separate because batch size inherently changes exposure
under matched steps. OFAT does not identify interactions or additive causal shares.
All future models must be compared on validation before a separately frozen test
cohort; current test results cannot change this predeclared plan.

No numeric long-run retraining budget was supplied, so scientific ablation values
are **pending**, not fabricated from historical checkpoints. Tiny smoke runs only
verify configuration/sampler/resume behavior; they are not hyperparameter findings.
See ../ablation/ablation_plan.json, configurations.csv, colab_config.yaml and README.md.
The budget-gated Colab workflow is runnable. Future same-test reuse must remain
non-adaptive to these already-reported test results.

## PCA, margins and missing Grad-CAM dependency

Part A showed frozen backbone coordinates are identical across heads, while hidden
spaces and decisions differ; global hidden silhouette did not universally improve
after LOA. Part B's actual2D PCA restrictions retained21.86% training variance and
agreed with original historical decisions only49.6–53.125%. They are not the full
classifier boundary, and t-SNE has no ordinary inverse or genuine classifier boundary.
Original-logit margins/confidence describe historical validation predictions, not
an explanation of causal test improvements. Classifier decision/score differences
can coexist with similar accuracy and different overconfidence on errors.

No gradcam.py or identifiable Kepeng results were available in the workspace.
Consequently no spatial facial-region findings are inferred or recreated. Those
files/results are the missing dependency for Grad-CAM integration; PCA/margins alone
cannot identify what facial region the network attends to.

All probabilities, manifest/image hashes, bootstrap replicates, model/statistical
CSV tables, confusion matrices and sensitivity outputs are retained. No retraining,
new model selection, threshold tuning, invented D result or test-driven ablation
configuration choice occurred after the freeze.
'''
    (out/'final_analysis.md').write_text(analysis)
    atomic_json(out/'completion.json',dict(protocol_sha256=sha256(out/'frozen_protocol.json'),models=names,test_samples=len(labels),
        bootstrap_replicates=bootstrap['replicates'],new_scientific_training=False,model_D_measured=False,
        model_comparison_sha256=sha256(out/'model_comparison.csv'),statistics_sha256=sha256(out/'statistical_comparison.csv')))
    print(pd.DataFrame(rows)[['model','accuracy','f1','roc_auc','pr_auc','bce']].to_string(index=False))
    print(pd.DataFrame(comparisons).query("metric=='accuracy'")[['reference','new','accuracy_improvement_percentage_points','relative_error_reduction_percent','mcnemar_exact_two_sided_p','mcnemar_holm_p']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT);parser.add_argument('--data-root',type=Path,default=WORKSPACE/'dataset/real_vs_fake/real-vs-fake')
    parser.add_argument('--device',default='auto');parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--bootstrap-replicates',type=int,default=2000);parser.add_argument('--resume',action='store_true')
    actions=parser.add_mutually_exclusive_group(required=True);actions.add_argument('--freeze',action='store_true');actions.add_argument('--evaluate-test',action='store_true')
    args=parser.parse_args()
    if args.batch_size<1 or args.bootstrap_replicates<100:parser.error('Invalid batch/bootstrap counts')
    if args.freeze:freeze(args)
    else:
        protocol=verify_protocol(args)
        with exclusive_lock(args.output/'evaluation.lock'):
            names,labels,scores,state,parameters=infer_test(args,protocol)
            report(args,protocol,names,labels,scores,state,parameters)


if __name__=='__main__':main()
