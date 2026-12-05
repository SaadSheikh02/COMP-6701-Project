"""Verify completed Task 2 runs and produce measured-only tables, figures and analysis."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
import torch

from common import Discriminator, PROJECT, load_discriminator, seed_everything, sha256
from evaluate_checkpoints import calculate_metrics
from extract_features import state_hash
from task2_support import atomic_json


def read_json(path):
    return json.loads(path.read_text())


def verify_runs(root,cache_root):
    experiment = read_json(root/'experiment.json')
    config = experiment['config']
    directory = cache_root/config['mode']/experiment['cache_key']
    metadata = read_json(directory/'metadata.json')
    assert metadata['complete'] and sha256(directory/'features.npy')==metadata['features_sha256']
    assert read_json(directory/'verification.json')['passed']
    manifest = metadata['manifest']
    features = np.load(directory/'features.npy',mmap_mode='r')
    assert features.dtype==np.float32 and features.shape==(len(manifest),2048)
    assert np.isfinite(features).all()
    labels = np.array([row['label'] for row in manifest])
    for row in manifest:
        assert row['split'] in ('train','valid')
        assert row['path'].split('/')[0]==row['split']
        assert row['label']==int(row['path'].split('/')[1]=='real')
    train = [row for row in manifest if row['split']=='train']
    valid = [row for row in manifest if row['split']=='valid']
    path_overlap = {r['path'] for r in train}&{r['path'] for r in valid}
    byte_overlap = {r['image_sha256'] for r in train}&{r['image_sha256'] for r in valid}
    assert not path_overlap and not byte_overlap,'Exact train/validation leakage found'
    expected_model = dict(hidden_widths=[128],learning_rate=6.558e-5,batch_size_per_class=32,betas=[.5,.999],weight_decay=1e-5)
    assert config['model']==expected_model
    source = PROJECT/'supervised_search_train_500_and_valid_50/experiment_resullts.txt'
    # Bundle reports can run without the original log; constants and optimizer state still checked.
    log_available = source.exists()
    if log_available:
        assert 'Best flags: --lr 6.558e-05 --batch_size 32 --disc_layers 1 --disc_widths 128 --weight_decay 1e-05' in source.read_text()
    for seed in {run['seed'] for run in experiment['runs']}:
        previous = set()
        for run in sorted((r for r in experiment['runs'] if r['seed']==seed),key=lambda r:r['size_per_class']):
            rows = run['train_rows']
            assert len(rows)==2*run['size_per_class'] and len(set(rows))==len(rows)
            assert np.bincount(labels[rows]).tolist()==[run['size_per_class']]*2
            assert all(manifest[i]['split']=='train' for i in rows)
            assert previous.issubset(rows)
            previous=set(rows)
    paths = sorted(root.glob('size_*/seed_*/result.json'))
    assert paths,'No completed results'
    for path in paths:
        result = read_json(path)
        run_dir=path.parent
        contract=read_json(run_dir/'contract.json')
        checkpoint=torch.load(run_dir/'latest.pt',map_location='cpu',weights_only=True)
        assert checkpoint['completed_updates']==result['optimizer_updates']
        assert contract['model']==expected_model
        for group in checkpoint['optimizer_state']['param_groups']:
            assert group['lr']==6.558e-5 and group['weight_decay']==1e-5 and tuple(group['betas'])==(.5,.999)
        seed_everything(result['seed'])
        assert state_hash(Discriminator([128]))==result['initial_state_sha256']
        head,architecture=load_discriminator(run_dir/'best_head.pt',torch.device('cpu'))
        assert architecture['hidden_widths']==[128] and architecture['sha256']==result['best_head_sha256']
        history=checkpoint['history']
        chosen=min(history,key=lambda r:(r['bce'],r['optimizer_updates']))
        assert chosen['optimizer_updates']==result['selected_update']
        selected_run=next(r for r in experiment['runs'] if r['seed']==result['seed'] and r['size_per_class']==result['size_per_class'])
        for split,rows in [('training',selected_run['train_rows']),('validation',experiment['valid_rows'])]:
            predictions=pd.read_csv(run_dir/f'{split}_predictions.csv')
            assert predictions.path.tolist()==[manifest[i]['path'] for i in rows]
            assert predictions.label.tolist()==labels[rows].tolist()
            recomputed=calculate_metrics(predictions.label.to_numpy(),predictions.p_real.to_numpy())
            assert np.isclose(recomputed['bce'],result[f'{split}_loss'],rtol=1e-10)
            assert np.isclose(recomputed['accuracy'],result[f'{split}_accuracy'])
            if split=='validation':
                for name,value in recomputed.items():
                    assert np.isclose(value,result[name],rtol=1e-10,atol=1e-12),name
            # Independent CPU replay of selected cached head; compare with accelerator predictions.
            replay=[]
            with torch.inference_mode():
                for offset in range(0,len(rows),512):
                    replay.extend(head(torch.from_numpy(np.array(features[rows[offset:offset+512]],copy=True))).flatten().tolist())
            np.testing.assert_allclose(replay,predictions.p_real,rtol=1e-4,atol=2e-6)
    report=dict(cache_key=experiment['cache_key'],cache_checksum_valid=True,cache_rows=len(manifest),
        class_mapping={'fake':0,'real':1},balanced_nested_subsets=True,train_valid_path_overlap=0,
        train_valid_byte_hash_overlap=0,identity_or_perceptual_overlap='Not assessed',
        fresh_seeded_initialization_verified=True,LOA_configuration_and_Adam_state_verified=True,
        original_LOA_log_available=log_available,selected_checkpoint_criterion_verified=True,
        saved_metrics_recomputed=True,strict_head_load_and_CPU_prediction_replay=True,
        completed_runs_verified=len(paths),test_access=False)
    atomic_json(root/'verification.json',report)
    return directory,metadata


def publish(root,cache_root):
    cache,metadata=verify_runs(root,cache_root)
    runs=[]
    for path in sorted(root.glob('size_*/seed_*/result.json')):
        row=read_json(path)
        row['generalization_gap']=row['training_accuracy']-row['validation_accuracy']
        runs.append(row)
    df=pd.DataFrame(runs).sort_values(['size_per_class','seed'])
    df.to_csv(root/'completed_runs.csv',index=False)
    atomic_json(root/'completed_runs.json',runs)
    measures=['training_loss','training_accuracy','validation_loss','validation_accuracy','f1','roc_auc',
              'generalization_gap','training_seconds','elapsed_seconds','epochs','optimizer_steps']
    records=[]
    for size,group in df.groupby('size_per_class'):
        record=dict(size_per_class=int(size),total_training_images=int(2*size),seeds_completed=len(group),
                    seeds=','.join(map(str,group.seed)))
        for metric in measures:
            record[metric+'_mean']=float(group[metric].mean())
            record[metric+'_std']=float(group[metric].std(ddof=1)) if len(group)>1 else None
        records.append(record)
    aggregate=pd.DataFrame(records)
    aggregate.to_csv(root/'aggregated_results.csv',index=False)
    atomic_json(root/'aggregated_results.json',records)
    marginal=[]
    sizes=sorted(df.size_per_class.unique())
    for smaller,larger in zip(sizes,sizes[1:]):
        left=df[df.size_per_class==smaller].set_index('seed')
        right=df[df.size_per_class==larger].set_index('seed')
        common=left.index.intersection(right.index)
        for seed in common:
            delta=float(right.loc[seed,'validation_accuracy']-left.loc[seed,'validation_accuracy'])*100
            marginal.append(dict(from_size=int(smaller),to_size=int(larger),seed=int(seed),
                accuracy_change_percentage_points=delta,
                change_per_1000_additional_images_per_class=delta*1000/(larger-smaller)))
    pd.DataFrame(marginal).to_csv(root/'marginal_improvements.csv',index=False)
    atomic_json(root/'marginal_improvements.json',marginal)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
    figures=root/'figures'; figures.mkdir(exist_ok=True)
    one_seed=bool((aggregate.seeds_completed==1).all())
    def axes(title,ylabel):
        fig,ax=plt.subplots(figsize=(6.6,4.5))
        ax.set(xscale='log',xlabel='Training images per class (log scale)',ylabel=ylabel,title=title)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xticks(aggregate.size_per_class.to_list())
        ax.grid(alpha=.25)
        return fig,ax
    def curve(ax,metric,label,scale=1):
        mean=aggregate[metric+'_mean'].to_numpy()*scale
        sd=aggregate[metric+'_std'].to_numpy(dtype=float)*scale
        ax.plot(aggregate.size_per_class,mean,'o-',label=label)
        mask=np.isfinite(sd)
        if mask.any():
            ax.errorbar(aggregate.size_per_class[mask],mean[mask],yerr=sd[mask],fmt='none',capsize=4)
    def save(fig,name):
        fig.text(.5,-.025,'Error bars: sample SD across seeds (ddof=1).' if not one_seed else 'One completed seed; across-seed SD unavailable (no error bars).',ha='center',fontsize=8)
        fig.tight_layout()
        fig.savefig(figures/f'{name}.png',dpi=300)
        fig.savefig(figures/f'{name}.pdf')
        plt.close(fig)
    for name,metric,title,ylabel,scale in [
        ('01_validation_accuracy','validation_accuracy','Validation accuracy','Accuracy (%)',100),
        ('02_roc_auc','roc_auc','Validation ROC-AUC','ROC-AUC (real positive)',1),
        ('03_f1','f1','Validation F1-score','F1 (real positive)',1),
        ('05_generalization_gap','generalization_gap','Generalization gap','Training − validation accuracy (percentage points)',100),
        ('06_training_time','training_seconds','Discriminator training time','Synchronized optimizer time (seconds)',1)]:
        fig,ax=axes(title,ylabel); curve(ax,metric,metric,scale); save(fig,name)
    fig,ax=axes('Loss at the validation-selected checkpoint','Binary cross-entropy (mean/image)')
    curve(ax,'training_loss','Training'); curve(ax,'validation_loss','Validation'); ax.legend(); save(fig,'04_training_validation_loss')
    fig,ax=axes('Marginal validation-accuracy change','Change (percentage points / 1,000 additional images per class)')
    if marginal:
        groups=pd.DataFrame(marginal).groupby('to_size').change_per_1000_additional_images_per_class
        means=groups.mean(); std=groups.std(ddof=1)
        ax.plot(means.index,means,'o-')
        mask=std.notna()
        if mask.any(): ax.errorbar(means.index[mask],means[mask],yerr=std[mask],fmt='none',capsize=4)
    ax.axhline(0,color='black',lw=.8,ls='--'); save(fig,'07_marginal_improvement')
    # Replace the trainer's quick preview with publication-resolution overview outputs.
    overview,overview_axes=plt.subplots(2,3,figsize=(12,7))
    for ax,metric,title,scale in zip(overview_axes.flat,
        ['validation_accuracy','roc_auc','f1','training_loss','validation_loss','generalization_gap'],
        ['Validation accuracy (%)','ROC-AUC','F1','Training BCE','Validation BCE','Accuracy gap (percentage points)'],
        [100,1,1,1,1,100]):
        curve(ax,metric,title,scale)
        ax.set(xscale='log',xlabel='Training images per class',ylabel=title)
        ax.grid(alpha=.25)
    overview.suptitle('Validation-selected learning curve; one seed: SD unavailable' if one_seed else 'Validation-selected learning curve; error bars: sample SD')
    overview.tight_layout()
    overview.savefig(root/'learning_curve.png',dpi=300)
    overview.savefig(root/'learning_curve.pdf')
    plt.close(overview)
    benchmark=read_json(cache/'benchmark.json')
    seconds_per_step=float(df.training_seconds.sum()/df.optimizer_steps.sum())
    # Observed run wall-time includes validation/checkpoint I/O, bounded projection separately below.
    full_steps=9*3*10000
    predicted_extraction=120000/benchmark['images_per_second']
    predicted_optimizer=full_steps*seconds_per_step
    projection=dict(measured_extraction=benchmark,measured_optimizer_seconds_per_step=seconds_per_step,
        measured_run_wall_seconds=float(df.elapsed_seconds.sum()),
        full_image_count=120000,full_optimizer_updates=full_steps,
        projected_extraction_seconds=predicted_extraction,projected_optimizer_seconds=predicted_optimizer,
        projected_partial_work_hours=(predicted_extraction+predicted_optimizer)/3600,
        caveat='Linear projections, not measured full/A100 times; omit full validation, checkpoint I/O, hashing, thermal throttling and final training-set scoring.',
        execution_decision='Do not start full locally: no numeric long-run execution budget was supplied; recommend Colab GPU for the 27-run study.')
    atomic_json(root/'benchmark.json',projection)
    pd.DataFrame([dict(stage='feature_extraction',measured_seconds=benchmark['seconds'],count=benchmark['images'],unit='images',rate_per_second=benchmark['images_per_second']),
                  dict(stage='optimizer_training',measured_seconds=float(df.training_seconds.sum()),count=int(df.optimizer_steps.sum()),unit='updates',rate_per_second=1/seconds_per_step)]).to_csv(root/'benchmark.csv',index=False)
    table='\n'.join(f'| {int(r.size_per_class)} | {r.validation_accuracy_mean*100:.2f}% | {r.roc_auc_mean:.4f} | {r.f1_mean:.4f} | {r.training_accuracy_mean*100:.2f}% | {r.validation_loss_mean:.4f} |' for r in aggregate.itertuples())
    gap_details='; '.join(f"{int(r.size_per_class)} images/class: {r.generalization_gap_mean*100:.2f} percentage points" for r in aggregate.itertuples())
    marginal_details='; '.join(f"{r['from_size']}→{r['to_size']}: {r['change_per_1000_additional_images_per_class']:+.2f} points per1,000 additional images/class" for r in marginal)
    deltas='; '.join(f"{r['from_size']}→{r['to_size']}: {r['accuracy_change_percentage_points']:+.2f} percentage points" for r in marginal)
    losses=aggregate.validation_loss_mean.to_numpy()
    loss_trend='non-monotonic' if len(losses)>2 and not ((np.diff(losses)>=0).all() or (np.diff(losses)<=0).all()) else 'monotonic over the completed sizes'
    pass_details='; '.join(f"{int(r.size_per_class)} images/class: {r.epochs_mean:.3f} passes" for r in aggregate.itertuples())
    trend='increased monotonically across these measured sizes' if (np.diff(aggregate.validation_accuracy_mean)>=0).all() else 'was non-monotonic across these measured sizes'
    analysis=f'''# Task 2 measured learning-curve analysis

Mode: {df.iloc[0]['mode']}; protocol: {df.iloc[0]['protocol']}. Completed runs: {len(df)}.
These are new measurements, distinct from the paper and historical team checkpoints.
All runs use a fresh frozen-feature LOA-configured [128] head; training membership is
nested by seed; validation membership is fixed. Test data was not accessed.

| Images/class | Validation accuracy | ROC-AUC | F1 | Training accuracy | Validation BCE |
|---:|---:|---:|---:|---:|---:|
{table}

The observed validation accuracy {trend}. Adjacent measured changes: {deltas}.
This describes these runs only; increasing training size is not guaranteed to improve
accuracy. Validation BCE is {loss_trend}; accuracy and probabilistic loss do not
have to improve together. Completed training exposure was {pass_details}. The
short matched-update quick budget is not a convergence study. Marginal changes are paired by seed and normalized per1,000 additional
images/class in figure7; negative changes are retained. Three short-budget points
cannot establish an asymptote or a reliable law of diminishing returns. A short fixed
update budget also changes the number of passes over each subset.

Training/validation BCE and accuracy gaps are measured on the *same validation-selected
checkpoint*, not from the last training mini-batch. Measured gaps: {gap_details}. Measured normalized marginal changes: {marginal_details}.
Positive accuracy gaps are consistent
with overfitting but cannot alone diagnose its cause; loss differences also reflect
confidence/calibration. Consult the saved loss/gap tables and figures rather than
assuming a larger dataset removes overfitting.

{'Only seed42 completed. Mean equals that one observation, sample SD is undefined and is saved as null/blank; error bars are omitted rather than fabricated as zero. Across-seed variance and statistical significance cannot be inferred.' if one_seed else 'Means and sample SD are over completed seeds, not confidence intervals. See seeds_completed; incomplete runs are excluded.'}
Validation is small in quick mode (100/class); changes can reflect sampling variability.
The same validation split was used historically for LOA and now for checkpoint selection;
these are not independent test/generalization estimates. Hyperparameters are fixed here,
not reoptimized per size. Byte-identical selected train/valid samples were checked and
none overlap, but shared identities/perceptual duplicates remain unassessed.

## Compute benchmark and execution decision

Measured extraction: {benchmark['images']} images in {benchmark['seconds']:.2f}s
({benchmark['images_per_second']:.2f} images/s), including decode/preprocess/cache writes.
Measured synchronized optimizer work: {df.training_seconds.sum():.2f}s for
{int(df.optimizer_steps.sum())} updates ({1/seconds_per_step:.2f} updates/s).
Total measured run wall time: {df.elapsed_seconds.sum():.2f}s, including validation and
checkpoint overhead (feature extraction is separate). Timing is hardware-specific.

Linear projection for120,000 full-cache images: {predicted_extraction/60:.1f} minutes;
270,000 optimizer updates: {predicted_optimizer/60:.1f} minutes. Combined **partial-work estimate** (not a runtime bound):
{(predicted_extraction+predicted_optimizer)/3600:.2f} hours, before full-validation scoring,
checkpoint I/O, hashing and possible sustained thermal slowdown. These are estimates,
not measured full-experiment times. Short runs include cold-start and resume/kernel
setup overhead, especially the first size; extrapolating that overhead per update can
overestimate sustained optimizer cost. Conversely omitted validation/I/O/thermal
costs can increase total time. The training-time curve is not a clean size-scaling benchmark. No A100 speedup is claimed without measurement.
The cache is about937.5 MiB; bounded batches make it memory-feasible locally, but the
27-run full study is a sustained workload. No numeric long-run budget was supplied;
full mode was not launched. Use the tested self-contained Colab notebook and explicit
full-mode gate for that study, preferably with a GPU. Quick results are not substitutes
for full-size/three-seed measurements.

## Reproducibility

verification.json checks array checksum/shape, class mapping, balance/nesting,
train/valid path and byte-hash separation, seeded initialization, actual Adam settings,
strict head compatibility, checkpoint selection, saved metric recomputation and CPU
score replay. Resume is tested by deliberately pausing quick extraction/training,
and by exact CPU unit tests. Checkpoints and predictions are retained per run.
Figures are PNG300 DPI plus vector PDF. All tables are CSV and JSON.
'''
    (root/'task2_analysis.md').write_text(analysis)
    # Stable top-level entry points; separate modes/protocols remain in their own directories.
    base=root.parents[1]
    (base/'task2_analysis.md').write_text(analysis+f'\nSource artifacts: {root.relative_to(base)}.\n')
    atomic_json(base/'latest_report.json',dict(mode=df.iloc[0]['mode'],protocol=df.iloc[0]['protocol'],results=str(root)))
    print(df[['size_per_class','seed','training_accuracy','validation_accuracy','f1','roc_auc','training_seconds']].to_string(index=False))
    print(json.dumps(projection,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=PROJECT/'experiments/results/task2')
    parser.add_argument('--cache-root',type=Path,default=PROJECT/'experiments/cache/task2')
    parser.add_argument('--mode',choices=['quick','full'],default='quick')
    parser.add_argument('--protocol',choices=['steps','epochs'],default='steps')
    args=parser.parse_args()
    publish(args.output_root/args.mode/args.protocol,args.cache_root)


if __name__=='__main__': main()
