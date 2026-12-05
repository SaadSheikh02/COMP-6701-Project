"""Pre-register one-group-at-a-time LOA ablations; budget-gated controlled reruns.

Default action writes the plan only. Scientific training requires --run and an explicit
positive --approved-budget-seconds. --smoke runs tiny cached validation-only checks.
"""
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import yaml
from common import PROJECT,seed_everything,select_device,sha256
from task2_support import DEFAULT_CONFIG,atomic_json,build_plan,validate_cache
from task2_learning_curve import train_run

ROOT=PROJECT/'experiments/results/ablation'
BASELINE=dict(hidden_widths=[512,256],learning_rate=2e-4,batch_size_per_class=64,betas=[.5,.999],weight_decay=0.)
LOA=dict(hidden_widths=[128],learning_rate=6.558e-5,batch_size_per_class=32,betas=[.5,.999],weight_decay=1e-5)


def variants():
    result={'baseline':copy.deepcopy(BASELINE)}
    for name,key in [('learning_rate_only','learning_rate'),('batch_size_only','batch_size_per_class'),
                     ('weight_decay_only','weight_decay'),('architecture_only','hidden_widths')]:
        config=copy.deepcopy(BASELINE);config[key]=copy.deepcopy(LOA[key]);result[name]=config
    result['complete_LOA']=copy.deepcopy(LOA)
    return result


def scientific_plan(output):
    source=PROJECT/'supervised_search_train_500_and_valid_50/experiment_resullts.txt'
    assert 'Best flags: --lr 6.558e-05 --batch_size 32 --disc_layers 1 --disc_widths 128 --weight_decay 1e-05' in source.read_text()
    plan=dict(schema_version=1,registered_utc=datetime.now(timezone.utc).isoformat(),
        training_per_class=500,seeds=[42,123,2026],validation_per_class=2000,validation_seed=42,
        optimizer='Adam',primary_protocol='matched_optimizer_steps',optimizer_steps=5000,
        validate_every_steps=250,epoch_sensitivity_epochs=100,validate_every_epochs=5,
        threshold=.5,selection='minimum validation BCE; earliest-update tie',
        variants=variants(),backbone='frozen ResNet50 IMAGENET1K_V2, deterministic weights.transforms()',
        membership='Task2 shuffled class prefixes without replacement; fixed within seed across ALL configurations',
        initialization='fresh head per configuration/seed; same seed reset. Identical weights for matching architectures; dimensions differ for architecture ablation.',
        batch_caveat='Matched steps changes processed examples/passes when batch size changes. Matched epochs is a separate sensitivity, not simultaneous control of both quantities.',
        contrasts='Each one-group change vs baseline and complete LOA; interactions are not identified by OFAT alone.',
        scientific_status='planned, not trained; no approved long-run budget supplied',
        validation_rule='All configuration/seed runs reported on validation before any future frozen test protocol. Never select configuration/seed by test scores.',
        current_test_exclusion='No new scientific ablation checkpoint is in the current historical A/B/C final test cohort.',
        model_D_status='not available; full-data LOA is a future separately registered run, not inferred from architecture',
        source_hashes={p.name:sha256(p) for p in [PROJECT/'supervised.py',PROJECT/'search_supervised.py',source]})
    output.mkdir(parents=True,exist_ok=True)
    path=output/'ablation_plan.json'
    if path.exists():
        old=json.loads(path.read_text());plan['registered_utc']=old['registered_utc']
        if old!=plan:raise ValueError('Existing preregistration differs; choose a new output path')
    else:atomic_json(path,plan)
    pd.DataFrame([dict(configuration=name,**config,status='planned_not_measured') for name,config in variants().items()]).to_csv(output/'configurations.csv',index=False)
    colab=dict(project_root='/content/project',data_root='dataset/real_vs_fake/real-vs-fake',
        cache_root='/content/drive/MyDrive/COMP6701/ablation_cache',output_root='/content/drive/MyDrive/COMP6701/ablation',
        seeds=plan['seeds'],train_per_class=500,valid_per_class=2000,steps=5000,
        budget_seconds=None,device='cuda',protocol='steps',resume=True)
    (output/'colab_config.yaml').write_text(yaml.safe_dump(colab,sort_keys=False))
    return plan


def run(args,plan):
    if args.run and (args.approved_budget_seconds is None or args.approved_budget_seconds<=0):
        raise ValueError('Scientific training requires an explicit positive --approved-budget-seconds; plan creation needs no budget')
    if args.run:
        # Hard timeout is enforced by a parent process, including Python/NumPy work between checkpoints.
        import subprocess,sys
        command=[sys.executable,str(Path(__file__)), '--worker','--output',str(args.output),
                 '--cache-root',str(args.cache_root),'--data-root',str(args.data_root),'--device',args.device,
                 '--protocol',args.protocol]
        if args.resume:command.append('--resume')
        try:subprocess.run(command,check=True,timeout=args.approved_budget_seconds)
        except subprocess.TimeoutExpired:print('Approved budget exhausted. Resume the last committed checkpoint with a fresh approved budget.')
        return
    device=select_device(args.device);seed_everything(42);torch.set_num_threads(2)
    if args.smoke:
        pca=PROJECT/'experiments/results/task3/pca'
        metadata=json.loads((pca/'features/backbone_metadata.json').read_text())
        if sha256(pca/'features/backbone.npy')!=metadata['features_sha256']:raise ValueError('PCA cache corrupted')
        manifest=metadata['manifest'];features=np.load(pca/'features/backbone.npy',mmap_mode='r')
        labels=np.array([row['label'] for row in manifest])
        rows=[r['row'] for c in (1,0) for r in [row for row in manifest if row['split']=='train' and row['label']==c][:8]]
        valid=[r['row'] for c in (1,0) for r in [row for row in manifest if row['split']=='valid' and row['label']==c][:20]]
        tiny_plan=dict(manifest=manifest,valid_rows=valid)
        config=yaml.safe_load(DEFAULT_CONFIG.read_text());config['mode']='ablation_smoke'
        config['experiment']=dict(optimizer_steps=4,validate_every_steps=2,epochs=2,validate_every_epochs=1)
        runs=[dict(seed=42,size_per_class=8,train_rows=rows)]
        key=metadata['identity'];base=args.output/'smoke'
        data_plan=tiny_plan
    else:
        config=yaml.safe_load(DEFAULT_CONFIG.read_text());config['mode']='quick'
        config['paths']={key:str(value) for key,value in dict(data_root=args.data_root,cache_root=args.cache_root,output_root=args.output).items()}
        config['experiment']=dict(sizes_per_class=[500],seeds=plan['seeds'],validation_per_class=2000,
            optimizer_steps=5000,validate_every_steps=250,epochs=100,validate_every_epochs=5)
        data_plan=build_plan(config)
        features,labels,key,_=validate_cache(config,data_plan)
        runs=data_plan['runs'];base=args.output/'controlled'/args.protocol
    config['validation']['batch_size']=512
    results=[]
    for name,model in variants().items():
        current=copy.deepcopy(config);current['model']=model
        for membership in runs:
            result=train_run(current,data_plan,membership,features,labels,key,device,args.protocol,base/name,args.resume)
            results.append(dict(configuration=name,**result))
    frame=pd.DataFrame(results)
    frame.to_csv(base/'validation_results.csv',index=False)
    atomic_json(base/'validation_results.json',results)
    if args.smoke:
        hashes=frame.set_index('configuration').initial_state_sha256
        assert len(set(hashes.loc[['baseline','learning_rate_only','batch_size_only','weight_decay_only']]))==1
        assert hashes.architecture_only==hashes.complete_LOA
        atomic_json(base/'verification.json',dict(all_six_variants_completed=True,training_rows_identical=True,validation_rows_identical=True,
            seed=42,fresh_initialization_paired_within_architecture=True,scientific_ablation_results=False,test_access=False))
    print(frame[['configuration','seed','accuracy','bce']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--cache-root',type=Path,default=PROJECT/'experiments/cache/task4')
    parser.add_argument('--data-root',type=Path,default=PROJECT.parent/'dataset/real_vs_fake/real-vs-fake')
    parser.add_argument('--device',default='auto');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--protocol',choices=['steps','epochs'],default='steps')
    group=parser.add_mutually_exclusive_group();group.add_argument('--smoke',action='store_true');group.add_argument('--run',action='store_true');group.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--approved-budget-seconds',type=float)
    args=parser.parse_args();plan=scientific_plan(args.output)
    if args.smoke or args.run or args.worker:run(args,plan)
    else:print('Plan only. Scientific runs require --run --approved-budget-seconds NUMBER. No training or test access.')


if __name__=='__main__':main()
