"""Consume the preregistered Colab YAML and enforce one budget over extraction+training.

No execution occurs unless --execute is supplied AND YAML budget_seconds is positive.
"""
import argparse
import json
import os
import signal
from pathlib import Path
import shutil
import subprocess
import sys
import time
import yaml


def commands(config):
    root=Path(config['project_root']);experiment=root/'COMP-6701-Project-main/experiments'
    data=Path(config['data_root']);data=data if data.is_absolute() else root/data
    shared=['--data-root',str(data),'--cache-root',config['cache_root'],'--output-root',config['output_root'],'--device',config['device']]
    extract=[sys.executable,str(experiment/'extract_features.py'),'--mode','quick','--sizes',str(config['train_per_class']),
        '--seeds',*map(str,config['seeds']),'--validation-per-class',str(config['valid_per_class']),*shared,
        '--batch-size','128','--resume']
    train=[sys.executable,str(experiment/'task4_ablation.py'),'--run','--output',config['output_root'],
        '--data-root',str(data),'--cache-root',config['cache_root'],'--device',config['device'],
        '--protocol',config['protocol'],'--resume']
    return extract,train


def run_limited(command,seconds):
    """Kill the entire session on timeout, including task4's nested training worker."""
    process=subprocess.Popen(command,start_new_session=True)
    try:
        code=process.wait(timeout=seconds)
        if code:raise subprocess.CalledProcessError(code,command)
    except BaseException:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();config=yaml.safe_load(args.config.read_text())
    if (config['train_per_class'],config['valid_per_class'],config['seeds'],config['steps'])!=(500,2000,[42,123,2026],5000):
        raise ValueError('This launcher preserves the preregistered fixed study. Register a separate plan before changing it.')
    extract,train=commands(config)
    if not args.execute:
        print(json.dumps(dict(status='PLAN ONLY; no extraction or training',feature_command=extract,
            training_command=train+['--approved-budget-seconds','REMAINING_APPROVED_SECONDS']),indent=2));return
    approved=config.get('budget_seconds')
    if approved is None or approved<=0:raise ValueError('Set an explicitly approved positive budget_seconds in YAML before --execute')
    project=Path(config['project_root']);source=project/'COMP-6701-Project-main/experiments/results/ablation/ablation_plan.json'
    if not source.exists():raise FileNotFoundError('Copy the small preregistered ablation_plan.json with the code; never recreate registration after reading test scores')
    destination=Path(config['output_root']);destination.mkdir(parents=True,exist_ok=True)
    registered=destination/'ablation_plan.json'
    if registered.exists() and registered.read_bytes()!=source.read_bytes():raise ValueError('Different existing preregistration at destination')
    if not registered.exists():shutil.copyfile(source,registered)
    started=time.monotonic()
    try:
        run_limited(extract,approved)
        remaining=approved-(time.monotonic()-started)
        if remaining<=0:raise subprocess.TimeoutExpired(train,approved)
        run_limited(train+['--approved-budget-seconds',str(remaining)],remaining)
    except subprocess.TimeoutExpired:
        print('Approved aggregate budget exhausted. Committed extraction batches/checkpoints persist; rerun only with another approved budget.')
    # Summaries remain VALIDATION-ONLY; this launcher never touches independent test images.
    import pandas as pd
    sys.path.insert(0,str(project/'COMP-6701-Project-main/experiments'))
    from common import Discriminator
    protocol_root=destination/'controlled'/config['protocol']
    completed=[]
    for path in sorted(protocol_root.glob('*/size_*/seed_*/result.json')):
        result=json.loads(path.read_text())
        result['configuration']=path.parents[2].name
        result['trainable_parameter_count']=sum(p.numel() for p in Discriminator(json.loads(result['model_configuration'])['hidden_widths']).parameters())
        completed.append(result)
    if completed:
        frame=pd.DataFrame(completed)
        frame.to_csv(protocol_root/'validation_results.csv',index=False)
        measures=['accuracy','balanced_accuracy','precision','recall','specificity','f1','roc_auc','pr_auc','bce','training_seconds','trainable_parameter_count']
        aggregated=frame.groupby('configuration')[measures].agg(['mean','std'])
        aggregated.columns=['_'.join(column) for column in aggregated.columns]
        aggregated['seeds_completed']=frame.groupby('configuration').seed.nunique()
        aggregated.to_csv(protocol_root/'validation_aggregated.csv')
        frame.to_json(protocol_root/'validation_results.json',orient='records',indent=2)
        print('Completed validation runs summarized (partial studies remain partial). No automatic test evaluation. Freeze a separate final controlled-test cohort before future evaluation.')


if __name__=='__main__':main()
