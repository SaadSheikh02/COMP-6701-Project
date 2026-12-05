"""Train fresh LOA-configured heads on nested cached train subsets; never access test."""
import argparse
import csv
import json
import logging
import math
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from common import Discriminator, seed_everything, select_device, sha256, synchronize
from evaluate_checkpoints import calculate_metrics
from extract_features import exclusive_lock, state_hash
from task2_support import (LOGGER, add_arguments, atomic_json, atomic_torch, build_plan, digest,
                           settings, validate_cache)


def write_rows(path,rows):
    if not rows:
        return
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


class BatchSchedule:
    """Separate class permutations per epoch, with tails retained as in supervised.py."""
    def __init__(self,rows,labels,size,seed,batch_size):
        self.pools = {label:np.asarray([row for row in rows if labels[row]==label],dtype=np.int64)
                      for label in (1,0)}
        if any(len(pool)!=size for pool in self.pools.values()):
            raise ValueError('Training subset must be balanced')
        self.size,self.seed,self.batch_size = size,seed,batch_size
        self.steps_per_epoch = math.ceil(size/batch_size)
        self.epoch = None

    def batch(self,step):
        epoch,offset = divmod(step,self.steps_per_epoch)
        if epoch!=self.epoch:
            self.orders = {label:np.random.default_rng(np.random.SeedSequence([self.seed,label,epoch,6701])).permutation(pool)
                           for label,pool in self.pools.items()}
            self.epoch = epoch
        return [self.orders[label][offset*self.batch_size:(offset+1)*self.batch_size] for label in (1,0)]


def budget(size,config,protocol):
    experiment = config['experiment']
    batches = math.ceil(size/config['model']['batch_size_per_class'])
    if protocol=='steps':
        total,interval = int(experiment['optimizer_steps']),int(experiment['validate_every_steps'])
    else:
        total,interval = batches*int(experiment['epochs']),batches*int(experiment['validate_every_epochs'])
    if min(total,interval)<1:
        raise ValueError('Training and validation intervals must be positive')
    return total,interval


def feature_tensor(features,indices,device):
    return torch.from_numpy(np.array(features[indices],dtype=np.float32,copy=True)).to(device)


def validate(head,features,labels,rows,batch_size,device):
    head.eval()
    values = []
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            scores = head(feature_tensor(features,rows[start:start+batch_size],device)).flatten()
            values.extend(scores.cpu().tolist())
    scores = np.asarray(values)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite validation scores')
    metrics = calculate_metrics(labels[rows],scores)
    metrics = {key:(value.item() if isinstance(value,np.generic) else value) for key,value in metrics.items()}
    return metrics,scores


def restore_rng(checkpoint,device):
    torch.set_rng_state(checkpoint['torch_cpu_rng'])
    old_device = checkpoint['device']
    if old_device==str(device) and checkpoint.get('accelerator_rng') is not None:
        if device.type=='mps':
            torch.mps.set_rng_state(checkpoint['accelerator_rng'])
        elif device.type=='cuda':
            torch.cuda.set_rng_state(checkpoint['accelerator_rng'],device)
    elif old_device!=str(device):
        LOGGER.warning('Resuming across devices (%s -> %s); numerical bitwise equality is not guaranteed',old_device,device)


def train_run(config,plan,run,features,labels,cache_key,device,protocol,root,resume=False,stop_after=None):
    size,seed = run['size_per_class'],run['seed']
    total,interval = budget(size,config,protocol)
    directory = root/f'size_{size:06d}'/f'seed_{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    sources = [Path(__file__),Path(__file__).with_name('common.py'),Path(__file__).with_name('task2_support.py'),
               Path(__file__).with_name('evaluate_checkpoints.py')]
    contract = dict(schema_version=1,mode=config['mode'],size_per_class=size,seed=seed,cache_key=cache_key,
                    train_rows=run['train_rows'],validation_rows=plan['valid_rows'],model=config['model'],
                    validation=config['validation'],protocol=protocol,total_updates=total,validate_every_updates=interval,
                    torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
                    source_hashes={p.name:sha256(p) for p in sources})
    signature = digest(contract)
    with exclusive_lock(directory/'writer.lock'):
        existing = directory/'contract.json'
        if existing.exists():
            if json.loads(existing.read_text()) != contract:
                raise ValueError(f'{directory}: changed experiment contract; use a new --output-root')
            if not resume:
                raise FileExistsError(f'{directory}: existing run; use --resume')
        else:
            atomic_json(existing,contract)
        if (directory/'result.json').exists():
            result = json.loads((directory/'result.json').read_text())
            if sha256(directory/'best_head.pt') != result['best_head_sha256']:
                raise ValueError('Completed best head checksum mismatch')
            LOGGER.info('Already complete: size=%d seed=%d',size,seed)
            return result
        seed_everything(seed)
        model_config = config['model']
        # Fresh weights, identical initialization across sizes within each seed. No old head is loaded.
        head = Discriminator(model_config['hidden_widths']).to(device)
        initial_hash = state_hash(head)
        optimizer = torch.optim.Adam(head.parameters(),lr=model_config['learning_rate'],
                                     betas=tuple(model_config['betas']),weight_decay=model_config['weight_decay'])
        completed,examples_per_class,best,history,elapsed = 0,0,None,[],0.0
        training_seconds = 0.0
        checkpoint_path = directory/'latest.pt'
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
            if checkpoint['signature']!=signature:
                raise ValueError('Resume checkpoint contract mismatch')
            head.load_state_dict(checkpoint['model_state'],strict=True)
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            completed,examples_per_class = checkpoint['completed_updates'],checkpoint['examples_per_class']
            best,history,elapsed = checkpoint['best'],checkpoint['history'],checkpoint['elapsed_seconds']
            training_seconds = checkpoint.get('training_seconds',0.0)
            initial_hash = checkpoint['initial_state_sha256']
            restore_rng(checkpoint,device)
            LOGGER.info('Resuming size=%d seed=%d at %d/%d updates',size,seed,completed,total)
        schedule = BatchSchedule(run['train_rows'],labels,size,seed,model_config['batch_size_per_class'])
        write_rows(directory/'train_manifest.csv',[plan['manifest'][row] for row in run['train_rows']])
        run_start = time.perf_counter()
        initial_completed = completed
        def save_checkpoint():
            accelerator_rng = (torch.mps.get_rng_state() if device.type=='mps' else
                               torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
            atomic_torch(checkpoint_path,dict(signature=signature,model_state=head.state_dict(),optimizer_state=optimizer.state_dict(),
                completed_updates=completed,examples_per_class=examples_per_class,best=best,history=history,
                initial_state_sha256=initial_hash,torch_cpu_rng=torch.get_rng_state(),accelerator_rng=accelerator_rng,
                device=str(device),training_seconds=training_seconds,elapsed_seconds=elapsed+time.perf_counter()-run_start))
            write_rows(directory/'history.csv',history)
        with tqdm(total=total,initial=completed,desc=f'{protocol} n={size}/class seed={seed}',unit='update') as bar:
            while completed<total:
                synchronize(device)
                update_start = time.perf_counter()
                real_rows,fake_rows = schedule.batch(completed)
                head.train()
                optimizer.zero_grad(set_to_none=True)
                real_scores = head(feature_tensor(features,real_rows,device))
                fake_scores = head(feature_tensor(features,fake_rows,device))
                real_loss = torch.nn.functional.binary_cross_entropy(real_scores,torch.ones_like(real_scores))
                fake_loss = torch.nn.functional.binary_cross_entropy(fake_scores,torch.zeros_like(fake_scores))
                loss = (real_loss+fake_loss)/2
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward(); optimizer.step()
                synchronize(device)
                training_seconds += time.perf_counter()-update_start
                completed += 1
                examples_per_class += len(real_rows)
                bar.update(1)
                if completed%interval==0 or completed==total:
                    metrics,_ = validate(head,features,labels,plan['valid_rows'],config['validation']['batch_size'],device)
                    record = dict(optimizer_updates=completed,epochs_completed=completed//schedule.steps_per_epoch,
                                  epoch_fraction=examples_per_class/size,examples_seen_per_class=examples_per_class,
                                  training_batch_bce=float(loss.detach().cpu()),**metrics)
                    history.append(record)
                    if best is None or metrics['bce']<best['metrics']['bce']:
                        best = dict(update=completed,epochs_completed=record['epochs_completed'],
                                    epoch_fraction=record['epoch_fraction'],metrics=metrics,
                                    state={key:value.detach().cpu().clone() for key,value in head.state_dict().items()})
                    bar.set_postfix(val_bce=f'{metrics["bce"]:.4f}',best_step=best['update'])
                    save_checkpoint()
                if stop_after is not None and completed-initial_completed>=stop_after and completed<total:
                    save_checkpoint()
                    LOGGER.info('Paused experiment at update %d; resume with identical config and --resume',completed)
                    return None
        # Materialize exactly the validation-selected checkpoint, not the final training state.
        head.load_state_dict(best['state'],strict=True)
        selected_metrics,scores = validate(head,features,labels,plan['valid_rows'],config['validation']['batch_size'],device)
        for key,value in selected_metrics.items():
            if not np.isclose(value,best['metrics'][key],rtol=1e-10,atol=1e-10):
                raise ValueError('Selected checkpoint validation replay differs')
        train_metrics,train_scores = validate(head,features,labels,run['train_rows'],config['validation']['batch_size'],device)
        write_rows(directory/'training_predictions.csv',[
            dict(path=plan['manifest'][row]['path'],label=int(labels[row]),p_real=float(score),prediction=int(score>=.5))
            for row,score in zip(run['train_rows'],train_scores)])
        atomic_torch(directory/'best_head.pt',best['state'])
        write_rows(directory/'validation_predictions.csv',[
            dict(path=plan['manifest'][row]['path'],label=int(labels[row]),p_real=float(score),prediction=int(score>=.5))
            for row,score in zip(plan['valid_rows'],scores)])
        synchronize(device)
        result = dict(mode=config['mode'],protocol=protocol,size_per_class=size,total_training_images=2*size,
            seed=seed,optimizer_updates=completed,epochs_completed=completed//schedule.steps_per_epoch,
            epoch_fraction=examples_per_class/size,examples_seen_per_class=examples_per_class,
            selected_update=best['update'],selected_epoch_fraction=best['epoch_fraction'],
            validation_images=len(plan['valid_rows']),validation_selection='minimum BCE, earliest tie',
            initial_state_sha256=initial_hash,best_head_sha256=sha256(directory/'best_head.pt'),
            elapsed_seconds=elapsed+time.perf_counter()-run_start,device=str(device),cache_key=cache_key,
            model_configuration=json.dumps(model_config,sort_keys=True),
            learning_rate=model_config['learning_rate'],batch_size_per_class=model_config['batch_size_per_class'],
            weight_decay=model_config['weight_decay'],epochs=examples_per_class/size,optimizer_steps=completed,
            training_loss=train_metrics['bce'],training_accuracy=train_metrics['accuracy'],
            validation_loss=selected_metrics['bce'],validation_accuracy=selected_metrics['accuracy'],
            training_seconds=training_seconds,checkpoint_location=str(directory/'best_head.pt'),
            **selected_metrics)
        atomic_json(directory/'result.json',result)
        LOGGER.info('Completed size=%d seed=%d: best update=%d accuracy=%.4f BCE=%.5f',size,seed,best['update'],result['accuracy'],result['bce'])
        return result


def summarize(root,results,plan,protocol):
    write_rows(root/'metrics.csv',results)
    measures = ['accuracy','balanced_accuracy','bce','roc_auc','pr_auc','f1','real_accuracy','fake_accuracy']
    aggregated = []
    for size in sorted({row['size_per_class'] for row in results}):
        rows = [row for row in results if row['size_per_class']==size]
        summary = dict(size_per_class=size,total_training_images=2*size,seeds_completed=len(rows),
                       seeds_planned=len(plan['seeds']))
        for metric in measures:
            values = [row[metric] for row in rows]
            summary[metric+'_mean'] = float(np.mean(values))
            summary[metric+'_std'] = float(np.std(values,ddof=1)) if len(values)>1 else None
        aggregated.append(summary)
    write_rows(root/'learning_curve.csv',aggregated)
    fig,axes = plt.subplots(2,3,figsize=(13,8))
    for ax,metric in zip(axes.flat,measures[:6]):
        x = [row['size_per_class'] for row in aggregated]
        means = [row[metric+'_mean'] for row in aggregated]
        std = [row[metric+'_std'] or 0 for row in aggregated]
        ax.errorbar(x,means,yerr=std,marker='o',capsize=3)
        ax.set(xscale='log',xlabel='Training images per class',ylabel=metric)
        ax.grid(alpha=.25)
    fig.suptitle(f'{protocol}: validation-selected heads; error bars = sample SD across completed seeds')
    fig.tight_layout(); fig.savefig(root/'learning_curve.png',dpi=160); plt.close(fig)
    complete = len(results)==len(plan['runs'])
    atomic_json(root/'summary.json',dict(complete=complete,completed_runs=len(results),planned_runs=len(plan['runs']),
                                       aggregation=aggregated))
    (root/'summary.md').write_text(f'''# Task 2 learning curve ({protocol})

Completed {len(results)} / {len(plan['runs'])} planned runs. {'Smoke/pipeline checks only; not research results.' if results[0]['mode']=='smoke' else 'Measured selected-validation results; not independent test estimates.'}
Each run uses a fresh [128] discriminator and fixed LOA Adam settings; no pretrained
head initialization. Training subsets are balanced, nested per seed, and drawn only
from train. Validation membership is fixed across every seed/size in this mode.
Minimum validation BCE selects the checkpoint, with earliest-update tie breaking.
The test split is never loaded. No early stopping is applied: all runs finish their
budget unless explicitly interrupted and resumed.

Primary steps protocol matches optimizer updates and validation opportunities;
it does not match epochs or exactly match processed examples because partial epoch
batches are retained. Epoch sensitivity matches full passes and validation epochs,
but update counts grow with dataset size. Full-mode defaults are a proposed budget,
not evidence of convergence. Inspect validation histories and report any budget
sensitivity without tuning on test. The LOA hyperparameters were themselves tuned
on validation in prior work: these curves describe validation selection performance.

metrics.csv contains one row per completed run, learning_curve.csv contains means
and sample SD (ddof=1). A single-seed SD is missing, not a confidence interval or
measured zero variance; single-seed plots omit visible error bars. The best raw head,
full resumable optimizer/RNG state, membership manifests, predictions and validation
history are stored under size_*/seed_*/. No result is fabricated for an incomplete run.
''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--protocol',choices=['steps','epochs'],default='steps')
    parser.add_argument('--steps',type=int,help='Override matched-step budget')
    parser.add_argument('--epochs',type=int,help='Override matched-epoch budget')
    parser.add_argument('--stop-after-updates',type=int,help='Pause the first unfinished run after this many new updates')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    config = settings(args)
    if args.steps is not None:
        config['experiment']['optimizer_steps'] = args.steps
    if args.epochs is not None:
        config['experiment']['epochs'] = args.epochs
    if args.stop_after_updates is not None and args.stop_after_updates<1:
        parser.error('--stop-after-updates must be positive')
    if int(config['validation']['batch_size'])<1:
        parser.error('Validation batch size must be positive')
    seed_everything(42)
    torch.set_num_threads(2)
    device = select_device(args.device)
    plan = build_plan(config)
    # No implicit extraction: a large cache build must be an explicit separate command.
    features,labels,key,cache_directory = validate_cache(config,plan)
    root = Path(config['paths']['output_root'])/config['mode']/args.protocol
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(root/'experiment.lock'):
        for run in plan['runs']:
            budget(run['size_per_class'],config,args.protocol)
        experiment_contract = dict(config=config,cache_key=key,runs=plan['runs'],valid_rows=plan['valid_rows'])
        existing = root/'experiment.json'
        if existing.exists() and json.loads(existing.read_text())!=experiment_contract:
            raise ValueError('Experiment plan changed; use a new --output-root')
        atomic_json(existing,experiment_contract)
        write_rows(root/'validation_manifest.csv',[plan['manifest'][row] for row in plan['valid_rows']])
        LOGGER.info('%s mode; %d runs; protocol=%s; cache=%s; device=%s',config['mode'],len(plan['runs']),args.protocol,cache_directory,device)
        results = []
        for run in tqdm(plan['runs'],desc='Learning-curve runs',unit='run'):
            result = train_run(config,plan,run,features,labels,key,device,args.protocol,root,args.resume,args.stop_after_updates)
            if result is None:
                LOGGER.info('Experiment paused. No incomplete-run metrics will be aggregated.')
                return
            results.append(result)
            summarize(root,results,plan,args.protocol)
        LOGGER.info('Task 2 execution complete: %s',root)


if __name__ == '__main__':
    main()
