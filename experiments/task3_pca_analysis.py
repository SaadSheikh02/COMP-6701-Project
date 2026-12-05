"""Train-only PCA of shared frozen features and model-specific output-input activations.

Defaults: 2,000/class train for PCA fitting; identical 2,000/class validation across
models (legacy evaluation seed42 selection). No discriminator training or test access.
"""
import argparse
import csv
import json
import logging
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import PIL
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits
import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from common import (CANDIDATES, PROJECT, WORKSPACE, WEIGHTS, balanced_indices,
                    load_backbone, load_discriminator, seed_everything, select_device, sha256)
from evaluate_checkpoints import calculate_metrics
from extract_features import ManifestImages, exclusive_lock, state_hash
from task2_support import atomic_json, digest, resolve_count, shuffled_order

LOGGER=logging.getLogger('pca')
COLORS={0:'#E69F00',1:'#0072B2'}  # fake orange, real blue (colour-vision friendly)
LABELS={0:'Fake',1:'Real'}


def write_csv(path,rows):
    pd.DataFrame(rows).to_csv(path,index=False)


def make_manifest(data_root,train_count,valid_count,seed):
    folders={split:ImageFolder(data_root/split) for split in ('train','valid')}
    for folder in folders.values():
        if folder.class_to_idx!={'fake':0,'real':1}:
            raise ValueError(f'Unexpected classes: {folder.class_to_idx}')
    train_count=resolve_count(train_count,min(folders['train'].targets.count(c) for c in (0,1)))
    valid_count=resolve_count(valid_count,min(folders['valid'].targets.count(c) for c in (0,1)))
    selected=[]
    for c in (1,0):
        pool=[i for i,y in enumerate(folders['train'].targets) if y==c]
        selected.extend(shuffled_order(pool,seed,c)[:train_count])
    manifest=[]
    for split,indices in [('train',selected),('valid',balanced_indices(folders['valid'],valid_count,seed))]:
        for index in tqdm(indices,desc=f'Hash PCA {split}',unit='image'):
            path,label=folders[split].samples[index]
            manifest.append(dict(row=len(manifest),path=Path(path).relative_to(data_root).as_posix(),
                                 label=label,split=split,image_sha256=sha256(path)))
    hashes=[{r['image_sha256'] for r in manifest if r['split']==split} for split in ('train','valid')]
    if hashes[0]&hashes[1]:
        raise ValueError('Byte-identical selected training/validation images overlap')
    return manifest,train_count,valid_count


def feature_recipe(backbone,device):
    return dict(weights=str(WEIGHTS),transform=str(WEIGHTS.transforms()),dtype='float32',feature_dim=2048,
                torch=torch.__version__,torchvision=torchvision.__version__,pillow=PIL.__version__,
                backbone_state_sha256=state_hash(backbone),extraction_device=str(device),augmentation='none')


def compatible_caches(cache_root,recipe):
    """Reuse old Task 2 caches by semantic recipe, actual weight hash and image-content hash."""
    sources=[]
    for path in sorted(cache_root.rglob('metadata.json')):
        meta=json.loads(path.read_text())
        old=meta.get('recipe',{})
        if not meta.get('complete') or any(old.get(k)!=recipe[k] for k in ('weights','transform','dtype','feature_dim','torch','torchvision','pillow')):
            continue
        if meta.get('backbone_state_sha256')!=recipe['backbone_state_sha256'] or meta.get('extraction_device')!=recipe['extraction_device']:
            continue
        if not (path.parent/'verification.json').exists() or not json.loads((path.parent/'verification.json').read_text()).get('passed'):
            continue
        array_path=path.parent/'features.npy'
        if sha256(array_path)!=meta['features_sha256']:
            raise ValueError(f'Corrupted compatible cache: {path.parent}')
        values=np.load(array_path,mmap_mode='r')
        if values.shape!=(len(meta['manifest']),2048) or values.dtype!=np.float32:
            raise ValueError('Invalid compatible feature-cache shape/dtype')
        sources.append((path.parent,meta,values))
    return sources


def backbone_features(output,data_root,manifest,cache_root,device,batch_size):
    directory=output/'features'; directory.mkdir(exist_ok=True)
    backbone=load_backbone(device)
    if any(m.training for m in backbone.modules()) or any(p.requires_grad for p in backbone.parameters()):
        raise RuntimeError('Backbone must be frozen and eval')
    recipe=feature_recipe(backbone,device)
    expected=dict(recipe=recipe,manifest=manifest)
    path=directory/'backbone.npy'
    state_path=directory/'backbone_progress.json'
    with exclusive_lock(directory/'backbone.lock'):
        if state_path.exists():
            state=json.loads(state_path.read_text())
            if state['identity']!=digest(expected):
                raise ValueError('Changed backbone recipe or image manifest; choose a new output directory')
            features=np.load(path,mmap_mode='r+')
            if state.get('complete') and sha256(path)!=state['features_sha256']:
                raise ValueError('PCA backbone cache is corrupted')
        else:
            features=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(manifest),2048))
            state=dict(identity=digest(expected),completed_rows=0,reused_rows=0,new_rows=0,complete=False)
        sources=compatible_caches(cache_root,recipe)
        lookup={}
        for source_index,(_,meta,_) in enumerate(sources):
            for row in meta['manifest']:
                lookup[(row['path'],row['image_sha256'])]=(source_index,row['row'])
        for start in tqdm(range(state['completed_rows'],len(manifest),batch_size),desc='Reuse/extract shared features',unit='batch'):
            rows=manifest[start:start+batch_size]
            missing=[]
            for row in rows:
                key=(row['path'],row['image_sha256'])
                if key in lookup:
                    source_index,source_row=lookup[key]
                    features[row['row']]=sources[source_index][2][source_row]
                    state['reused_rows']+=1
                else:
                    missing.append(row)
            if missing:
                images,indices=next(iter(DataLoader(ManifestImages(data_root,missing),batch_size=len(missing))))
                with torch.inference_mode():
                    values=backbone(images.to(device)).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError('Invalid extracted features')
                features[indices.numpy()]=values
                state['new_rows']+=len(missing)
            features.flush()
            state['completed_rows']=start+len(rows)
            atomic_json(state_path,state)
        # Direct-vs-cached parity, including examples in both splits/classes.
        selected=[]
        for split in ('train','valid'):
            for label in (0,1):
                selected.extend([r for r in manifest if r['split']==split and r['label']==label][:2])
        images,indices=next(iter(DataLoader(ManifestImages(data_root,selected),batch_size=len(selected))))
        with torch.inference_mode():
            direct=backbone(images.to(device)).cpu().numpy()
        cached=np.array(features[indices.numpy()],copy=True)
        np.testing.assert_allclose(direct,cached,rtol=1e-4,atol=2e-5)
        state.update(complete=True,features_sha256=sha256(path),parity_max_abs_difference=float(np.max(np.abs(direct-cached))))
        atomic_json(state_path,state)
        atomic_json(directory/'backbone_metadata.json',dict(**expected,**state,
                    compatible_source_caches=[str(p) for p,_,_ in sources]))
    del backbone
    return features,state


def hidden_and_scores(head,features,batch_size,device):
    """Post-final-LeakyReLU activations, immediately before scalar output Linear."""
    hidden=[];scores=[]
    with torch.inference_mode():
        for start in range(0,len(features),batch_size):
            batch=torch.from_numpy(np.array(features[start:start+batch_size],copy=True)).to(device)
            activation=head.model[:-2](batch)
            probability=head.model[-2:](activation).flatten()
            reference=head(batch).flatten()
            torch.testing.assert_close(probability,reference,rtol=0,atol=0)
            hidden.append(activation.cpu().numpy()); scores.extend(probability.cpu().tolist())
    return np.concatenate(hidden),np.asarray(scores)


def fit_train_pca(train,validation):
    """No standardization/whitening: raw expected classifier inputs; centering is train-only."""
    pca=PCA(svd_solver='covariance_eigh',whiten=False)
    pca.fit(np.asarray(train,dtype=np.float64))
    return pca,pca.transform(train),pca.transform(validation)


def silhouette_subset(labels,per_class,seed):
    chosen=[]
    for label in (0,1):
        pool=np.flatnonzero(labels==label)
        rng=np.random.default_rng(np.random.SeedSequence([seed,label,3]))
        chosen.extend(rng.permutation(pool)[:min(per_class,len(pool))].tolist())
    return np.array(chosen,dtype=int)


def separation_metrics(values,labels,silhouette_indices):
    x=np.asarray(values,dtype=np.float64)
    labels=np.asarray(labels)
    mean=x.mean(axis=0)
    centroids=[x[labels==c].mean(axis=0) for c in (0,1)]
    within=sum(float(np.square(x[labels==c]-centroids[c]).sum()) for c in (0,1))
    between=sum(int((labels==c).sum())*float(np.square(centroids[c]-mean).sum()) for c in (0,1))
    distance=float(np.linalg.norm(centroids[1]-centroids[0]))
    total=within+between
    sampled=x[silhouette_indices]
    sample_labels=labels[silhouette_indices]
    silhouette=float(silhouette_score(sampled,sample_labels,metric='euclidean')) if len(sampled)>2 else None
    db=float(davies_bouldin_score(x,labels))
    return dict(n=len(x),dimensions=x.shape[1],silhouette_score=silhouette,silhouette_n=len(sampled),
        davies_bouldin_index=db,within_class_scatter=within,between_class_scatter=between,
        within_class_scatter_per_sample=within/len(x),between_class_scatter_per_sample=between/len(x),
        centroid_distance=distance,fisher_trace_ratio=between/within if within else None,
        between_total_scatter_fraction=between/total if total else None)


def save_figure(fig,output,name):
    fig.tight_layout(rect=(0,.08,1,.94) if fig.legends else (0,0,1,1));fig.savefig(output/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(output/f'{name}.pdf',bbox_inches='tight');plt.close(fig)


def scatter(ax,coords,labels,wrong=None):
    for label in (0,1):
        mask=labels==label
        correct=mask if wrong is None else mask&~wrong
        ax.scatter(coords[correct,0],coords[correct,1],s=9,alpha=.5,color=COLORS[label],label=LABELS[label],rasterized=True)
        if wrong is not None:
            bad=mask&wrong
            ax.scatter(coords[bad,0],coords[bad,1],s=28,marker='x',linewidths=.9,color=COLORS[label],rasterized=True)


def label_axes(ax,pca,title):
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% training variance)',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% training variance)',title=title)


def plot_model_views(output,coords,pca,labels,models,records):
    n=len(models);columns=min(3,n);rows=int(np.ceil(n/columns))
    legend=[Line2D([],[],marker='o',linestyle='',color=COLORS[c],label=LABELS[c]) for c in (1,0)]
    for mode in ('predicted_class','confidence','errors'):
        fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4.3*rows),squeeze=False,sharex=True,sharey=True)
        for ax,(name,record) in zip(axes.flat,records.items()):
            prediction=record['predicted'];wrong=prediction!=labels
            if mode=='confidence':
                points=ax.scatter(coords[:,0],coords[:,1],c=record['confidence'],vmin=.5,vmax=1,cmap='viridis',s=10,alpha=.7,rasterized=True)
                ax.scatter(coords[wrong,0],coords[wrong,1],marker='x',c='crimson',s=25,linewidths=.8,rasterized=True)
                fig.colorbar(points,ax=ax,label='max(P(real), P(fake)); uncalibrated')
            else:
                scatter(ax,coords,prediction if mode=='predicted_class' else labels,wrong)
            label_axes(ax,pca,name)
        for ax in list(axes.flat)[len(records):]:ax.set_visible(False)
        handles=([Line2D([],[],marker='x',linestyle='',color='crimson',label='Incorrect prediction')] if mode=='confidence' else legend+[Line2D([],[],marker='x',linestyle='',color='black',label='Incorrect prediction')])
        fig.legend(handles=handles,loc='lower center',ncol=3)
        fig.suptitle(f'Same frozen backbone coordinates — {mode.replace("_"," ")}');fig.subplots_adjust(bottom=.13)
        save_figure(fig,output,'backbone_'+mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=WORKSPACE/'dataset/real_vs_fake/real-vs-fake')
    parser.add_argument('--cache-root',type=Path,default=PROJECT/'experiments/cache/task2')
    parser.add_argument('--output',type=Path,default=PROJECT/'experiments/results/task3/pca')
    parser.add_argument('--train-per-class',default='2000')
    parser.add_argument('--valid-per-class',default='2000')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--head-batch-size',type=int,default=512)
    parser.add_argument('--silhouette-per-class',type=int,default=500)
    parser.add_argument('--variance-target',type=float,default=.95)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--include-task2',action='store_true',help='Include completed quick/steps best heads at each size')
    parser.add_argument('--checkpoint',action='append',metavar='NAME=PATH',help='Append any strict-compatible raw head (e.g. Task2 best_head.pt)')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if min(args.batch_size,args.head_batch_size,args.silhouette_per_class)<1 or not 0<args.variance_target<=1:
        parser.error('Invalid counts/variance target')
    logging.getLogger('fontTools').setLevel(logging.WARNING)
    seed_everything(args.seed);torch.set_num_threads(2)
    device=select_device(args.device)
    models={name:path for name,path in CANDIDATES.items() if path.exists()}
    if args.include_task2:
        for path in sorted((PROJECT/'experiments/results/task2/quick/steps').glob('size_*/seed_*/best_head.pt')):
            models['task2_quick_'+path.parent.parent.name+'_'+path.parent.name]=path
    for item in args.checkpoint or []:
        name,separator,path=item.partition('=')
        if not separator or not name or name in models or not all(c.isalnum() or c in '_-' for c in name):
            parser.error('Additional checkpoints need unique safe NAME=PATH')
        models[name]=Path(path)
    if not models:parser.error('No compatible candidate checkpoints supplied/found')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error('Output must be new or --resume explicitly supplied')
    args.output.mkdir(parents=True,exist_ok=True)
    heads={};architectures={}
    for name,path in models.items():
        heads[name],architectures[name]=load_discriminator(path,device)
        LOGGER.info('%s: verified widths=%s',name,architectures[name]['hidden_widths'])
    manifest,ntrain,nvalid=make_manifest(args.data_root,args.train_per_class,args.valid_per_class,args.seed)
    contract=dict(train_per_class=ntrain,valid_per_class=nvalid,seed=args.seed,models=architectures,
                  manifest_hash=digest(manifest),variance_target=args.variance_target,
                  silhouette_per_class=args.silhouette_per_class,source_sha256=sha256(Path(__file__)),device=str(device))
    if (args.output/'analysis_contract.json').exists() and json.loads((args.output/'analysis_contract.json').read_text())!=contract:
        raise ValueError('Analysis contract changed; choose a fresh output directory')
    atomic_json(args.output/'analysis_contract.json',contract)
    write_csv(args.output/'sample_manifest.csv',manifest)
    features,cache_state=backbone_features(args.output,args.data_root,manifest,args.cache_root,device,args.batch_size)
    labels=np.array([r['label'] for r in manifest])
    train_rows=np.array([r['row'] for r in manifest if r['split']=='train'])
    valid_rows=np.array([r['row'] for r in manifest if r['split']=='valid'])
    if nvalid==2000 and args.seed==42:
        previous=PROJECT/'experiments/results/checkpoint_evaluation/subset_manifest.csv'
        if previous.exists():
            reference=pd.read_csv(previous).path.tolist()
            if reference!=[manifest[i]['path'] for i in valid_rows]:raise ValueError('Legacy validation membership/order mismatch')
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    figures=args.output/'figures';figures.mkdir(exist_ok=True)
    metric_rows=[];variance_rows=[];classifications=[];projections=[];centroid_rows=[]
    predictions={};hidden_pcas={};hidden_coords={};classification_rows=[]
    silhouette_indices=silhouette_subset(labels[valid_rows],args.silhouette_per_class,args.seed)
    def analyze_representation(name,all_values):
        LOGGER.info('Fitting train-only PCA: %s (%d dimensions)',name,all_values.shape[1])
        train=all_values[train_rows];valid=all_values[valid_rows]
        with threadpool_limits(limits=2):
            pca,train_z,valid_z=fit_train_pca(train,valid)
        joblib.dump(pca,args.output/'features'/f'{name}_pca.joblib')
        np.save(args.output/'features'/f'{name}_pca_train.npy',train_z)
        np.save(args.output/'features'/f'{name}_pca_valid.npy',valid_z)
        cumulative=np.cumsum(pca.explained_variance_ratio_)
        k=min(int(np.searchsorted(cumulative,args.variance_target)+1),len(cumulative))
        for component,(ratio,total) in enumerate(zip(pca.explained_variance_ratio_,cumulative),1):
            variance_rows.append(dict(representation=name,component=component,explained_variance_ratio=float(ratio),cumulative_explained_variance=float(total)))
        for space,values,retained in [('original',valid,1.0),('pca_2d',valid_z[:,:2],float(cumulative[1])),(f'pca_{args.variance_target:.0%}_train_variance',valid_z[:,:k],float(cumulative[k-1]))]:
            with threadpool_limits(limits=2):
                metrics=separation_metrics(values,labels[valid_rows],silhouette_indices)
            metric_rows.append(dict(representation=name,space=space,split='valid',pca_fit_split='train',
                                    pca_fit_n=len(train),pca_retained_training_variance=retained,**metrics))
            for label in (0,1):
                centroid=values[labels[valid_rows]==label].mean(axis=0)
                centroid_rows.append(dict(representation=name,space=space,label=label,class_name=LABELS[label],
                                          centroid_norm=float(np.linalg.norm(centroid)),centroid_coordinates=json.dumps(centroid.tolist())))
        for row,z in zip(valid_rows,valid_z):
            projections.append(dict(representation=name,path=manifest[row]['path'],label=int(labels[row]),pc1=float(z[0]),pc2=float(z[1])))
        return pca,valid_z
    backbone_pca,backbone_z=analyze_representation('backbone',features)
    for name,head in heads.items():
        hidden,scores=hidden_and_scores(head,features,args.head_batch_size,device)
        np.save(args.output/'features'/f'{name}_hidden.npy',hidden)
        hidden_pcas[name],hidden_coords[name]=analyze_representation(name+'_hidden',hidden)
        probabilities=scores[valid_rows];predicted=(probabilities>=.5).astype(int)
        confidence=np.maximum(probabilities,1-probabilities)
        predictions[name]=dict(probabilities=probabilities,predicted=predicted,confidence=confidence)
        metrics=calculate_metrics(labels[valid_rows],probabilities)
        classification_rows.append(dict(model=name,**metrics))
        for i,row in enumerate(valid_rows):
            classifications.append(dict(model=name,path=manifest[row]['path'],file_identifier=manifest[row]['path'],
                image_sha256=manifest[row]['image_sha256'],split='valid',label=int(labels[row]),predicted_label=int(predicted[i]),
                p_real=float(probabilities[i]),p_fake=float(1-probabilities[i]),confidence=float(confidence[i]),
                correct=bool(predicted[i]==labels[row]),backbone_pc1=float(backbone_z[i,0]),backbone_pc2=float(backbone_z[i,1]),
                hidden_pc1=float(hidden_coords[name][i,0]),hidden_pc2=float(hidden_coords[name][i,1])))
        del hidden
    fig,ax=plt.subplots(figsize=(6.5,5));scatter(ax,backbone_z,labels[valid_rows]);ax.legend()
    label_axes(ax,backbone_pca,'Frozen ResNet50: ground-truth classes');save_figure(fig,figures,'backbone_ground_truth')
    plot_model_views(figures,backbone_z,backbone_pca,labels[valid_rows],models,predictions)
    n=len(models);columns=min(3,n);rows=int(np.ceil(n/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4.3*rows),squeeze=False)
    for ax,name in zip(axes.flat,models):
        scatter(ax,hidden_coords[name],labels[valid_rows],predictions[name]['predicted']!=labels[valid_rows])
        label_axes(ax,hidden_pcas[name],name+' (separate PCA)')
    for ax in list(axes.flat)[len(models):]:ax.set_visible(False)
    fig.legend(handles=[Line2D([],[],marker='o',color=COLORS[c],linestyle='',label=LABELS[c]) for c in (1,0)]+[Line2D([],[],marker='x',color='black',linestyle='',label='Incorrect prediction')],loc='lower center',ncol=3)
    fig.suptitle('Output-input hidden activations: model-specific coordinates');fig.subplots_adjust(bottom=.13)
    save_figure(fig,figures,'hidden_representations')
    fig,ax=plt.subplots(figsize=(6.5,5))
    for label in (0,1):
        z=backbone_z[labels[valid_rows]==label,:2];center=z.mean(axis=0)
        ax.scatter(z[:,0],z[:,1],s=7,alpha=.2,color=COLORS[label],rasterized=True)
        ax.scatter(*center,marker='*',s=220,color=COLORS[label],edgecolor='black',label=LABELS[label]+' centroid')
    centers=[backbone_z[labels[valid_rows]==c,:2].mean(axis=0) for c in (0,1)]
    ax.plot(*np.array(centers).T,'k--',lw=1);ax.legend();label_axes(ax,backbone_pca,'Validation class centroids (2D projection)')
    save_figure(fig,figures,'class_centroids')
    variances=pd.DataFrame(variance_rows)
    for cumulative in (False,True):
        fig,ax=plt.subplots(figsize=(7,5))
        for name,group in variances.groupby('representation',sort=False):
            if cumulative:
                ax.plot(group.component,group.cumulative_explained_variance*100,label=name)
            else:
                group=group.iloc[:30];ax.plot(group.component,group.explained_variance_ratio*100,label=name)
        ax.set(xlabel='Principal component (PCA fitted on train only)',ylabel='Cumulative training variance (%)' if cumulative else 'Training variance explained (%)')
        if cumulative:ax.set_xscale('log');ax.axhline(args.variance_target*100,c='grey',ls='--',lw=.8)
        ax.legend(fontsize=7);ax.grid(alpha=.2);save_figure(fig,figures,'cumulative_explained_variance' if cumulative else 'explained_variance_scree')
    write_csv(args.output/'pca_metrics.csv',metric_rows);write_csv(args.output/'pca_explained_variance.csv',variance_rows)
    write_csv(args.output/'predictions.csv',classifications);write_csv(args.output/'pca_coordinates.csv',projections)
    write_csv(args.output/'centroids.csv',centroid_rows);write_csv(args.output/'classification_metrics.csv',classification_rows)
    changes=[]
    names=list(models)
    for i,left in enumerate(names):
        for right in names[i+1:]:
            a=predictions[left];b=predictions[right]
            changes.append(dict(model_a=left,model_b=right,decision_disagreements=int(np.sum(a['predicted']!=b['predicted'])),
                probability_mean_abs_difference=float(np.mean(np.abs(a['probabilities']-b['probabilities']))),
                shared_backbone_coordinates_identical=True))
    write_csv(args.output/'model_decision_comparisons.csv',changes)
    frame=pd.DataFrame(classifications)
    if not all(np.array_equal(group[['backbone_pc1','backbone_pc2']].to_numpy(),backbone_z[:,:2]) for _,group in frame.groupby('model',sort=False)):
        raise AssertionError('Backbone coordinates changed across models')
    atomic_json(args.output/'verification.json',dict(train_only_PCA=True,train_per_class=ntrain,valid_per_class=nvalid,
        pca_fit_paths=[manifest[i]['path'] for i in train_rows],shared_backbone_coordinates_bitwise_identical=True,
        correct_class_mapping={'fake':0,'real':1},hidden_split_forward_exact=True,
        cache_reused_rows=cache_state['reused_rows'],newly_extracted_rows=cache_state['new_rows'],
        direct_cached_feature_max_abs_difference=cache_state['parity_max_abs_difference'],
        test_data_accessed=False,silhouette_sample_size=len(silhouette_indices),
        checkpoint_architectures=architectures,versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__)))
    table='\n'.join(f"| {r['model']} | {r['accuracy']:.2%} | {r['roc_auc']:.4f} |" for r in classification_rows)
    separation_table='\n'.join(f"| {r['representation']} | {r['space']} | {r['silhouette_score']:.4f} | {r['centroid_distance']:.4f} | {r['fisher_trace_ratio']:.4f} |" for r in metric_rows)
    comparison=next((r for r in changes if r['model_a']=='train_500' and r['model_b']=='train_500_loa'),None)
    explanation=(f"The historical 500/class baseline and LOA heads disagree on {comparison['decision_disagreements']} of {len(valid_rows)} validation decisions; mean absolute P(real) change is {comparison['probability_mean_abs_difference']:.6f}." if comparison else 'No historical baseline/LOA decision comparison was available.')
    report=f'''# Task 3 Part A — PCA feature-space analysis

New measurements: PCA fit on {ntrain:,} real + {ntrain:,} fake **training** images;
all models transformed/classified the identical {nvalid:,} real + {nvalid:,} fake
validation subset, seed{args.seed}. The configured analysis is bounded; it is not a
claim that every training/validation image was used. No test data or model training.
Train membership follows the Task2 per-class shuffled prefix; validation follows
legacy balanced seed sampling (matching the earlier4000-image evaluation at default settings).
All image identifiers, labels, content hashes and ordering are saved in sample_manifest.csv.

| Checkpoint | Validation accuracy | ROC-AUC |
|---|---:|---:|
{table}

## What optimization changes

One frozen ResNet50 V2 produces the same raw2048-D vectors for every head. All shared
backbone plots reuse ONE training-fitted PCA and bitwise-identical validation
coordinates. **LOA does not move backbone features or these PCA coordinates.**
Predicted colours, confidence and error markers change because the heads differ.
{explanation}
Historical baseline and LOA output-input activations have dimensions256 and128,
respectively. Their separately learned transformations differ; separate training-fitted
PCA is required. Axes, signs, orientations, scales and variance percentages in those
panels are model-specific and must not be compared as aligned coordinates. Task2
heads likewise receive separate hidden PCA, even where dimensions match.
These observations show differences between saved heads, not a causal isolated LOA
benefit: architectures, optimizer settings and update counts differ historically.
Task2 quick heads are short-budget, size-specific checkpoints, not the historical runs.

## Representations and interpretation

Raw features are the exact unnormalized output after frozen ResNet50 global pooling
and fc=Identity, with pinned ImageNet V2 preprocessing (resize232, center-crop224,
RGB/ImageNet normalization; no stochastic augmentation). Compatible Task2 cached
vectors were reused for {cache_state['reused_rows']} rows; {cache_state['new_rows']} missing vectors were extracted.
Metadata checks actual backbone hash, preprocessing, versions, backend and image
content; cache SHA256 and sampled direct-feature parity are checked.
Hidden activations are after the final LeakyReLU(0.2), immediately BEFORE the final
scalar Linear/Sigmoid. Splitting the head at this point exactly reproduces its
ordinary forward scores. Original backbone/hidden arrays are retained in features/;
PCA estimators and all transformed coordinates are saved, not substituted for originals.
Confidence=max(P(real),1-P(real)); it is uncalibrated model certainty, not probability
of correctness. Real=blue, fake=orange; x markers identify incorrect predictions.

PCA centers using training means only; there is no validation-fitted scaling,
standardization, whitening or label-aware projection. Complete training covariance
spectra use sklearn covariance_eigh PCA in float64. Scree shows first30 components;
cumulative CSV/plot cover all fitted components. Shared backbone PC1+PC2 retain
{backbone_pca.explained_variance_ratio_[:2].sum():.2%} of training variance. Top components maximize variance,
not classification accuracy. Projected overlap does not imply high-dimensional
inseparability, and visual separation is not the actual classifier decision boundary.
No boundary is inferred from these plots.

## Quantitative separability

All quantitative rows use ground-truth classes on the SAME validation images.
Original dimensions, 2D PCA, and enough PCs for {args.variance_target:.0%} **training** variance are reported.
Silhouette uses a fixed balanced subset of {len(silhouette_indices)} validation images (Euclidean);
Davies-Bouldin, centroids and scatter use all {len(valid_rows)} validation rows. These different sample
scopes are explicit; do not compare a sampled silhouette to a fictitious full score.

Within scatter SW=sum_c sum_i||x_i-mu_c||²; between scatter
SB=sum_c n_c||mu_c-mu||². Fisher-style ratio=SB/SW (trace ratio, not inverse-covariance
LDA). Centroid distance=||mu_real-mu_fake||₂. Per-sample scatters and SB/(SW+SB)
are also saved. Higher silhouette/trace ratio and lower Davies-Bouldin generally
indicate stronger Euclidean class separation. Raw distances/scatters depend on
scale and dimension; a128-D versus256-D hidden-space distance is not directly an
optimization score. PCA is orthogonal, but2D discards components and can remove
both class differences and within-class variability. These metrics are descriptive,
not hypothesis tests, classifier margins or causal LOA estimates.

| Representation | Space | Silhouette | Centroid distance | SB/SW |
|---|---|---:|---:|---:|
{separation_table}

## Limits and reproducibility

The PCA training sample is a representation-fit sample, not proven historical training
membership of every head. Validation was already used for LOA/checkpoint selection;
these are not independent test findings. Selected train/valid byte hashes are disjoint,
but identities/perceptual duplicates and ImageNet overlap remain unassessed. Seed42
is one visualization/sample choice; no repeated-seed uncertainty is claimed.
Unsupervised training-only fitting avoids projection leakage but cannot undo earlier
selection bias. Historical backbone identity is inferred from source, not stored in
head-only checkpoints. All states loaded strictly with weights_only=True; frozen eval
models run under inference_mode(). See analysis_contract.json and verification.json.

Reproduce default configured analysis from workspace root:

```bash
.venv-comp6701/bin/python COMP-6701-Project-main/experiments/task3_pca_analysis.py --include-task2 --resume
```

Additional raw Task2 head: --checkpoint NAME=PATH (repeatable); wrapped latest.pt is
intentionally rejected. --train-per-class/--valid-per-class accept positive counts or
full; full image extraction can take substantial time. --silhouette-per-class controls
only the pairwise metric sample, not projection membership. --output selects a fresh
result directory; --resume verifies the contract and reuses committed features.
All figures are300-DPI PNG and vector PDF. No missing checkpoint results are fabricated.
'''
    (args.output/'pca_analysis.md').write_text(report)
    LOGGER.info('PCA analysis complete: %s; reused=%d new=%d',args.output,cache_state['reused_rows'],cache_state['new_rows'])


if __name__=='__main__':main()
