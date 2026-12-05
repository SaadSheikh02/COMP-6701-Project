"""Reproducible validation-only t-SNE; no inverse, surrogate, or decision boundary."""
import argparse
import json
import logging
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE,trustworthiness
from threadpoolctl import threadpool_limits
from tqdm import tqdm
import torch
from common import seed_everything,sha256
from task3_decision_common import (TASK3_ROOT,COLORS,add_input_arguments,load_inputs,
                                 save_plot,prepare_output)
from task2_support import atomic_json


def draw_classes(ax,z,labels,wrong=None):
    for label in (0,1):
        mask=labels==label
        if wrong is None:
            ax.scatter(z[mask,0],z[mask,1],s=7,alpha=.45,c=COLORS[label],rasterized=True)
        else:
            correct=mask&~wrong;bad=mask&wrong
            ax.scatter(z[correct,0],z[correct,1],s=7,alpha=.4,c=COLORS[label],rasterized=True)
            ax.scatter(z[bad,0],z[bad,1],marker='x',s=20,linewidths=.7,c=COLORS[label],rasterized=True)
    ax.set(xlabel='t-SNE dimension 1 (arbitrary units)',ylabel='t-SNE dimension 2 (arbitrary units)')
    ax.set_xticks([]);ax.set_yticks([])


def main():
    parser=argparse.ArgumentParser(description=__doc__);add_input_arguments(parser)
    parser.add_argument('--output',type=Path,default=TASK3_ROOT/'tsne')
    parser.add_argument('--perplexities',type=float,nargs='+',default=[15,30,50])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,123])
    parser.add_argument('--max-iter',type=int,default=1000)
    parser.add_argument('--pca-components',type=int,default=50)
    parser.add_argument('--hidden-sweep',action='store_true',help='Run all perplexity/seed combinations for every hidden space; default hidden: perplexity30 seed42')
    args=parser.parse_args()
    if args.max_iter<300 or args.pca_components<2:parser.error('Need >=300 iterations and >=2 pre-PCA components')
    seed_everything(42);torch.set_num_threads(2)
    data=load_inputs(args)
    if min(args.perplexities)<=0 or max(args.perplexities)>=len(data['labels']):parser.error('Perplexities must be positive and below sample count')
    config=dict(pca_root=str(args.pca_root.resolve()),per_class=args.per_class,perplexities=args.perplexities,
        seeds=args.seeds,max_iter=args.max_iter,pca_components=args.pca_components,hidden_sweep=args.hidden_sweep,
        model_hashes={name:data['contract']['models'][name]['sha256'] for name in data['models']},
        input_artifact_hashes=data['input_artifact_hashes'],feature_sha256=data['feature_sha256'],source_sha256=sha256(Path(__file__)),
        helper_sha256=sha256(Path(__file__).with_name('task3_decision_common.py')))
    prepare_output(args.output,config,args.resume)
    figures=args.output/'figures';figures.mkdir(exist_ok=True)
    embeddings=args.output/'embeddings';embeddings.mkdir(exist_ok=True)
    data['manifest'].to_csv(args.output/'sample_manifest.csv',index=False)
    representation_names=['backbone']+[name+'_hidden' for name in data['models']]
    summaries=[];all_points=[]
    legend=[Line2D([],[],marker='o',ls='',color=COLORS[c],label='Real' if c else 'Fake') for c in (1,0)]
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    # Same fixed balanced metric subset for every representation/perplexity/seed.
    metric_indices=np.concatenate([np.flatnonzero(data['labels']==c)[:min(250,args.per_class)] for c in (0,1)])
    for representation in tqdm(representation_names,desc='t-SNE representations'):
        pca=data['pca'] if representation=='backbone' else joblib.load(data['root']/'features'/f'{representation}_pca.joblib')
        components=min(args.pca_components,pca.n_components_)
        input_values=np.load(data['root']/'features'/f'{representation}_pca_valid.npy',mmap_mode='r')[data['positions'],:components].astype(np.float32)
        # These PCs/means were fitted on TRAIN in Part A; t-SNE itself is fit on the selected validation sample.
        pairs=[(p,s) for p in args.perplexities for s in args.seeds] if representation=='backbone' or args.hidden_sweep else [(30.,42)]
        for perplexity,seed in pairs:
            if perplexity>=len(input_values):raise ValueError('Hidden perplexity must be below sample count')
            tag=f'{representation}_perp{perplexity:g}_seed{seed}'
            target=embeddings/f'{tag}.npz'
            if target.exists():
                saved=np.load(target,allow_pickle=False)
                z=saved['embedding'];kl=float(saved['kl_divergence']);iterations=int(saved['iterations']);seconds=float(saved['elapsed_seconds'])
                if not np.array_equal(saved['paths'],data['manifest'].path.to_numpy(dtype=str)):raise ValueError('Embedding sample order changed')
            else:
                start=time.perf_counter()
                with threadpool_limits(limits=2):
                    tsne=TSNE(n_components=2,perplexity=perplexity,random_state=seed,init='pca',learning_rate='auto',
                        max_iter=args.max_iter,method='barnes_hut',angle=.5,n_jobs=2,verbose=0)
                    z=tsne.fit_transform(input_values)
                seconds=time.perf_counter()-start;kl=float(tsne.kl_divergence_);iterations=int(tsne.n_iter_)
                np.savez_compressed(target,embedding=z,paths=data['manifest'].path.to_numpy(dtype=str),labels=data['labels'],
                    perplexity=perplexity,seed=seed,pre_PCA_components=components,kl_divergence=kl,iterations=iterations,elapsed_seconds=seconds)
            with threadpool_limits(limits=2):
                trust=float(trustworthiness(input_values[metric_indices],z[metric_indices],n_neighbors=10))
            summaries.append(dict(representation=representation,perplexity=perplexity,seed=seed,n=len(z),
                pre_PCA_components=components,pre_PCA_training_variance=float(pca.explained_variance_ratio_[:components].sum()),
                kl_divergence=kl,iterations=iterations,elapsed_seconds=seconds,trustworthiness_k10=trust,
                trustworthiness_n=len(metric_indices),trustworthiness_reference='train-PCA-reduced features; same fixed sample'))
            print(f'{tag}: {seconds:.2f}s KL={kl:.5f} trust(k10,n={len(metric_indices)})={trust:.4f}',flush=True)
            for index,path in enumerate(data['manifest'].path):
                all_points.append(dict(representation=representation,perplexity=perplexity,seed=seed,path=path,
                    label=int(data['labels'][index]),tsne1=float(z[index,0]),tsne2=float(z[index,1])))
            if representation=='backbone':
                fig,ax=plt.subplots(figsize=(6.5,5));draw_classes(ax,z,data['labels']);ax.legend(handles=legend)
                ax.set_title(f'Shared frozen features: perplexity={perplexity:g}, seed={seed}')
                save_plot(fig,figures,tag+'_ground_truth')
                for colouring in ('predicted','confidence','correctness'):
                    columns=min(3,len(data['models']));rows=int(np.ceil(len(data['models'])/columns))
                    fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4.4*rows),squeeze=False,sharex=True,sharey=True)
                    for ax,name in zip(axes.flat,data['models']):
                        record=data['stored'][name];wrong=record.predicted_label.to_numpy()!=data['labels']
                        if colouring=='confidence':
                            scatter=ax.scatter(z[:,0],z[:,1],c=record.confidence,vmin=.5,vmax=1,cmap='viridis',s=8,alpha=.65,rasterized=True)
                            ax.scatter(z[wrong,0],z[wrong,1],marker='x',c='crimson',s=20,linewidths=.6,rasterized=True)
                            ax.set(xlabel='t-SNE dimension 1 (arbitrary units)',ylabel='t-SNE dimension 2 (arbitrary units)')
                            ax.set_xticks([]);ax.set_yticks([]);fig.colorbar(scatter,ax=ax,label='Uncalibrated max class probability')
                        else:draw_classes(ax,z,record.predicted_label.to_numpy() if colouring=='predicted' else data['labels'],wrong)
                        ax.set_title(name)
                    for ax in list(axes.flat)[len(data['models']):]:ax.set_visible(False)
                    handles=legend+[Line2D([],[],marker='x',ls='',c='black',label='Incorrect prediction')] if colouring!='confidence' else [Line2D([],[],marker='x',ls='',c='crimson',label='Incorrect prediction')]
                    fig.legend(handles=handles,loc='lower center',ncol=3)
                    fig.suptitle(f'SAME backbone embedding — {colouring}; perplexity={perplexity:g}, seed={seed}')
                    save_plot(fig,figures,tag+'_'+colouring)
            else:
                name=representation.removesuffix('_hidden');wrong=data['stored'][name].predicted_label.to_numpy()!=data['labels']
                fig,ax=plt.subplots(figsize=(6.5,5));draw_classes(ax,z,data['labels'],wrong)
                ax.legend(handles=legend+[Line2D([],[],marker='x',ls='',c='black',label='Incorrect prediction')])
                ax.set_title(f'{name}\nHidden-specific t-SNE: p={perplexity:g}, seed={seed}')
                save_plot(fig,figures,tag)
        pd.DataFrame(summaries).to_csv(args.output/'embedding_metrics.csv',index=False)
    pd.DataFrame(all_points).to_csv(args.output/'embedding_coordinates.csv',index=False)
    # Historical baseline/LOA hidden embeddings are intentionally separate, never aligned or shared.
    atomic_json(args.output/'verification.json',dict(shared_backbone_embedding_once_per_perplexity_seed=True,
        balanced_samples_per_class=args.per_class,embeddings=len(summaries),labels_only_used_for_colour_and_balanced_sampling=True,
        pre_PCA_fit_split='train',tSNE_fit_split='valid',test_access=False,no_inverse_or_classifier_boundary=True,
        hidden_default_scope='perplexity30 seed42; enable --hidden-sweep for all combinations'))
    (args.output/'methodology.md').write_text('''# t-SNE methodology and limits

The same deterministic balanced Part-A validation subset and one shared frozen-backbone
embedding per perplexity/seed are reused for every classifier-colour comparison. Inputs
are the first50 unwhitened PCs (or available count) of training-fitted PCA, not a PCA
fit on validation. t-SNE is then fit to the validation inputs without class labels.
Perplexities15/30/50 and seeds42/123 are visualization sensitivity settings, not tuned
classifier hyperparameters. Default hidden plots use perplexity30,seed42 to bound cost;
--hidden-sweep enables the full grid separately for every model-specific hidden space.
No independent test images are used. Paths/labels and every coordinate are CSV/NPZ.

For high-D affinities p_ij and low-D Student-t affinities q_ij, t-SNE minimizes
KL(P||Q)=sum_ij p_ij log(p_ij/q_ij). It emphasizes local neighbourhoods. Distances between
clusters, their areas, orientation and global positions are not reliable global feature
geometry. Different runs or hidden spaces are not coordinate-aligned. No ordinary inverse
transformation or out-of-sample transform is provided by sklearn t-SNE. Trustworthiness
is a descriptive local-neighbour check on a fixed balanced subsample against pre-PCA
inputs, not classifier accuracy or a global fidelity guarantee. KL values across different
perplexities/representations are not a valid classifier-ranking objective.

Confidence is max(p,1-p), not calibrated correctness. Real blue/fake orange apply to
class-coloured views; confidence has a separate colour bar. Crosses mark original-head
errors. NO t-SNE decision boundary, inverse reconstruction, or surrogate is drawn.
''')


if __name__=='__main__':main()
