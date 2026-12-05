"""Verified Part-A inputs shared by t-SNE and actual-head decision analysis."""
import argparse
import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from common import CANDIDATES, PROJECT, load_discriminator, sha256

PCA_ROOT=PROJECT/'experiments/results/task3/pca'
TASK3_ROOT=PROJECT/'experiments/results/task3'
COLORS={0:'#E69F00',1:'#0072B2'}


def add_input_arguments(parser):
    parser.add_argument('--pca-root',type=Path,default=PCA_ROOT)
    parser.add_argument('--per-class',type=int,default=2000)
    parser.add_argument('--checkpoint',action='append',metavar='NAME=PATH')
    parser.add_argument('--device',default='auto')
    parser.add_argument('--resume',action='store_true')


def load_inputs(args):
    root=args.pca_root
    contract=json.loads((root/'analysis_contract.json').read_text())
    manifest=pd.read_csv(root/'sample_manifest.csv')
    if not set(manifest.split).issubset({'train','valid'}):raise ValueError('Unexpected split')
    if not (manifest.label==(manifest.path.str.split('/').str[1]=='real').astype(int)).all():raise ValueError('Label mapping mismatch')
    if not (manifest.path.str.split('/').str[0]==manifest.split).all():raise ValueError('Split path mismatch')
    metadata=json.loads((root/'features/backbone_metadata.json').read_text())
    feature_path=root/'features/backbone.npy'
    if not metadata['complete'] or sha256(feature_path)!=metadata['features_sha256']:raise ValueError('Backbone cache checksum mismatch')
    all_features=np.load(feature_path,mmap_mode='r')
    train_rows=np.flatnonzero(manifest.split=='train')
    valid_rows=np.flatnonzero(manifest.split=='valid')
    valid=manifest.iloc[valid_rows].reset_index(drop=True)
    positions=[]
    for label in (1,0):
        pool=np.flatnonzero(valid.label.to_numpy()==label)
        if args.per_class<1 or len(pool)<args.per_class:raise ValueError('Insufficient balanced validation samples')
        positions.extend(pool[:args.per_class])
    positions=np.array(positions,dtype=int)
    selected=valid.iloc[positions].reset_index(drop=True)
    x=np.array(all_features[valid_rows[positions]],copy=True)
    pca=joblib.load(root/'features/backbone_pca.joblib')
    if pca.whiten:raise ValueError('Expected unwhitened original PCA')
    np.testing.assert_allclose(pca.mean_,np.asarray(all_features[train_rows],dtype=np.float64).mean(axis=0),atol=1e-12)
    coords=np.load(root/'features/backbone_pca_valid.npy',mmap_mode='r')[positions]
    predictions=pd.read_csv(root/'predictions.csv')
    model_names=list(contract['models'])
    paths=dict(CANDIDATES)
    for path in (PROJECT/'experiments/results/task2/quick/steps').glob('size_*/seed_*/best_head.pt'):
        paths['task2_quick_'+path.parent.parent.name+'_'+path.parent.name]=path
    for item in args.checkpoint or []:
        name,separator,path=item.partition('=')
        if not separator:raise ValueError('Expected NAME=PATH')
        paths[name]=Path(path)
    for name in model_names:
        if name not in paths or not paths[name].exists():raise FileNotFoundError(f'Supply --checkpoint {name}=PATH')
        if sha256(paths[name])!=contract['models'][name]['sha256']:raise ValueError(f'Checkpoint no longer matches PCA hidden features: {name}')
    stored={}
    for name in model_names:
        rows=predictions[predictions.model==name].reset_index(drop=True)
        if rows.path.tolist()!=valid.path.tolist():raise ValueError('PCA prediction membership mismatch')
        stored[name]=rows.iloc[positions].reset_index(drop=True)
    artifacts=[root/'sample_manifest.csv',root/'predictions.csv',root/'features/backbone_pca.joblib',root/'features/backbone_pca_valid.npy']
    artifacts.extend(root/'features'/f'{name}_hidden_pca_valid.npy' for name in model_names)
    artifacts.extend(root/'features'/f'{name}_hidden_pca.joblib' for name in model_names)
    input_hashes={str(p.relative_to(root)):sha256(p) for p in artifacts}
    return dict(input_artifact_hashes=input_hashes,root=root,manifest=selected,positions=positions,features=x,pca=pca,coords=coords,
                labels=selected.label.to_numpy(),models=model_names,paths=paths,stored=stored,
                contract=contract,feature_sha256=metadata['features_sha256'])


def infer(head,features,device,batch_size=512):
    logits=[]
    head.eval()
    with torch.inference_mode():
        for start in range(0,len(features),batch_size):
            x=torch.from_numpy(np.asarray(features[start:start+batch_size],dtype=np.float32).copy()).to(device)
            s=head.model[:-1](x).flatten()
            p=torch.sigmoid(s)
            torch.testing.assert_close(p,head(x).flatten(),atol=0,rtol=0)
            logits.extend(s.cpu().tolist())
    logits=np.asarray(logits)
    # Compute probability from original device logits with a stable torch sigmoid on CPU;
    # tiny backend differences are checked against saved probabilities, never clipped logits.
    probabilities=torch.sigmoid(torch.tensor(logits,dtype=torch.float32)).numpy().astype(float)
    if not np.isfinite(logits).all():raise ValueError('Invalid original logits')
    return logits,probabilities


def two_component_pca(pca):
    """Exact existing train PCA restricted to its first two components; no refitting."""
    result=copy.copy(pca)
    result.components_=pca.components_[:2].copy()
    result.n_components_=2
    result.explained_variance_=pca.explained_variance_[:2].copy()
    result.explained_variance_ratio_=pca.explained_variance_ratio_[:2].copy()
    result.singular_values_=pca.singular_values_[:2].copy()
    return result


def signed_margins(labels,logits):
    return (2*np.asarray(labels,dtype=int)-1)*np.asarray(logits)


def save_plot(fig,directory,name):
    import matplotlib.pyplot as plt
    fig.tight_layout(rect=(0,.035,1,.94) if fig.legends else (0,0,1,.94))
    fig.savefig(directory/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(directory/f'{name}.pdf',dpi=300,bbox_inches='tight')
    plt.close(fig)


def prepare_output(directory,contract,resume):
    from task2_support import atomic_json
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'run_config.json'
    if path.exists():
        if not resume:raise FileExistsError('Output exists; use --resume or a fresh output path')
        if json.loads(path.read_text())!=contract:raise ValueError('Changed analysis contract; choose a new output path')
    atomic_json(path,contract)
