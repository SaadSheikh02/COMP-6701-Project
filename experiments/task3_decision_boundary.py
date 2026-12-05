"""Actual discriminator on a train-PCA two-component affine slice; original-logit margins."""
import argparse
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,ListedColormap
from matplotlib.lines import Line2D
import torch
from tqdm import tqdm
from common import load_discriminator,seed_everything,select_device,sha256
from task2_support import atomic_json
from task3_decision_common import (TASK3_ROOT,COLORS,add_input_arguments,load_inputs,infer,
    two_component_pca,signed_margins,save_plot,prepare_output)


def boundary_and_margins(args):
    seed_everything(42);torch.set_num_threads(2)
    data=load_inputs(args);device=select_device(args.device)
    out=args.output;margins_out=args.margin_output
    config=dict(pca_root=str(args.pca_root.resolve()),per_class=args.per_class,grid_size=args.grid_size,
        low_confidence_threshold=args.low_confidence_threshold,device=str(device),source_sha256=sha256(Path(__file__)),
        helper_sha256=sha256(Path(__file__).with_name('task3_decision_common.py')),models=data['contract']['models'],
        input_artifact_hashes=data['input_artifact_hashes'],feature_sha256=data['feature_sha256'],slice='train mean + PC1*u1 + PC2*u2; omitted coordinates zero')
    prepare_output(out,config,args.resume);prepare_output(margins_out,config,args.resume)
    data['manifest'].to_csv(out/'sample_manifest.csv',index=False)
    pca2=two_component_pca(data['pca']);xy=data['coords'][:,:2]
    reconstructed=pca2.inverse_transform(xy).astype(np.float32)
    residual=data['features'].astype(float)-reconstructed.astype(float)
    mse=(residual**2).mean(axis=1);l2=np.linalg.norm(residual,axis=1)
    centered=data['features'].astype(float)-data['pca'].mean_
    retained_valid=1-float(np.square(residual).sum()/np.square(centered).sum())
    variance=float(pca2.explained_variance_ratio_.sum())
    limits=[]
    for axis in (0,1):
        lower,upper=xy[:,axis].min(),xy[:,axis].max();padding=.05*(upper-lower)
        limits.append((float(lower-padding),float(upper+padding)))
    gx,gy=np.meshgrid(np.linspace(*limits[0],args.grid_size),np.linspace(*limits[1],args.grid_size))
    grid=np.column_stack([gx.ravel(),gy.ravel()])
    probability_grids=[];quality=[];quality_points=[];margin_rows=[];margin_summary=[];orig={}
    for name in tqdm(data['models'],desc='Actual-head slices and margins'):
        head,architecture=load_discriminator(data['paths'][name],device)
        logits,p=infer(head,data['features'],device)
        np.testing.assert_allclose(p,data['stored'][name].p_real,rtol=1e-4,atol=2e-6)
        _,q=infer(head,reconstructed,device)
        prediction=(p>=.5).astype(int);reconstruction_prediction=(q>=.5).astype(int)
        grid_values=[];negative_grid_coordinates=0
        for start in range(0,len(grid),512):
            # inverse_transform with TWO retained components is mathematically the same as
            # a full coordinate vector [u1,u2,0,...,0], without a huge all-zero matrix.
            high=pca2.inverse_transform(grid[start:start+512]).astype(np.float32)
            negative_grid_coordinates+=int((high<0).sum())
            _,values=infer(head,high,device)
            grid_values.extend(values)
        grid_values=np.asarray(grid_values).reshape(gx.shape)
        probability_grids.append(grid_values)
        confidence=np.maximum(p,1-p);correct=prediction==data['labels']
        margin=signed_margins(data['labels'],logits)
        orig[name]=dict(p=p,predicted=prediction,confidence=confidence,margin=margin,correct=correct,logits=logits)
        quality.append(dict(model=name,n=len(p),prediction_agreement=float((prediction==reconstruction_prediction).mean()),
            probability_mean_absolute_difference=float(np.abs(p-q).mean()),original_accuracy=float(correct.mean()),
            reconstructed_accuracy=float((reconstruction_prediction==data['labels']).mean()),
            mean_feature_MSE=float(mse.mean()),mean_feature_L2_error=float(l2.mean()),
            relative_centered_feature_RMSE=float(np.sqrt(np.square(residual).sum()/np.square(centered).sum())),
            two_PC_explained_training_variance=variance,two_PC_retained_validation_centered_variance=retained_valid,
            reconstructed_negative_feature_fraction=float((reconstructed<0).mean()),
            grid_negative_feature_fraction=negative_grid_coordinates/(len(grid)*data['features'].shape[1]),
            grid_min_probability=float(grid_values.min()),grid_max_probability=float(grid_values.max()),
            decision_contour_present=bool(grid_values.min()<.5<grid_values.max())))
        margin_summary.append(dict(model=name,n=len(p),negative_margin_fraction=float((margin<0).mean()),
            zero_margin_count=int((margin==0).sum()),original_error_fraction=float((~correct).mean()),
            low_confidence_threshold=args.low_confidence_threshold,
            low_confidence_fraction=float((confidence<args.low_confidence_threshold).mean()),
            mean_signed_margin=float(margin.mean()),median_signed_margin=float(np.median(margin)),
            margin_q05=float(np.quantile(margin,.05)),margin_q95=float(np.quantile(margin,.95)),
            mean_confidence_correct=float(confidence[correct].mean()) if correct.any() else None,
            mean_confidence_incorrect=float(confidence[~correct].mean()) if (~correct).any() else None))
        for i,path in enumerate(data['manifest'].path):
            quality_points.append(dict(model=name,path=path,label=int(data['labels'][i]),pc1=float(xy[i,0]),pc2=float(xy[i,1]),
                original_p_real=float(p[i]),reconstructed_p_real=float(q[i]),original_prediction=int(prediction[i]),
                reconstructed_prediction=int(reconstruction_prediction[i]),probability_abs_difference=float(abs(p[i]-q[i])),
                reconstruction_MSE=float(mse[i]),reconstruction_L2_error=float(l2[i])))
            margin_rows.append(dict(model=name,path=path,label=int(data['labels'][i]),signed_label=int(2*data['labels'][i]-1),
                logit=float(logits[i]),signed_margin=float(margin[i]),p_real=float(p[i]),predicted_label=int(prediction[i]),
                correct=bool(correct[i]),confidence=float(confidence[i]),low_confidence=bool(confidence[i]<args.low_confidence_threshold)))
    pd.DataFrame(quality).to_csv(out/'boundary_fidelity.csv',index=False)
    pd.DataFrame(quality_points).to_csv(out/'reconstruction_predictions.csv',index=False)
    pd.DataFrame(margin_rows).to_csv(margins_out/'sample_margins.csv',index=False)
    pd.DataFrame(margin_summary).to_csv(margins_out/'margin_metrics.csv',index=False)
    np.savez_compressed(out/'decision_grid.npz',pc1=gx,pc2=gy,p_real=np.stack(probability_grids),models=np.array(data['models']),
                        grid_limits=np.array(limits),two_PC_explained_training_variance=variance)
    np.savez_compressed(out/'reconstruction.npz',paths=data['manifest'].path.to_numpy(dtype=str),labels=data['labels'],
                        pc_coordinates=xy,reconstruction_mse=mse,reconstruction_l2=l2)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    probability_cmap=LinearSegmentedColormap.from_list('fake_white_real',[COLORS[0],'white',COLORS[1]])
    def plot_slices(names,title,stem,regions=False):
        columns=min(3,len(names));rows=int(np.ceil(len(names)/columns))
        fig,axes=plt.subplots(rows,columns,figsize=(5.3*columns,4.7*rows),squeeze=False,sharex=True,sharey=True)
        for ax,name in zip(axes.flat,names):
            index=data['models'].index(name);values=probability_grids[index]
            levels=[-.01,.5,1.01] if regions else np.linspace(0,1,21)
            image=ax.contourf(gx,gy,values,levels=levels,cmap=ListedColormap([COLORS[0],COLORS[1]]) if regions else probability_cmap,
                              vmin=0,vmax=1,alpha=.2 if regions else .65)
            if values.min()<.5<values.max():ax.contour(gx,gy,values,levels=[.5],colors='black',linewidths=1.5)
            else:ax.text(.03,.97,'No 0.5 contour in this grid',transform=ax.transAxes,va='top',fontsize=8)
            for label in (0,1):
                mask=data['labels']==label
                ax.scatter(xy[mask,0],xy[mask,1],s=5,alpha=.35,c=COLORS[label],rasterized=True)
            wrong=~orig[name]['correct']
            ax.scatter(xy[wrong,0],xy[wrong,1],marker='x',s=17,c='crimson',linewidths=.6,rasterized=True)
            agreement=quality[index]['prediction_agreement']
            ax.set(title=f'{name}\nOriginal/reconstructed agreement: {agreement:.1%}',
                xlabel=f'PC1 ({pca2.explained_variance_ratio_[0]*100:.2f}% train variance)',
                ylabel=f'PC2 ({pca2.explained_variance_ratio_[1]*100:.2f}% train variance)',xlim=limits[0],ylim=limits[1])
            if not regions:fig.colorbar(image,ax=ax,label='Actual D(ẑ): P(real)',ticks=[0,.25,.5,.75,1])
        for ax in list(axes.flat)[len(names):]:ax.set_visible(False)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',c=COLORS[c],label='Real' if c else 'Fake') for c in (1,0)]+[
            Line2D([],[],marker='x',ls='',c='crimson',label='Original high-D error'),Line2D([],[],c='black',label='Actual D(ẑ)=0.5')],loc='lower center',ncol=4)
        fig.suptitle(title+' — fixed omitted PCs = 0; not the full high-D boundary')
        save_plot(fig,out,stem)
    plot_slices(data['models'],'Train-PCA restriction of each actual classifier','probability_contours')
    plot_slices(data['models'],'Classification regions on the SAME affine slice','classification_regions',True)
    pair=[name for name in ('train_500','train_500_loa') if name in orig]
    if len(pair)==2:plot_slices(pair,'500/class baseline versus LOA: same PCA/grid/colour scale','baseline_LOA_comparison')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].bar(range(len(quality)),[q['prediction_agreement']*100 for q in quality]);axes[0].set(ylabel='Original/reconstructed agreement (%)',ylim=(0,100))
    axes[1].bar(range(len(quality)),[q['probability_mean_absolute_difference'] for q in quality]);axes[1].set(ylabel='Mean |D(z) − D(ẑ)|')
    for ax in axes:ax.set_xticks(range(len(quality)),data['models'],rotation=45,ha='right')
    save_plot(fig,out,'slice_fidelity')
    common_bins=np.linspace(min(v['margin'].min() for v in orig.values()),max(v['margin'].max() for v in orig.values()),81)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,record in orig.items():ax.hist(record['margin'],bins=common_bins,density=True,histtype='step',label=name,linewidth=1.3)
    ax.axvline(0,c='black',ls='--');ax.set(xlabel='Signed margin m=(2y−1) × original output logit',ylabel='Density',title='Actual high-dimensional margins (all values retained)');ax.legend(fontsize=7)
    save_plot(fig,margins_out,'signed_margin_distributions')
    fig,ax=plt.subplots(figsize=(8,5))
    for name,record in orig.items():
        values=np.sort(record['margin']);ax.plot(values,np.arange(1,len(values)+1)/len(values),label=name)
    ax.axvline(0,c='black',ls='--');ax.set(xlabel='Original signed logit margin (zoom −5 to +5)',ylabel='Empirical cumulative fraction',xlim=(-5,5));ax.legend(fontsize=7)
    save_plot(fig,margins_out,'margin_CDF_zoom')
    columns=min(3,len(orig));rows=int(np.ceil(len(orig)/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4*rows),squeeze=False,sharex=True)
    for ax,(name,record) in zip(axes.flat,orig.items()):
        for correct,color,label in [(True,'#0072B2','Correct'),(False,'#CC3311','Incorrect')]:
            values=record['confidence'][record['correct']==correct]
            if len(values):ax.hist(values,bins=np.linspace(.5,1,31),density=True,histtype='step',color=color,label=f'{label} (n={len(values)})',lw=1.5)
        ax.set(title=name,xlabel='max(P(real), P(fake)); uncalibrated',ylabel='Density');ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(orig):]:ax.set_visible(False)
    save_plot(fig,margins_out,'confidence_correct_incorrect')
    if len(pair)==2:
        a,b=(orig[name] for name in pair)
        paired=pd.DataFrame(dict(path=data['manifest'].path,baseline_margin=a['margin'],LOA_margin=b['margin'],
                                 LOA_minus_baseline_margin=b['margin']-a['margin'],baseline_confidence=a['confidence'],LOA_confidence=b['confidence']))
        paired.to_csv(margins_out/'baseline_LOA_paired_margins.csv',index=False)
    atomic_json(out/'verification.json',dict(train_only_existing_PCA=True,actual_discriminator_not_surrogate=True,
        identical_PCA_grid_samples_limits_and_probability_scale=True,validation_samples=len(xy),test_access=False,
        omitted_components_zero_equals_training_mean=True,original_probabilities_match_PartA=True,
        margin_source='actual final Linear output before Sigmoid; never inverse-sigmoid clipped scores'))
    (out/'methodology.md').write_text('''# PCA-restricted actual decision function

Let z be the 2048-D frozen feature, μ the training mean and U₂ the first two training
PCA axes. The plotted function is f(u)=D(μ+uU₂), evaluated by PCA.inverse_transform
using the existing first-two-component estimator, not by training a surrogate.
All omitted centered coordinates equal zero (their training mean). Its 0.5 contour
is only the intersection/restriction of D(z)=0.5 with this affine plane, not the full
high-dimensional boundary. There is no claim of valid-image generation or on-manifold
feature vectors. Reconstructed/grid pooled features can even become negative.
Overlay x markers denote ORIGINAL high-dimensional classifier errors. A projected
point's location does not imply its original score equals the background slice score.
Fidelity CSV/NPZ explicitly quantifies this discrepancy; original and reconstructed
accuracy differ. Full-feature logits, not 2D scores, define margins.

With y=real:1/fake:0, signed label t=2y−1 and signed margin m=t*s(z), where s is
original pre-Sigmoid output. Negative margins indicate strict misclassification;
exact zero ties need separate accounting because P(real)>=0.5 predicts real.
Low confidence means max(p,1-p)<the saved threshold (default0.6), not calibrated error
probability. Raw logit scales differ between heads; magnitudes are not comparable
calibrated certainty or causal LOA effects. No surrogate or t-SNE boundary is fitted.
''')
    print(pd.DataFrame(quality).to_string(index=False));print(pd.DataFrame(margin_summary).to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);add_input_arguments(parser)
    parser.add_argument('--output',type=Path,default=TASK3_ROOT/'decision_boundary')
    parser.add_argument('--margin-output',type=Path,default=TASK3_ROOT/'margin_analysis')
    parser.add_argument('--grid-size',type=int,default=200)
    parser.add_argument('--low-confidence-threshold',type=float,default=.6)
    args=parser.parse_args()
    if args.grid_size<3 or not .5<args.low_confidence_threshold<=1:parser.error('Invalid grid/confidence threshold')
    boundary_and_margins(args)


if __name__=='__main__':main()
