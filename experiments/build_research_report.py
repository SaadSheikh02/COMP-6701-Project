"""Build publication materials ONLY from existing verified outputs; never trains/evaluates.

Run from any cwd. Tables/plots are regenerated from CSV/JSON/NPZ. Legacy search scores
are not promoted to verified results. Reports preserve unexecuted-study status.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import PROJECT,WORKSPACE,sha256

RESULTS=PROJECT/'experiments/results'
DEFAULT_OUTPUT=PROJECT/'experiments/report'
MODEL_MAP={'A':'train_500','B':'train_500_loa','C':'default'}
COLORS={0:'#E69F00',1:'#0072B2'}


def read_json(path):return json.loads(Path(path).read_text())


def md_table(frame):
    columns=list(frame.columns)
    lines=['| '+' | '.join(map(str,columns))+' |','|'+'|'.join(['---']*len(columns))+'|']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join('NA' if pd.isna(value) else str(value) for value in row)+' |')
    return '\n'.join(lines)


def fill(text,values):
    for name,value in values.items():text=text.replace('@@'+name+'@@',str(value))
    if re.search(r'@@[a-zA-Z_]+@@',text):raise ValueError('Unfilled report template token')
    return text


def tex_escape(value):
    text=str(value)
    return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
                    '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}'}.get(c,c) for c in text)


def latex_table(command,caption,frame,label,source):
    rows=[' & '.join(tex_escape(c) for c in frame.columns)+r' \\ \midrule']
    rows.extend(' & '.join(tex_escape('NA' if pd.isna(value) else value) for value in row)+r' \\' for row in frame.itertuples(index=False,name=None))
    return '\n'.join(['\\newcommand{\\'+command+r'}{%',r'\begin{table}[htbp]\centering\small',
        r'\caption{'+tex_escape(caption)+r'}\label{'+label+r'}',r'\resizebox{\linewidth}{!}{\begin{tabular}{'+'l'*len(frame.columns)+'}',
        r'\toprule',*rows,r'\bottomrule\end{tabular}}',r'\par\smallskip\footnotesize Source: \path{'+source+'}',r'\end{table}}',''])


def load_evidence():
    required={
        'quick':RESULTS/'task2/quick/steps/verification.json',
        'pca':RESULTS/'task3/pca/independent_verification.json',
        'partb':RESULTS/'task3/decision_analysis_verification.json',
        'final':RESULTS/'final_evaluation/verification.json'}
    checks={name:read_json(path) for name,path in required.items()}
    assert checks['quick']['saved_metrics_recomputed'] and checks['pca']['train_fit_means_independently_verified']
    assert checks['partb']['fidelity_agreement_and_probability_MAE_recomputed']
    assert checks['final']['protocol_immutable'] and checks['final']['all_bootstrap_CIs_recomputed']
    final_root=RESULTS/'final_evaluation'
    completion=read_json(final_root/'completion.json')
    for file,key in [('frozen_protocol.json','protocol_sha256'),('model_comparison.csv','model_comparison_sha256'),('statistical_comparison.csv','statistics_sha256')]:
        if sha256(final_root/file)!=completion[key]:raise ValueError(f'Verified final artifact changed: {file}')
    data=dict(checks=checks,dataset=read_json(PROJECT/'experiments/dataset_audit.json'),
        quick=pd.read_csv(RESULTS/'task2/quick/steps/completed_runs.csv'),
        quick_aggregate=pd.read_csv(RESULTS/'task2/quick/steps/aggregated_results.csv'),
        quick_config=read_json(RESULTS/'task2/quick/steps/experiment.json'),
        pca=pd.read_csv(RESULTS/'task3/pca/pca_metrics.csv'),
        variance=pd.read_csv(RESULTS/'task3/pca/pca_explained_variance.csv'),
        tsne=pd.read_csv(RESULTS/'task3/tsne/embedding_metrics.csv'),
        task3=read_json(RESULTS/'task3/task3_summary.json'),
        fidelity=pd.read_csv(RESULTS/'task3/decision_boundary/boundary_fidelity.csv'),
        margins=pd.read_csv(RESULTS/'task3/margin_analysis/margin_metrics.csv'),
        final=pd.read_csv(final_root/'model_comparison.csv'),stats=pd.read_csv(final_root/'statistical_comparison.csv'),
        freeze=read_json(final_root/'frozen_protocol.json'),ablation=read_json(RESULTS/'ablation/ablation_plan.json'),
        leakage=read_json(final_root/'leakage_audit.json'),sensitivity=pd.read_csv(final_root/'strict_unseen_sensitivity.csv'),
        saturation=pd.read_csv(final_root/'probability_saturation_diagnostic.csv'))
    # This report describes the verified completed study, not arbitrary future runs.
    # Refuse changed protocols instead of retaining stale sample/budget prose.
    quick=data['quick']
    if (sorted(quick.size_per_class.tolist())!=[50,100,500] or set(quick.seed)!={42}
            or set(quick.optimizer_steps)!={100} or set(quick.validation_images)!={200}):
        raise ValueError('Quick-study protocol changed; review report templates before rebuilding')
    if (set(data['final'].model)!={'A','B','C'} or set(data['final'].test_images)!={20000}
            or set(data['final'].threshold)!={.5}):
        raise ValueError('Final cohort/model/threshold differs from the reviewed report')
    membership=pd.read_csv(RESULTS/'task3/pca/sample_manifest.csv')
    if membership.split.value_counts().to_dict()!={'train':4000,'valid':4000}:
        raise ValueError('PCA sample counts changed; review report scope')
    if len(data['tsne'])!=12 or set(data['tsne'].n)!={4000}:
        raise ValueError('t-SNE experiment scope changed; review report templates')
    return data


def make_tables(data,output):
    tables={}
    counts=[]
    for split in ('train','valid','test'):
        record=data['dataset'][split];assert record['directory_counts']==record['metadata_counts']
        counts.append({'Split':split,'Real':record['directory_counts']['real'],'Fake':record['directory_counts']['fake'],'Total':record['rows']})
    tables['dataset']=pd.DataFrame(counts)
    q=data['quick'].sort_values('size_per_class')
    tables['learning_curve']=pd.DataFrame({'Train/class':q.size_per_class,'Train total':q.total_training_images,
        'Train acc (%)':q.training_accuracy.map(lambda x:f'{100*x:.2f}'),'Valid acc (%)':q.validation_accuracy.map(lambda x:f'{100*x:.2f}'),
        'ROC-AUC':q.roc_auc.map(lambda x:f'{x:.4f}'),'F1':q.f1.map(lambda x:f'{x:.4f}'),
        'Epochs':q.epochs.map(lambda x:f'{x:.3f}'),'Across-seed SD':['NA (one seed)']*len(q)})
    rows=[]
    for r in data['final'].itertuples():
        rows.append({'Model':r.model,'Accuracy (%)':f'{100*r.accuracy:.3f}',
            '95% CI (%)':f'[{100*r.accuracy_ci95_low:.3f}, {100*r.accuracy_ci95_high:.3f}]',
            'F1':f'{r.f1:.4f}','ROC-AUC':f'{r.roc_auc:.4f}','PR-AUC':f'{r.pr_auc:.4f}','BCE':f'{r.bce:.4f}'})
    tables['final_test']=pd.DataFrame(rows)
    rows=[]
    for r in data['stats'][data['stats'].metric=='accuracy'].itertuples():
        rows.append({'Contrast':f'{r.new} - {r.reference}','Accuracy delta (pp)':f'{r.accuracy_improvement_percentage_points:+.3f}',
            'Paired 95% CI (pp)':f'[{r.accuracy_improvement_ci95_low_pp:+.3f}, {r.accuracy_improvement_ci95_high_pp:+.3f}]',
            'Error reduction (%)':f'{r.relative_error_reduction_percent:+.3f}',
            'Holm McNemar p':f'{r.mcnemar_holm_p:.6f}' if r.mcnemar_holm_p>0 else 'Underflow; see log-p CSV'})
    tables['statistics']=pd.DataFrame(rows)
    rows=[]
    for letter,name in MODEL_MAP.items():
        r=data['fidelity'].set_index('model').loc[name]
        rows.append({'Model':letter,'Agreement (%)':f'{100*r.prediction_agreement:.3f}',
            'Probability MAE':f'{r.probability_mean_absolute_difference:.4f}',
            'Original acc (%)':f'{100*r.original_accuracy:.3f}','2D slice acc (%)':f'{100*r.reconstructed_accuracy:.3f}'})
    tables['slice_fidelity']=pd.DataFrame(rows)
    rows=[]
    for letter,name in MODEL_MAP.items():
        r=data['margins'].set_index('model').loc[name]
        rows.append({'Model':letter,'Negative margin (%)':f'{100*r.negative_margin_fraction:.3f}',
            'Low confidence (%)':f'{100*r.low_confidence_fraction:.3f}',
            'Median margin':f'{r.median_signed_margin:.4f}','Confidence on errors':f'{r.mean_confidence_incorrect:.4f}'})
    tables['margins']=pd.DataFrame(rows)
    rows=[]
    for name,config in data['ablation']['variants'].items():
        rows.append({'Configuration':name.replace('_',' '),'LR':f"{config['learning_rate']:.6g}",
                     'Batch/class':config['batch_size_per_class'],'Decay':f"{config['weight_decay']:.6g}",
                     'Hidden widths':','.join(map(str,config['hidden_widths'])),'Result':'Pending; not measured'})
    tables['ablation_plan']=pd.DataFrame(rows)
    rows=[]
    for r in data['final'].itertuples():
        rows.append({'Model':r.model,'Head parameters':r.trainable_parameter_count,'Shared backbone (s)':f'{r.shared_backbone_seconds:.2f}',
                     'Head-only (s)':f'{r.head_only_seconds:.3f}','Standalone estimate (s)':f'{r.inference_seconds:.2f}'})
    tables['complexity_timing']=pd.DataFrame(rows)
    p=data['pca'];selected=p[(p.space=='original')&(p.representation.isin(['backbone','default_hidden','train_500_hidden','train_500_loa_hidden']))]
    tables['separability']=pd.DataFrame({'Representation':selected.representation,'Dimensions':selected.dimensions,
        'Silhouette':selected.silhouette_score.map(lambda x:f'{x:.4f}'),'Davies-Bouldin':selected.davies_bouldin_index.map(lambda x:f'{x:.4f}'),
        'Centroid distance':selected.centroid_distance.map(lambda x:f'{x:.4f}'),'SB/SW':selected.fisher_trace_ratio.map(lambda x:f'{x:.4f}')})
    table_dir=output/'tables';table_dir.mkdir(exist_ok=True)
    for name,frame in tables.items():frame.to_csv(table_dir/f'{name}.csv',index=False)
    # Detailed machine-readable tables are copied without changing the verified primary outputs.
    for name,source in [('final_metrics_full',RESULTS/'final_evaluation/model_comparison.csv'),('paired_statistics_full',RESULTS/'final_evaluation/statistical_comparison.csv'),
                        ('learning_curve_full',RESULTS/'task2/quick/steps/completed_runs.csv'),('pca_metrics_full',RESULTS/'task3/pca/pca_metrics.csv'),
                        ('tsne_metrics_full',RESULTS/'task3/tsne/embedding_metrics.csv'),('margin_metrics_full',RESULTS/'task3/margin_analysis/margin_metrics.csv'),
                        ('mcnemar_precision',RESULTS/'final_evaluation/mcnemar_numerical_precision.csv'),
                        ('saturation_diagnostic',RESULTS/'final_evaluation/probability_saturation_diagnostic.csv'),
                        ('strict_unseen_sensitivity',RESULTS/'final_evaluation/strict_unseen_sensitivity.csv')]:
        shutil.copyfile(source,table_dir/f'{name}.csv')
    meta=[('DatasetTable','dataset','Verified directory/CSV inventory; these counts do not establish identity disjointness.','tab:dataset','../dataset_audit.json'),
        ('LearningCurveTable','learning_curve','Task 2 quick validation results: seed 42, matched 100 updates, 200 validation images. One-seed SD is undefined.','tab:curve','../results/task2/quick/steps/completed_runs.csv'),
        ('FinalTestTable','final_test','Frozen historical test cohort: 20,000 images. Intervals are image-level bootstrap, not training-seed uncertainty.','tab:final','../results/final_evaluation/model_comparison.csv'),
        ('StatisticsTable','statistics','Historical paired accuracy contrasts. Raw floating underflow is not mathematical zero; precise tails are retained in the original outputs.','tab:stats','../results/final_evaluation/statistical_comparison.csv'),
        ('SliceTable','slice_fidelity','Validation fidelity of actual-head restrictions to the shared two-PC plane; these are not full boundaries.','tab:slice','../results/task3/decision_boundary/boundary_fidelity.csv'),
        ('MarginTable','margins','Original-logit margins on 4,000 validation images. Low confidence means maximum class probability below 0.6.','tab:margins','../results/task3/margin_analysis/margin_metrics.csv'),
        ('AblationPlanTable','ablation_plan','Preregistered OFAT configurations. No scientific ablation effect has been measured.','tab:ablation','../results/ablation/ablation_plan.json'),
        ('TimingTable','complexity_timing','Single local M1/MPS timing on 20,000 images; shared backbone is included in each standalone estimate.','tab:timing','../results/final_evaluation/model_comparison.csv'),
        ('SeparabilityTable','separability','Validation separability in original feature spaces. Silhouette uses 1,000 images; other metrics use 4,000. Cross-dimensional distances are not causal quality measures.','tab:separability','../results/task3/pca/pca_metrics.csv')]
    (output/'latex_tables.tex').write_text('% Generated from verified output files; see experiment_manifest.csv.\n'+''.join(latex_table(cmd,caption,tables[name],label,source) for cmd,name,caption,label,source in meta))
    return tables


def make_figures(data,output):
    figures=output/'figures';figures.mkdir(exist_ok=True);provenance=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name,source,description):
        fig.tight_layout();fig.savefig(figures/f'{name}.png',dpi=300,bbox_inches='tight')
        fig.savefig(figures/f'{name}.pdf',dpi=300,bbox_inches='tight');plt.close(fig)
        provenance.append(dict(figure=name,source=source,description=description))
    q=data['quick'].sort_values('size_per_class')
    for name,metric,ylabel,factor in [('learning_accuracy','validation_accuracy','Validation accuracy (%)',100),
          ('learning_auc','roc_auc','Validation ROC-AUC',1),('learning_f1','f1','Validation F1',1),
          ('learning_gap','generalization_gap','Train minus validation accuracy (pp)',100),('learning_time','training_seconds','Synchronized optimizer time (s)',1)]:
        fig,ax=plt.subplots(figsize=(6,4));ax.plot(q.size_per_class,q[metric]*factor,'o-',color='#0072B2')
        ax.set(xscale='log',xticks=q.size_per_class,xlabel='Training images per class (log scale)',ylabel=ylabel)
        ax.set_xticklabels(q.size_per_class);ax.grid(alpha=.25)
        fig.suptitle('Quick mode: one seed, matched optimizer updates')
        fig.text(.5,-.03,'No across-seed error bars: SD undefined for one seed.',ha='center',fontsize=8)
        save(fig,name,'task2/quick/steps/completed_runs.csv','Quick-only measured points; no full-size extrapolation.')
    fig,ax=plt.subplots(figsize=(6,4))
    ax.plot(q.size_per_class,q.training_loss,'o-',label='Train (selected head)');ax.plot(q.size_per_class,q.validation_loss,'s-',label='Validation (same head)')
    ax.set(xscale='log',xlabel='Training images per class (log scale)',ylabel='Mean binary cross-entropy',xticks=q.size_per_class)
    ax.set_xticklabels(q.size_per_class);ax.legend();ax.grid(alpha=.25)
    save(fig,'learning_losses','task2/quick/steps/completed_runs.csv','Same validation-selected checkpoint for train and validation.')
    marginal=pd.read_csv(RESULTS/'task2/quick/steps/marginal_improvements.csv')
    fig,ax=plt.subplots(figsize=(6,4));ax.plot(marginal.to_size,marginal.change_per_1000_additional_images_per_class,'o-')
    ax.axhline(0,c='grey',ls='--');ax.set(xscale='log',xlabel='Larger training size per class (log scale)',ylabel='Accuracy change (pp per 1,000 added images/class)')
    save(fig,'learning_marginal','task2/quick/steps/marginal_improvements.csv','Paired adjacent quick-size changes; not proof of a saturation law.')
    final=data['final'];fig,ax=plt.subplots(figsize=(6,4))
    ax.errorbar(final.model,final.accuracy*100,yerr=np.vstack([(final.accuracy-final.accuracy_ci95_low)*100,(final.accuracy_ci95_high-final.accuracy)*100]),fmt='o',capsize=5)
    ax.set(xlabel='Frozen historical model',ylabel='Test accuracy (%)',title='Paired stratified bootstrap 95% intervals');ax.grid(axis='y',alpha=.2)
    save(fig,'final_accuracy','final_evaluation/model_comparison.csv','Historical comparisons; image-level uncertainty, not controlled causal effects.')
    grid=np.load(RESULTS/'task3/decision_boundary/decision_grid.npz',allow_pickle=False)
    points=pd.read_csv(RESULTS/'task3/decision_boundary/reconstruction_predictions.csv')
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('real_fake',[COLORS[0],'white',COLORS[1]])
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharex=True,sharey=True)
    for ax,name in zip(axes,['train_500','train_500_loa']):
        probability=grid['p_real'][grid['models'].tolist().index(name)]
        im=ax.contourf(grid['pc1'],grid['pc2'],probability,levels=np.linspace(0,1,21),cmap=cmap,vmin=0,vmax=1,alpha=.65)
        if probability.min()<.5<probability.max():ax.contour(grid['pc1'],grid['pc2'],probability,levels=[.5],colors='black',linewidths=1.5)
        rows=points[points.model==name]
        for label in (0,1):
            subset=rows[rows.label==label];ax.scatter(subset.pc1,subset.pc2,s=4,c=COLORS[label],alpha=.25,rasterized=True)
        wrong=rows[rows.label!=rows.original_prediction];ax.scatter(wrong.pc1,wrong.pc2,marker='x',s=12,c='crimson',lw=.5,rasterized=True)
        variance=data['variance'].query("representation == 'backbone'").explained_variance_ratio.to_numpy()
        ax.set(xlabel=f'PC1 ({variance[0]*100:.2f}% training variance)',ylabel=f'PC2 ({variance[1]*100:.2f}% training variance)',title=('A: default, 500/class' if name=='train_500' else 'B: LOA, 500/class'))
        handles=[Line2D([],[],marker='o',ls='',color=COLORS[1],label='Real'),
                 Line2D([],[],marker='o',ls='',color=COLORS[0],label='Fake'),
                 Line2D([],[],marker='x',ls='',color='crimson',label='Original high-D error'),
                 Line2D([],[],color='black',label='P(real)=0.5 on plane')]
        ax.legend(handles=handles,loc='upper right',fontsize=7)
        fig.colorbar(im,ax=ax,label='P(real), reconstructed features')
    fig.suptitle('Two-dimensional restriction, not the complete decision boundary')
    save(fig,'pca_classifier_slice','task3/decision_boundary/decision_grid.npz;task3/decision_boundary/reconstruction_predictions.csv','Same PCA/grid/scale; x marks original high-dimensional errors.')
    coords=pd.read_csv(RESULTS/'task3/pca/pca_coordinates.csv');z=coords[coords.representation=='backbone']
    fig,ax=plt.subplots(figsize=(6,4.8))
    for label,name in [(1,'Real'),(0,'Fake')]:
        rows=z[z.label==label];ax.scatter(rows.pc1,rows.pc2,s=5,c=COLORS[label],alpha=.35,label=name,rasterized=True)
    v=data['variance'];v=v[v.representation=='backbone']
    ax.set(xlabel=f'PC1 ({v.iloc[0].explained_variance_ratio*100:.2f}% train variance)',ylabel=f'PC2 ({v.iloc[1].explained_variance_ratio*100:.2f}% train variance)',title='Shared frozen backbone; training-only PCA');ax.legend()
    save(fig,'pca_backbone','task3/pca/pca_coordinates.csv;task3/pca/pca_explained_variance.csv','No model-specific movement of fixed backbone coordinates.')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(v.component.iloc[:30],v.explained_variance_ratio.iloc[:30]*100,'o-',ms=3)
    axes[0].set(xlabel='Component',ylabel='Explained training variance (%)',title='Scree: first 30 components')
    axes[1].plot(v.component,v.cumulative_explained_variance*100);axes[1].axhline(95,c='grey',ls='--');axes[1].set(xscale='log',xlabel='Components (log scale)',ylabel='Cumulative training variance (%)')
    save(fig,'pca_variance','task3/pca/pca_explained_variance.csv','Complete fitted spectrum; no validation-fitted projection.')
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(perplexity,seed) in zip(axes.flat,[(p,s) for s in (42,123) for p in (15,30,50)]):
        name=f'backbone_perp{perplexity}_seed{seed}'
        values=np.load(RESULTS/'task3/tsne/embeddings'/f'{name}.npz',allow_pickle=False)
        for label in (0,1):
            mask=values['labels']==label;ax.scatter(*values['embedding'][mask].T,s=3,c=COLORS[label],alpha=.4,rasterized=True)
        ax.set(title=f'Perplexity {perplexity}; seed {seed}',xlabel='t-SNE 1 (arbitrary units)',ylabel='t-SNE 2 (arbitrary units)',xticks=[],yticks=[])
    axes.flat[0].legend(handles=[Line2D([],[],marker='o',ls='',color=COLORS[1],label='Real'),
                                Line2D([],[],marker='o',ls='',color=COLORS[0],label='Fake')],loc='upper right')
    fig.suptitle('Same 4,000 validation images; no global-distance or boundary claim')
    save(fig,'tsne_sensitivity','task3/tsne/embeddings/backbone_perp*_seed*.npz','Independent settings are not coordinate-aligned; each setting is shared across model comparisons.')
    margin=pd.read_csv(RESULTS/'task3/margin_analysis/sample_margins.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ('train_500','train_500_loa'):
        rows=margin[margin.model==name];ordered=np.sort(rows.signed_margin)
        axes[0].plot(ordered,np.arange(1,len(ordered)+1)/len(ordered),label=name)
        for correct,style in [(True,'-'),(False,'--')]:
            conf=np.sort(rows[rows.correct==correct].confidence)
            axes[1].plot(conf,np.arange(1,len(conf)+1)/len(conf),ls=style,label=f'{name}: '+('correct' if correct else 'incorrect'))
    axes[0].axvline(0,c='grey',ls=':');axes[0].set(xlabel='Original signed logit margin',ylabel='Empirical cumulative fraction');axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Maximum class probability (uncalibrated)',ylabel='Conditional cumulative fraction');axes[1].legend(fontsize=6)
    save(fig,'margin_confidence','task3/margin_analysis/sample_margins.csv','Validation-only actual logits, not inverse-sigmoid of saturated scores.')
    # Preserve already-verified complex panels as exact copies, with their numerical sources identified.
    for stem,source in [('hidden_pca',RESULTS/'task3/pca/figures/hidden_representations'),('final_confusions',RESULTS/'final_evaluation/confusion_matrices'),
                        ('final_roc',RESULTS/'final_evaluation/roc_curves'),('final_pr',RESULTS/'final_evaluation/pr_curves')]:
        for extension in ('.png','.pdf'):shutil.copyfile(source.with_suffix(extension),figures/(stem+extension))
        provenance.append(dict(figure=stem,source=str(source.relative_to(RESULTS)),description='Exact copy of verified publication artifact; underlying CSV/NPZ retained in source experiment.'))
    pd.DataFrame(provenance).to_csv(output/'figure_sources.csv',index=False)
    return provenance


def manifest(data,output):
    rows=[]
    def add(identifier,status,source,split='',model='',train='',valid='',test='',seeds='',notes=''):
        path=PROJECT/'experiments'/source
        rows.append(dict(experiment_id=identifier,status=status,evidence_path=source,sha256=sha256(path),split=split,model=model,
            train_images=train,validation_images=valid,test_images=test,seeds=seeds,notes=notes))
    add('dataset_inventory','verified_inventory','dataset_audit.json',notes='Full path/label inventory; later byte-overlap audit is separate.')
    add('legacy_LOA_search','historical_report_not_reproduced','../supervised_search_train_500_and_valid_50/experiment_resullts.txt',
        split='train/valid',notes='Winning flags used; unverified legacy score values omitted from measured-result tables.')
    for r in data['quick'].itertuples():
        add(f'task2_quick_{r.size_per_class}_seed{r.seed}','verified_completed','results/task2/quick/steps/completed_runs.csv',
            'train/valid',f'LOA-configured fresh head n={r.size_per_class}',int(r.total_training_images),int(r.validation_images),'',r.seed,
            f'{r.optimizer_steps} updates; {r.epochs:.3f} passes; one-seed SD undefined; checkpoint {r.best_head_sha256}')
    add('task2_full','planned_not_executed','configs/task2.yaml','train/valid',seeds='42;123;2026',notes='No full-grid numerical result exists.')
    add('pca','verified_completed','results/task3/pca/pca_metrics.csv','train-fit/valid-transform',train=4000,valid=4000,seeds=42,notes='Shared backbone PCA + six separate hidden PCA fits; silhouette subsample explicitly recorded.')
    for r in data['tsne'].itertuples():
        add(f'tsne_{r.representation}_p{r.perplexity:g}_s{r.seed}','verified_completed','results/task3/tsne/embedding_metrics.csv',
            'valid',r.representation,valid=int(r.n),seeds=int(r.seed),notes=f'Perplexity {r.perplexity:g}; {r.pre_PCA_components} train PCs; KL/local fidelity not classifier accuracy.')
    for r in data['fidelity'].itertuples():
        add(f'slice_{r.model}','verified_completed','results/task3/decision_boundary/boundary_fidelity.csv','valid',r.model,valid=int(r.n),notes='Actual head on two-PC affine restriction, not full decision boundary.')
    add('margins','verified_completed','results/task3/margin_analysis/margin_metrics.csv','valid',valid=4000,notes='Original pre-Sigmoid logits; uncalibrated scales differ by head.')
    for r in data['final'].itertuples():
        add(f'final_{r.model}','verified_historical_comparison','results/final_evaluation/model_comparison.csv','test',r.model,
            train='nominal '+str(2*int(r.nominal_training_images_per_class)),test=int(r.test_images),
            notes=f'Frozen threshold 0.5; historical seed/membership unknown; checkpoint {r.checkpoint_sha256}')
    add('paired_test_statistics','verified_completed','results/final_evaluation/statistical_comparison.csv','test',test=20000,seeds=2026,
        notes='2,000 paired class-stratified replicates; seed is bootstrap seed, not training seed.')
    add('strict_unseen_sensitivity','verified_completed','results/final_evaluation/strict_unseen_sensitivity.csv','test',test=19998,
        notes='Prospectively excludes two early pipeline-check examples.')
    add('controlled_OFAT','preregistered_not_scientifically_trained','results/ablation/ablation_plan.json','train/valid',seeds='42;123;2026',notes='Six configurations planned; no contribution effect sizes measured.')
    add('ablation_smoke','verified_smoke_not_research_result','results/ablation/smoke/verification.json','train/valid',train=16,valid=40,seeds=42,notes='Only four updates/configuration; excluded from research result tables.')
    add('Model_D','missing_verified_checkpoint','results/final_evaluation/unavailable_models.csv',notes='No full-training LOA numerical result.')
    add('GradCAM_Kepeng','missing_dependency','results/final_evaluation/frozen_protocol.json',notes='No local gradcam.py or identifiable results; no spatial interpretation invented.')
    pd.DataFrame(rows).to_csv(output/'experiment_manifest.csv',index=False)
    return rows


def context(data,tables):
    q=data['quick'].sort_values('size_per_class');f=data['final'].set_index('model')
    s=data['stats'];contrast=s[(s.reference=='A')&(s.new=='B')&(s.metric=='accuracy')].iloc[0]
    v=data['variance'];v=v[v.representation=='backbone']
    pca95=data['pca'][(data['pca'].representation=='backbone')&data['pca'].space.str.startswith('pca_95')].iloc[0]
    p=data['pca'].query("space=='original'").set_index('representation')
    return dict(dataset_table=md_table(tables['dataset']),curve_table=md_table(tables['learning_curve']),final_table=md_table(tables['final_test']),
        stats_table=md_table(tables['statistics']),slice_table=md_table(tables['slice_fidelity']),margin_table=md_table(tables['margins']),
        ablation_table=md_table(tables['ablation_plan']),timing_table=md_table(tables['complexity_timing']),separation_table=md_table(tables['separability']),
        quick_accuracy=' → '.join(f'{r.validation_accuracy*100:.2f}%' for r in q.itertuples()),
        quick_auc=' → '.join(f'{r.roc_auc:.4f}' for r in q.itertuples()),quick_f1=' → '.join(f'{r.f1:.4f}' for r in q.itertuples()),
        quick_loss=' → '.join(f'{r.validation_loss:.4f}' for r in q.itertuples()),
        quick_train_acc=' → '.join(f'{r.training_accuracy*100:.2f}%' for r in q.itertuples()),
        quick_gaps=' → '.join(f'{r.generalization_gap*100:.2f}' for r in q.itertuples()),
        quick_epochs=' / '.join(f'{r.epochs:.3f}' for r in q.itertuples()),
        c_accuracy=f"{f.loc['C','accuracy']*100:.3f}",c_auc=f"{f.loc['C','roc_auc']:.6f}",
        delta_pp=f'{contrast.accuracy_improvement_percentage_points:+.3f}',ci_low=f'{contrast.accuracy_improvement_ci95_low_pp:+.3f}',ci_high=f'{contrast.accuracy_improvement_ci95_high_pp:+.3f}',
        rer=f'{contrast.relative_error_reduction_percent:.3f}',pvalue=f'{contrast.mcnemar_holm_p:.6f}',
        a_bce=f"{f.loc['A','bce']:.4f}",b_bce=f"{f.loc['B','bce']:.4f}",
        pca2=f'{v.iloc[1].cumulative_explained_variance*100:.2f}',pca95=int(pca95.dimensions),
        baseline_silhouette=f"{p.loc['train_500_hidden','silhouette_score']:.4f}",loa_silhouette=f"{p.loc['train_500_loa_hidden','silhouette_score']:.4f}",
        tsne_trust_min=f"{data['task3']['backbone_trustworthiness_range'][0]:.4f}",tsne_trust_max=f"{data['task3']['backbone_trustworthiness_range'][1]:.4f}",
        pca50=f"{data['task3']['backbone_prePCA_training_variance']*100:.2f}",
        recon_mse=f"{data['task3']['reconstruction_mean_MSE']:.6f}",recon_l2=f"{data['task3']['reconstruction_mean_L2']:.4f}",
        param_reduction=f"{100*(1-f.loc['B','trainable_parameter_count']/f.loc['A','trainable_parameter_count']):.2f}",
        freeze_time=data['freeze']['frozen_utc'],table_count=len(tables))


def write_documents(data,tables,output,values):
    methodology=r'''# Methodology: supervised real versus AI-generated faces

## Problem statement, objectives and scope

We study binary classification of an input face image as dataset-labelled real or fake.
This is not identity recognition, demographic inference, or universal deepfake detection.
The objectives are (i) measure how available labelled training size affects a fixed
supervised head under a declared budget; (ii) inspect representations, original scores,
PCA restrictions and margins without mistaking plots for the complete classifier;
and (iii) evaluate validation-frozen historical checkpoints on a held-out test cohort.
No novel optimizer, architecture or state-of-the-art performance claim is made.

**Terminology correction:** this project implements **Lyrebird Optimization Algorithm**
(LOA), not Lion Optimization Algorithm. `search_supervised.py` explicitly calls
`pymetaheuristic.optimize(algorithm="loa_lyrebird", ...)`; the baseline paper also names
Lyrebird. Lion operators were neither implemented nor studied. The canonical algorithm
reference is [Dehghani et al.](https://doi.org/10.3390/biomimetics8060507).

## Baseline research paper and the professor-approved adaptation

Kalaimani, Kavitha, Chinnaiyan and Mylapalli (2024), *Optimally configured generative
adversarial networks to distinguish real and AI-generated human faces*, Signal, Image
and Video Processing 18:7921–7938, DOI [10.1007/s11760-024-03440-6](https://doi.org/10.1007/s11760-024-03440-6),
is supplied at the workspace root. Its methodology standardizes faces, extracts
ResNet50 features and describes alternating generator/discriminator training, with
LOA-based configuration. Its Kaggle/Runway data and evaluation protocol are not
established as the current dataset/protocol. The paper alternates language about
weight optimization and hyperparameter optimization; the current code unambiguously
uses outer hyperparameter search and inner Adam weight updates. Paper equations also
contain sign/objective inconsistencies documented in PROJECT_AUDIT.md. We use standard
BCE rather than copying inconsistent expressions. Paper performance percentages are
not inserted into our measured-result tables or directly ranked against our scores.

The professor-approved project removes the trainable generator and adversarial game.
Pre-existing fake images are ordinary supervised negatives. A frozen ImageNet ResNet50
maps an image to a feature vector and a trainable MLP estimates P(real). Thus this is
an adaptation, not an exact GAN reproduction. The paper's conceptual GAN objective,
$\min_G\max_D E_{x\sim p_r}\log D(x)+E_z\log(1-D(G(z)))$, includes a generator distribution
that our supervised objective does not optimize. Neither GAN convergence nor generator
quality is an experimental outcome here. See REFERENCES.md for verified bibliographic sources.

## Dataset and label provenance

@@dataset_table@@

Source: `../dataset_audit.json`. Directory counts agree with train/valid/test CSV paths
and labels; the audit found no missing/unlisted paths, duplicate CSV paths or
cross-split original-source-path overlap. Fake=0, real=1; every prediction means P(real).
The supplied metadata points to historical FFHQ/Flickr and generated-face source paths;
those external origins were not independently revalidated here. Dataset labels are
accepted as supplied, not forensic proof for individual images. There is no demographic
annotation audit, identity-disjointness guarantee or cross-generator test.

Final evaluation's SHA256 audit compared all train/validation files with the official
test files and found no exact-byte overlaps (see `../results/final_evaluation/leakage_audit.json`).
This does not rule out near duplicates or repeated identities. Two test examples had
been inspected during the original pipeline smoke check; this is disclosed, not erased.
A prospectively fixed sensitivity excludes those examples. Later training, selection
and representation fitting used train/validation, not test.

## Frozen feature extractor and exact classifier representations

Let $x$ be RGB image data and $z=\phi(x)\in\mathbb R^{2048}$. We use
`ResNet50_Weights.IMAGENET1K_V2`: bilinear resize to shorter side 232, centre crop to
224×224, conversion to [0,1] and ImageNet channel normalization. ResNet50's classifier
is replaced with Identity, yielding global-average-pooled features. All extractor
parameters are frozen and every module is eval; BatchNorm statistics do not adapt.
No stochastic augmentation appears in the original source. One float32 vector/image
therefore preserves this deterministic input procedure. Cached features are not
standardized/whitened before the original discriminator. Source: `common.py`,
`supervised.py`, cache metadata and parity checks. [He et al.](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
provides the underlying residual-network architecture, not our measured results.

For layers $h_0=z$, $h_l=\max(a_l,0)+0.2\min(a_l,0)$ with
$a_l=W_lh_{l-1}+b_l$, the output logit is $s=w^Th_L+b$ and
$D(z)=\sigma(s)=1/(1+e^{-s})$. Real is predicted iff $D(z)\ge0.5$, equivalently
$s\ge0$ in exact arithmetic. Original/default heads use widths [512,256]; the
LOA winner uses [128]. Hidden analysis takes $h_L$, **after** the last LeakyReLU and
**before** the scalar output Linear layer. Split-forward tests reproduce the ordinary
head output. Raw state dictionaries are loaded strictly; hidden widths are recovered
from tensor shapes, not assumed identical. Head-only checkpoints do not encode the
historical backbone, optimizer, membership or random seed.

## Binary cross-entropy and optimization

For $y\in\{0,1\}$ and $p=D(\phi(x))$, the Bernoulli likelihood is
$p^y(1-p)^{1-y}$. Its negative logarithm is
$\ell(y,p)=-y\log p-(1-y)\log(1-p)$.
The original supervised loop uses separate real/fake batches and
$L=\tfrac12[\operatorname{mean}_{r}(-\log p)+\operatorname{mean}_{f}(-\log(1-p))]$.
This equals ordinary image-mean BCE on a balanced combined batch. With a logit,
$\ell(y,s)=\log(1+e^s)-ys=\max(s,0)-ys+\log(1+e^{-|s|})$.
Differentiation gives $\partial\ell/\partial s=\sigma(s)-y$.
Only head parameters receive Adam updates; the feature extractor is not fine-tuned.

For compatibility, the actual training/evaluation pipeline retains Sigmoid+BCELoss;
it does not retroactively replace historical evaluation with logit BCE. Final BCE
uses float64 CPU values of the saved float32 probabilities and the legacy log clamp
at −100. Incorrect exact 0/1 probabilities therefore make large finite contributions.
This numerical convention must accompany BCE comparisons. Stable logit BCE is a
mathematical explanation/future improvement, not a secretly substituted metric.

## LOA as actually called, and evidence limits

The wrapper maps a continuous candidate $(\log_{10}\eta,b,d,a,\lambda)$ to a learning
rate and rounded indices for batch, depth, width scale and decay. Bounds/categories:
LR [5e-5,1.6e-3]; batch/class {32,64,128,256}; depths {1,2,3,4}; width scales
{0.25,0.5,1,2} applied to the truncated profile [512,256,128,64]; decay
{0,1e-5,1e-4,1e-3,1e-2}. LR is rounded to four significant figures. Duplicate decoded
configurations are cached. The objective is $\hat\theta=\arg\min_\theta L_{val}(\theta)$,
not maximum accuracy or a direct search of every neural-network weight. A default
configuration is evaluated first. The call fixes population 4 and seed 42. The
historical console command used 5 LOA steps and 1,000 inner optimizer updates with
500 train/class and 50 validation/class; validation inference batch is separately 64.
The recorded winner is LR 6.558e-5, batch/class 32, widths [128], decay 1e-5;
Adam betas remain (0.5,0.999). Baseline source defaults are LR 2e-4, batch/class 64,
widths [512,256], decay 0. The historical environment export lists pymetaheuristic7.4.3;
that engine was not installed/re-executed in the Mac environment. Library-internal
escape/hiding updates are delegated, not locally reimplemented or independently
verified. No Lion mechanism or added optimizer mechanism is inferred.

Legacy console score values are historical reports and are deliberately excluded
from verified numerical-result tables. The log verifies which flags were reported;
checkpoint shapes verify architecture, not every training argument. A fixed update
budget with different batch sizes also changes processed-example counts. The planned
matched ablations address this transparently, with a separate epoch sensitivity.

## Task 2: nested learning curves

For class $c$ and seed $r$, generate one shuffled ordering $\pi_{c,r}$ of original
training IDs. Set $S_{n,r}=\pi_{0,r}[1:n]\cup\pi_{1,r}[1:n]$; then
$S_{n,r}\subseteq S_{m,r}$ for $n<m$ and sampling is balanced without replacement.
A fresh head is initialized for every size/seed; matching architectures share the
same seeded initialization across sizes. The frozen extractor, LR, optimizer, widths,
batch/class and decay remain fixed to the LOA configuration. Validation membership
is fixed across all quick runs. The learning curve at budget $T$ is
$\hat g_T(n)=R_{val}(A(S_{n,r};T))$, not a curve assuming every model has converged.
Across completed seeds, report $\bar g(n)=R^{-1}\sum_rg_r(n)$ and sample SD
$\sqrt{\sum_r(g_r-\bar g)^2/(R-1)}$; with one seed SD is undefined.

Only quick sizes 50/100/500, seed 42, 100 updates, 200 validation images have scientific
results. Validation checks every 25 updates choose minimum BCE, earliest tie. Epochs
and examples are also recorded; retained partial batches mean matched updates do not
exactly match processed examples. Full sizes through the available balanced split,
three seeds and longer matched-step/matched-epoch budgets are implemented but unrun.
Memmapped float32 features are content/version/weight/transform keyed; direct-vs-cache
parity and resumable states were tested. Timings include cold/resume overhead and are
not clean complexity scaling measurements.

## PCA, separability and t-SNE

For training matrix $X$, centre with $\mu=N_{tr}^{-1}\sum_iX_i$ and form
$\Sigma=(X-\mu)^T(X-\mu)/(N_{tr}-1)$. The eigendecomposition
$\Sigma=V\Lambda V^T$ orders $\lambda_1\ge\cdots\ge0$. Maximizing projected variance
under $v^Tv=1$ yields $\Sigma v=\lambda v$ via a Lagrange multiplier. Coordinates
are $u_k=V_k^T(z-\mu)$; explained variance is
$EVR_j=\lambda_j/\sum_l\lambda_l$, with cumulative sum over retained components.
PCA means/axes are fitted on training only; validation is transformed. Backbone
comparisons share one PCA and bitwise-identical coordinates. Different hidden spaces
receive separate PCA and are not coordinate-aligned, even when dimensions match.
Raw features are retained for quantitative analysis, not replaced by two PCs.

For class means $\mu_c$ and global mean $\mu$, $S_W=\sum_c\sum_{i:y_i=c}\|z_i-\mu_c\|^2$,
$S_B=\sum_cn_c\|\mu_c-\mu\|^2$, and the Fisher-style trace ratio is $S_B/S_W$.
Centroid distance is $\|\mu_1-\mu_0\|$. Silhouette is
$(b_i-a_i)/\max(a_i,b_i)$, using within-class and nearest-other-class mean distances;
Davies–Bouldin averages the worst $(s_c+s_d)/\|\mu_c-\mu_d\|$ ratio. These are descriptive
Euclidean summaries, not classifier margins or causal optimizer scores. Raw distances
across different dimensions/scales cannot be ranked as isolated LOA benefits.

In t-SNE, neighbourhood affinities $p_{j|i}\propto\exp(-\|x_i-x_j\|^2/(2\sigma_i^2))$
and symmetric $p_{ij}$ are matched to $q_{ij}\propto(1+\|u_i-u_j\|^2)^{-1}$ by minimizing
$\sum_{ij}p_{ij}\log(p_{ij}/q_{ij})$. Perplexity controls effective neighbourhood size.
Our implementation uses up to50 training-fitted PCs and fits t-SNE only on the fixed
validation subset. Backbone perplexities15/30/50 and seeds 42/123 are examined; each
setting is shared across model-colour comparisons. Six hidden views use 30/42 by
default. No classifier is selected using visual appearance. sklearn t-SNE runs on CPU.
Global distances, densities and orientations are unreliable, and there is no ordinary
inverse or out-of-sample transform. See [van der Maaten and Hinton](https://www.jmlr.org/papers/v9/vandermaaten08a.html).

## Actual decision restrictions and signed margins

The complete decision boundary is $\{z:D(z)=0.5\}$. Define
$\hat z=\mu+V_2u$ with omitted centred coordinates zero. We evaluate
$f(u)=D(\mu+V_2u)$ using the **actual trained head** and PCA.inverse_transform, on a
common grid with common limits and probability scale. The 0.5 contour is a genuine
restriction to one affine plane, not the complete high-dimensional boundary or a
surrogate. Overlaid crosses denote original high-D errors, not necessarily slice
errors. Fidelity is measured by prediction agreement and mean $|D(z)-D(\hat z)|$;
reconstruction MSE is $\|z-\hat z\|^2/d$. Inverse PCA does not reconstruct a face image
or guarantee on-manifold/nonnegative pooled features. No t-SNE boundary is drawn.

With $t=2y-1\in\{-1,+1\}$, the signed logit margin is $m=t\,s(z)$. Negative margins
are strict wrong-side predictions; exact zero ties are counted separately because
p≥0.5 predicts real. Original output logits are extracted before Sigmoid, never by
inverting clipped probabilities. Confidence is $\max(p,1-p)$; low confidence means
less than 0.6, equivalently $|s|<\log(0.6/0.4)$ at that cutoff. This is uncalibrated
model certainty; raw logit scales differ between heads.

## Frozen final evaluation and metrics

The protocol was frozen at @@freeze_time@@ using training/validation evidence only.
A/B/C are the three pre-reviewed historical candidates; C is primary by minimum
validation BCE. There was no unreviewed per-epoch sweep or test-driven threshold change.
A/B have nominal 500/class and C nominal full training, but IDs/seeds/optimizer arguments
are not recoverable from their head-only states. Inferred updates differ. Model D is
not available. The official20,000-image test set is used identically for every head;
the predeclared sensitivity excludes the two early pipeline examples.

Real is positive. Accuracy=(TP+TN)/N; recall=TP/(TP+FN); specificity=TN/(TN+FP);
precision=TP/(TP+FP); F1=2TP/(2TP+FP+FN); balanced accuracy=(recall+specificity)/2.
ROC-AUC is the probability a positive score exceeds a negative, with half-credit ties.
PR-AUC is trapezoidal precision–recall area, distinct from separately saved average
precision and dependent on class prevalence. Undefined precision uses the implemented
zero-division convention0. Confusion order is [fake,real] for rows(actual)/columns(predicted).

The paired class-stratified bootstrap resamples image IDs within each true class,
using identical weights for every model. Percentile quantiles at.025/.975 give
pointwise95% intervals for metrics and paired differences. This conditions on fixed
models/prevalence, not training-seed variation. With discordant correctness counts
$b,c$, exact two-sided McNemar is $\min[1,2P\{Bin(b+c,1/2)\le\min(b,c)\}]$ (including
zero-discordance handling). Holm adjusts three predeclared accuracy tests: for ordered
p-values, adjusted $p_{(i)}=\min[1,\max_{j\le i}(m-j+1)p_{(j)}]$. It does not convert
all reported metric intervals into simultaneous intervals. Log-space binomial tails
avoid representing extremely small p-values as mathematical zero.

An accuracy change is $100(a_{new}-a_{ref})$ percentage points. Relative error reduction
is $100[(1-a_{ref})-(1-a_{new})]/(1-a_{ref})$, undefined for a perfect reference.
Non-significance is not equivalence/non-inferiority. Inference timing includes shared
backbone plus head per standalone estimate and excludes decoding/warmup/statistics;
head parameters count those trainable during training, not enabled inference gradients.

## Controlled ablation status

@@ablation_table@@

This is a **plan**, not an ablation result. The six variants and seeds are registered
before the current historical test, with 500/class, matched 5000 updates, fixed validation
membership, same-seed initialization within architecture, and minimum-BCE checkpoints.
A matched 100-epoch sensitivity is separate. OFAT cannot identify interactions/additive
causal shares. Tiny 4-update smoke runs verify code only and are excluded from measured
findings. Scientific training requires an explicit approved budget; Colab YAML/launcher
is supplied. New configuration comparisons must first use validation, then a separately
frozen non-adaptive test protocol. Existing test scores must not redesign the plan.
'''
    results=r'''# Verified results

## Evidence policy

Only existing verified experiment files supply measured numbers. Every table/figure
has source paths and hashes in experiment_manifest.csv, source_manifest.csv and
figure_sources.csv. Historical console scores are not promoted to reproduced results.
Paper percentages, simulated learning-curve extensions, scientific ablation estimates
and Model D scores are absent. Configuration values and planned budgets are labelled
as such. No new training, feature extraction or test inference is run by report generation.

## Dataset and task scope

@@dataset_table@@

Inventory: `../dataset_audit.json`. Final exact-byte train/valid–test overlap was zero;
identity/perceptual overlap remains unknown. The supplied baseline paper uses a
not-established-equivalent dataset and GAN protocol; no direct percentage ranking
against its published performance is justified.

## Task 2 — only the completed quick study

@@curve_table@@

Source: `../results/task2/quick/steps/completed_runs.csv`. These are three LOA-configured
fresh heads, seed 42, 100 matched optimizer updates and a fixed 200-image validation set.
They are NOT the historical A/B/C checkpoints. Validation accuracy was @@quick_accuracy@@;
ROC-AUC @@quick_auc@@; F1 @@quick_f1@@. Training accuracy decreased @@quick_train_acc@@.
Accuracy gaps narrowed @@quick_gaps@@ percentage points. Training exposure was
@@quick_epochs@@ epochs/passes, reflecting the matched-update protocol. Validation BCE
was @@quick_loss@@ and therefore non-monotonic. Accuracy did improve in these three
runs, but neither universal monotonicity nor an asymptotic law is established.

One completed seed means the mean equals the observation and sample SD is undefined.
No zero error bars or fabricated three-seed means are plotted. The full-size grid,
three-seed uncertainty and longer epoch sensitivity remain unexecuted. Training-time
plots include startup/resume/kernel overhead; they do not establish intrinsic size scaling.
Figures: [accuracy](figures/learning_accuracy.pdf), [losses](figures/learning_losses.pdf),
[ROC-AUC](figures/learning_auc.pdf), [F1](figures/learning_f1.pdf),
[gap](figures/learning_gap.pdf), [time](figures/learning_time.pdf),
[marginal changes](figures/learning_marginal.pdf).

## PCA/hidden representations — validation, not final test

@@separation_table@@

Source: `../results/task3/pca/pca_metrics.csv`. PCA fits 4000 training images and
transforms4000 shared validation images. The first two backbone PCs explain @@pca2@@%
of training variance; @@pca95@@ PCs retain 95%. Shared backbone coordinates are identical
for all heads. Separate hidden PCA is required for256-D baseline and128-D LOA activations;
axes/scales are not aligned. Original hidden silhouette is @@baseline_silhouette@@ versus
@@loa_silhouette@@, so stronger global Euclidean clustering after LOA is not supported
by this historical comparison. Different dimensions/scales also prevent naive raw-distance
causal claims. Silhouette uses 1000 balanced samples; other metrics use 4000.
Figures: [shared backbone](figures/pca_backbone.pdf), [variance](figures/pca_variance.pdf),
[hidden spaces](figures/hidden_pca.pdf).

## t-SNE sensitivity and actual decision restrictions

The completed study has12 fits: six shared-backbone combinations (perplexities15/30/50,
seeds 42/123) and six separate hidden fits at 30/42. Pre-PCA50 retains @@pca50@@% of backbone
training variance. Backbone trustworthiness spans @@tsne_trust_min@@–@@tsne_trust_max@@
on a fixed 500-image sample, not the full4000-image neighbourhood population.
No global geometry, inverse, boundary or classifier-ranking claim follows from it.
The [six-panel sensitivity figure](figures/tsne_sensitivity.pdf) shows existing coordinates;
no synthetic points or model-specific backbone embeddings were generated.

@@slice_table@@

Source: `../results/task3/decision_boundary/boundary_fidelity.csv`. Only @@pca2@@%
training variance lies in the plane. Mean feature MSE is @@recon_mse@@ and mean L2 error
@@recon_l2@@. Historical original/reconstructed agreement is only about half, despite
much stronger original classification. Reconstructed probability differences are large.
Thus the [actual-head slice](figures/pca_classifier_slice.pdf) is a restricted function,
not a valid replacement for the full decision boundary. Some inverse-PCA features lie
off the nonnegative pooled-feature manifold. Crosses mark original high-D errors.

@@margin_table@@

Source: `../results/task3/margin_analysis/margin_metrics.csv`. These are original-logit
validation margins; confidence is uncalibrated. The [margin/confidence distributions](figures/margin_confidence.pdf)
show different scales and error confidence, not causal effects or new test margins.

## Final held-out historical comparison

@@final_table@@

A=default nominal 500/class, B=LOA nominal 500/class, C=default nominal full split.
C was chosen by validation before test and achieved @@c_accuracy@@% test accuracy and
@@c_auc@@ ROC-AUC. These results do not reproduce the paper's GAN experiment.
Model D has no verified trained checkpoint and no result. Detailed precision, recall,
specificity, balanced accuracy, confusion counts, PR-AUC/BCE, timing and parameter counts
are in [the full table](tables/final_metrics_full.csv). All models used identical20,000
images with real-positive threshold 0.5; the predeclared19998-image exposure sensitivity
is retained in the original outputs.

@@stats_table@@

B−A is @@delta_pp@@pp,95% paired CI[@@ci_low@@,@@ci_high@@]pp, with @@rer@@% relative
error reduction and Holm McNemar p=@@pvalue@@. The interval includes zero: no accuracy
improvement is established at.05, and no formal equivalence/non-inferiority test was
registered. Ranking/BCE differences have separate pointwise intervals; these do not
constitute a global multiple-metric significance claim. B's legacy BCE is @@b_bce@@,
versus A's @@a_bce@@. Numerical saturation/log-clamping is explicitly part of that metric.
Statistical contrasts are historical, not causal ablation or pure dataset-size effects.
Figures: [accuracy intervals](figures/final_accuracy.pdf), [confusions](figures/final_confusions.pdf),
[ROC](figures/final_roc.pdf), [PR](figures/final_pr.pdf).

@@timing_table@@

B has @@param_reduction@@% fewer head parameters, but the shared frozen backbone
dominates full inference time. Timing is a single M1/MPS run, not an A100 benchmark.
No scientific OFAT ablation effects were measured; see the planned configuration table
in METHODOLOGY.md and the budget-gated launcher. Grad-CAM/Kepeng findings are missing,
so no spatial facial-region explanation is invented.
'''
    discussion=r'''# Discussion, validity and future work

## Interpretation supported by completed measurements

The defensible contribution is an auditable supervised adaptation and an experimental
pipeline, not a novel GAN or optimizer. The quick learning curve increases in accuracy
(@@quick_accuracy@@) while its BCE is non-monotonic (@@quick_loss@@). More data can
change exposure, optimization, confidence and sampling difficulty under fixed updates.
These three single-seed points support a limited observed trend, not a general rule,
a reliable saturation curve, or variance estimates across training seeds. Marginal
per-added-image changes do not establish diminishing returns from this small grid.

Frozen backbone vectors and their common projections cannot move under LOA. The heads
change high-dimensional activations, probabilities and some decisions. Global hidden
silhouette changes from @@baseline_silhouette@@ to @@loa_silhouette@@ while small accuracy
changes can go the other way. Local/global geometry summaries do not define the learned
classifier or calibrated uncertainty. PCA retains only @@pca2@@% variance in 2D; actual
classifier restrictions show poor fidelity. t-SNE can preserve neighbourhoods reasonably
without preserving global class geometry or providing an inverse. A visually attractive
embedding is not a decision-boundary or generalization proof.

The final test comparison is strongest as a **fixed historical checkpoint evaluation**.
B−A accuracy is @@delta_pp@@pp with CI[@@ci_low@@,@@ci_high@@]pp and p=@@pvalue@@.
The small descriptive @@rer@@% relative error reduction does not establish an accuracy
benefit. No-effect, equivalence and non-inferiority are different claims; the latter two
were not tested. Lower BCE and slightly different rank metrics ask different questions,
with pointwise—not simultaneous—intervals. The baseline's exact-probability saturation
amplifies legacy BCE; stable logit BCE was not retroactively substituted.

C's @@c_accuracy@@% accuracy does not isolate training size: historical seeds, membership,
optimizer settings and update counts are unmatched/unrecoverable. No hyperparameter's
causal contribution can be estimated from A/B alone. Model D and controlled OFAT results
are absent, not negative findings. The preregistered reruns, not narrative assumptions,
are needed to distinguish LR/batch/decay/architecture effects and interactions.

## Threats to validity

1. **Internal validity:** legacy provenance is incomplete; different architectures and
   budgets confound historical comparisons. Source default hyperparameters do not prove
   the exact CLI arguments used to train a checkpoint. Head-only states omit the backbone.
2. **Selection bias:** prior LOA repeatedly used a small validation subset; later checkpoint
   selection also uses validation. PCA fitting is train-only, but that cannot undo prior
   selection bias. Only the final fixed cohort is evaluated prospectively on test.
3. **Prior exposure:** two test examples were inspected during initial pipeline checks.
   This is disclosed and a prespecified exclusion sensitivity is supplied; the test is
   not falsely described as wholly unseen at every prior moment.
4. **Statistical validity:** paired image bootstrap assumes adequate image independence,
   fixes balanced prevalence and excludes training-seed variation. Exact byte overlap is
   absent, but identity/perceptual correlation and pretrained ImageNet overlap are unknown.
   Holm covers three accuracy tests only; other metric intervals are pointwise. Extremely
   small exact p-values require log-space representation, not literal mathematical zero.
5. **Measurement validity:** sigmoid saturation/log-clamping affects BCE; raw logit scales
   and confidence are uncalibrated. Timing includes specified components, warmup/resume
   effects and local hardware, so complexity/speed conclusions are limited.
6. **Construct validity:** generated-versus-real labels are dataset-provided. There is no
   identity recognition, demographic fairness audit, fraud-risk estimate or validation
   on arbitrary modern generators/compression pipelines.
7. **Visualization validity:** different hidden PCA/t-SNE fits are not aligned. PCA favours
   variance rather than class signal; pre-PCA discards dimensions before t-SNE. t-SNE
   cluster distances/areas are unreliable. Inverse-PCA features can be off-manifold.
   The plane is not the complete classifier boundary; no t-SNE boundary or surrogate was used.
8. **External validity:** the paper's dataset/GAN protocol differs, so no direct percentage
   competition or reproduction claim is defensible. Single-dataset, balanced-test scores
   do not determine performance under changing prevalence or distribution shift.
9. **Completion validity:** full Task 2 sizes/three seeds/longer sensitivity, scientific
   controlled ablations, Model D and remote A100 execution remain incomplete. Smoke
   outcomes, registered budgets and bootstrap/embedding seeds are not completed training
   replications. No figures interpolate fictitious full experiments.
10. **Missing explanation dependency:** no gradcam.py or identifiable Kepeng results exist
    locally. Global features/margins cannot substitute for validated spatial heat maps;
    no claims about eye/mouth/background attention are made.

## Conclusions and prioritized future work

A frozen ResNet50/MLP adaptation can be measured reproducibly with strict state loading,
verified labels, nested training subsets, reusable feature caches and predeclared test
statistics. The completed quick study and geometric analysis reveal budget dependence,
projection information loss and the danger of attributing fixed-backbone changes to LOA.
Historical Model C is strong on this test cohort; B's small accuracy difference from A
is inconclusive. These are project findings, not a new state-of-the-art claim.

Next: obtain an explicit execution budget; complete the registered size grid and three
training seeds; compare matched-update with matched-epoch budgets; execute all fixed
OFAT configurations on identical IDs/seeds, report all validation results, and freeze
any future non-adaptive confirmation before test use. Train/validate a genuine full-data
LOA Model D only if budgeted. If redesigning after inspecting current test results,
prefer a fresh independent corpus. Then evaluate generator/domain shift, image corruption,
identity-aware uncertainty and calibration (including stable logit losses in a newly
specified protocol). Obtain Kepeng's actual Grad-CAM code/results before integrating
spatial explanations. No missing experiment or dependency is silently filled in.
'''
    contribution=r'''# Contribution summary: assigned Tasks 2 and 3

This statement describes artifacts implemented in the shared workspace. It does not
assert sole authorship of the teammates' model/search code, paper or dataset. Human
contributors should review names/attribution before submission. The original scripts,
checkpoints and data were preserved. These are engineering/research-assistance tasks,
not a claimed novel optimizer or architecture.

## Task 2 — completed implementation and bounded experiment

Implemented deterministic balanced nested class prefixes, fresh same-seed head
initialization, configurable size/seed grids, matched-step/epoch protocols, fixed
validation selection, cached exact ResNet50 vectors, checksum/recipe invalidation,
CPU/MPS/CUDA selection, disk-backed arrays and resumable extraction/optimizer state.
Verified cache/direct scores, labels, membership separation, initialization and metrics.
Executed only quick sizes 50/100/500, seed 42, 100 updates, fixed 200 validation images;
produced measured curves, losses, gaps, timing/marginal tables and a portable notebook.
Observed accuracy @@quick_accuracy@@ and non-monotonic loss @@quick_loss@@; one-seed
SD is undefined. The full grid/three-seed scientific experiment was NOT completed.

## Task 3 Part A — completed configured PCA analysis

Reused frozen features, exact output-input hidden activations and strict-compatible
historical plus Task 2 heads. Fitted PCA on 4000 training images and transformed 4000
fixed validation images; shared backbone coordinates are identical across models.
Saved original arrays/IDs/predictions/confidence and model-specific hidden projections,
full variance spectra, centroid/scatter and sampled silhouette metrics. Two backbone
PCs retain @@pca2@@%; @@pca95@@ retain 95%. Explained why2D separation is not the
actual high-dimensional classifier and why separate hidden axes cannot be aligned.

## Task 3 Part B — completed configured decision analysis

Ran 12 t-SNE embeddings (six backbone settings plus six default hidden views), reusing
each shared embedding for all prediction/confidence/error overlays. Implemented the
actual discriminator on a common two-PC affine grid, evaluated reconstruction fidelity,
and extracted original pre-Sigmoid signed margins. The configured4000-image slice has
poor agreement with the original historical models; no t-SNE boundary, inverse or
unlabelled surrogate is presented as the actual classifier. Saved all numeric evidence
and publication figures, with an executed portable notebook and focused tests.

## Supporting final evaluation and reporting

Prepared a validation-only protocol freeze, fixed historical A/B/C test inference,
paired class-stratified confidence intervals, exact McNemar/Holm contrasts, parameter
counts/timing and an exact-byte audit. Registered but did not scientifically train
controlled OFAT models. Organized a verifiable report package from existing outputs.
The reporting task performs no new model fitting, test inference or data copying.

## Incomplete work and missing dependencies

- Full-size/three-seed Task 2 learning curves and scientific epoch sensitivity.
- Controlled LR/batch/decay/architecture effects; only tiny pipeline smoke checks exist.
- A verified full-training LOA Model D and any claim about its performance.
- Remote Colab/A100/Drive execution tests (local notebook execution was verified).
- Kepeng's gradcam.py/validated spatial findings; identity/fairness/domain-shift audits.
- Exact historical optimizer/seed/membership/backbone provenance beyond what raw states
  and supplied logs establish. Do not substitute source defaults for missing facts.
'''
    for name,text in [('METHODOLOGY.md',methodology),('RESULTS.md',results),('DISCUSSION.md',discussion),('CONTRIBUTION_TASK2_TASK3.md',contribution)]:
        (output/name).write_text(fill(text,values))


def references(output):
    refs=[
        ('paper','G. Kalaimani, G. Kavitha, Selvan Chinnaiyan, and Srikanth Mylapalli','Optimally configured generative adversarial networks to distinguish real and AI-generated human faces','Signal, Image and Video Processing 18, 7921--7938 (2024)','https://doi.org/10.1007/s11760-024-03440-6'),
        ('resnet','Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun','Deep Residual Learning for Image Recognition','CVPR, 770--778 (2016)','https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html'),
        ('loa','Mohammad Dehghani, Gulnara Bektemyssova, Zeinab Montazeri, Galymzhan Shaikemelev, Om Parkash Malik, and Gaurav Dhiman','Lyrebird Optimization Algorithm: A New Bio-Inspired Metaheuristic Algorithm for Solving Optimization Problems','Biomimetics 8(6), 507 (2023)','https://doi.org/10.3390/biomimetics8060507'),
        ('tsne','Laurens van der Maaten and Geoffrey Hinton','Visualizing Data using t-SNE','Journal of Machine Learning Research 9(86), 2579--2605 (2008)','https://www.jmlr.org/papers/v9/vandermaaten08a.html'),
        ('bootstrap','Bradley Efron','Bootstrap Methods: Another Look at the Jackknife','The Annals of Statistics 7(1), 1--26 (1979)','https://doi.org/10.1214/aos/1176344552'),
        ('mcnemar','Quinn McNemar','Note on the sampling error of the difference between correlated proportions or percentages','Psychometrika 12, 153--157 (1947)','https://doi.org/10.1007/BF02295996'),
        ('holm','Sture Holm','A Simple Sequentially Rejective Multiple Test Procedure','Scandinavian Journal of Statistics 6(2), 65--70 (1979)','https://www.jstor.org/stable/4615733')]
    (output/'REFERENCES.md').write_text('# References and attribution\n\nBibliographic metadata checked against the supplied paper and original publication/author records.\nThese citations support methods, not unverified project scores. No external performance\npercentages are used in measured tables.\n\n'+'\n\n'.join(f'- {authors}. **{title}**. {venue}. [Primary publication]({url}).' for _,authors,title,venue,url in refs)+
        '\n\nLocal implementation/evidence references: supervised.py; search_supervised.py;\nexperiment_manifest.csv; source_manifest.csv; figure_sources.csv; and the archived\nprotocol/verification outputs. The historical environment export is a record, not an\nindependently rerun library implementation. No Lion-optimizer citation is attached to\ncode that calls Lyrebird.\n')
    return '\n'.join(r'\bibitem{'+key+'} '+tex_escape(authors)+'. '+tex_escape(title)+'. '+tex_escape(venue)+'. '+r'\url{'+url+'}.' for key,authors,title,venue,url in refs)


def latex_report(output,values,bibliography):
    text=r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref,array}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}
\setlength{\emergencystretch}{3em}
\input{latex_tables.tex}
\title{COMP 6701: Supervised Real versus AI-Generated Face Classification\\\large Research progress and verified results}
\author{Project team\\\small Author names and contribution attribution to be confirmed by the team}
\date{Fall 2026}
\begin{document}
\maketitle
\begin{abstract}
We adapt a GAN-oriented baseline into professor-approved supervised discriminator-only
classification using frozen ResNet50 features and a trainable MLP. The completed study
contains a bounded single-seed learning curve, training-only PCA and nonlinear
visualizations, actual-head PCA restrictions and logit margins, and a frozen historical
test evaluation. Model C achieved @@c_accuracy@@\% test accuracy. The nominal 500-per-class
LOA versus default accuracy difference was @@delta_pp@@ percentage points with paired
95\% interval [@@ci_low@@,@@ci_high@@] and adjusted McNemar p=@@pvalue@@. Historical
confounding prevents causal attribution. Full learning-curve replications, controlled
ablations and full-data LOA remain unexecuted. No exact adversarial reproduction,
novel optimizer or cross-dataset performance superiority is claimed.
\end{abstract}
\tableofcontents
\section{Problem and objectives}
The task predicts dataset-labelled real/fake faces, not identity, protected attributes
or arbitrary fraud risk. Research questions concern training size under fixed budgets,
what frozen versus learned representations show, fidelity of low-dimensional decision
views, and validation-frozen held-out performance. Engineering objectives include
strict checkpoint compatibility, reproducible IDs/seeds, bounded memory and honest
completion/provenance accounting.

\section{Baseline paper versus the supervised adaptation}
The supplied paper\cite{paper} describes standardization, ResNet50 features and a GAN
with alternating generator/discriminator training and Lyrebird configuration. It uses
Kaggle/Runway data not established as our benchmark. Its conceptual game is
\begin{equation}
\min_G\max_D\;\mathbb E_{x\sim p_r}\log D(x)+\mathbb E_{z}\log(1-D(G(z))).
\end{equation}
Our professor-approved method removes generator optimization and uses existing fake
images as supervised negatives. It therefore does not reproduce the adversarial game,
generator behaviour or paper percentages. Numerical paper performance is not directly
ranked against our results. Ambiguous/inconsistent paper objective signs are documented
in the audit; standard supervised BCE is used instead.

\section{Dataset, preprocessing and representations}
\DatasetTable
CSV/directory labels agree: fake=0, real=1. The final byte-hash audit found no exact
train/validation--test overlap, while identities/perceptual duplicates and demographic
coverage remain unassessed. Preprocessing uses pinned ImageNet ResNet50 V2: RGB, resize
232, centre crop 224, [0,1] conversion and ImageNet normalization. The backbone\cite{resnet}
is frozen/eval (including BatchNorm); its final classifier is Identity and pooled
features have dimension 2048. No stochastic augmentation occurs in the original source.
Cached float32 vectors therefore preserve the input procedure; recipe/content hashes
and direct-vs-cache parity prevent silent stale features.

For $h_0=\phi(x)$, hidden layers use $h_l=\operatorname{LeakyReLU}_{0.2}(W_lh_{l-1}+b_l)$.
The output is $s=w^Th_L+b$, $p=D(\phi(x))=\sigma(s)$, and $p\ge 0.5$ predicts real.
Default widths are [512,256]; the recorded LOA configuration uses [128]. Hidden analysis
takes $h_L$ before output Linear/Sigmoid. Raw head state dictionaries are inspected and
loaded strictly; historical optimizer/membership/seed facts are not inferred from tensors.

\section{Loss and optimization derivation}
The Bernoulli likelihood $p^y(1-p)^{1-y}$ yields
\begin{align}
\ell(y,p)&=-y\log p-(1-y)\log(1-p),\\
\ell(y,s)&=\log(1+e^s)-ys=\max(s,0)-ys+\log(1+e^{-|s|}),\\
\frac{\partial\ell}{\partial s}&=\sigma(s)-y.
\end{align}
Training averages real/fake class BCE equally, with separate class batches. Adam updates
only the head. The implemented legacy Sigmoid-probability BCE is preserved for evaluation,
including its $-100$ log clamp and finite-precision saturation; stable logit BCE is not
retroactively substituted after test. This convention affects probability-loss interpretation.

\section{The actual LOA configuration search}
LOA here means \textbf{Lyrebird}, not Lion. The source explicitly calls
\texttt{algorithm="loa\_lyrebird"}; the canonical reference is\cite{loa}. It is outer
hyperparameter search with inner Adam training, not a local implementation of direct
metaheuristic neural-weight updates. Continuous candidate coordinates map to log-LR,
rounded batch/depth/width-scale/decay indices. LR bounds are $[5\cdot10^{-5},1.6\cdot10^{-3}]$;
batches/class are 32/64/128/256, depths 1--4 and width scales .25/.5/1/2 on the truncated
[512,256,128,64] profile. Decays are $0,10^{-5},10^{-4},10^{-3},10^{-2}$. Duplicate decoded
settings are cached. The criterion is $\arg\min_\theta L_{val}(\theta)$.
The call fixes population 4 and seed 42; the archived team command used five search
steps, 1,000 inner updates, 500 training/class and 50 validation/class. The recorded
winner is LR $6.558\cdot10^{-5}$, batch/class 32, [128], decay $10^{-5}$, with Adam
betas (.5,.999). Library internals were delegated, not independently rerun on the Mac.
Legacy console scores are omitted from verified-result tables; the log establishes
reported flags, not full historical training provenance.

\section{Training protocol and Task 2 learning curves}
One shuffled class ordering per seed defines nested balanced subsets:
$S_{n,r}=\pi_{0,r}[1:n]\cup\pi_{1,r}[1:n]$. Each size/seed starts a fresh head; fixed
model/optimizer settings and validation IDs make the completed quick comparison controlled
with respect to declared conditions. A budget-dependent learning curve is
\begin{equation}
\widehat g_T(n)=R_{val}(A(S_{n,r};T)),\qquad
\bar g(n)=\frac1R\sum_rg_r(n),\quad
s_g=\sqrt{\frac{\sum_r(g_r-\bar g)^2}{R-1}}.
\end{equation}
SD is undefined when $R=1$. Matched updates do not exactly match processed examples or
epochs, especially with different partial batches. Matched-epoch sensitivity is a separate
protocol. Minimum validation BCE with earliest tie selects checkpoints; test is not used.
\LearningCurveTable
Accuracy rises on the three measured quick sizes, but validation BCE is non-monotonic.
Exposure changes under fixed updates; no convergence/saturation law or general monotonic
improvement follows. Full sizes/three training seeds remain planned, not fabricated.
\begin{figure}[htbp]\centering
\includegraphics[width=.49\linewidth]{figures/learning_accuracy.pdf}
\includegraphics[width=.49\linewidth]{figures/learning_losses.pdf}
\caption{Measured single-seed quick results only. No across-seed SD exists; no full-grid extrapolation is plotted.}
\end{figure}

\section{PCA derivation and quantitative separation}
Centre training features with $\mu$ and diagonalize the training covariance:
\begin{equation}
\Sigma=\frac{(X-\mu)^T(X-\mu)}{N_{tr}-1}=V\Lambda V^T,\quad
u_k=V_k^T(z-\mu),\quad EVR_j=\frac{\lambda_j}{\sum_l\lambda_l}.
\end{equation}
The variance maximization constraint $v^Tv=1$ yields $\Sigma v=\lambda v$ by Lagrange
multipliers. Means/axes are training-only; no validation standardization or whitening
is fitted. One backbone PCA is shared across heads; distinct hidden spaces have separate
PCA with unaligned signs/orientations/scales. Two backbone PCs retain @@pca2@@\% training
variance; @@pca95@@ components retain 95\%.
\begin{equation}
S_W=\sum_c\sum_{i:y_i=c}\|z_i-\mu_c\|^2,\quad
S_B=\sum_cn_c\|\mu_c-\mu\|^2,\quad J=\frac{S_B}{S_W}.
\end{equation}
Silhouette uses within/other-class distances; Davies--Bouldin compares cluster radii to
centroid separation. These are Euclidean summaries, not the actual classifier.
\SeparabilityTable
Historical hidden silhouette decreases from @@baseline_silhouette@@ to @@loa_silhouette@@;
that does not prove worse classification, just as an attractive projection does not
prove better classification. Different dimensions/scales preclude naive distance rankings.
\begin{figure}[htbp]\centering
\includegraphics[width=.49\linewidth]{figures/pca_backbone.pdf}
\includegraphics[width=.49\linewidth]{figures/pca_variance.pdf}
\caption{Validation projected using training-fitted PCA. Frozen coordinates are identical across models.}
\end{figure}

\section{t-SNE analysis and limits}
For conditional Gaussian affinities $p_{j|i}$ and Student-t affinities $q_{ij}$,
\begin{equation}
p_{j|i}\propto e^{-\|x_i-x_j\|^2/(2\sigma_i^2)},\quad
q_{ij}\propto(1+\|u_i-u_j\|^2)^{-1},\quad
\mathcal L_{tSNE}=\sum_{ij}p_{ij}\log\frac{p_{ij}}{q_{ij}}.
\end{equation}
The implementation\cite{tsne} uses up to 50 training-fitted PCs before fitting t-SNE
to the common validation sample. Six backbone settings span perplexities 15/30/50 and
seeds 42/123; six hidden views use 30/42. This is twelve fits, not a full hidden sweep.
Pre-PCA50 retains @@pca50@@\% backbone training variance. Subsample trustworthiness spans
@@tsne_trust_min@@--@@tsne_trust_max@@; it is local fidelity, not class accuracy. Global
distances, densities and orientations are unreliable; no ordinary inverse/out-of-sample
transform or t-SNE classifier boundary is supplied. Embedding seeds do not measure
training-seed uncertainty. The same embedding is reused for all model-colour comparisons.
\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{figures/tsne_sensitivity.pdf}
\caption{Existing shared-backbone coordinates across settings. Real is blue, fake orange. No global separation or boundary claim is made.}
\end{figure}

\section{Actual PCA-restricted classifier and margins}
The full boundary is $\{z:D(z)=0.5\}$. The plotted restriction is
\begin{equation}
\widehat z=\mu+V_2u,\qquad f(u)=D(\mu+V_2u),
\end{equation}
with omitted centred coordinates zero. The actual head evaluates inverse-PCA feature
grid points; no surrogate is trained. Shared axes/limits/samples/probability scale enable
comparison, but the plane is not the complete boundary or an image manifold. Agreement
and mean $|D(z)-D(\hat z)|$ quantify decision distortion. MSE is $\|z-\hat z\|^2/d$.
\SliceTable
\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{figures/pca_classifier_slice.pdf}
\caption{Actual 500/class baseline and LOA restrictions. Crosses are ORIGINAL high-dimensional errors; background scores belong to reconstructed points. Low fidelity forbids substituting this plane for the full classifier.}
\end{figure}
For original pre-Sigmoid logit $s$, signed margin $m=(2y-1)s$. Negative margins are
strict errors; zero ties are separate because p at least .5 predicts real. Low confidence
means $\max(p,1-p)<.6$, not calibrated error probability. Logits are extracted directly,
not inverse-sigmoid recovered from saturated scores. Scales differ between heads.
\MarginTable

\section{Frozen final evaluation and statistical methods}
The immutable protocol/checkpoint hashes were registered using training/validation
before current test inference. C is primary by validation BCE; A/B/C are all reported
without test-driven threshold/model changes. D has no verified trained checkpoint.
A sensitivity excludes the two examples exposed in the first pipeline audit. Every
head uses identical test IDs and real-positive threshold .5.
\begin{align}
Acc&=\frac{TP+TN}{N},& BAcc&=\tfrac12\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right),\\
Precision&=\frac{TP}{TP+FP},& Recall&=\frac{TP}{TP+FN},\\
Specificity&=\frac{TN}{TN+FP},&F1&=\frac{2TP}{2TP+FP+FN}.
\end{align}
ROC-AUC gives half-credit tied positive/negative scores; PR-AUC is trapezoidal and
prevalence-dependent, distinct from average precision. Paired class-stratified image
bootstrap\cite{bootstrap} uses common resampling weights across all models, fixed
prevalence and 2,000 replicates with percentile 95\% intervals. It excludes training-seed
uncertainty and assumes adequate image independence. Exact McNemar\cite{mcnemar} uses
$\min(1,2P[Bin(b+c,.5)\le\min(b,c)])$; Holm\cite{holm} adjusts the three predefined accuracy
contrasts. Other metric intervals are pointwise, not globally simultaneous.
\FinalTestTable
\StatisticsTable
B--A is @@delta_pp@@ pp, CI [@@ci_low@@,@@ci_high@@], relative error reduction @@rer@@\%,
with adjusted p=@@pvalue@@. The accuracy difference is inconclusive, not an equivalence
finding. B has lower legacy BCE (@@b_bce@@ versus @@a_bce@@), but saturation/clamping
and uncalibrated scores limit interpretation. Extremely small p-values are retained in
log/scientific notation, not interpreted as mathematical zero. C's higher performance
cannot isolate data-size effects from unmatched historical conditions.
\TimingTable
\begin{figure}[htbp]\centering\includegraphics[width=.7\linewidth]{figures/final_accuracy.pdf}
\caption{Frozen historical test results. Image-level confidence intervals do not establish causal optimization effects.}
\end{figure}

\section{Controlled ablation status and missing dependencies}
\AblationPlanTable
The planned study fixes IDs/seeds/features and matches updates, with a separate epoch
sensitivity. Architecture changes necessarily change parameter dimensions. OFAT does
not identify interactions/additive causal shares. No numeric long-run budget was
approved, so no scientific ablation effects or full-data LOA result are reported.
The runnable Colab launcher is budget-gated and resumes caches/checkpoints. Future
configuration comparisons must first use validation and a separately frozen,
non-adaptive confirmation plan; current test scores must not redesign the preregistration.
No gradcam.py/Kepeng results exist locally; global PCA/margins cannot establish spatial
facial-region attention, and no replacement findings were invented.

\section{Threats to validity and future work}
Historical seeds, membership, optimizer/backbone provenance and budgets are incomplete;
validation reuse induces selection bias. A single quick training seed cannot measure
training variance. Test image bootstrap cannot capture identities, distribution shift
or pretrained overlap; exact bytes are not semantic independence. Balanced prevalence
limits deployment interpretations. Probability saturation affects BCE, and timing is
one M1/MPS measurement rather than an A100 benchmark. Separate PCA/t-SNE spaces are
not aligned; t-SNE has no reliable global geometry or inverse, and the PCA plane has
poor classifier fidelity. The baseline paper's dataset/adversarial protocol differs.
These are descriptive project results, not novel algorithms or state-of-the-art claims.

Future work is to complete the registered full-size/three-seed curves, matched-budget
OFAT and epoch sensitivities within an approved budget; validate genuine Model D; obtain
actual Grad-CAM dependencies; and evaluate calibration, identity-aware uncertainty and
external-generator shift. If redesigning after viewing this test, use a fresh independent
corpus. No missing result is simulated or inferred from a folder name.

\section{Contribution and reproducibility}
Assigned Tasks 2/3 produced nested/cache/resume protocols, bounded learning curves,
training-only representation fits, shared versus model-specific plots, actual classifier
restrictions and margin/fidelity measurements. The team supplied the original scripts
and checkpoints; human attribution remains subject to team review. This report adds
traceable packaging and does not assert sole authorship or novelty.

Run \texttt{build\_research\_report.py} from any directory to rebuild tables/figures/prose
from verified CSV/JSON/NPZ. No inference or training runs during packaging. The manifest
records completed, historical, planned, smoke-only and missing-dependency categories.
The README documents native Mac setup, cached training/evaluation, notebooks and Colab.
No automatic GitHub push is performed. Full numeric sources and figures accompany this
report; Markdown documents contain expanded methods, results and discussion.
\clearpage
\begin{thebibliography}{9}
@@bibliography@@
\end{thebibliography}
\end{document}
'''
    values=dict(values,bibliography=bibliography)
    (output/'progress_report.tex').write_text(fill(text,values))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();output=args.output;output.mkdir(parents=True,exist_ok=True)
    data=load_evidence();tables=make_tables(data,output);values=context(data,tables)
    write_documents(data,tables,output,values);figures=make_figures(data,output)
    entries=manifest(data,output);bib=references(output);latex_report(output,values,bib)
    # Every used evidence file is hashed; relative paths are portable, absolute paths not embedded.
    sources=set()
    for row in entries:sources.add(PROJECT/'experiments'/row['evidence_path'])
    for path in [RESULTS/'task2/quick/steps/verification.json',RESULTS/'task3/pca/independent_verification.json',
                 RESULTS/'task3/decision_analysis_verification.json',RESULTS/'final_evaluation/verification.json',
                 RESULTS/'final_evaluation/frozen_protocol.json',RESULTS/'final_evaluation/completion.json',
                 RESULTS/'task3/pca/sample_manifest.csv',RESULTS/'task3/pca/analysis_contract.json',
                 RESULTS/'task3/pca/pca_coordinates.csv',RESULTS/'task3/pca/pca_explained_variance.csv',
                 RESULTS/'task3/decision_boundary/decision_grid.npz',RESULTS/'task3/decision_boundary/reconstruction_predictions.csv',
                 RESULTS/'task3/margin_analysis/sample_margins.csv',RESULTS/'task2/quick/steps/marginal_improvements.csv',
                 RESULTS/'task3/task3_summary.json',RESULTS/'task2/quick/steps/experiment.json',
                 RESULTS/'final_evaluation/leakage_audit.json',RESULTS/'final_evaluation/probability_saturation_diagnostic.csv',
                 RESULTS/'final_evaluation/mcnemar_numerical_precision.csv',WORKSPACE/'requirements-macos.txt',
                 WORKSPACE/'s11760-024-03440-6.pdf',PROJECT/'supervised.py',PROJECT/'search_supervised.py',PROJECT/'environment.yml']:
        sources.add(path)
    sources.update((RESULTS/'task3/tsne/embeddings').glob('*.npz'))
    sources.update(WORKSPACE/record['checkpoint'] for record in data['freeze']['models'].values())
    sources.update(PROJECT/'experiments'/name for name in ['common.py','evaluate_checkpoints.py','task2_support.py',
                   'task2_learning_curve.py','task3_pca_analysis.py','task3_tsne_analysis.py',
                   'task3_decision_boundary.py','final_evaluation.py','final_statistics.py'])
    for row in figures:
        if row['description'].startswith('Exact copy'):
            source=RESULTS/row['source']
            sources.update([source.with_suffix('.png'),source.with_suffix('.pdf')])
    records=[dict(path=path.resolve().relative_to(WORKSPACE).as_posix(),sha256=sha256(path),bytes=path.stat().st_size) for path in sorted(sources)]
    pd.DataFrame(records).to_csv(output/'source_manifest.csv',index=False)
    contract=dict(generated_utc=datetime.now(timezone.utc).isoformat(),generator_sha256=sha256(Path(__file__)),
        result_policy='Existing verified output files only; no new training/inference; no unverified legacy-score result table',
        source_manifest_sha256=sha256(output/'source_manifest.csv'),experiment_rows=len(entries),figure_pairs=len(figures),
        tables=list(tables),algorithm='Lyrebird (loa_lyrebird), not Lion',scientific_ablation_effects_available=False,
        Model_D_available=False,GradCAM_Kepeng_available=False,git_push_performed=False)
    (output/'report_build.json').write_text(json.dumps(contract,indent=2)+'\n')
    (output/'README.md').write_text('''# Research results package

Start with METHODOLOGY.md, RESULTS.md, DISCUSSION.md and CONTRIBUTION_TASK2_TASK3.md.
progress_report.tex is a self-contained LaTeX report using latex_tables.tex/figures/;
compile from this directory with pdflatex twice (or latexmk -pdf). The compiled PDF
is supplied when local validation succeeds. No fabricated author names or result points.

From parent project/: `.venv-comp6701/bin/python COMP-6701-Project-main/experiments/build_research_report.py`.
This regenerates report content/figures from immutable experiment evidence, not training
or evaluation. It does not update any model/test protocol. Source/experiment/figure
manifests expose hashes, scope and completion status; tables/ includes full numeric CSVs.
Report verification/tests are recorded separately after build.

LOA is Lyrebird, NOT Lion. Legacy search scores are not newly verified results and are
excluded from measured tables. Full curves, controlled scientific ablations, Model D,
remote A100 execution and Grad-CAM/Kepeng spatial findings are not silently supplied.
No dataset/cache/checkpoint files are bundled or deleted by report generation.
''')
    print(json.dumps(contract,indent=2))


if __name__=='__main__':main()
