"""Derived presentation and numerical-precision notes; no model/data selection or inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln,logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import PROJECT


def exact_log_p(b,c):
    n=int(b+c)
    if not n:return 0.
    j=np.arange(min(b,c)+1,dtype=float)
    return min(0.,float(np.log(2)+logsumexp(gammaln(n+1)-gammaln(j+1)-gammaln(n-j+1)-n*np.log(2))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'experiments/results/final_evaluation')
    args=parser.parse_args();root=args.output
    models=pd.read_csv(root/'model_comparison.csv').set_index('model')
    stats=pd.read_csv(root/'statistical_comparison.csv');accuracy=stats[stats.metric=='accuracy'].copy()
    logs=np.array([exact_log_p(r.reference_wrong_new_correct,r.reference_correct_new_wrong) for r in accuracy.itertuples()])
    order=np.argsort(logs);adjusted=np.empty(len(logs));running=-np.inf
    for rank,index in enumerate(order):
        running=max(running,min(0.,logs[index]+np.log(len(logs)-rank)));adjusted[index]=running
    records=[]
    def scientific(logp):
        exponent=int(np.floor(logp/np.log(10)));mantissa=float(np.exp(logp-exponent*np.log(10)))
        return f'{mantissa:.6f}e{exponent:+d}'
    for i,row in enumerate(accuracy.itertuples()):
        records.append(dict(reference=row.reference,new=row.new,log10_exact_McNemar_p=logs[i]/np.log(10),
            exact_p_scientific=scientific(logs[i]),log10_Holm_p=adjusted[i]/np.log(10),Holm_p_scientific=scientific(adjusted[i])))
    pd.DataFrame(records).to_csv(root/'mcnemar_numerical_precision.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,4.5));plt.rcParams['pdf.fonttype']=42
    values=models.accuracy.to_numpy()*100
    low=models.accuracy_ci95_low.to_numpy()*100;high=models.accuracy_ci95_high.to_numpy()*100
    ax.errorbar(models.index,values,yerr=np.vstack([values-low,high-values]),fmt='o',capsize=5,color='#0072B2')
    ax.set(xlabel='Frozen historical model',ylabel='Independent test accuracy (%)',title='20,000 images; paired stratified bootstrap95% intervals')
    ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(root/'accuracy_confidence_intervals.png',dpi=300);fig.savefig(root/'accuracy_confidence_intervals.pdf');plt.close(fig)
    validation=pd.read_csv(PROJECT/'experiments/results/checkpoint_evaluation/metrics.csv').set_index('model')
    mapping={'A':'train_500','B':'train_500_loa','C':'default'}
    comparison=[]
    for name,key in mapping.items():
        comparison.append(dict(model=name,validation_n=4000,test_n=20000,validation_accuracy=validation.loc[key,'accuracy'],
            test_accuracy=models.loc[name,'accuracy'],test_minus_validation_accuracy_pp=100*(models.loc[name,'accuracy']-validation.loc[key,'accuracy'])))
    pd.DataFrame(comparison).to_csv(root/'validation_test_comparison.csv',index=False)
    primary=accuracy[(accuracy.reference=='A')&(accuracy.new=='B')].iloc[0]
    auc=stats[(stats.reference=='A')&(stats.new=='B')&(stats.metric=='roc_auc')].iloc[0]
    bce=stats[(stats.reference=='A')&(stats.new=='B')&(stats.metric=='bce')].iloc[0]
    parameter_reduction=100*(1-models.loc['B','trainable_parameter_count']/models.loc['A','trainable_parameter_count'])
    net_correct=int(round((models.loc['B','accuracy']-models.loc['A','accuracy'])*models.loc['A','test_images']))
    evidence=('The paired interval includes zero and the Holm-adjusted test does not reject an accuracy difference at0.05.' if primary.mcnemar_holm_p>=.05 else 'The Holm-adjusted paired test rejects equal accuracy at0.05; this remains a historical association, not a causal effect.')
    change_text='; '.join(f"{r['model']}: {r['test_minus_validation_accuracy_pp']:+.3f}pp" for r in comparison)
    notes=f'''## Detailed interpretation of the measured final contrasts

B has {net_correct:+d} net additional correct decisions relative to A out of20000:
{primary.accuracy_improvement_percentage_points:+.3f} percentage points,
paired95% CI[{primary.accuracy_improvement_ci95_low_pp:+.3f}, {primary.accuracy_improvement_ci95_high_pp:+.3f}].
Holm-adjusted exact McNemar p={primary.mcnemar_holm_p:.4f}. {evidence} This is NOT a formal
equivalence or non-inferiority finding (no such margin was preregistered).

B−A ROC-AUC difference is {auc.difference_new_minus_reference:+.6f}, with pointwise
paired95% CI[{auc.paired_ci95_low:+.6f}, {auc.paired_ci95_high:+.6f}]. BCE difference
is {bce.difference_new_minus_reference:+.6f}, CI[{bce.paired_ci95_low:+.6f}, {bce.paired_ci95_high:+.6f}].
These score-based differences are not the same question as accuracy. AUC/BCE intervals
are pointwise across multiple reported metrics, not family-wise adjusted tests.
B uses {parameter_reduction:.2f}% fewer head parameters. Its lower test BCE is consistent
with the more moderate confidence on historical validation errors seen in Task3 margins,
but no formal calibration study or isolated hyperparameter attribution is established.

C was selected BEFORE test by validation BCE. Its test performance cannot isolate
the effect of more data because historical budgets, IDs/seeds and potentially optimizer
arguments are unmatched. The validation-to-test accuracy changes are {change_text}; sampling differences/selection bias are possible, not proved
causes. Controlled ablation contributions remain unmeasured until the registered
matched reruns are completed within an approved budget. No effect is assigned to LR,
batch size, decay or architecture from these historical differences alone.

For the very large C contrasts, raw SciPy exact p-values underflow to floating zero.
mcnemar_numerical_precision.csv evaluates the SAME symmetric binomial tails in log
space, with scientific-notation strings and Holm adjustment; no new statistical test
or comparison was selected. Primary numeric tables/protocol/bootstrap remain unchanged.
'''
    predictions=pd.read_csv(root/'predictions.csv')
    saturation=[]
    for name,group in predictions.groupby('model'):
        extreme=group.p_real.isin([0.,1.]);wrong=group.predicted_label!=group.label
        saturation.append(dict(model=name,saturated_probabilities=int(extreme.sum()),saturated_errors=int((extreme&wrong).sum()),
            saturated_error_contribution_to_legacy_mean_BCE=float((extreme&wrong).sum()*100/len(group))))
    pd.DataFrame(saturation).to_csv(root/'probability_saturation_diagnostic.csv',index=False)
    notes+='''
## Exploratory numerical diagnostic (not a new selection criterion)

probability_saturation_diagnostic.csv counts exact0/1 sigmoid outputs and errors.
The frozen legacy probability-BCE clamps log terms at−100; an incorrect saturated
probability contributes100/N to mean BCE. Thus the BCE gap reflects both scoring
confidence and finite-precision saturation, not a standalone formal calibration
result. No retrospective switch to logit-space BCE or change of the frozen metric
was made. This descriptive diagnostic does not alter the primary statistical family.
'''
    (root/'additional_interpretation.md').write_text(notes)
    path=root/'final_analysis.md';text=path.read_text();marker='## Detailed interpretation of the measured final contrasts'
    if marker in text:text=text.split(marker)[0]
    path.write_text(text+'\n'+notes)
    print(pd.DataFrame(records).to_string(index=False))


if __name__=='__main__':main()
