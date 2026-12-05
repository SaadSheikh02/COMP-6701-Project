"""Paired class-stratified bootstrap and exact two-sided McNemar tests.

Weighted rank/PR calculations avoid re-sorting each model's scores in every bootstrap.
"""
import numpy as np
from scipy.stats import binomtest

METRICS=['accuracy','balanced_accuracy','precision','recall','specificity','f1','roc_auc','pr_auc','bce']


def prepare(labels,scores):
    labels=np.asarray(labels,dtype=int);scores=np.asarray(scores,dtype=float)
    order=np.argsort(scores,kind='stable')
    starts=np.flatnonzero(np.r_[True,np.diff(scores[order])!=0])
    with np.errstate(divide='ignore'):
        loss=-(labels*np.maximum(np.log(scores),-100)+(1-labels)*np.maximum(np.log1p(-scores),-100))
    return dict(y=labels,pred=scores>=.5,order=order,starts=starts,loss=loss)


def weighted_metrics(prepared,weights):
    y=prepared['y'];pred=prepared['pred'];w=np.asarray(weights,dtype=float)
    tp=float(w[(y==1)&pred].sum());tn=float(w[(y==0)&~pred].sum())
    fp=float(w[(y==0)&pred].sum());fn=float(w[(y==1)&~pred].sum())
    pos=tp+fn;neg=tn+fp;total=pos+neg
    precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/pos;specificity=tn/neg
    order=prepared['order'];starts=prepared['starts'];ordered_y=y[order];ordered_w=w[order]
    p=np.add.reduceat(ordered_w*ordered_y,starts)
    n=np.add.reduceat(ordered_w*(1-ordered_y),starts)
    roc=float((p*(np.cumsum(n)-n+.5*n)).sum()/(pos*neg))
    active=(p+n)>0;p=p[active][::-1];n=n[active][::-1]
    ctp=np.cumsum(p);cfp=np.cumsum(n)
    pr=float(np.trapezoid(np.r_[1.,ctp/(ctp+cfp)],np.r_[0.,ctp/pos]))
    return np.array([(tp+tn)/total,(recall+specificity)/2,precision,recall,specificity,
                     2*tp/(2*tp+fp+fn),roc,pr,float(np.dot(w,prepared['loss'])/total)])


def paired_bootstrap(labels,scores_by_model,replicates=2000,seed=2026):
    labels=np.asarray(labels,dtype=int);names=list(scores_by_model)
    prepared=[prepare(labels,scores_by_model[name]) for name in names]
    observed=np.stack([weighted_metrics(p,np.ones(len(labels))) for p in prepared])
    distribution=np.empty((replicates,len(names),len(METRICS)),dtype=np.float64)
    pools=[np.flatnonzero(labels==c) for c in (0,1)]
    rng=np.random.default_rng(seed)
    for replicate in range(replicates):
        indices=np.concatenate([rng.choice(pool,len(pool),replace=True) for pool in pools])
        weights=np.bincount(indices,minlength=len(labels))
        for index,p in enumerate(prepared):distribution[replicate,index]=weighted_metrics(p,weights)
    return names,observed,distribution


def mcnemar(labels,reference,new):
    a=(np.asarray(reference)>=.5)==labels;b=(np.asarray(new)>=.5)==labels
    reference_wrong_new_correct=int((~a&b).sum());reference_correct_new_wrong=int((a&~b).sum())
    discordant=reference_wrong_new_correct+reference_correct_new_wrong
    p=1. if discordant==0 else float(binomtest(reference_wrong_new_correct,discordant,p=.5,alternative='two-sided').pvalue)
    return dict(reference_wrong_new_correct=reference_wrong_new_correct,reference_correct_new_wrong=reference_correct_new_wrong,
                discordant_pairs=discordant,mcnemar_exact_two_sided_p=p)


def holm(pvalues):
    values=np.asarray(pvalues,dtype=float);order=np.argsort(values)
    adjusted=np.empty(len(values));running=0.
    for rank,index in enumerate(order):
        running=max(running,min(1.,(len(values)-rank)*values[index]));adjusted[index]=running
    return adjusted
