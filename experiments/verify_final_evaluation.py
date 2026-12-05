"""Independent saved-artifact checks; never extracts images, trains, or selects models."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from common import PROJECT,WORKSPACE,load_discriminator,sha256
from evaluate_checkpoints import calculate_metrics
from final_statistics import METRICS,mcnemar,holm
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'experiments/results/final_evaluation')
    args=parser.parse_args();root=args.output
    protocol=json.loads((root/'frozen_protocol.json').read_text())
    assert sha256(root/'frozen_protocol.json')==(root/'frozen_protocol.sha256').read_text().strip()
    assert sha256(PROJECT/'experiments/results/ablation/ablation_plan.json')==protocol['controlled_ablation_plan_sha256']
    for name,checksum in protocol['source_hashes'].items():assert sha256(PROJECT/'experiments'/name)==checksum
    manifest=pd.read_csv(root/'test_manifest.csv');predictions=pd.read_csv(root/'predictions.csv')
    metrics=pd.read_csv(root/'model_comparison.csv').set_index('model');statistics=pd.read_csv(root/'statistical_comparison.csv')
    assert len(manifest)==20000 and np.bincount(manifest.label).tolist()==[10000,10000]
    assert set(metrics.index)=={'A','B','C'} and len(predictions)==60000
    assert all(manifest.path.str.startswith('test/'))
    assert metrics.test_images.tolist()==[20000]*3 and (metrics.threshold==.5).all()
    sample=np.load(root/'bootstrap_replicates.npz',allow_pickle=False)
    values=sample['values'];assert values.shape==(2000,3,len(METRICS))
    labels=manifest.label.to_numpy();scores={}
    for index,name in enumerate(sample['models'].tolist()):
        rows=predictions[predictions.model==name].reset_index(drop=True)
        assert rows.path.tolist()==manifest.path.tolist() and rows.label.tolist()==manifest.label.tolist()
        assert rows.image_sha256.tolist()==manifest.image_sha256.tolist()
        p=rows.p_real.to_numpy();scores[name]=p
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        assert np.array_equal(rows.predicted_label.to_numpy(),p>=.5)
        observed=calculate_metrics(labels,p)
        for key,value in observed.items():assert np.isclose(metrics.loc[name,key],value,rtol=1e-10,atol=1e-12),key
        for k,key in enumerate(METRICS):
            interval=np.quantile(values[:,index,k],[.025,.975])
            np.testing.assert_allclose(interval,[metrics.loc[name,key+'_ci95_low'],metrics.loc[name,key+'_ci95_high']],atol=1e-12)
        record=protocol['models'][name]
        head,architecture=load_discriminator(WORKSPACE/record['checkpoint'],torch.device('cpu'))
        assert architecture['sha256']==record['sha256']
        assert sum(p.numel() for p in head.parameters())==metrics.loc[name,'trainable_parameter_count']
    pvalues=[]
    for comparison in protocol['comparisons']:
        test=mcnemar(labels,scores[comparison['reference']],scores[comparison['new']]);pvalues.append(test['mcnemar_exact_two_sided_p'])
        rows=statistics[(statistics.reference==comparison['reference'])&(statistics.new==comparison['new'])]
        for k,key in enumerate(METRICS):
            row=rows[rows.metric==key].iloc[0]
            a=sample['models'].tolist().index(comparison['reference']);b=sample['models'].tolist().index(comparison['new'])
            np.testing.assert_allclose(np.quantile(values[:,b,k]-values[:,a,k],[.025,.975]),[row.paired_ci95_low,row.paired_ci95_high],atol=1e-12)
        accuracy=rows[rows.metric=='accuracy'].iloc[0]
        for key,value in test.items():assert np.isclose(accuracy[key],value),key
        delta=metrics.loc[comparison['new'],'accuracy']-metrics.loc[comparison['reference'],'accuracy']
        assert np.isclose(accuracy.accuracy_improvement_percentage_points,100*delta)
        assert np.isclose(accuracy.relative_error_reduction_percent,100*delta/(1-metrics.loc[comparison['reference'],'accuracy']))
    np.testing.assert_allclose(statistics[statistics.metric=='accuracy'].mcnemar_holm_p,holm(pvalues))
    state=json.loads((root/'inference_progress.json').read_text())
    assert state['complete'] and state['completed_rows']==20000
    assert sha256(root/'features/test_features.npy')==state['features_sha256']
    assert sha256(root/'features/test_probabilities.npy')==state['scores_sha256']
    assert np.load(root/'features/test_features.npy',mmap_mode='r').shape==(20000,2048)
    # Independently replay selected saved test vectors through each actual CPU head.
    features=np.load(root/'features/test_features.npy',mmap_mode='r')
    indices=np.r_[np.arange(8),np.arange(10000,10008)]
    for name,record in protocol['models'].items():
        head,_=load_discriminator(WORKSPACE/record['checkpoint'],torch.device('cpu'))
        with torch.inference_mode():p=head(torch.from_numpy(np.array(features[indices],copy=True))).flatten().numpy()
        np.testing.assert_allclose(p,scores[name][indices],rtol=1e-4,atol=2e-6)
    sensitivity=pd.read_csv(root/'strict_unseen_sensitivity.csv');assert (sensitivity.n==19998).all()
    for path in root.glob('*.png'):
        assert abs(Image.open(path).info['dpi'][0]-300)<1 and path.with_suffix('.pdf').exists()
    assert not json.loads((root/'completion.json').read_text())['model_D_measured']
    report=dict(protocol_immutable=True,all_model_source_and_checkpoint_hashes_valid=True,ablation_preregistration_unchanged=True,
        test_samples=20000,prediction_rows=60000,all_metrics_recomputed=True,all_bootstrap_CIs_recomputed=True,
        paired_contrasts_McNemar_Holm_and_relative_error_reductions_recomputed=True,
        inference_cache_checksums_valid=True,actual_test_feature_CPU_head_replay=True,strict_unseen_sensitivity_n=19998,
        publication_plots_300dpi_PDF=True,model_D_not_fabricated=True,scientific_ablation_results_pending=True)
    (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
