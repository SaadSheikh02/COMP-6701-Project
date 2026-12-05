"""Recompute metrics from saved predictions and check paired manifests/repeat scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import ImageFolder

from common import WORKSPACE, balanced_indices
from evaluate_checkpoints import calculate_metrics


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).parent/'results'
    parser.add_argument('--results',type=Path,default=base/'checkpoint_evaluation')
    parser.add_argument('--reference',type=Path,default=base/'checkpoint_evaluation_reproducibility_reference')
    args = parser.parse_args()
    metrics = read_csv(args.results/'metrics.csv')
    manifest = read_csv(args.results/'subset_manifest.csv')
    predictions = read_csv(args.results/'predictions.csv')
    reference = read_csv(args.reference/'predictions.csv')
    assert len(predictions) == len(manifest)*len(metrics)
    assert len({row['path'] for row in manifest}) == len(manifest)
    assert all(row['path'].startswith('valid/') for row in manifest)
    verified = []
    for metric in metrics:
        rows = [row for row in predictions if row['model']==metric['model']]
        assert [row['path'] for row in rows] == [row['path'] for row in manifest]
        assert [row['label'] for row in rows] == [row['label'] for row in manifest]
        assert [row['image_sha256'] for row in rows] == [row['image_sha256'] for row in manifest]
        labels = np.array([int(row['label']) for row in rows])
        scores = np.array([float(row['p_real']) for row in rows])
        assert all(int(row['prediction']) == int(float(row['p_real'])>=.5) for row in rows)
        assert np.bincount(labels).tolist() == [int(metric['per_class'])]*2
        for key,value in calculate_metrics(labels,scores).items():
            assert np.isclose(float(metric[key]),value,rtol=1e-12,atol=1e-12),key
        verified.append(metric['model'])
    assert len(reference) == len(predictions)
    differences = []
    for previous,current in zip(reference,predictions):
        for key in ('model','path','label','prediction','image_sha256'):
            assert previous[key] == current[key],key
        differences.append(abs(float(previous['p_real'])-float(current['p_real'])))
    assert max(differences) <= 1e-7, 'Replay prediction discrepancy'
    folder = ImageFolder(WORKSPACE/'dataset/real_vs_fake/real-vs-fake/valid')
    tuning = set(balanced_indices(folder,50,42))
    selected_paths = {row['path'] for row in manifest}
    shared = [i for i in tuning if 'valid/'+Path(folder.samples[i][0]).relative_to(folder.root).as_posix() in selected_paths]
    overlap = {name:sum(folder.targets[i]==label for i in shared) for name,label in folder.class_to_idx.items()}
    report = dict(models_verified=verified,prediction_rows=len(predictions),
                  manifest_images=len(manifest),metrics_recomputed=True,identical_manifests=True,
                  replay_max_absolute_score_difference=max(differences),
                  replay_predictions_exactly_equal=all(value==0 for value in differences),
                  reconstructed_prior_LOA_subset_overlap=overlap,
                  prior_LOA_overlap_caveat='Reconstructed using current sorted validation inventory and legacy seed42 sampling; historical membership not saved.')
    (args.results/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
