"""Check report evidence fidelity, provenance and portable publication artifacts.

These tests read saved evidence only; no image loading or training takes place.
"""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

EXPERIMENTS=Path(__file__).resolve().parents[1]
WORKSPACE=EXPERIMENTS.parents[1]
REPORT=EXPERIMENTS/'report'
sys.path.insert(0,str(EXPERIMENTS))
from evaluate_checkpoints import calculate_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResearchReportTests(unittest.TestCase):
    def test_manifest_hashes_and_relative_paths(self):
        records=pd.read_csv(REPORT/'source_manifest.csv')
        self.assertGreater(len(records),30)
        for row in records.itertuples():
            with self.subTest(source=row.path):
                self.assertFalse(Path(row.path).is_absolute())
                self.assertEqual(digest(WORKSPACE/row.path),row.sha256)
        for row in pd.read_csv(REPORT/'experiment_manifest.csv').itertuples():
            self.assertEqual(digest(EXPERIMENTS/row.evidence_path),row.sha256)
        build=json.loads((REPORT/'report_build.json').read_text())
        self.assertEqual(build['source_manifest_sha256'],digest(REPORT/'source_manifest.csv'))
        self.assertEqual(build['generator_sha256'],digest(EXPERIMENTS/'build_research_report.py'))

    def test_numeric_copies_and_test_predictions(self):
        for name,source in [('final_metrics_full','final_evaluation/model_comparison.csv'),
                            ('paired_statistics_full','final_evaluation/statistical_comparison.csv'),
                            ('learning_curve_full','task2/quick/steps/completed_runs.csv'),
                            ('pca_metrics_full','task3/pca/pca_metrics.csv'),
                            ('tsne_metrics_full','task3/tsne/embedding_metrics.csv')]:
            self.assertEqual(digest(REPORT/'tables'/f'{name}.csv'),digest(EXPERIMENTS/'results'/source))
        predictions=pd.read_csv(EXPERIMENTS/'results/final_evaluation/predictions.csv')
        metrics=pd.read_csv(REPORT/'tables/final_metrics_full.csv').set_index('model')
        common=None
        for model,rows in predictions.groupby('model',sort=True):
            identifiers=rows[['path','label']].reset_index(drop=True)
            if common is None:common=identifiers
            else:pd.testing.assert_frame_equal(common,identifiers)
            self.assertEqual(rows.label.value_counts().to_dict(),{0:10000,1:10000})
            np.testing.assert_array_equal(rows.predicted_label,(rows.p_real>=.5).astype(int))
            actual=calculate_metrics(rows.label.to_numpy(),rows.p_real.to_numpy())
            for metric,value in actual.items():
                self.assertAlmostEqual(value,metrics.loc[model,metric],places=10)

    def test_unexecuted_experiments_and_seed_uncertainty(self):
        manifest=pd.read_csv(REPORT/'experiment_manifest.csv').set_index('experiment_id')
        self.assertEqual(manifest.loc['task2_full','status'],'planned_not_executed')
        self.assertEqual(manifest.loc['controlled_OFAT','status'],'preregistered_not_scientifically_trained')
        self.assertEqual(manifest.loc['Model_D','status'],'missing_verified_checkpoint')
        self.assertEqual(set(pd.read_csv(REPORT/'tables/final_metrics_full.csv').model),{'A','B','C'})
        curve=pd.read_csv(REPORT/'tables/learning_curve.csv',keep_default_na=False)
        self.assertEqual(len(curve),3)
        self.assertTrue((curve['Across-seed SD']=='NA (one seed)').all())
        self.assertIn('Lyrebird', (REPORT/'METHODOLOGY.md').read_text())

    def test_publication_figures(self):
        sources=pd.read_csv(REPORT/'figure_sources.csv')
        self.assertEqual(len(sources),17)
        for row in sources.itertuples():
            with self.subTest(figure=row.figure):
                with Image.open(REPORT/'figures'/f'{row.figure}.png') as image:
                    self.assertAlmostEqual(image.info['dpi'][0],300,delta=1)
                    self.assertGreater(image.width,1000)
                self.assertGreater(len(PdfReader(REPORT/'figures'/f'{row.figure}.pdf').pages),0)

    def test_complete_templates_and_portable_latex_assets(self):
        for name in ['METHODOLOGY.md','RESULTS.md','DISCUSSION.md','CONTRIBUTION_TASK2_TASK3.md',
                     'latex_tables.tex','progress_report.tex']:
            text=(REPORT/name).read_text()
            self.assertNotIn('@@',text)
            self.assertNotIn('/Users/',text)
            self.assertGreater(len(text),500)
        import re
        tex=(REPORT/'progress_report.tex').read_text()
        for asset in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',tex):
            self.assertTrue((REPORT/asset).is_file(),asset)


if __name__=='__main__':unittest.main()
