"""Validate weighted bootstrap metrics, pairing, exact McNemar and OFAT changes."""
import sys
from pathlib import Path
import unittest
import subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_checkpoints import calculate_metrics
from final_statistics import METRICS,prepare,weighted_metrics,paired_bootstrap,mcnemar,holm
from task4_ablation import variants,BASELINE,LOA
from run_ablation_colab import run_limited


class FinalTests(unittest.TestCase):
    def test_weighted_rank_PR_BCE_matches_literal_resampling(self):
        labels=np.array([0,0,0,0,1,1,1,1])
        scores=np.array([0,.2,.7,1.,0.,.2,.7,1.])
        indices=np.array([0,0,2,3,4,5,5,7])
        weights=np.bincount(indices,minlength=8)
        expected=calculate_metrics(labels[indices],scores[indices])
        actual=weighted_metrics(prepare(labels,scores),weights)
        for name,value in zip(METRICS,actual):self.assertAlmostEqual(value,expected[name],places=12)
        # Also remove entire tied score groups from the sample.
        indices=np.array([0,0,0,3,4,4,7,7]);weights=np.bincount(indices,minlength=8)
        expected=calculate_metrics(labels[indices],scores[indices])
        for name,value in zip(METRICS,weighted_metrics(prepare(labels,scores),weights)):
            self.assertAlmostEqual(value,expected[name],places=12)

    def test_pairing_identical_models_yields_exact_zero_delta(self):
        labels=np.array([0,0,0,1,1,1]);scores=np.array([.1,.7,.3,.2,.8,.9])
        names,observed,samples=paired_bootstrap(labels,{'a':scores,'b':scores},replicates=30,seed=42)
        np.testing.assert_array_equal(samples[:,0],samples[:,1])
        self.assertEqual(mcnemar(labels,scores,scores)['mcnemar_exact_two_sided_p'],1.)
        test=mcnemar(labels,np.array([.8,.8,.8,.2,.2,.2]),scores)
        self.assertEqual(test['reference_wrong_new_correct'],4)
        self.assertAlmostEqual(test['mcnemar_exact_two_sided_p'],.125)

    def test_colab_scientific_budget_gate_rejects_unapproved_run(self):
        experiment=Path(__file__).resolve().parents[1]
        result=subprocess.run([sys.executable,str(experiment/'run_ablation_colab.py'),'--config',
                               str(experiment/'results/ablation/colab_config.yaml'),'--execute'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('approved positive budget_seconds',result.stderr)

    def test_budget_timeout_terminates_process_session(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            run_limited([sys.executable,'-c','import time; time.sleep(10)'],.1)
        run_limited([sys.executable,'-c','pass'],2)

    def test_OFAT_only_one_group_changes(self):
        configurations=variants()
        self.assertEqual(len(configurations),6)
        for name,config in configurations.items():
            if name.endswith('_only'):self.assertEqual(sum(config[k]!=BASELINE[k] for k in BASELINE),1)
        self.assertEqual(configurations['complete_LOA'],LOA)
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])


if __name__=='__main__':unittest.main()
