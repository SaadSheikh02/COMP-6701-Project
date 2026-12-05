"""Small correctness checks independent of dataset inference."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from common import Discriminator, balanced_indices, load_discriminator
from evaluate_checkpoints import calculate_metrics


class EvaluationTests(unittest.TestCase):
    def test_known_metrics_and_real_positive_threshold(self):
        result = calculate_metrics(np.array([0,0,1,1]),np.array([.1,.6,.5,.9]))
        self.assertEqual([result[k] for k in ('tn','fp','fn','tp')],[1,1,0,2])
        self.assertEqual(result['accuracy'],.75)
        self.assertEqual(result['recall'],1)
        self.assertEqual(result['specificity'],.5)
        self.assertAlmostEqual(result['precision'],2/3)
        self.assertAlmostEqual(result['f1'],.8)
        self.assertAlmostEqual(result['roc_auc'],.75)
        self.assertAlmostEqual(result['bce'],-np.log([.9,.4,.5,.9]).mean())

    def test_strict_rejection_of_missing_and_extra_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'head.pt'
            state = Discriminator([128]).state_dict()
            for mutated in ({k:v for k,v in state.items() if k!='model.0.bias'},
                            {**state,'unexpected':torch.zeros(1)},
                            {**state,'model.0.weight':torch.zeros(128,100)}):
                torch.save(mutated,path)
                with self.assertRaises((ValueError,RuntimeError)):
                    load_discriminator(path,torch.device('cpu'))

    def test_balanced_sampling_is_fixed_and_rejects_shortage(self):
        class Folder:
            class_to_idx = {'fake':0,'real':1}
            targets = [0]*30+[1]*30
        indices = balanced_indices(Folder(),20,42)
        self.assertEqual(indices,balanced_indices(Folder(),20,42))
        self.assertEqual(len(set(indices)),40)
        self.assertEqual(sum(Folder.targets[i] for i in indices),20)
        with self.assertRaises(ValueError):
            balanced_indices(Folder(),31,42)


if __name__ == '__main__':
    unittest.main()
