"""Analytical scatter, train-only fitting, and exact hidden activation invariants."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import Discriminator
from task3_pca_analysis import fit_train_pca, hidden_and_scores, separation_metrics, silhouette_subset


class PCATests(unittest.TestCase):
    def test_fit_is_independent_of_validation_values(self):
        train=np.array([[0.,0.],[2.,0.],[4.,0.],[6.,0.]])
        first,_,z=fit_train_pca(train,np.array([[100.,100.]]))
        second,_,_=fit_train_pca(train,np.array([[-900.,30.]]))
        np.testing.assert_array_equal(first.mean_,[3.,0.])
        np.testing.assert_array_equal(first.components_,second.components_)
        self.assertEqual(z.shape,(1,2))
        self.assertAlmostEqual(first.explained_variance_ratio_[0],1)

    def test_known_scatter_and_centroid_distance(self):
        x=np.array([[0.,0.],[2.,0.],[4.,0.],[6.,0.]])
        metrics=separation_metrics(x,np.array([0,0,1,1]),np.arange(4))
        self.assertEqual(metrics['within_class_scatter'],4)
        self.assertEqual(metrics['between_class_scatter'],16)
        self.assertEqual(metrics['centroid_distance'],4)
        self.assertEqual(metrics['fisher_trace_ratio'],4)

    def test_hidden_hook_matches_classifier_input_and_forward(self):
        torch.manual_seed(42)
        features=np.random.default_rng(42).normal(size=(6,2048)).astype(np.float32)
        for widths in ([512,256],[128]):
            head=Discriminator(widths).eval().requires_grad_(False)
            captured=[]
            hook=head.model[-2].register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0].clone()))
            with torch.inference_mode():
                expected=head(torch.from_numpy(features)).flatten().numpy()
            hook.remove()
            hidden,scores=hidden_and_scores(head,features,10,torch.device('cpu'))
            np.testing.assert_array_equal(hidden,captured[0].numpy())
            np.testing.assert_array_equal(scores,expected)
            self.assertEqual(hidden.shape,(6,widths[-1]))

    def test_metric_sampling_is_balanced_fixed_without_replacement(self):
        labels=np.array([0]*30+[1]*30)
        rows=silhouette_subset(labels,10,42)
        np.testing.assert_array_equal(rows,silhouette_subset(labels,10,42))
        self.assertEqual(len(set(rows)),20)
        np.testing.assert_array_equal(np.bincount(labels[rows]),[10,10])


if __name__=='__main__':unittest.main()
