"""Inverse-slice identity, true saturated logits, signed margins and resume contracts."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from sklearn.decomposition import PCA
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import Discriminator
from task3_decision_common import two_component_pca,signed_margins,infer,prepare_output


class DecisionTests(unittest.TestCase):
    def test_two_component_inverse_is_full_zero_omitted_inverse(self):
        rng=np.random.default_rng(42)
        pca=PCA(svd_solver='full').fit(rng.normal(size=(30,5)))
        grid=rng.normal(size=(20,2))
        full=np.zeros((20,5));full[:,:2]=grid
        np.testing.assert_allclose(two_component_pca(pca).inverse_transform(grid),pca.inverse_transform(full),atol=1e-14)
        np.testing.assert_array_equal(two_component_pca(pca).mean_,pca.mean_)

    def test_signed_label_convention(self):
        np.testing.assert_array_equal(signed_margins([0,1,0,1],[-2,3,1,-1]),[2,3,-1,-1])

    def test_saturated_probabilities_preserve_actual_logit(self):
        head=Discriminator([]).eval()
        with torch.no_grad():head.model[0].weight.zero_();head.model[0].bias.fill_(80)
        logits,p=infer(head,np.zeros((2,2048),dtype=np.float32),torch.device('cpu'))
        np.testing.assert_array_equal(logits,[80,80]);np.testing.assert_array_equal(p,[1,1])
        np.testing.assert_array_equal(signed_margins([0,1],logits),[-80,80])
        with torch.no_grad():head.model[0].bias.zero_()
        logits,p=infer(head,np.zeros((2,2048),dtype=np.float32),torch.device('cpu'))
        self.assertEqual(int((signed_margins([0,1],logits)<0).sum()),0)
        self.assertEqual(int(((p>=.5)!=np.array([0,1])).sum()),1) # exact threshold tie

    def test_resume_rejects_changed_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            prepare_output(path,{'seed':42},False)
            prepare_output(path,{'seed':42},True)
            with self.assertRaises(ValueError):prepare_output(path,{'seed':123},True)
            with self.assertRaises(FileExistsError):prepare_output(path,{'seed':42},False)


if __name__=='__main__':unittest.main()
