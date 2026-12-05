"""Task 2 invariants and exact CPU interrupted/resumed training equivalence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
import yaml

from common import sha256
from task2_learning_curve import BatchSchedule, budget, train_run
from task2_support import (DEFAULT_CONFIG, atomic_json, build_plan, cache_identity,
                           cache_path, epoch_batches, nested_subsets, validate_cache)


class LearningCurveTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(DEFAULT_CONFIG.read_text())
        self.config['mode'] = 'smoke'
        self.config['experiment'] = copy.deepcopy(self.config['modes']['smoke'])
        torch.set_num_threads(2)

    def test_nested_balanced_without_replacement_and_seed_effect(self):
        labels = [0]*100+[1]*100
        for seed in (42,123,2026):
            subsets = nested_subsets(labels,[5,20,100],seed)
            self.assertEqual(subsets,nested_subsets(labels,[5,20,100],seed))
            previous = set()
            for size,rows in subsets.items():
                self.assertEqual(len(set(rows)),2*size)
                self.assertEqual(sum(labels[i] for i in rows),size)
                self.assertTrue(previous.issubset(rows))
                previous = set(rows)
        self.assertNotEqual(nested_subsets(labels,[5],42),nested_subsets(labels,[5],123))
        with self.assertRaises(ValueError):
            nested_subsets(labels,[101],42)

    def test_sampler_tails_resume_and_budget_protocols(self):
        labels = np.array([0]*50+[1]*50)
        rows = list(range(100))
        sampler = BatchSchedule(rows,labels,50,42,32)
        self.assertEqual([len(x) for x in sampler.batch(0)],[32,32])
        self.assertEqual([len(x) for x in sampler.batch(1)],[18,18])
        resumed = BatchSchedule(rows,labels,50,42,32)
        for step in (0,1,2,5):
            for actual,expected,independent in zip(sampler.batch(step),resumed.batch(step),epoch_batches(rows,labels,50,42,step)):
                np.testing.assert_array_equal(actual,expected)
                np.testing.assert_array_equal(actual,independent)
        self.assertEqual(budget(50,self.config,'steps'),budget(500,self.config,'steps'))
        self.assertEqual(budget(50,self.config,'epochs')[0],4)
        self.assertEqual(budget(500,self.config,'epochs')[0],32)

    def test_plan_only_train_valid_and_fixed_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # No test folder exists: the planner must never require it.
            for split in ('train','valid'):
                for label in ('real','fake'):
                    target = root/split/label
                    target.mkdir(parents=True)
                    for i in range(4):
                        Image.new('RGB',(8,8),(i,30,80)).save(target/f'{i}.png')
            config = self.config
            config['paths']['data_root'] = str(root)
            config['experiment'].update(sizes_per_class=[1,2,4],seeds=[42,123],validation_per_class=2)
            plan = build_plan(config)
            self.assertEqual(len(plan['valid_rows']),4)
            for run in plan['runs']:
                self.assertTrue(all(plan['manifest'][i]['split']=='train' for i in run['train_rows']))
            original,_ = cache_identity(plan)
            manifest_path = root/plan['manifest'][0]['path']
            Image.new('RGB',(8,8),(99,99,99)).save(manifest_path)
            changed,_ = cache_identity(build_plan(config))
            self.assertNotEqual(original,changed)

    def test_cache_missing_verification_incomplete_and_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config
            config['paths']['cache_root'] = directory
            plan = dict(manifest=[dict(row=0,path='train/fake/a.png',label=0,split='train',image_sha256='test')])
            key,recipe = cache_identity(plan)
            path = cache_path(config,key)
            path.mkdir(parents=True)
            np.save(path/'features.npy',np.zeros((1,2048),dtype=np.float32))
            metadata = dict(recipe=recipe,manifest=plan['manifest'],complete=False,features_sha256=sha256(path/'features.npy'))
            atomic_json(path/'metadata.json',metadata)
            with self.assertRaises(ValueError):
                validate_cache(config,plan)
            metadata['complete'] = True
            atomic_json(path/'metadata.json',metadata)
            with self.assertRaises(ValueError):
                validate_cache(config,plan)
            atomic_json(path/'verification.json',dict(passed=True))
            validate_cache(config,plan)
            np.save(path/'features.npy',np.ones((1,2048),dtype=np.float32))
            with self.assertRaises(ValueError):
                validate_cache(config,plan)

    def test_exact_interrupted_resume_and_fresh_initialization(self):
        rng = np.random.default_rng(2026)
        features = rng.normal(0,.1,(24,2048)).astype(np.float32)
        labels = np.array([0]*8+[1]*8+[0]*4+[1]*4)
        features[:,0] += labels*.5
        manifest = [dict(row=i,path=f'{"train" if i<16 else "valid"}/{i}.png',label=int(labels[i]),
                         split='train' if i<16 else 'valid',image_sha256='synthetic') for i in range(24)]
        plan = dict(manifest=manifest,valid_rows=list(range(16,24)))
        run = dict(seed=42,size_per_class=8,train_rows=list(range(16)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = train_run(self.config,plan,run,features,labels,'synthetic',torch.device('cpu'),'steps',root/'reference')
            paused = train_run(self.config,plan,run,features,labels,'synthetic',torch.device('cpu'),'steps',root/'resumed',stop_after=1)
            self.assertIsNone(paused)
            actual = train_run(self.config,plan,run,features,labels,'synthetic',torch.device('cpu'),'steps',root/'resumed',resume=True)
            self.assertEqual(expected['best_head_sha256'],actual['best_head_sha256'])
            self.assertEqual(expected['bce'],actual['bce'])
            self.assertEqual(actual['optimizer_updates'],4)
            self.assertEqual(actual['examples_seen_per_class'],32)
            self.assertEqual(actual['epochs_completed'],4)
            small = dict(seed=42,size_per_class=4,train_rows=list(range(4))+list(range(8,12)))
            smaller = train_run(self.config,plan,small,features,labels,'synthetic',torch.device('cpu'),'steps',root/'smaller')
            self.assertEqual(expected['initial_state_sha256'],smaller['initial_state_sha256'])
            paused_after_validation = train_run(self.config,plan,run,features,labels,'synthetic',torch.device('cpu'),'steps',root/'resume_after_val',stop_after=2)
            self.assertIsNone(paused_after_validation)
            resumed_after_validation = train_run(self.config,plan,run,features,labels,'synthetic',torch.device('cpu'),'steps',root/'resume_after_val',resume=True)
            self.assertEqual(expected['best_head_sha256'],resumed_after_validation['best_head_sha256'])
            changed = copy.deepcopy(self.config)
            changed['experiment']['optimizer_steps'] = 5
            with self.assertRaises(ValueError):
                train_run(changed,plan,run,features,labels,'synthetic',torch.device('cpu'),'steps',root/'resumed',resume=True)


if __name__ == '__main__':
    unittest.main()
