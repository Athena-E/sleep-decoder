import unittest
from collections import Counter

import numpy as np
import torch

from experiment import chunks
from study import FEATURES, HEADS, SEEDS, folds, manifest
from study_train import lazy_chunks, spec, summarize


class StudyTest(unittest.TestCase):
    def test_people(self):
        people = {n[:5] for n in manifest()}
        self.assertEqual(len(people), 78)
        for split in folds():
            self.assertEqual(Counter(sum(split.values(), [])), Counter(people))
        for group in ["test", "validation"]:
            self.assertEqual(Counter(p for f in folds() for p in f[group]), Counter(people))

    def test_jobs(self):
        self.assertEqual({spec(i) for i in range(200)},
                         {(m,s,f) for m in HEADS for s in SEEDS for f in range(10)})
        with self.assertRaises(ValueError):
            spec(200)

    def test_batches(self):
        nights = [(torch.randn(n, 6), torch.arange(n) % 5) for n in [123, 59]]
        nights[0][1][4:35] = -1
        x, y = chunks(nights, 1., 2., 20)
        a, b = lazy_chunks(nights, 1., 2., 20)
        order = torch.randperm(len(x))
        torch.testing.assert_close(x[order], a[order])
        torch.testing.assert_close(y[order], b[order])

    def test_subject_level_bootstrap(self):
        rows = []
        for i in range(200):
            model, seed, fold = spec(i)
            split = folds()[fold]
            for feature in FEATURES:
                value = (1. if feature == "sleepgpt" else 0.) + seed/10000
                rows.append(dict(model=model, seed=seed, fold=fold, split=split, inputs={},
                                 feature=feature, subjects={p:dict(raw=dict(macro_f1=value))
                                                            for p in split["test"]}))
        out = summarize(rows)
        self.assertEqual(out["all"]["small"]["sleepgpt_minus_random"]["n"], 78)
        delta = out["outside_pilot"]["small"]["sleepgpt_minus_random"]
        self.assertEqual(delta["n"], 72)
        np.testing.assert_allclose(delta["ci95"], [1., 1.])
        with self.assertRaises(ValueError):
            summarize(rows+[rows[-1]])
