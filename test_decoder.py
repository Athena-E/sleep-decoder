import tempfile
import unittest
from pathlib import Path

import edfio
import numpy as np
import torch

from experiment import chunks, load, metrics, predict
from models import build
from prepare import encode, targets
from replay import Stream


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        self.raw = np.random.default_rng(8).normal(size=(3, 6000)).astype('f')

    def test_sparse_labels_and_future_signal(self):
        x, y = encode(self.raw, [1, 3], 1)
        self.assertEqual(x.shape, (31, 18))
        self.assertEqual(np.flatnonzero(y >= 0).tolist(), [0, 30])
        self.raw[:, 4100:] *= 100
        changed, _ = encode(self.raw, [1, 3], 1)
        np.testing.assert_array_equal(x[:12], changed[:12])
        self.assertFalse(np.allclose(x[12], changed[12]))

    def test_stage_conversion(self):
        ann = [edfio.EdfAnnotation(i*30, 30, "Sleep stage " + c)
               for i, c in enumerate("W1234R?")]
        self.assertEqual(targets(ann, 8).tolist(), [0, 1, 2, 3, 3, 4, -1, -1])

    def test_no_future_attention(self):
        for name in ("linear", "gru", "small", "full"):
            model = build(name, 18, 600).eval()
            x = torch.randn(2, 21, 18)
            with torch.no_grad():
                original = model(x)
                x[:, 10:] *= -50
                torch.testing.assert_close(model(x)[:, :10], original[:, :10])

    def test_control_removes_history_only(self):
        temporal = build("small", 18, 20).eval()
        control = build("independent", 18, 20).eval()
        control.load_state_dict(temporal.state_dict())
        x = torch.randn(2, 20, 18)
        with torch.no_grad():
            torch.testing.assert_close(temporal(x)[:, 0], control(x)[:, 0])
            before = control(x)[:, -1]
            x[:, :-1] *= -20
            torch.testing.assert_close(before, control(x)[:, -1])

    def test_stream_matches_evaluation(self):
        x, y = map(torch.from_numpy, encode(self.raw, [1, 2], 1))
        model = build("small", 18, 8)
        mean, std = torch.zeros(18), torch.ones(18)
        logits, _ = predict(model, [(x, y)], "cpu", 4, 8, mean, std)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "small.pt")
            torch.save(dict(model="small", context=8, weights=model.state_dict(),
                            mean=mean, std=std, stride=1, temperature=1.5), path)
            stream = Stream(path)
            outputs = [stream.push(t) for t in self.raw.reshape(3, 60, 100).transpose(1, 0, 2)]
        self.assertEqual(outputs[:29], [None]*29)
        self.assertTrue(all(p is not None for p in outputs[29:]))
        torch.testing.assert_close(torch.tensor([outputs[29], outputs[-1]]),
                                   (logits/1.5).softmax(-1))

    def test_chunks_keep_nights_separate(self):
        x = torch.arange(17.).reshape(-1, 1)
        y = torch.arange(17) % 5
        y[4:10] = -1
        for context in (1, 5, 10, 600):
            a, b = chunks([(x, y), (x+100, y)], 0, 1, context)
            actual = a[b >= 0].flatten()
            expected = x[y >= 0].flatten()
            torch.testing.assert_close(actual, torch.cat([expected, expected+100]))

    def test_split_and_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(ValueError):
                load(path, dict(train=["SC400"], test=["SC400"]))
            for name, value in [("SC4001", 1), ("SC4002", 3), ("SC4011", 100)]:
                np.savez(path / f"{name}.npz", x=[[value]], y=[2], stride=30)
            _, _, mean, std, _, _ = load(path, dict(train=["SC400"], test=["SC401"]))
            self.assertEqual((mean.item(), std.item()), (2., 1.))

    def test_metrics(self):
        m = metrics(torch.eye(5)*100, torch.arange(5))
        self.assertEqual((m["macro_f1"], m["brier"], m["ece"]), (1., 0., 0.))
