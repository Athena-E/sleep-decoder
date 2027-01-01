import unittest

import torch
from torch.nn import functional as F

from fetch_sleepgpt import DEST
from sleepgpt import SLOTS, WIDTH, frozen, modalities


def reference(model, raw):
    """Check compact inference against eight-channel convolutions and masked attention."""
    x, spectrum = modalities(raw)
    tokens = []
    for kind, (data, conv, cls) in enumerate([
        (x, model.patch_embed.proj, model.cls_token),
        (spectrum, model.patch_embed.fft_proj, model.fft_cls_token),
    ]):
        padded = data.new_zeros((len(raw), 8, *data.shape[2:]))
        padded[:, SLOTS] = data
        y = conv(padded).reshape(len(raw), 8, WIDTH, 15).transpose(-1, -2)
        y = y + model.pos_embed + model.channel_embed.unsqueeze(2)
        first = (cls + model.cls_token_pos_embed).expand(len(raw), -1, -1)
        tokens.append(torch.cat([first, y.flatten(1, 2)], 1) + model.token_type_embeddings.weight[kind])
    y = torch.cat(tokens, 1)
    mask = torch.zeros(8, dtype=torch.bool)
    mask[SLOTS] = True
    keep = torch.cat([torch.ones(1, dtype=torch.bool), mask.repeat_interleave(15)]).repeat(2)
    for i, block in enumerate(model.blocks):
        a = block.attn
        bias = torch.cat([a.q_bias, torch.zeros_like(a.v_bias), a.v_bias])
        qkv = F.linear(block.norm1(y), a.qkv.weight, bias)
        q, k, v = qkv.reshape(len(raw), 242, 3, 16, 48).permute(2, 0, 3, 1, 4)
        scores = (q * 48**-.5) @ k.transpose(-1, -2)
        out = scores.masked_fill(~keep, -torch.inf).softmax(-1) @ v
        y = y + block.gamma_1 * a.proj(out.transpose(1, 2).reshape_as(y))
        if i < 10:
            a = block.mlp_time(block.norm2_time(y[:, :121]))
            b = block.mlp_fft(block.norm2_fft(y[:, 121:]))
            y = y + block.gamma_2 * torch.cat([a, b], 1)
        else:
            y = y + block.gamma_2 * block.mlp_tf(block.norm2_tf(y))
    patches = model.norm(y[:, keep]).chunk(2, 1)
    return torch.cat([p[:, 1:].mean(1) for p in patches], -1)


class EncoderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.raw = torch.randn(2, 3, 3000, generator=torch.Generator().manual_seed(42)) * 30

    def test_preprocessing(self):
        x, freq = modalities(self.raw)
        torch.testing.assert_close(x[:, 0], (self.raw[:, 2]+2.0938)/35.4035)
        torch.testing.assert_close(x[:, 1], (self.raw[:, 0]+4.8439e-5)/4.9272)
        torch.testing.assert_close(x[:, 2], (self.raw[:, 1]-7.1748e-5)/3.6142)
        self.assertEqual(freq.shape, (2, 3, 30, 100))
        self.assertTrue(modalities(torch.zeros_like(self.raw))[1].isfinite().all())

    def check_model(self, model):
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        actual = model(self.raw)
        self.assertEqual(actual.shape, (2, 1536))
        torch.testing.assert_close(actual[:1], model(self.raw[:1]), atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(actual, reference(model, self.raw), atol=2e-4, rtol=2e-4)

    def test_random(self):
        self.check_model(frozen(random=True))

    @unittest.skipUnless(DEST.exists(), "Download official SleepGPT weights first")
    def test_pretrained(self):
        self.check_model(frozen())
