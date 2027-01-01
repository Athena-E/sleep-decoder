"""Inference-only SleepGPT large patch-200 backbone for the three Sleep Cassette leads.

Reference implementation: LordXX505/SleepGPT fcbb2c7, multiway_transformer.py.
Only observed channels enter attention. No masking task, downstream head or optimizer.
"""
import torch
from torch import nn
from torch.nn import functional as F

from fetch_sleepgpt import DEST, verify

WIDTH = 768
SLOTS = [3, 5, 7]  # horizontal EOG, Fpz-Cz, Pz-Oz
SEED = 8678


def norm():
    return nn.LayerNorm(WIDTH, eps=1e-6)


def modalities(raw):
    x = raw[:, [2, 0, 1]]
    mean = x.new_tensor([-2.0938, -4.8439e-5, 7.1748e-5])
    std = x.new_tensor([35.4035, 4.9272, 3.6142])
    x = (x - mean[:, None]) / std[:, None]
    stft = torch.stft(x.flatten(0, 1), 256, 100, 200,
                      torch.hann_window(200, device=x.device), return_complex=True)
    z = stft[:, :100, 1:]
    log = 10 * torch.log10((z.real.square() + z.imag.square()).sqrt() + 1e-8)
    scale = log.std(dim=1, keepdim=True)
    spectrum = torch.where(scale > 0, (log - log.mean(1, keepdim=True)) / scale, 0.)
    return x, spectrum.transpose(1, 2).reshape(len(x), 3, 30, 100)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(WIDTH))
        self.v_bias = nn.Parameter(torch.zeros(WIDTH))
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        b, n, d = x.shape
        bias = torch.cat([self.q_bias, torch.zeros_like(self.q_bias), self.v_bias])
        qkv = F.linear(x, self.qkv.weight, bias)
        q, k, v = qkv.view(b, n, 3, 16, 48).permute(2, 0, 3, 1, 4)
        # Local attention is bidirectional within one fully observed trailing window.
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, d))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, 4 * WIDTH)
        self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.gamma_1 = nn.Parameter(torch.full((WIDTH,), .1))
        self.gamma_2 = nn.Parameter(torch.full((WIDTH,), .1))
        self.norm1 = norm()
        self.attn = Attention()
        self.joint = joint
        for name in (["tf"] if joint else ["time", "fft"]):
            setattr(self, "norm2_" + name, norm())
            setattr(self, "mlp_" + name, MLP())

    def forward(self, x):
        x = x + self.gamma_1 * self.attn(self.norm1(x))
        if self.joint:
            y = self.mlp_tf(self.norm2_tf(x))
        else:
            t, f = x.chunk(2, dim=1)
            y = torch.cat([self.mlp_time(self.norm2_time(t)),
                           self.mlp_fft(self.norm2_fft(f))], dim=1)
        return x + self.gamma_2 * y


class SleepGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv1d(8, 8*WIDTH, 200, 200, groups=8)
        self.patch_embed.fft_proj = nn.Conv2d(8, 8*WIDTH, (2, 100), (2, 100), groups=8)
        for name, length in [("cls_token", 1), ("fft_cls_token", 1), ("pos_embed", 15),
                             ("cls_token_pos_embed", 1), ("channel_embed", 8)]:
            self.register_parameter(name, nn.Parameter(torch.randn(1, length, WIDTH)*.02))
        self.token_type_embeddings = nn.Embedding(2, WIDTH)
        self.blocks = nn.Sequential(*(Block(i >= 10) for i in range(12)))
        self.norm = norm()

    def project(self, x, conv, cls, kind):
        # Grouped convolutions restricted to observed slots, with non-overlapping patches.
        weight = conv.weight.view(8, WIDTH, 200)[SLOTS]
        bias = conv.bias.view(8, WIDTH)[SLOTS]
        patches = x.reshape(len(x), 3, 15, 200)
        z = patches @ weight.transpose(1, 2) + bias[:, None]
        z = z + self.pos_embed + self.channel_embed[:, SLOTS, None]
        first = (cls + self.cls_token_pos_embed).expand(len(x), 1, WIDTH)
        return torch.cat([first, z.flatten(1, 2)], 1) + self.token_type_embeddings.weight[kind]

    def forward(self, raw):
        x, s = modalities(raw)
        time = self.project(x, self.patch_embed.proj, self.cls_token, 0)
        freq = self.project(s, self.patch_embed.fft_proj, self.fft_cls_token, 1)
        y = self.norm(self.blocks(torch.cat([time, freq], dim=1)))
        return y.view(len(x), 2, 46, WIDTH)[:, :, 1:].mean(2).flatten(1)


def frozen(random=False, device="cpu"):
    if random:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            model = SleepGPT()
            for module in model.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
                    nn.init.xavier_uniform_(module.weight.flatten(1))
    else:
        verify(DEST)
        ckpt = torch.load(DEST, map_location="cpu", weights_only=True, mmap=True)
        cfg = ckpt["hyper_parameters"]["config"]
        if cfg["model_arch"] != "backbone_large_patch200" or cfg["use_cb"] or cfg["use_relative_pos_emb"]:
            raise ValueError("Incompatible checkpoint configuration")
        weights = {k.removeprefix("transformer."): v for k, v in ckpt["state_dict"].items()
                   if (k.startswith("transformer.") and k != "transformer.mask_token")
                   or k == "token_type_embeddings.weight"}
        with torch.device("meta"):
            model = SleepGPT()
        model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


class Encoder:
    def __init__(self, name, device="cpu", batch=64):
        if name not in ("sleepgpt", "random"):
            raise ValueError(name)
        self.model = frozen(name == "random", device)
        self.device = device
        self.batch = batch

    @torch.inference_mode()
    def __call__(self, windows):
        outputs = []
        for i in range(0, len(windows), self.batch):
            x = torch.from_numpy(windows[i:i+self.batch].copy()).float().to(self.device)
            outputs.append(self.model(x).cpu())
        return torch.cat(outputs).numpy()
