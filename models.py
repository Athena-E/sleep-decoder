"""All models emit per-token logits in W, N1, N2, N3, REM order."""
import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, angles):
    a, b = x.chunk(2, dim=-1)
    c, s = angles.cos(), angles.sin()
    return torch.cat((a*c - b*s, a*s + b*c), -1)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % (2 * heads):
            raise ValueError("RoPE needs an even number of features per head")
        self.heads = heads
        dim = width // heads
        self.register_buffer("freq", 10000 ** (-torch.arange(0, dim, 2) / dim))
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3*width))
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                 nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        angles = torch.outer(torch.arange(length, device=x.device), self.freq)
        z = F.scaled_dot_product_attention(rotate(q, angles), rotate(k, angles), v,
                                           is_causal=True)
        x = x + self.out(z.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(x)


class Decoder(nn.Module):
    def __init__(self, inputs, width=64, layers=2, heads=4, context=20):
        super().__init__()
        self.context = context
        self.body = nn.Sequential(nn.Linear(inputs, width),
                                  *(Block(width, heads) for _ in range(layers)),
                                  nn.LayerNorm(width))
        self.stage = nn.Linear(width, 5)

    def forward(self, x):
        if x.size(1) > self.context:
            raise ValueError("Input exceeds context")
        return self.stage(self.body(x))


class Independent(Decoder):
    """Identical weights and training batches, but no cross-token attention."""

    def forward(self, x):
        return super().forward(x.reshape(-1, 1, x.size(-1))).reshape(*x.shape[:2], 5)


class Recurrent(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.gru = nn.GRU(inputs, 64, batch_first=True)
        self.stage = nn.Linear(64, 5)

    def forward(self, x):
        return self.stage(self.gru(x)[0])


def build(name, inputs, context):
    if name == "linear":
        return nn.Linear(inputs, 5)
    if name == "gru":
        return Recurrent(inputs)
    if name == "independent":
        return Independent(inputs, context=context)
    if name == "small":
        return Decoder(inputs, context=context)
    if name == "full":
        return Decoder(inputs, 512, 6, 8, context)
    raise ValueError(name)
