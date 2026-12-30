import torch
from torch import nn
from torch.nn import functional as F

from physics import A0, AC

TAU_MAX = 0.8e-5 / (0.291 * (4e-5)**2 * 2e-4)
TAU_MIN = 0.75 * TAU_MAX


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64)
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return F.gelu(self.norm(self.linear(x)) + x)


class AIMPINN(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.embedding = nn.Parameter(torch.randn(3, 64) * 0.02)
        self.inputs = nn.ModuleList(nn.Linear(1, 64) for _ in range(3))
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.project = nn.Linear(192, 64)
        self.blocks = nn.Sequential(*(ResidualBlock() for _ in range(3)))
        self.out = nn.Linear(64, 1)
        for layer in (*self.inputs, self.project, self.out):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.out.weight.mul_(0.01)

    def forward(self, a, T, tau):
        inputs = (2 * (a - A0) / (AC - A0) - 1, 2 * (T - 298.15) / 155 - 1,
                  2 * (tau - TAU_MIN) / (TAU_MAX - TAU_MIN) - 1)
        tokens = torch.stack([layer(x) for layer, x in zip(self.inputs, inputs)], dim=1) + self.embedding
        attn = self.attention
        qkv = F.linear(tokens, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = (z.reshape(-1, 3, 4, 16).transpose(1, 2) for z in qkv.chunk(3, dim=-1))
        weights = torch.softmax((q @ k.transpose(-2, -1)) / 4, dim=-1)
        mixed = attn.out_proj((weights @ v).transpose(1, 2).reshape(-1, 3, 64))
        x = self.blocks(self.project(mixed.flatten(1)))
        return F.softplus(self.out(x)) * ((a - A0) / (AC - A0)).clamp_min(0) * self.scale
