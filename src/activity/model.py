"""Small temporal classifier over per-frame features [B, T, D] -> outcome logits."""
from __future__ import annotations

import torch
import torch.nn as nn

ACTIVITIES = ["normal", "wide", "legbye", "four", "six"]


class TemporalBlock(nn.Module):
    def __init__(self, d: int, k: int = 3, p: float = 0.2):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=k // 2)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x):  # [B, T, d]
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x + self.drop(torch.nn.functional.gelu(y)))


class TemporalClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = len(ACTIVITIES), hidden: int = 256,
                 n_blocks: int = 2, p: float = 0.3, t: int = 16):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(0.1)
        self.proj = nn.Linear(in_dim, hidden)
        self.pos = nn.Parameter(torch.zeros(1, t, hidden))
        self.blocks = nn.Sequential(*[TemporalBlock(hidden, 3, p) for _ in range(n_blocks)])
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(hidden, n_classes))

    def forward(self, x):  # x: [B, T, D]
        h = self.proj(self.in_drop(self.in_norm(x)))
        h = h + self.pos[:, : h.shape[1]]
        h = self.blocks(h)
        h, _ = self.gru(h)
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)  # [B, T]
        pooled = (h * w.unsqueeze(-1)).sum(1)
        return self.head(pooled), w


class GatedCloseupClassifier(nn.Module):
    """Scene + pose trunk, with umpire and striker close-ups added through learned gates.

    Simply concatenating the close-ups triples the input size and overfits on a few hundred clips. Here each
    close-up is squeezed to a few dims, and a gate decides per frame how much of it to add.
    Input per frame: [scene emb, umpire emb, striker emb, umpire found, striker found, pose signal].
    """

    def __init__(self, n_classes: int = len(ACTIVITIES), t: int = 24, emb: int = 768, sig: int = 10,
                 small: int = 48, hidden: int = 256, view_drop: float = 0.2):
        super().__init__()
        self.emb, self.sig, self.view_drop = emb, sig, view_drop
        self.base = TemporalClassifier(emb + sig, n_classes, hidden=hidden, t=t)
        self.pr = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(emb), nn.Dropout(0.4), nn.Linear(emb, small), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(small, hidden)) for _ in range(2)])
        self.gate = nn.ModuleList([nn.Linear(hidden * 2, 1) for _ in range(2)])

    def forward(self, x):  # x: [B, T, 3 * emb + 2 + sig]
        b, e = self.base, self.emb
        h = b.proj(b.in_drop(b.in_norm(torch.cat([x[..., :e], x[..., -self.sig:]], -1))))
        add = 0
        for k in range(2):
            found = x[..., 3 * e + k:3 * e + k + 1]
            if self.training:       # sometimes hide a close-up, so the model can do without it
                found = found * (torch.rand(len(x), 1, 1, device=x.device) > self.view_drop)
            u = self.pr[k](x[..., e * (k + 1):e * (k + 2)])
            add = add + found * torch.sigmoid(self.gate[k](torch.cat([h, u], -1))) * u
        h = h + add + b.pos[:, :h.shape[1]]
        h, _ = b.gru(b.blocks(h))
        w = torch.softmax(b.attn(h).squeeze(-1), dim=1)
        return b.head((h * w.unsqueeze(-1)).sum(1)), w


def build_model(kind: str, in_dim: int, n_classes: int, t: int) -> nn.Module:
    if kind == "gated":
        return GatedCloseupClassifier(n_classes, t=t)
    return TemporalClassifier(in_dim, n_classes, t=t)
