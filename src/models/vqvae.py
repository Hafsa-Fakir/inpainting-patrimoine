"""VQ-VAE : transforme une image en une grille de codes visuels (indices d'un dictionnaire).

128×128 avec downsample=4 → grille 32×32 de codes parmi K=512.
Dictionnaire mis à jour par moyenne mobile exponentielle (EMA) + relance des codes morts.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch, hidden=None):
        super().__init__()
        hidden = hidden or ch // 2
        self.block = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, hidden, 3, padding=1),
                                   nn.ReLU(), nn.Conv2d(hidden, ch, 1))

    def forward(self, x):
        return x + self.block(x)


class Encoder(nn.Module):
    def __init__(self, ch, n_down, n_res, emb_dim):
        super().__init__()
        layers, cin = [], 3
        for i in range(n_down):
            cout = ch if i == n_down - 1 else ch // 2
            layers += [nn.Conv2d(cin, cout, 4, 2, 1), nn.ReLU()]
            cin = cout
        layers += [nn.Conv2d(cin, ch, 3, padding=1)]
        layers += [ResBlock(ch) for _ in range(n_res)]
        layers += [nn.ReLU(), nn.Conv2d(ch, emb_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, ch, n_down, n_res, emb_dim):
        super().__init__()
        layers = [nn.Conv2d(emb_dim, ch, 3, padding=1)]
        layers += [ResBlock(ch) for _ in range(n_res)]
        layers += [nn.ReLU()]
        cin = ch
        for i in range(n_down):
            last = i == n_down - 1
            cout = 3 if last else ch // 2
            layers += [nn.ConvTranspose2d(cin, cout, 4, 2, 1)]
            if not last:
                layers += [nn.ReLU()]
            cin = cout
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return torch.tanh(self.net(z))


class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_codes=512, dim=64, beta=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.beta, self.decay, self.eps = num_codes, dim, beta, decay, eps
        embed = torch.randn(num_codes, dim) * 0.1
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.zeros(num_codes))
        self.register_buffer("embed_avg", embed.clone())

    def codes(self, z: torch.Tensor) -> torch.Tensor:
        """z (B,D,H,W) → indices (B,H,W)."""
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.D)
        d = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t()
             + self.embed.pow(2).sum(1)[None])
        return d.argmin(1).view(z.size(0), z.size(2), z.size(3))

    def lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """indices (B,H,W) → vecteurs (B,D,H,W)."""
        return F.embedding(idx, self.embed).permute(0, 3, 1, 2).contiguous()

    def forward(self, z):
        idx = self.codes(z)
        zq = self.lookup(idx)
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx.view(-1), self.K).type_as(z)
                flat = z.permute(0, 2, 3, 1).reshape(-1, self.D)
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                size = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embed.copy_(self.embed_avg / size[:, None])
                # relance des codes morts : on les replace sur des vecteurs du batch
                dead = self.cluster_size < 1e-3
                if dead.any():
                    rnd = flat[torch.randint(0, flat.size(0), (int(dead.sum()),), device=z.device)]
                    self.embed[dead] = rnd
                    self.embed_avg[dead] = rnd
                    self.cluster_size[dead] = 1.0
        commit = F.mse_loss(z, zq.detach())
        zq = z + (zq - z).detach()  # straight-through estimator
        probs = torch.bincount(idx.view(-1), minlength=self.K).float() / idx.numel()
        perplexity = torch.exp(-(probs * torch.log(probs + 1e-10)).sum())
        return zq, self.beta * commit, idx, perplexity


class VQVAE(nn.Module):
    def __init__(self, ch=128, downsample=4, n_res=2, emb_dim=64, num_codes=512, beta=0.25, decay=0.99):
        super().__init__()
        n_down = int(round(math.log2(downsample)))
        self.downsample = 2 ** n_down
        self.encoder = Encoder(ch, n_down, n_res, emb_dim)
        self.quantizer = VectorQuantizerEMA(num_codes, emb_dim, beta, decay)
        self.decoder = Decoder(ch, n_down, n_res, emb_dim)

    @property
    def num_codes(self) -> int:
        return self.quantizer.K

    def forward(self, x):
        zq, vq_loss, idx, ppl = self.quantizer(self.encoder(x))
        return self.decoder(zq), vq_loss, idx, ppl

    @torch.no_grad()
    def encode(self, x) -> torch.Tensor:
        return self.quantizer.codes(self.encoder(x))

    @torch.no_grad()
    def decode(self, idx) -> torch.Tensor:
        return self.decoder(self.quantizer.lookup(idx))
