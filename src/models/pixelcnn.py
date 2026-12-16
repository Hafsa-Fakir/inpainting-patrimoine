"""PixelCNN conditionnel (Gated PixelCNN, van den Oord et al. 2016) sur la grille de codes VQ-VAE.

Problème du PixelCNN classique : il génère en ordre « raster » (haut→bas, gauche→droite)
et ne voit donc pas les codes connus situés SOUS ou À DROITE du trou → raccords visibles.
Solution retenue : on ajoute une branche de conditionnement NON causale qui lit toute la
grille masquée (codes connus + jeton « inconnu ») et le masque. Le PixelCNN prédit alors
chaque code manquant en connaissant :
  * les codes déjà générés (au-dessus / à gauche) via les piles causales ;
  * tout le contexte connu autour du trou via le conditionnement.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Conv2d):
    def __init__(self, cin, cout, kernel_size, mask: torch.Tensor):
        kh, kw = kernel_size
        super().__init__(cin, cout, kernel_size, padding=(kh // 2, kw // 2))
        self.register_buffer("wmask", mask.view(1, 1, kh, kw))

    def forward(self, x):
        return F.conv2d(x, self.weight * self.wmask, self.bias, padding=self.padding)


def vertical_mask(k):
    m = torch.zeros(k, k)
    m[: k // 2 + 1] = 1  # lignes au-dessus + ligne courante (décalée ensuite d'un cran)
    return m


def horizontal_mask(k, mask_type):
    m = torch.zeros(1, k)
    m[0, : k // 2] = 1           # pixels à gauche
    if mask_type == "B":
        m[0, k // 2] = 1         # + pixel courant (couches suivantes)
    return m


def down_shift(x):
    return F.pad(x, (0, 0, 1, 0))[:, :, :-1]


class GatedLayer(nn.Module):
    def __init__(self, ch, k, mask_type, cond_ch):
        super().__init__()
        self.residual = mask_type == "B"
        self.v_conv = MaskedConv2d(ch, 2 * ch, (k, k), vertical_mask(k))
        self.h_conv = MaskedConv2d(ch, 2 * ch, (1, k), horizontal_mask(k, mask_type))
        self.v_to_h = nn.Conv2d(2 * ch, 2 * ch, 1)
        self.h_out = nn.Conv2d(ch, ch, 1)
        self.cond_v = nn.Conv2d(cond_ch, 2 * ch, 1)
        self.cond_h = nn.Conv2d(cond_ch, 2 * ch, 1)

    @staticmethod
    def gate(x):
        a, b = x.chunk(2, 1)
        return torch.tanh(a) * torch.sigmoid(b)

    def forward(self, v, h, c):
        v_raw = self.v_conv(v)
        v_new = self.gate(v_raw + self.cond_v(c))
        h_raw = self.h_conv(h) + self.v_to_h(down_shift(v_raw)) + self.cond_h(c)
        h_new = self.h_out(self.gate(h_raw))
        if self.residual:
            h_new = h_new + h
        return v_new, h_new


class CondNet(nn.Module):
    """Lit la grille masquée en entier (non causal) → carte de conditionnement."""

    def __init__(self, num_codes, cond_ch, n_blocks=4):
        super().__init__()
        self.emb = nn.Embedding(num_codes + 1, cond_ch)   # +1 : jeton « inconnu »
        self.inp = nn.Conv2d(cond_ch + 1, cond_ch, 3, padding=1)
        blocks = []
        for i in range(n_blocks):
            d = 2 ** (i % 3)  # dilatations 1,2,4 → voit loin autour du trou
            blocks.append(nn.Sequential(nn.GroupNorm(8, cond_ch), nn.GELU(),
                                        nn.Conv2d(cond_ch, cond_ch, 3, padding=d, dilation=d)))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, cond_codes, lmask):
        x = self.emb(cond_codes).permute(0, 3, 1, 2)
        x = self.inp(torch.cat([x, lmask], 1))
        for b in self.blocks:
            x = x + b(x)
        return x


class CondGatedPixelCNN(nn.Module):
    def __init__(self, num_codes=512, ch=128, n_layers=12, kernel=5, cond_ch=128, cond_blocks=4):
        super().__init__()
        self.K = num_codes
        self.emb = nn.Embedding(num_codes, ch)
        self.cond_net = CondNet(num_codes, cond_ch, cond_blocks)
        self.layers = nn.ModuleList(
            GatedLayer(ch, 7 if i == 0 else kernel, "A" if i == 0 else "B", cond_ch)
            for i in range(n_layers))
        self.head = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, 2 * ch, 1), nn.ReLU(),
                                  nn.Conv2d(2 * ch, num_codes, 1))

    def condition(self, codes, lmask):
        """codes (B,H,W), lmask (B,1,H,W) 1 = code inconnu."""
        cond_codes = torch.where(lmask[:, 0].bool(), torch.full_like(codes, self.K), codes)
        return self.cond_net(cond_codes, lmask)

    def forward_with_cond(self, codes, c):
        x = self.emb(codes).permute(0, 3, 1, 2)
        v, h = x, x
        for layer in self.layers:
            v, h = layer(v, h, c)
        return self.head(h)  # logits (B,K,H,W)

    def forward(self, codes, lmask):
        return self.forward_with_cond(codes, self.condition(codes, lmask))

    @torch.no_grad()
    def sample(self, codes, lmask, temperature=1.0, top_k: int | None = None):
        """Remplit les codes inconnus (lmask=1) dans l'ordre raster, un par un."""
        codes = codes.clone()
        known = ~lmask[:, 0].bool()
        codes = torch.where(known, codes, torch.zeros_like(codes))
        c = self.condition(codes, lmask)  # le conditionnement ne dépend que des codes connus
        rows, cols = torch.nonzero(lmask[:, 0].any(0), as_tuple=True)  # ordre raster
        for i, j in zip(rows.tolist(), cols.tolist()):
            logits = self.forward_with_cond(codes, c)[:, :, i, j] / max(temperature, 1e-4)
            if top_k:
                kth = logits.topk(top_k, dim=1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            new = torch.multinomial(F.softmax(logits, 1), 1)[:, 0]
            codes[:, i, j] = torch.where(known[:, i, j], codes[:, i, j], new)
        return codes


def latent_mask(mask: torch.Tensor, downsample: int, dilate: int = 1) -> torch.Tensor:
    """Masque pixel (B,1,H,W) → masque latent (B,1,h,w) : une case est inconnue si un seul de ses
    pixels manque ; on dilate d'une case car le champ réceptif de l'encodeur déborde."""
    lm = F.max_pool2d(mask, downsample)
    if dilate > 0:
        lm = F.max_pool2d(lm, 2 * dilate + 1, stride=1, padding=dilate)
    return (lm > 0).float()
