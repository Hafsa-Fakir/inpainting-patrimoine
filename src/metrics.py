"""Mesures chiffrées.

* PSNR (dB, ↑)  : fidélité pixel à pixel par rapport à l'image d'origine.
* SSIM (↑)      : fidélité des structures locales (contours, motifs).
* LPIPS (↓)     : distance perçue (réseau AlexNet), plus proche du jugement humain.
* L1 trou (↓)   : erreur absolue moyenne dans la zone manquante seulement.
* Diversité (↑) : LPIPS moyen entre les propositions d'une même image (0 = toutes identiques).
* Meilleur-de-n : LPIPS de la proposition la plus proche de l'original (on propose plusieurs
                  complétions plausibles, il est normal qu'une seule ressemble à l'original).

Remarque : il existe plusieurs complétions plausibles d'un même trou. PSNR/SSIM pénalisent une
complétion réaliste mais différente de l'original : il faut donc les lire avec LPIPS et les figures.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
from skimage.metrics import structural_similarity

from .utils import to_uint8


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) dans [-1,1] → (B,)"""
    mse = ((pred - target) / 2).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10 * torch.log10(1 / mse)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p, t = to_uint8(pred), to_uint8(target)
    return torch.tensor([structural_similarity(a, b, channel_axis=2, data_range=255)
                         for a, b in zip(p, t)])


def hole_l1(pred, target, mask) -> torch.Tensor:
    err = ((pred - target).abs() / 2 * mask).sum(dim=(1, 2, 3))
    return err / (mask.sum(dim=(1, 2, 3)) * 3).clamp_min(1)


class LPIPS:
    def __init__(self, device):
        import lpips  # import tardif : télécharge les poids au premier appel
        self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, a, b) -> torch.Tensor:
        return self.fn(a.to(self.device), b.to(self.device)).flatten().cpu()


def diversity(lp: LPIPS, proposals: torch.Tensor) -> torch.Tensor:
    """proposals (B,n,3,H,W) → LPIPS moyen sur toutes les paires (B,)."""
    n = proposals.size(1)
    if n < 2:
        return torch.zeros(proposals.size(0))
    pairs = list(itertools.combinations(range(n), 2))
    return torch.stack([lp(proposals[:, i], proposals[:, j]) for i, j in pairs]).mean(0)


def summarize(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
