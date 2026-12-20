"""GAN d'inpainting.

Générateur : encodeur-décodeur à convolutions « gated » (adaptées aux trous irréguliers),
blocs résiduels dilatés au centre (grand champ réceptif) et un bruit z injecté au goulot
pour pouvoir produire plusieurs propositions différentes.
Discriminateur : SN-PatchGAN (normalisation spectrale, jugement par patchs).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class GatedConv(nn.Module):
    """y = ELU(conv_f(x)) * sigmoid(conv_g(x)) : le réseau apprend où faire confiance aux pixels."""

    def __init__(self, cin, cout, k=3, stride=1, dilation=1, act=True):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv = nn.Conv2d(cin, 2 * cout, k, stride, pad, dilation=dilation)
        self.act = act

    def forward(self, x):
        f, g = self.conv(x).chunk(2, dim=1)
        if self.act:
            f = F.elu(f)
        return f * torch.sigmoid(g)


class ResGated(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.c1 = GatedConv(ch, ch, 3, dilation=dilation)
        self.c2 = GatedConv(ch, ch, 3)

    def forward(self, x):
        return x + self.c2(self.c1(x))


class Generator(nn.Module):
    def __init__(self, base: int = 48, z_dim: int = 32, n_down: int = 3,
                 dilations=(2, 4, 8, 16)):
        super().__init__()
        self.z_dim = z_dim
        chs = [base * min(2 ** i, 4) for i in range(n_down + 1)]  # ex. 48, 96, 192, 192
        self.inp = GatedConv(4, chs[0], 5)
        self.down = nn.ModuleList(GatedConv(chs[i], chs[i + 1], 3, stride=2) for i in range(n_down))
        c = chs[-1]
        self.z_proj = nn.Linear(z_dim, c) if z_dim > 0 else None
        self.mid = nn.Sequential(*[ResGated(c, d) for d in dilations])
        self.up = nn.ModuleList()
        for i in reversed(range(n_down)):
            # skip connection : on concatène les features de l'encodeur de même résolution
            self.up.append(GatedConv(chs[i + 1] + chs[i + 1], chs[i], 3))
        self.out = nn.Sequential(GatedConv(chs[0] + chs[0], chs[0] // 2, 3),
                                 nn.Conv2d(chs[0] // 2, 3, 3, padding=1))

    def forward(self, img_masked: torch.Tensor, mask: torch.Tensor, z: torch.Tensor | None = None):
        x = self.inp(torch.cat([img_masked, mask], 1))
        skips = [x]
        for d in self.down:
            x = d(x)
            skips.append(x)
        if self.z_proj is not None:
            if z is None:
                z = torch.randn(x.size(0), self.z_dim, device=x.device)
            x = x + self.z_proj(z)[:, :, None, None]
        x = self.mid(x)
        for up in self.up:
            x = torch.cat([x, skips.pop()], 1)
            x = F.interpolate(up(x), scale_factor=2, mode="nearest")
        x = torch.cat([x, skips.pop()], 1)
        return torch.tanh(self.out(x))


class PatchDiscriminator(nn.Module):
    """SN-PatchGAN : sortie = carte de scores, un par patch de l'image."""

    def __init__(self, base: int = 64, n_layers: int = 5):
        super().__init__()
        layers, cin = [], 4
        for i in range(n_layers):
            cout = base * min(2 ** i, 4)
            layers += [spectral_norm(nn.Conv2d(cin, cout, 5, 2 if i < n_layers - 1 else 1, 2)),
                       nn.LeakyReLU(0.2, inplace=True)]
            cin = cout
        layers.append(spectral_norm(nn.Conv2d(cin, 1, 3, 1, 1)))
        self.net = nn.Sequential(*layers)

    def forward(self, img, mask):
        return self.net(torch.cat([img, mask], 1))


class VGGPerceptual(nn.Module):
    """Perte perceptuelle (VGG16 jusqu'à relu3_3), optionnelle."""

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in feats.parameters():
            p.requires_grad_(False)
        self.feats = feats
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        a = ((a + 1) / 2 - self.mean) / self.std
        b = ((b + 1) / 2 - self.mean) / self.std
        return F.l1_loss(self.feats(a), self.feats(b))


def mode_seeking_loss(out1, out2, mask, z1, z2, margin=0.15, eps=1e-5):
    """Mode seeking (d'après Mao et al., 2019), version bornée : pénalise deux propositions trop
    proches, jusqu'à un écart `margin`, puis s'annule.

    L'écart est mesuré dans le trou seulement. La forme d'origine (1 / écart moyen sur toute l'image)
    n'est pas bornée et explose pour les petits trous : le générateur y répondait par des aplats de
    couleurs aléatoires."""
    diff = ((out1 - out2).abs() * mask).sum(dim=(1, 2, 3)) / (3 * mask.sum(dim=(1, 2, 3)) + eps)
    ratio = diff / ((z1 - z2).abs().mean(dim=1) + eps)
    return F.relu(margin - ratio).mean()


def n_down_for(size: int) -> int:
    """128 → 3 sous-échantillonnages (goulot 16×16), 256 → 4."""
    return max(2, int(math.log2(size)) - 4)
