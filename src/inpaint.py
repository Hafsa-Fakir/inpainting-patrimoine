"""Interface commune à toutes les méthodes : `method(img, mask, n)` → n propositions.

img  : (B,3,H,W) dans [-1,1] ; mask : (B,1,H,W), 1 = manquant.
Sortie : (B,n,3,H,W), déjà recomposée (pixels connus inchangés).

Méthodes :
  * telea / ns   : méthode simple (OpenCV, diffusion de pixels voisins, sans apprentissage)
  * gan          : GAN conditionnel à bruit z (propositions variées)
  * vqvae_pixelcnn : VQ-VAE + PixelCNN conditionnel (propositions par échantillonnage)
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .data import composite, masked_input
from .models.gan import Generator
from .models.pixelcnn import CondGatedPixelCNN, latent_mask
from .models.vqvae import VQVAE
from .utils import from_uint8, load_checkpoint, resolve_path, to_uint8


class Method:
    name = "method"
    stochastic = False

    def __call__(self, img: torch.Tensor, mask: torch.Tensor, n: int = 1) -> torch.Tensor:
        raise NotImplementedError


# ------------------------------------------------------------------ méthode simple
def opencv_inpaint(img: torch.Tensor, mask: torch.Tensor, algo: str = "telea", radius: int = 5):
    flag = cv2.INPAINT_TELEA if algo == "telea" else cv2.INPAINT_NS
    outs = []
    for x, m in zip(to_uint8(img), mask[:, 0].cpu().numpy().astype(np.uint8)):
        bgr = cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
        res = cv2.cvtColor(cv2.inpaint(bgr, m * 255, radius, flag), cv2.COLOR_BGR2RGB)
        outs.append(from_uint8(res))
    return torch.stack(outs).to(img.device)


class OpenCVMethod(Method):
    stochastic = False

    def __init__(self, algo="telea", radius=5):
        self.algo, self.radius = algo, radius
        self.name = algo

    def __call__(self, img, mask, n=1):
        out = composite(opencv_inpaint(img, mask, self.algo, self.radius), img, mask)
        return out.unsqueeze(1).expand(-1, n, -1, -1, -1).contiguous()


# ------------------------------------------------------------------ GAN
class GANMethod(Method):
    name = "gan"
    stochastic = True

    def __init__(self, ckpt_path, device="cpu"):
        ck = load_checkpoint(ckpt_path, device)
        self.G = Generator(**ck["model_args"]).to(device).eval()
        self.G.load_state_dict(ck["G_ema"] if "G_ema" in ck else ck["G"])
        self.device = device

    @torch.no_grad()
    def __call__(self, img, mask, n=1):
        img, mask = img.to(self.device), mask.to(self.device)
        B = img.size(0)
        x = masked_input(img, mask).repeat_interleave(n, 0)
        m = mask.repeat_interleave(n, 0)
        z = torch.randn(B * n, self.G.z_dim, device=self.device)
        out = composite(self.G(x, m, z), img.repeat_interleave(n, 0), m)
        return out.view(B, n, *out.shape[1:])


# ------------------------------------------------------------------ VQ-VAE + PixelCNN
class VQPixelCNNMethod(Method):
    name = "vqvae_pixelcnn"
    stochastic = True

    def __init__(self, vq_ckpt, pcnn_ckpt, device="cpu", temperature=1.0, top_k=None, dilate=1):
        vq = load_checkpoint(vq_ckpt, device)
        self.vq = VQVAE(**vq["model_args"]).to(device).eval()
        self.vq.load_state_dict(vq["model"])
        pc = load_checkpoint(pcnn_ckpt, device)
        self.pcnn = CondGatedPixelCNN(**pc["model_args"]).to(device).eval()
        self.pcnn.load_state_dict(pc["model"])
        self.device, self.temperature, self.top_k = device, temperature, top_k
        self.dilate = pc.get("latent_dilate", dilate)

    @torch.no_grad()
    def __call__(self, img, mask, n=1):
        img, mask = img.to(self.device), mask.to(self.device)
        B = img.size(0)
        # On pré-remplit le trou avec Telea avant d'encoder : les codes connus proches du trou
        # sont ainsi moins perturbés par les pixels mis à zéro.
        prefilled = composite(opencv_inpaint(img, mask, "telea", 5), img, mask)
        codes = self.vq.encode(prefilled)
        lm = latent_mask(mask, self.vq.downsample, self.dilate)
        codes = codes.repeat_interleave(n, 0)
        lm = lm.repeat_interleave(n, 0)
        sampled = self.pcnn.sample(codes, lm, self.temperature, self.top_k)
        dec = self.vq.decode(sampled)
        out = composite(dec, img.repeat_interleave(n, 0), mask.repeat_interleave(n, 0))
        return out.view(B, n, *out.shape[1:])


# ------------------------------------------------------------------ fabrique
def build_methods(cfg: dict, device, names=None) -> dict[str, Method]:
    """Construit les méthodes dont les checkpoints existent (les autres sont ignorées avec un message)."""
    ck = resolve_path(cfg["paths"]["checkpoints"])
    ecfg = cfg.get("eval", {})
    names = names or ecfg.get("methods", ["telea", "ns", "gan", "vqvae_pixelcnn"])
    methods: dict[str, Method] = {}
    for name in names:
        if name in ("telea", "ns"):
            methods[name] = OpenCVMethod(name, ecfg.get("opencv_radius", 5))
        elif name == "gan":
            p = ck / "gan.pt"
            if p.exists():
                methods[name] = GANMethod(p, device)
            else:
                print(f"[info] {p} introuvable : méthode 'gan' ignorée")
        elif name == "vqvae_pixelcnn":
            p1, p2 = ck / "vqvae.pt", ck / "pixelcnn.pt"
            if p1.exists() and p2.exists():
                methods[name] = VQPixelCNNMethod(p1, p2, device, ecfg.get("temperature", 1.0),
                                                 ecfg.get("top_k"))
            else:
                print(f"[info] {p1.name}/{p2.name} introuvables : méthode 'vqvae_pixelcnn' ignorée")
        else:
            raise ValueError(f"méthode inconnue : {name}")
    return methods
