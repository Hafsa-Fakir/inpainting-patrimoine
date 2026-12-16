"""Démo interactive : charger une image, marquer la zone abîmée, obtenir 4 propositions.

    python demo/app.py                    # http://127.0.0.1:7860
    python demo/app.py --share            # lien public temporaire (utile sur Colab)

Deux façons de définir la zone manquante :
  1. peindre directement sur l'image avec le pinceau ;
  2. ou cocher « masque automatique » (carré / central / irrégulier, 10-40 %).
Les méthodes dont le checkpoint est absent sont simplement masquées de la liste.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import masked_input  # noqa: E402
from src.inpaint import build_methods  # noqa: E402
from src.masks import make_mask  # noqa: E402
from src.utils import get_device, load_config, to_uint8  # noqa: E402

LABELS = {"telea": "Méthode simple (Telea)", "ns": "Méthode simple (Navier-Stokes)",
          "gan": "GAN", "vqvae_pixelcnn": "VQ-VAE + PixelCNN"}
DISPLAY = 384  # taille d'affichage des résultats


def square_crop(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    s = min(h, w)
    return a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]


def build_app(cfg: dict, device) -> gr.Blocks:
    size = cfg["data"]["size"]
    methods = build_methods(cfg, device)
    choices = [(LABELS.get(k, k), k) for k in methods]

    def run(editor, method_name, auto, kind, ratio, temperature, seed):
        if editor is None or editor.get("background") is None:
            raise gr.Error("Chargez d'abord une image.")
        bg = np.asarray(editor["background"])
        rgb = square_crop(bg[..., :3].astype(np.uint8))
        if auto:
            m = make_mask(kind, ratio / 100, size, size, np.random.default_rng(int(seed)))
        else:
            layers = editor.get("layers") or []
            if not layers:
                raise gr.Error("Peignez la zone à compléter, ou cochez « masque automatique ».")
            alpha = np.zeros(bg.shape[:2], bool)
            for layer in layers:
                layer = np.asarray(layer)
                alpha |= (layer[..., 3] > 0) if layer.ndim == 3 and layer.shape[2] == 4 else (layer.max(-1) > 0)
            m_full = square_crop(alpha.astype(np.uint8) * 255)
            m = (np.asarray(Image.fromarray(m_full).resize((size, size), Image.NEAREST)) > 127).astype(np.uint8)
            if m.sum() == 0:
                raise gr.Error("Le masque est vide : peignez la zone à compléter.")
        img = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BICUBIC))
        x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1
        mt = torch.from_numpy(m).float()[None, None]

        method = methods[method_name]
        if hasattr(method, "temperature"):
            method.temperature = float(temperature)
        torch.manual_seed(int(seed))
        props = method(x, mt, 4)[0]  # (4,3,H,W)

        def up(a):
            return Image.fromarray(a).resize((DISPLAY, DISPLAY), Image.LANCZOS)

        damaged = to_uint8(masked_input(x[0], mt[0]) + mt[0])  # trou affiché en blanc
        gallery = [(up(p), f"proposition {i+1}") for i, p in enumerate(to_uint8(props))]
        note = ("" if method.stochastic else
                "ℹ️ Méthode déterministe : les 4 propositions sont identiques.")
        return up(damaged), gallery, note

    with gr.Blocks(title="Restauration du patrimoine par inpainting") as app:
        gr.Markdown("# Restauration de zelliges et manuscrits par inpainting\n"
                    "Chargez une image, **peignez la zone abîmée** (ou utilisez un masque automatique), "
                    "choisissez une méthode et obtenez **4 propositions**. "
                    f"Les images sont traitées en {size}×{size} pixels (recadrage carré central).")
        with gr.Row():
            with gr.Column():
                editor = gr.ImageEditor(label="Image (peindre la zone manquante)", type="numpy",
                                        image_mode="RGBA", height=420,
                                        brush=gr.Brush(colors=["#ffffff"], color_mode="fixed", default_size=20))
                method = gr.Dropdown(choices, value=choices[-1][1], label="Méthode")
                with gr.Accordion("Options", open=False):
                    auto = gr.Checkbox(False, label="masque automatique (ignore le dessin)")
                    kind = gr.Radio(["square", "central", "irregular"], value="irregular", label="type de masque")
                    ratio = gr.Slider(5, 50, value=20, step=5, label="taille du trou (% de l'image)")
                    temperature = gr.Slider(0.5, 1.5, value=cfg["eval"].get("temperature", 1.0), step=0.1,
                                            label="température (VQ-VAE + PixelCNN)")
                    seed = gr.Number(0, precision=0, label="graine aléatoire")
                btn = gr.Button("Compléter", variant="primary")
            with gr.Column():
                damaged = gr.Image(label="Entrée abîmée", height=260)
                gallery = gr.Gallery(label="4 propositions", columns=2, height=520)
                note = gr.Markdown()
        btn.click(run, [editor, method, auto, kind, ratio, temperature, seed], [damaged, gallery, note])
        examples_dir = ROOT / "demo" / "examples"
        if examples_dir.exists():
            ex = sorted(str(p) for p in examples_dir.glob("*.png"))[:6]
            if ex:
                gr.Examples([[p] for p in ex], inputs=[editor], label="Exemples")
        gr.Markdown("⚠️ Les complétions sont **des hypothèses générées**, pas une restitution historique. "
                    "Voir docs/ethique.md.")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    build_app(cfg, get_device(cfg["device"])).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
