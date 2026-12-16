"""Test rapide de toute la chaîne sur de fausses images géométriques (≈ 2-5 min sur CPU).

    python scripts/smoke_test.py

Génère 60 motifs synthétiques façon zellige dans un dossier temporaire, puis enchaîne :
préparation → VQ-VAE → PixelCNN → GAN → évaluation, avec 1 époque chacun.
Sert uniquement à vérifier que le code tourne (après une modification par exemple) ;
les chiffres obtenus n'ont AUCUNE valeur.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def star_tile(rng, size=192):
    """Étoile à n branches répétée en mosaïque, couleurs aléatoires."""
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = rng.integers(150, 255, 3)
    cell = size // int(rng.choice([2, 3, 4]))
    n = int(rng.choice([6, 8, 12]))
    colors = rng.integers(0, 255, (3, 3))
    for cy in range(cell // 2, size + cell, cell):
        for cx in range(cell // 2, size + cell, cell):
            pts = []
            for k in range(2 * n):
                r = cell * (0.48 if k % 2 == 0 else 0.25)
                a = math.pi * k / n
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
            cv2.fillPoly(img, [np.array(pts, np.int32)], colors[0].tolist())
            cv2.circle(img, (cx, cy), cell // 8, colors[1].tolist(), -1)
            cv2.polylines(img, [np.array(pts, np.int32)], True, colors[2].tolist(), 2)
    return img


def run(*args):
    print("\n$ python " + " ".join(args), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # accents et flèches sur la console Windows
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "raw" / "synth"
        raw.mkdir(parents=True)
        rng = np.random.default_rng(0)
        for i in range(60):
            cv2.imwrite(str(raw / f"s{i:03d}.png"), star_tile(rng))
        common = ["--set", f"paths.raw={tmp/'raw'}", f"paths.processed={tmp/'proc'}",
                  f"paths.splits={tmp/'proc'/'splits.csv'}", f"paths.checkpoints={tmp/'ck'}",
                  f"paths.results={tmp/'res'}", "data.size=64", "data.num_workers=0", "device=cpu"]
        tiny = ["train.epochs=1", "train.batch_size=8", "train.log_every=1"]
        run("-m", "src.prepare_data", "--config", "configs/base.yaml", *common)
        run("-m", "src.train_vqvae", "--config", "configs/vqvae.yaml", *common, *tiny, "model.ch=32",
            "model.num_codes=64")
        run("-m", "src.train_pixelcnn", "--config", "configs/pixelcnn.yaml", *common, *tiny,
            "model.ch=32", "model.cond_ch=32", "model.n_layers=3", "train.augment_dihedral=false")
        run("-m", "src.train_gan", "--config", "configs/gan.yaml", *common, *tiny, "model.base=16",
            "train.w_perc=0")
        run("-m", "src.evaluate", "--config", "configs/base.yaml", *common, "eval.max_images=4",
            "eval.batch_size=4", "eval.ratios=[0.1,0.4]", "eval.n_samples=2", "eval.n_figure_examples=2")
        figs = sorted(p.name for p in (tmp / "res" / "figures").glob("*.png"))
        print(f"\nOK — chaîne complète exécutée. Figures produites : {figs}")


if __name__ == "__main__":
    main()
