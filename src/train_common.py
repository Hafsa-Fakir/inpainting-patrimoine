"""Outils partagés par les scripts d'entraînement : chargeurs, journal CSV, grilles d'exemples."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from .data import InpaintDataset, read_split, worker_init_fn
from .utils import resolve_path


def make_loaders(cfg: dict, batch_size: int):
    d = cfg["data"]
    train = InpaintDataset(read_split(cfg["paths"]["splits"], "train"), d["size"], "train",
                           tuple(d["mask_types"]), tuple(d["train_ratio_range"]), seed=cfg["seed"],
                           augment=d.get("augment", "dihedral"))
    # validation : masque irrégulier 20 % déterministe → courbe comparable d'une époque à l'autre
    val = InpaintDataset(read_split(cfg["paths"]["splits"], "val"), d["size"], "eval",
                         eval_kind="irregular", eval_ratio=0.2, seed=cfg["seed"])
    nw = d.get("num_workers", 2)
    tl = DataLoader(train, batch_size, shuffle=True, drop_last=len(train) >= batch_size,
                    num_workers=nw, worker_init_fn=worker_init_fn, pin_memory=torch.cuda.is_available(),
                    persistent_workers=nw > 0)
    vl = DataLoader(val, batch_size, shuffle=False, num_workers=nw)
    return tl, vl


class CSVLogger:
    def __init__(self, path: Path, resume: bool = False):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fields = None
        if not resume and path.exists():
            path.unlink()

    def log(self, **row):
        row = {"time": round(time.time(), 1), **row}
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)


def save_grid(path: Path, rows: list[torch.Tensor], nrow: int):
    """rows : liste de tenseurs (B,3,H,W) dans [-1,1], empilés ligne par ligne."""
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = torch.cat([r[:nrow].cpu() for r in rows], 0)
    save_image((grid + 1) / 2, path, nrow=nrow, padding=2)


def psnr_batch(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a - b) / 2).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return (10 * torch.log10(1 / mse)).mean().item()


def peak_vram_mb() -> float:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0


def ckpt_dir(cfg) -> Path:
    p = resolve_path(cfg["paths"]["checkpoints"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(cfg, *sub) -> Path:
    p = resolve_path(cfg["paths"]["results"]).joinpath(*sub)
    p.mkdir(parents=True, exist_ok=True)
    return p
