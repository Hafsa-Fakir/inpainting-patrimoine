"""Jeu de données PyTorch : image saine + masque → (image, masque)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .masks import MASK_TYPES, eval_mask, random_mask
from .utils import resolve_path


def read_split(splits_csv: str | Path, split: str) -> list[Path]:
    """Renvoie la liste des fichiers d'un découpage ('train', 'val' ou 'test')."""
    splits_csv = resolve_path(splits_csv)
    df = pd.read_csv(splits_csv)
    root = splits_csv.parent
    files = [root / f for f in df.loc[df["split"] == split, "file"]]
    if not files:
        raise RuntimeError(f"aucune image pour le split '{split}' dans {splits_csv}")
    return files


def load_image(path: str | Path, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1).contiguous()


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """Une des 8 symétries du carré (rotations ×90° + miroir). Les zelliges y sont souvent invariants."""
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))


class InpaintDataset(Dataset):
    """
    mode='train' : augmentation + masque aléatoire à chaque tirage.
                   augment = 'dihedral' (8 symétries, zelliges) | 'hflip' | 'none' (manuscrits).
    mode='eval'  : pas d'augmentation, masque déterministe de type/taille fixés.
    """

    def __init__(self, files: list[Path], size: int = 128, mode: str = "train",
                 mask_types: tuple[str, ...] = MASK_TYPES,
                 ratio_range: tuple[float, float] = (0.05, 0.45),
                 eval_kind: str = "square", eval_ratio: float = 0.2, seed: int = 0,
                 augment: str = "dihedral"):
        self.files, self.size, self.mode, self.augment = list(files), size, mode, augment
        self.mask_types, self.ratio_range = tuple(mask_types), tuple(ratio_range)
        self.eval_kind, self.eval_ratio, self.seed = eval_kind, eval_ratio, seed
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        img = load_image(self.files[i], self.size)
        if self.mode == "train":
            if self.augment == "dihedral":   # zelliges : invariants par rotation/miroir
                img = dihedral(img, int(self._rng.integers(8)))
            elif self.augment == "hflip" and self._rng.random() < 0.5:  # manuscrits : pas de rotation
                img = img.flip(-1)
            m = random_mask(self.size, self.size, self._rng, self.mask_types, self.ratio_range)
        else:
            m = eval_mask(self.eval_kind, self.eval_ratio, self.size, self.size, i, self.seed)
        return img, torch.from_numpy(m).float().unsqueeze(0)


def worker_init_fn(worker_id: int) -> None:
    """Chaque worker du DataLoader a son propre générateur de masques."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    ds._rng = np.random.default_rng((torch.initial_seed() + worker_id) % 2**32)


def masked_input(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Image abîmée vue par le modèle : pixels manquants mis à 0 (gris moyen)."""
    return img * (1 - mask)


def composite(pred: torch.Tensor, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """On ne garde la prédiction que dans le trou ; les pixels connus restent intacts."""
    return img * (1 - mask) + pred * mask
