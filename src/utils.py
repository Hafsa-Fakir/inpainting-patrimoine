"""Fonctions utilitaires : configuration, graine aléatoire, appareil, checkpoints."""
from __future__ import annotations

import argparse
import copy
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- config
def _deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _parse_value(text: str) -> Any:
    """Convertit '0.1' -> 0.1, 'true' -> True, '[1,2]' -> [1, 2] ..."""
    return yaml.safe_load(text)


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Charge un YAML. La clé `base:` permet d'hériter d'un autre fichier.

    `overrides` : liste de 'cle.sous_cle=valeur' (ex. 'train.epochs=5').
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = path.parent / cfg.pop("base")
        cfg = _deep_update(load_config(base_path), cfg)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(value)
    return cfg


def resolve_path(p: str | os.PathLike) -> Path:
    """Chemin relatif -> relatif à la racine du dépôt."""
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else ROOT / p


def base_argparser(description: str, default_config: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=default_config, help="fichier YAML de configuration")
    ap.add_argument("--set", nargs="*", default=[], metavar="CLE=VALEUR",
                    help="surcharge de paramètres, ex. --set train.epochs=5 data.size=128")
    return ap


# --------------------------------------------------------------------------- divers
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path: str | os.PathLike, **payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | os.PathLike, device: torch.device | str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """Tenseur [-1,1] (3,H,W) ou (B,3,H,W) -> tableau uint8 (H,W,3) ou (B,H,W,3)."""
    x = ((x.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
    return x.permute(0, 2, 3, 1).numpy() if x.dim() == 4 else x.permute(1, 2, 0).numpy()


def from_uint8(a: np.ndarray) -> torch.Tensor:
    """Tableau uint8 (H,W,3) -> tenseur [-1,1] (3,H,W)."""
    return torch.from_numpy(a).permute(2, 0, 1).float() / 127.5 - 1
