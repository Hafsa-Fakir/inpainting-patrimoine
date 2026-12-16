"""Génération automatique des masques (zones manquantes).

Convention : 1 = pixel manquant, 0 = pixel connu.
Trois formes demandées par le sujet : carré (position aléatoire), central, irrégulier.
Trois tailles : ~10 %, ~20 %, ~40 % de la surface de l'image.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

MASK_TYPES = ("square", "central", "irregular")
MASK_RATIOS = (0.10, 0.20, 0.40)


def square_mask(h: int, w: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    side = int(round(math.sqrt(ratio * h * w)))
    side = max(1, min(side, h, w))
    y = int(rng.integers(0, h - side + 1))
    x = int(rng.integers(0, w - side + 1))
    m = np.zeros((h, w), np.uint8)
    m[y:y + side, x:x + side] = 1
    return m


def central_mask(h: int, w: int, ratio: float, rng: np.random.Generator | None = None) -> np.ndarray:
    side = int(round(math.sqrt(ratio * h * w)))
    side = max(1, min(side, h, w))
    y, x = (h - side) // 2, (w - side) // 2
    m = np.zeros((h, w), np.uint8)
    m[y:y + side, x:x + side] = 1
    return m


def irregular_mask(h: int, w: int, ratio: float, rng: np.random.Generator,
                   max_iter: int = 2000) -> np.ndarray:
    """Traits de pinceau aléatoires (style « fissures / taches ») jusqu'à atteindre `ratio`.

    On dessine segment par segment et on s'arrête dès que la couverture cible est atteinte,
    ce qui garde la couverture réelle proche de la cible (écart typique < 2 points).
    """
    m = np.zeros((h, w), np.uint8)
    target = ratio * h * w
    s = min(h, w)
    it = 0
    while m.sum() < target and it < max_iter:
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        thickness = int(rng.integers(max(2, s // 20), max(3, s // 8)))
        angle = rng.uniform(0, 2 * math.pi)
        for _ in range(int(rng.integers(3, 10))):
            angle += rng.uniform(-math.pi / 3, math.pi / 3)
            length = rng.uniform(s / 12, s / 4)
            nx = int(np.clip(x + length * math.cos(angle), 0, w - 1))
            ny = int(np.clip(y + length * math.sin(angle), 0, h - 1))
            cv2.line(m, (x, y), (nx, ny), 1, thickness)
            cv2.circle(m, (nx, ny), thickness // 2, 1, -1)
            x, y = nx, ny
            it += 1
            if m.sum() >= target:
                break
    return m


_GENERATORS = {"square": square_mask, "central": central_mask, "irregular": irregular_mask}


def make_mask(kind: str, ratio: float, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    if kind not in _GENERATORS:
        raise ValueError(f"type de masque inconnu : {kind} (choix : {MASK_TYPES})")
    return _GENERATORS[kind](h, w, ratio, rng)


def random_mask(h: int, w: int, rng: np.random.Generator,
                types: tuple[str, ...] = MASK_TYPES,
                ratio_range: tuple[float, float] = (0.05, 0.45)) -> np.ndarray:
    """Masque d'entraînement : type et taille tirés au hasard (couvre les 3 tailles d'évaluation)."""
    kind = types[int(rng.integers(len(types)))]
    ratio = float(rng.uniform(*ratio_range))
    return make_mask(kind, ratio, h, w, rng)


def eval_mask(kind: str, ratio: float, h: int, w: int, index: int, seed: int = 0) -> np.ndarray:
    """Masque d'évaluation déterministe : le même pour chaque méthode → comparaison équitable."""
    key = (seed * 1_000_003 + index * 97 + MASK_TYPES.index(kind) * 13 + int(ratio * 1000)) % (2**32)
    return make_mask(kind, ratio, h, w, np.random.default_rng(key))
