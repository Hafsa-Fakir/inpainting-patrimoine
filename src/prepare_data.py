"""Préparation des données : recadrage carré, redimensionnement, dédoublonnage, découpage 70/15/15.

    python -m src.prepare_data --config configs/base.yaml \
        --sources data/raw/kaggle data/raw/wikimedia --patches 4

* Image dont le petit côté est < 4×taille (ex. Kaggle, 256 px) : recadrage carré central.
* Grande image (Wikimedia, ≥ 4×taille, soit 512 px en 128) et --patches N > 0 : N patchs carrés
  aléatoires par image (sur une image de 256 px, des patchs se recouvriraient presque entièrement).
* Doublons : même structure (dHash en niveaux de gris, distance de Hamming ≤ 4) ET mêmes couleurs
  (vignettes 16×16 proches) → supprimés. Même structure mais autres couleurs (variante de couleur
  d'un même motif, fréquent dans le jeu Kaggle) → gardée, mais dans le même groupe que l'original.
* Découpage PAR IMAGE SOURCE : tous les patchs d'une même photo vont dans le même split,
  sinon le test contiendrait des morceaux d'images vues à l'entraînement (fuite). De même, les
  variantes de couleur d'un même motif restent ensemble.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from .utils import base_argparser, load_config, resolve_path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def dhash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def color_sig(img: Image.Image) -> np.ndarray:
    """Vignette 16×16 en couleur : distingue deux variantes de couleur d'un même motif."""
    return np.asarray(img.resize((16, 16), Image.BILINEAR), dtype=np.float32)


COLOR_DUP = 12.0  # écart moyen (sur 255) sous lequel deux images de même structure sont des doublons


def center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def random_patches(img: Image.Image, n: int, size: int, rng: np.random.Generator):
    w, h = img.size
    s_min = min(w, h)
    for _ in range(n):
        s = int(rng.uniform(max(size, s_min * 0.35), s_min * 0.7))
        x, y = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
        yield img.crop((x, y, x + s, y + s))


def main():
    ap = base_argparser(__doc__, "configs/base.yaml")
    ap.add_argument("--sources", nargs="+", default=None, help="dossiers d'images brutes")
    ap.add_argument("--patches", type=int, default=0, help="patchs par grande image (0 = désactivé)")
    ap.add_argument("--min-side", type=int, default=64)
    ap.add_argument("--max-images", type=int, default=None, help="limite (essais rapides)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    size, seed = cfg["data"]["size"], cfg["seed"]
    rng = np.random.default_rng(seed)
    sources = [resolve_path(s) for s in (args.sources or [cfg["paths"]["raw"]])]
    for s in [s for s in sources if not s.is_dir()]:
        print(f"[info] dossier absent, ignoré : {s}")
    sources = [s for s in sources if s.is_dir()]
    out = resolve_path(cfg["paths"]["processed"])
    img_dir = out / f"images_{size}"
    img_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for s in sources for p in s.rglob("*") if p.suffix.lower() in EXTS)
    if args.max_images:
        files = files[: args.max_images]
    if not files:
        raise SystemExit(f"aucune image trouvée dans {sources} — voir data/README.md")
    print(f"{len(files)} fichiers trouvés")

    records, hashes, sigs, groups_of = [], [], [], []
    skipped = {"illisible": 0, "trop_petite": 0, "doublon": 0}
    n_variants = 0
    for gid, path in enumerate(tqdm(files, desc="préparation")):
        try:
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception:
            skipped["illisible"] += 1
            continue
        if min(img.size) < args.min_side:
            skipped["trop_petite"] += 1
            continue
        crops = (list(random_patches(img, args.patches, size, rng))
                 if args.patches > 0 and min(img.size) >= 4 * size else [center_square(img)])
        src = next(s for s in sources if s in path.parents)
        for k, crop in enumerate(crops):
            crop = crop.resize((size, size), Image.BICUBIC)
            h, sig, group = dhash(crop), color_sig(crop), gid
            if hashes:
                close = np.flatnonzero(np.bitwise_count(np.array(hashes, dtype=np.uint64) ^ np.uint64(h)) <= 4)
                if any(np.abs(sigs[j] - sig).mean() < COLOR_DUP for j in close):
                    skipped["doublon"] += 1
                    continue
                if len(close):  # même motif, autres couleurs : on garde, dans le même groupe
                    group = groups_of[close[0]]
                    n_variants += 1
            hashes.append(h)
            sigs.append(sig)
            groups_of.append(group)
            name = f"{len(records):05d}.png"
            crop.save(img_dir / name)
            records.append(dict(file=f"{img_dir.name}/{name}", source=src.name,
                                original=str(path.relative_to(src)).replace("\\", "/"), group=group))

    df = pd.DataFrame(records)
    # découpage par groupe (image source)
    groups = df["group"].unique()
    rng.shuffle(groups)
    p_tr, p_va, _ = cfg["data"]["split"]
    n_tr, n_va = int(round(p_tr * len(groups))), int(round(p_va * len(groups)))
    split_of = {g: "train" for g in groups[:n_tr]}
    split_of.update({g: "val" for g in groups[n_tr:n_tr + n_va]})
    split_of.update({g: "test" for g in groups[n_tr + n_va:]})
    df["split"] = df["group"].map(split_of)
    splits_csv = resolve_path(cfg["paths"]["splits"])
    df.to_csv(splits_csv, index=False)

    print(f"{len(df)} images gardées → {img_dir}")
    print(f"écartées : {skipped}")
    print(f"variantes de couleur gardées (regroupées avec leur motif) : {n_variants}")
    print(f"groupes (images sources indépendantes) : {df['group'].nunique()}")
    print(df["split"].value_counts().to_string())
    print(f"découpage écrit dans {splits_csv}")


if __name__ == "__main__":
    main()
