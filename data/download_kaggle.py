"""Récupère le jeu « Moroccan Zellige » (Kaggle) dans data/raw/kaggle/.

    # sans jeton : zip téléchargé à la main (bouton « Download » de la page Kaggle)
    python data/download_kaggle.py --zip ~/Downloads/archive.zip

    # avec jeton API Kaggle
    python data/download_kaggle.py            # slug lu dans configs/base.yaml

Jeu : https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige (ODbL 1.0).
C'est un jeu de CLASSIFICATION : dossiers true/ (zelliges) et false/ (autres carreaux peints,
souvent avec filigrane). Pour l'inpainting de zelliges on ne garde que true/ ; --include-false
copie tout.

Jeton Kaggle (Kaggle → Settings → API → Create New Token) :
  * en local : fichier ~/.kaggle/kaggle.json ;
  * sur Colab : secrets KAGGLE_USERNAME et KAGGLE_KEY ;
  * sur Kaggle : ajouter le jeu au notebook (« Add Input »), puis --src /kaggle/input/moroccan-zellige.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def keep(rel: str, include_false: bool) -> bool:
    parts = rel.replace("\\", "/").lower().split("/")
    return rel.lower().endswith(EXTS) and (include_false or "true" in parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--zip", help="archive téléchargée à la main depuis la page Kaggle")
    src.add_argument("--src", help="dossier déjà présent (ex. /kaggle/input/moroccan-zellige)")
    ap.add_argument("--slug", default=None, help="sinon data.kaggle_slug de configs/base.yaml")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "kaggle"))
    ap.add_argument("--include-false", action="store_true", help="copier aussi les images false/")
    args = ap.parse_args()
    out = Path(args.out)
    n = 0

    if args.zip:
        with zipfile.ZipFile(args.zip) as z:
            for info in z.infolist():
                name = info.filename
                if info.is_dir() or name.startswith("/") or ".." in name or not keep(name, args.include_false):
                    continue
                dest = out / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
                n += 1
    else:
        if args.src:
            path = Path(args.src)
        else:
            slug = args.slug or load_config("configs/base.yaml")["data"]["kaggle_slug"]
            try:
                import kagglehub
            except ImportError:
                raise SystemExit("pip install kagglehub")
            path = Path(kagglehub.dataset_download(slug))
        for f in path.rglob("*"):
            rel = str(f.relative_to(path))
            if f.is_file() and keep(rel, args.include_false):
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                n += 1

    print(f"{n} images copiées dans {out}" + ("" if args.include_false else " (dossiers true/ seulement)"))


if __name__ == "__main__":
    main()
