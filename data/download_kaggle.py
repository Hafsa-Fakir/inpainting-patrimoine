"""Télécharge le jeu « Moroccan Zellige » depuis Kaggle dans data/raw/kaggle/.

    python data/download_kaggle.py --slug <proprietaire>/<nom-du-jeu>

Prérequis : un jeton Kaggle (Kaggle → Settings → API → Create New Token) :
  * en local : fichier ~/.kaggle/kaggle.json ;
  * sur Colab : variables d'environnement KAGGLE_USERNAME et KAGGLE_KEY (secrets Colab) ;
  * sur Kaggle : ajouter directement le jeu au notebook (« Add Input »), pas besoin de ce script.

Le slug est la fin de l'URL du jeu : https://www.kaggle.com/datasets/<slug>.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", default=None, help="ex. proprietaire/moroccan-zellige (sinon data.kaggle_slug)")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "kaggle"))
    args = ap.parse_args()
    slug = args.slug or load_config("configs/base.yaml")["data"]["kaggle_slug"]
    if not slug or slug.startswith("A_COMPLETER"):
        raise SystemExit("Indiquez le slug Kaggle : --slug proprietaire/nom-du-jeu "
                         "(ou data.kaggle_slug dans configs/base.yaml)")
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("pip install kagglehub")
    path = Path(kagglehub.dataset_download(slug))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in path.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            dest = out / f.relative_to(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            n += 1
    print(f"{n} images copiées dans {out}")
    print("Pensez à reporter la licence du jeu Kaggle dans data/licenses.csv et docs/licences.md.")


if __name__ == "__main__":
    main()
