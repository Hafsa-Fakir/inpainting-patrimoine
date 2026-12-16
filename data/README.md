# Fiche des données

Aucune image n'est versionnée dans Git : ce dossier contient seulement les scripts de
téléchargement, cette fiche et le registre des licences `licenses.csv`.

## 1. Jeu principal : Moroccan Zellige (Kaggle)

| | |
|---|---|
| Page | https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige |
| Contenu | jeu de **classification** : `true/` = zelliges (983 images), `false/` = autres carreaux peints (577) |
| Taille | 1 560 fichiers JPEG, 37,5 Mo, découpés par l'auteur en train / validation / test |
| Utilisation | **`true/` uniquement** ; notre propre découpage (voir §3), celui de Kaggle est ignoré |
| Licence | ODbL 1.0 (base) · DbCL 1.0 (contenu) → `docs/licences.md` |
| Remarques | certaines images portent un filigrane ; le jeu contient des copies en niveaux de gris et des variantes de couleur d'un même motif (traitées au §3) |

Téléchargement, au choix :

```bash
# sans jeton : bouton « Download » de la page Kaggle, puis
python data/download_kaggle.py --zip ~/Downloads/archive.zip
# avec jeton API Kaggle (Settings → API → Create New Token)
python data/download_kaggle.py
```

## 2. Complément : Wikimedia Commons

```bash
python data/fetch_wikimedia.py --categories "Zellij in Morocco" "Zellij" --limit 400
```

* Ne garde que les licences compatibles : domaine public, CC0, CC BY, CC BY-SA.
* Télécharge une vignette de 1024 px (pas l'original) : quelques dizaines de Mo au total.
* Chaque image est inscrite dans `licenses.csv` : **fichier, titre, auteur, licence, URL**.
* Les grandes images sont découpées en patchs (`prepare_data --patches 4`).

Pour des **manuscrits**, utiliser des catégories de manuscrits en domaine public
(ex. `"Arabic manuscripts"`) et passer `data.augment=none` (un texte ne se retourne pas).

## 3. Préparation

```bash
python -m src.prepare_data --sources data/raw/kaggle data/raw/wikimedia --patches 4
```

| Étape | Détail |
|---|---|
| Recadrage | carré central (ou patchs aléatoires pour les grandes images) |
| Taille | 128×128, interpolation bicubique |
| Doublons | même structure (dHash, Hamming ≤ 4) **et** mêmes couleurs → supprimés ; même motif en d'autres couleurs → gardé mais **dans le même groupe** (même split) |
| Découpage | 70 % train / 15 % val / 15 % test, **par image source** (pas de fuite entre splits) |
| Sortie | `data/processed/images_128/*.png` + `data/processed/splits.csv` |

## 4. Masques (créés automatiquement, `src/masks.py`)

| Forme | Description |
|---|---|
| `square` | carré placé au hasard |
| `central` | carré au centre de l'image |
| `irregular` | traits de pinceau aléatoires (fissures, éclats) |

Tailles : **10 %, 20 %, 40 %** de la surface. À l'entraînement : forme et taille tirées au
hasard entre 5 % et 45 %. À l'évaluation : masques **déterministes** (mêmes trous pour toutes
les méthodes).

## 5. Statistiques

Préparation du 16/12/2026 (`--sources data/raw/kaggle`, 128×128, graine 42 de `configs/base.yaml`) :
983 images `true/` → **958 gardées**, 25 doublons supprimés (surtout des copies en niveaux de gris),
131 variantes de couleur regroupées avec leur motif → 827 groupes indépendants.

| | train | val | test |
|---|---|---|---|
| Kaggle — images | 672 | 141 | 145 |
| Kaggle — groupes (motifs distincts) | 579 | 124 | 124 |
| Wikimedia | – | – | – |
| **Total images** | **672** | **141** | **145** |

Wikimedia : à ajouter (téléchargement interrompu, à relancer).
