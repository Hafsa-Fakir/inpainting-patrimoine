# Fiche des données

Aucune image n'est versionnée dans Git : ce dossier contient seulement les scripts de
téléchargement, cette fiche et le registre des licences `licenses.csv`.

## 1. Jeu principal : Moroccan Zellige (Kaggle)

| | |
|---|---|
| Contenu | photographies de zelliges marocains |
| Taille | environ 1 560 fichiers, 37,5 Mo (d'après le sujet) |
| Utilisation | 1 000 à 1 500 images, redimensionnées en 128×128 (ou 256×256) |
| Licence | **à recopier depuis la page Kaggle du jeu** → `docs/licences.md` |
| Téléchargement | `python data/download_kaggle.py --slug <proprietaire>/<nom-du-jeu>` |

Le slug est la fin de l'URL du jeu (`https://www.kaggle.com/datasets/<slug>`) ; le reporter aussi
dans `configs/base.yaml` (`data.kaggle_slug`). Il faut un jeton API Kaggle
(Kaggle → *Settings* → *API* → *Create New Token*).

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
| Doublons | empreinte dHash, distance de Hamming ≤ 4 → supprimés |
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

## 5. Statistiques (à compléter après préparation)

| | train | val | test |
|---|---|---|---|
| Kaggle | | | |
| Wikimedia | | | |
| **Total** | | | |
