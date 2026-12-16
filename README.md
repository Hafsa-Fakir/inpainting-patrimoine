# Restaurer le patrimoine par inpainting

**Projet 1 — IA générative visuelle.** Le modèle reçoit une image de zellige (ou de manuscrit)
abîmée et propose **plusieurs façons cohérentes** de compléter la zone manquante.

Trois méthodes sont comparées sur les mêmes images et les mêmes masques :

| Méthode | Principe | Plusieurs propositions ? |
|---|---|---|
| **Simple** (OpenCV Telea / Navier-Stokes) | propage les pixels du bord vers l'intérieur, sans apprentissage | non |
| **GAN** | générateur à convolutions *gated* + discriminateur SN-PatchGAN, bruit *z* | oui (bruit *z* + *mode seeking*) |
| **VQ-VAE + PixelCNN** | l'image devient une grille de codes visuels ; un PixelCNN conditionnel prédit les codes manquants | oui (échantillonnage) |

On étudie aussi **l'effet de la taille de la zone manquante** (10 %, 20 %, 40 %) pour trois formes
de masque (carré, central, irrégulier).

> Tout tourne sur **Google Colab / Kaggle (GPU T4, < 12 Go de VRAM)** : images 128×128,
> modèles de 1 à 15 M de paramètres (GAN : G 8,6 M + D 4,3 M ; VQ-VAE 0,8 M ; PixelCNN 15,5 M).

---

## Installation

```bash
git clone https://github.com/Hafsa-Fakir/inpainting-patrimoine.git
cd inpainting-patrimoine
pip install -r requirements.txt
```

Sur Colab : ouvrir directement les notebooks de `notebooks/`. La première cellule clone le dépôt,
installe les dépendances, monte Google Drive (checkpoints et résultats y sont conservés) et
extrait les données de `Mon Drive/inpainting/inpainting_donnees.zip`.
**Pas à pas (jeton GitHub, Drive, GPU, reprise après coupure) : [docs/guide_colab.md](docs/guide_colab.md).**

## Lancement (ordre des étapes)

```bash
# 1. Données (voir data/README.md)
python data/download_kaggle.py --zip ~/Downloads/archive.zip    # ou sans --zip avec un jeton Kaggle
python data/fetch_wikimedia.py --limit 400                  # complément optionnel, licences libres
python -m src.prepare_data --sources data/raw/kaggle data/raw/wikimedia --patches 4

# 2. Entraînement
python -m src.train_gan      --config configs/gan.yaml
python -m src.train_vqvae    --config configs/vqvae.yaml
python -m src.train_pixelcnn --config configs/pixelcnn.yaml   # après le VQ-VAE

# 3. Évaluation (toutes méthodes × 3 formes × 3 tailles)
python -m src.evaluate

# 4. Démo
python demo/app.py            # --share sur Colab
```

Tout paramètre se surcharge en ligne de commande, par ex. :
`python -m src.train_gan --set train.epochs=50 data.size=256`.
Une coupure de session ? `--resume` reprend à la dernière époque enregistrée.

**Vérification rapide** (2-5 min sur CPU, fausses images) : `python scripts/smoke_test.py`.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | `01_donnees` · `02_baseline` · `03_modele_gan` · `04_modele_vqvae_pixelcnn` · `05_evaluation` · `06_demo` |
| `src/` | code réutilisable : masques, données, modèles, entraînement, métriques, évaluation |
| `configs/` | paramètres des expériences (YAML) |
| `data/` | scripts de téléchargement, fiche des données, `licenses.csv` (pas d'images dans Git) |
| `results/` | figures, tableaux, journaux d'entraînement |
| `demo/` | application Gradio + vidéo courte |
| `report/` | rapport final |
| `docs/` | licences, fiche du modèle, réflexion éthique, planning |

## Résultats principaux

> À compléter après `python -m src.evaluate` (tableau copié depuis `results/metrics_summary.md`).

| Méthode | PSNR ↑ (10/20/40 %) | SSIM ↑ | LPIPS ↓ | Diversité ↑ | Temps / image |
|---|---|---|---|---|---|
| Telea | – | – | – | 0 | – |
| GAN | – | – | – | – | – |
| VQ-VAE + PixelCNN | – | – | – | – | – |

![Effet de la taille du trou](results/figures/metrics_vs_ratio.png)

## Équipe

| Membre | Rôle principal |
|---|---|
| … | données, masques, baseline |
| … | GAN |
| … | VQ-VAE + PixelCNN |
| … | évaluation, démo, rapport |

Répartition détaillée et planning : [docs/planning.md](docs/planning.md).
Licences des données : [docs/licences.md](docs/licences.md). Éthique : [docs/ethique.md](docs/ethique.md).
