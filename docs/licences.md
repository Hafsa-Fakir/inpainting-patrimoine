# Licences

## Données

| Source | Licence | Obligations | Où c'est tracé |
|---|---|---|---|
| Moroccan Zellige (Kaggle) | **ODbL 1.0** (base de données) · **DbCL 1.0** (contenu) | citer le jeu et son auteur ; une base dérivée publiée reste sous ODbL | ci-dessous + `data/licenses.csv` + rapport |
| Wikimedia Commons | domaine public, CC0, CC BY, CC BY-SA (filtrées par le script) | **attribution** de chaque auteur ; CC BY-SA : les images dérivées publiées restent sous CC BY-SA | `data/licenses.csv` (une ligne par image) |
| Photos de l'équipe (si utilisées) | au choix de l'équipe (ex. CC BY 4.0) | — | ajouter une ligne dans `data/licenses.csv` |

Référence complète du jeu Kaggle :
> anassiguedmi, *Moroccan Zellige*, Kaggle, version 1,
> https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige — licence Open Database License
> (ODbL 1.0), contenu sous Database Contents License (DbCL 1.0). Consulté le 16/12/2026.

Points d'attention sur ce jeu :
* La licence ODbL/DbCL est celle choisie par l'auteur du jeu. Les photos semblent provenir du web
  (certaines portent un **filigrane**) : leurs auteurs d'origine ne sont pas identifiés. On les
  utilise donc uniquement pour l'entraînement et l'évaluation dans un cadre pédagogique, et on
  préfère des images Wikimedia (auteur et licence connus) pour les figures du rapport et la démo.
* Seul le dossier `true/` (983 zelliges) est utilisé ; `false/` (autres carreaux peints) est écarté.

**Images générées** affichées dans le rapport ou la démo à partir d'une image Wikimedia
CC BY-SA : ce sont des œuvres dérivées → citer l'auteur original et indiquer la licence CC BY-SA.

## Code et modèles

| Élément | Licence |
|---|---|
| Code de ce dépôt | MIT (à confirmer par l'équipe ; ajouter un fichier `LICENSE`) |
| Poids VGG16 / AlexNet (perte perceptuelle, LPIPS) | torchvision, BSD-3 ; LPIPS : BSD-2 |
| OpenCV | Apache 2.0 |
| Gradio | Apache 2.0 |

## Références des méthodes

* Telea, *An image inpainting technique based on the fast marching method*, 2004.
* Yu et al., *Free-Form Image Inpainting with Gated Convolution* (gated conv, SN-PatchGAN), ICCV 2019.
* Mao et al., *Mode Seeking GANs for Diverse Image Synthesis*, CVPR 2019.
* van den Oord et al., *Neural Discrete Representation Learning* (VQ-VAE), NeurIPS 2017.
* van den Oord et al., *Conditional Image Generation with PixelCNN Decoders* (Gated PixelCNN), NeurIPS 2016.
* Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018.
