# Licences

## Données

| Source | Licence | Obligations | Où c'est tracé |
|---|---|---|---|
| Moroccan Zellige (Kaggle) | **à recopier depuis la page du jeu** | citer l'auteur du jeu ; respecter un éventuel usage non commercial | ci-dessous + rapport |
| Wikimedia Commons | domaine public, CC0, CC BY, CC BY-SA (filtrées par le script) | **attribution** de chaque auteur ; CC BY-SA : les images dérivées publiées restent sous CC BY-SA | `data/licenses.csv` (une ligne par image) |
| Photos de l'équipe (si utilisées) | au choix de l'équipe (ex. CC BY 4.0) | — | ajouter une ligne dans `data/licenses.csv` |

Référence complète du jeu Kaggle (à compléter) :
> Auteur, *titre du jeu*, Kaggle, année, URL, licence.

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
