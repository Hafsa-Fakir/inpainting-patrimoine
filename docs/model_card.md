# Fiche du modèle : inpainting de zelliges

## Description

Deux modèles génératifs entraînés pour compléter une zone manquante d'une image de zellige
(128×128), comparés à une méthode simple sans apprentissage (OpenCV).

| | GAN | VQ-VAE + PixelCNN |
|---|---|---|
| Architecture | générateur encodeur-décodeur à convolutions *gated*, blocs dilatés, bruit *z* (32) ; discriminateur SN-PatchGAN | VQ-VAE (grille 32×32, 512 codes) + Gated PixelCNN avec conditionnement non causal |
| Paramètres | G ≈ … M, D ≈ … M | VQ-VAE ≈ … M, PixelCNN ≈ … M |
| Entrée | image abîmée + masque | image abîmée + masque |
| Sortie | n propositions (n = 4 dans la démo) | n propositions |
| Entraînement | … époques, … min sur T4 | … + … époques, … min sur T4 |
| VRAM max entraînement | … Go | … Go |
| Temps d'inférence (T4) | … ms / image | … s / image (génération code par code) |

*(remplir à partir des journaux `results/logs/*.csv` et de `results/metrics_summary.md`)*

## Usage prévu

* Pédagogique et exploratoire : proposer **des hypothèses visuelles** de complétion d'un motif
  géométrique abîmé, pour aider un restaurateur à imaginer des options.
* **Pas** une restitution historique : le modèle invente un contenu plausible, pas le contenu réel.

## Hors du champ d'usage

* Restauration effective d'une œuvre sans validation d'un expert.
* Images très différentes des données d'entraînement (photos de personnes, scènes naturelles,
  textes longs) : résultats non fiables.
* Hautes résolutions : le modèle travaille en 128×128.

## Données d'entraînement

Voir [data/README.md](../data/README.md) : jeu Kaggle *Moroccan Zellige* + images Wikimedia
Commons sous licence libre (registre `data/licenses.csv`).

## Évaluation

Split test (15 %, images jamais vues), 3 formes × 3 tailles de masque, masques identiques
pour toutes les méthodes. Métriques : PSNR, SSIM, LPIPS, L1 dans le trou, LPIPS meilleur-de-4,
diversité. Résultats : `results/metrics_summary.md`.

## Limites connues

* Les métriques de fidélité (PSNR/SSIM) pénalisent une complétion plausible mais différente
  de l'original : il faut les lire avec LPIPS et les exemples visuels.
* Les grands trous (40 %) dépassent souvent ce que le contexte permet de deviner.
* Le jeu est petit (~1 000-1 500 images) et centré sur certains styles et couleurs :
  les motifs rares sont moins bien complétés.
* VQ-VAE + PixelCNN : la qualité est plafonnée par la reconstruction du VQ-VAE ; la génération
  code par code est lente.
* GAN : risque d'effondrement de mode (propositions trop semblables), suivi par la mesure de diversité.

## Considérations éthiques

Voir [ethique.md](ethique.md).
