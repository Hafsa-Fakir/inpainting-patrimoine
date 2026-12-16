# Restaurer le patrimoine par inpainting : méthode simple, GAN et VQ-VAE + PixelCNN

*Projet 1 — IA générative visuelle · Équipe : … · Date : …*

> Les parties **[À COMPLÉTER]** contiennent les chiffres et observations tirés de
> `results/metrics_summary.md`, `results/figures/` et `results/logs/`. Le reste décrit ce qui est
> implémenté dans le dépôt. Cible : 6 à 8 pages avec les figures (exporter en PDF avec Pandoc,
> Word ou Google Docs).

---

## 1. Introduction (½ page)

Les zelliges et les manuscrits anciens présentent souvent des zones abîmées : carreaux tombés,
fissures, taches, lacunes. L'**inpainting** consiste à compléter automatiquement ces zones à
partir du contexte visible. Comme plusieurs complétions sont plausibles pour un même trou,
nous cherchons un modèle capable de proposer **plusieurs complétions cohérentes**, pas une seule.

Nous comparons trois approches :
1. une **méthode simple** sans apprentissage (OpenCV, Telea et Navier-Stokes) ;
2. un **GAN** conditionnel ;
3. une méthode en deux étapes **VQ-VAE + PixelCNN**.

Nous étudions aussi l'**effet de la taille de la zone manquante** (10 %, 20 %, 40 %) pour trois
formes de masque. Toutes les expériences tiennent sur un GPU de moins de 12 Go (Colab / Kaggle).

## 2. Données (¾ page)

**Sources.** Jeu *Moroccan Zellige* (Kaggle, environ 1 560 fichiers, 37,5 Mo) **[À COMPLÉTER :
auteur, licence]**, complété par **[N]** images libres de Wikimedia Commons (catégories *Zellij in
Morocco*, *Zellij* ; licences domaine public, CC0, CC BY, CC BY-SA), découpées en patchs.
Auteur, URL et licence de chaque image sont conservés dans `data/licenses.csv`.

**Préparation.** Recadrage carré, redimensionnement en 128×128, suppression des quasi-doublons
(empreinte dHash, distance de Hamming ≤ 4), découpage 70/15/15 **par image source** pour que des
patchs d'une même photo ne se retrouvent pas à la fois en entraînement et en test.

| | train | val | test |
|---|---|---|---|
| Nombre d'images **[À COMPLÉTER]** | | | |

**Masques.** Générés automatiquement (`src/masks.py`) : carré à position aléatoire, carré central,
et irrégulier (traits de pinceau imitant fissures et éclats). Trois tailles : 10, 20, 40 % de la
surface (couverture mesurée : **[À COMPLÉTER, notebook 01]**). En entraînement, forme et taille
sont tirées au hasard (5-45 %) ; en test, les masques sont **déterministes**, donc identiques pour
toutes les méthodes.

*Figure 1 — exemples d'images et des 9 types de masques (notebook 01).*

## 3. Méthodes (2 pages)

### 3.1 Méthode simple : Telea et Navier-Stokes

L'algorithme de Telea (2004) remplit le trou du bord vers l'intérieur (*fast marching*) ; chaque
pixel reçoit une moyenne pondérée de ses voisins connus. Navier-Stokes prolonge les lignes de
même intensité (isophotes). Sans apprentissage, ces méthodes sont rapides mais ne peuvent pas
inventer de motif : elles servent de référence.

### 3.2 GAN conditionnel

**Générateur.** Encodeur-décodeur avec connexions *skip*. Toutes les couches sont des
**convolutions gated** (Yu et al., 2019) : `y = ELU(conv_f(x)) · σ(conv_g(x))`. La porte σ apprend,
pixel par pixel, à ignorer les zones vides du masque, ce qui convient aux trous irréguliers.
Au goulot (16×16), quatre blocs résiduels dilatés (dilatations 2, 4, 8, 16) donnent un grand champ
réceptif : la répétition d'un motif loin du trou peut guider la complétion. Un **bruit z**
(dimension 32) est ajouté au goulot pour obtenir des propositions différentes.

**Discriminateur.** SN-PatchGAN : réseau convolutif avec normalisation spectrale, qui juge le
réalisme de chaque patch de l'image (carte de scores 8×8) plutôt que de l'image entière.

**Pertes du générateur.**
* L1 pondérée : ×6 dans le trou, ×1 ailleurs (fidélité) ;
* perceptuelle VGG16 (relu3_3, poids 0,1) : textures plus nettes ;
* adversariale *hinge* (poids 0,1) : réalisme ;
* ***mode seeking*** (Mao et al., 2019, poids 0,05) : pour deux bruits z₁ ≠ z₂, on pénalise
  `1 / (|G(z₁) − G(z₂)| / |z₁ − z₂|)`. Sans ce terme, la perte L1 pousse le générateur à ignorer z
  (*mode collapse*). La L1 ne s'applique qu'à la première proposition, pour laisser la seconde
  libre de différer de l'original.

Optimisation : Adam (β = 0,5 ; 0,999), lr 1e-4 (G) et 4e-4 (D), batch 16, 150 époques, moyenne
mobile exponentielle (EMA 0,999) des poids de G pour l'inférence.

### 3.3 VQ-VAE + PixelCNN

**Étape 1 : VQ-VAE.** Un encodeur convolutif réduit l'image 128×128 en une grille 32×32 de vecteurs
de dimension 64. Chaque vecteur est remplacé par le plus proche d'un **dictionnaire de 512
codes** : l'image devient une grille d'indices, ses « codes visuels ». Un décodeur reconstruit
l'image à partir de ces codes. Le dictionnaire est mis à jour par moyenne mobile (EMA), et les codes
inutilisés sont relancés sur des vecteurs du batch. Perte : MSE + 0,25 × perte d'engagement.
Le VQ-VAE apprend uniquement sur des images saines.

**Étape 2 : PixelCNN conditionnel.** Le Gated PixelCNN (van den Oord et al., 2016) modélise la
grille de codes de façon **autorégressive** : chaque code est prédit à partir des codes au-dessus
et à gauche (piles verticale et horizontale à convolutions masquées, sans « angle mort »).

*Problème :* en ordre raster, un PixelCNN classique ignore les codes connus **sous et à droite**
du trou, ce qui crée des raccords visibles. *Solution retenue :* une **branche de
conditionnement non causale** lit toute la grille masquée (codes connus + jeton « inconnu ») et le
masque, avec des convolutions dilatées. Sa sortie est injectée dans chaque couche du PixelCNN,
qui connaît ainsi tout le contexte autour du trou.

*Entraînement :* codes pré-calculés pour les 8 symétries de chaque image d'entraînement (les
zelliges sont invariants par rotation et miroir) ; masque latent obtenu du masque pixel par
max-pooling, dilaté d'une case ; entropie croisée **uniquement sur les codes cachés**.

*Inférence :* (1) le trou est pré-rempli par Telea puis l'image est encodée, pour que les codes
connus voisins du trou ne soient pas perturbés par les pixels à zéro ; (2) les codes inconnus sont
échantillonnés un par un (température T) ; (3) la grille est décodée ; (4) seuls les pixels du
trou sont remplacés. Chaque tirage donne une proposition différente.

### 3.4 Protocole d'évaluation

Même split test, mêmes masques (3 formes × 3 tailles) pour toutes les méthodes ; 4 propositions
par image pour les méthodes génératives. Dans tous les cas, les pixels connus sont recopiés tels
quels (seul le trou est évalué en pratique).

| Mesure | Ce qu'elle mesure |
|---|---|
| PSNR ↑, SSIM ↑ | fidélité à l'original (pixels, structures) |
| LPIPS ↓ | distance perçue (réseau AlexNet), proche du jugement humain |
| L1 trou ↓ | erreur moyenne dans la zone manquante |
| LPIPS meilleur-de-4 ↓ | la meilleure des 4 propositions : une seule a besoin de ressembler à l'original |
| Diversité ↑ | LPIPS moyen entre les 4 propositions |
| Temps, VRAM | coût |

*Limite assumée :* PSNR et SSIM pénalisent une complétion réaliste mais différente de l'original.
Nous les lisons avec LPIPS et les exemples visuels. Le FID n'est pas utilisé : avec environ 200
images de test, son estimation serait trop bruitée.

## 4. Résultats (2 pages)

### 4.1 Entraînement **[À COMPLÉTER]**

| Modèle | Paramètres | Époques | Durée (T4) | VRAM max |
|---|---|---|---|---|
| GAN (G + D) | | 150 | | |
| VQ-VAE | | 100 | | |
| PixelCNN | | 100 | | |

VQ-VAE : PSNR de reconstruction en validation = … dB, perplexité = … / 512 codes utilisés.
*Figure 2 — courbes d'entraînement (notebooks 03, 04).*

### 4.2 Comparaison quantitative **[À COMPLÉTER — copier `results/metrics_summary.md`]**

| Méthode | Trou | PSNR ↑ | SSIM ↑ | LPIPS ↓ | LPIPS best-of-4 ↓ | Diversité ↑ | ms/img |
|---|---|---|---|---|---|---|---|
| Telea | 10 % | | | | | 0 | |
| | 20 % | | | | | 0 | |
| | 40 % | | | | | 0 | |
| GAN | 10 % | | | | | | |
| | … | | | | | | |
| VQ-VAE + PixelCNN | … | | | | | | |

### 4.3 Effet de la taille de la zone manquante

*Figure 3 — `results/figures/metrics_vs_ratio.png`.*

**[À COMPLÉTER]** Points à discuter :
* toutes les méthodes se dégradent quand le trou grandit : de combien, et laquelle le moins ?
* sur les petits trous fins (irréguliers 10 %), la méthode simple est-elle déjà suffisante ?
* sur les grands trous (40 %), les méthodes génératives produisent-elles des motifs plausibles là
  où Telea étale des couleurs floues ?
* le trou **central** est-il plus difficile que le carré aléatoire (moins de contexte proche) ?

### 4.4 Exemples visuels et diversité

*Figure 4 — `qualitative_irregular_40.png` / `qualitative_central_40.png`.*
*Figure 5 — `diversity_gan.png` et `diversity_vqvae_pixelcnn.png` : 4 propositions.*

**[À COMPLÉTER]** Les propositions du GAN varient-elles vraiment (*mode collapse*) ? Celles du
PixelCNN respectent-elles la symétrie du motif ? Les raccords au bord du trou sont-ils visibles ?

### 4.5 Température du PixelCNN

| T | LPIPS ↓ | LPIPS best-of-4 ↓ | Diversité ↑ |
|---|---|---|---|
| 0,7 | | | |
| 1,0 | | | |
| 1,3 | | | |

**[À COMPLÉTER]** Compromis fidélité / diversité.

### 4.6 Analyse des échecs

**[À COMPLÉTER — notebook 05, pires cas]** Exemples typiques : motifs rares, couleurs peu
présentes dans le jeu, trou couvrant le centre d'une étoile, bords de l'image.

## 5. Discussion (1 page)

**[À COMPLÉTER — trame]**
* **Qualité** : quelle méthode a la meilleure qualité perçue, selon les tailles de trou ?
* **Diversité** : GAN (rapide, diversité limitée) vs PixelCNN (lent, diversité naturelle par
  échantillonnage) ;
* **Coût** : temps d'inférence (le PixelCNN génère environ 400 codes un par un pour un trou de 40 %) ;
* **Plafond du VQ-VAE** : une reconstruction imparfaite limite la netteté ;
* **Limites** : petit jeu de données, résolution 128×128, métriques de fidélité inadaptées à la
  multiplicité des solutions ;
* **Pistes** : modèle de diffusion pour l'inpainting, transformer bidirectionnel (MaskGIT) à la
  place du PixelCNN, résolution 256, évaluation humaine (préférence entre propositions).

## 6. Éthique (¼ page)

Une complétion est une hypothèse, pas une vérité historique. Les images générées doivent être
signalées comme telles. Les licences sont tracées image par image, et le savoir-faire des artisans
doit être reconnu. Détails : `docs/ethique.md`.

## 7. Conclusion (¼ page)

**[À COMPLÉTER]**

## Contributions

| Membre | Contributions (issues, commits) |
|---|---|
| | |

## Références

Voir `docs/licences.md` (Telea 2004 ; Yu et al. 2019 ; Mao et al. 2019 ; van den Oord et al. 2016,
2017 ; Zhang et al. 2018).
