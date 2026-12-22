# Restaurer le patrimoine par inpainting : méthode simple, GAN et VQ-VAE + PixelCNN

*Projet 1 — IA générative visuelle · Équipe : Hafsa Fakir, Maha El Yamni, Ilham Berrada · Date : décembre 2026*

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

**Sources.** Jeu *Moroccan Zellige* (Kaggle, environ 1 560 fichiers, 37,5 Mo), publié par
*anassiguedmi* sous licence ODbL 1.0 (contenu : DbCL 1.0). Nous n'utilisons que le dossier `true/`
(983 zelliges) ; `false/` (autres carreaux peints) est écarté. Le complément Wikimedia Commons prévu
n'a pas été intégré : tous les résultats portent sur le seul jeu Kaggle.

**Préparation.** Recadrage carré, redimensionnement en 128×128, suppression des quasi-doublons
(empreinte dHash, distance de Hamming ≤ 4), découpage 70/15/15 **par groupe** : les variantes
de couleur d'un même motif restent dans le même split, pour éviter les fuites entre entraînement et
test. Sur 983 images, 25 doublons sont supprimés : il en reste 958, en 827 groupes indépendants.

| | train | val | test |
|---|---|---|---|
| Images | 672 | 141 | 145 |
| Groupes (motifs distincts) | 579 | 124 | 124 |

**Masques.** Générés automatiquement (`src/masks.py`) : carré à position aléatoire, carré central,
et irrégulier (traits de pinceau imitant fissures et éclats). Trois tailles : 10, 20, 40 % de la
surface (couverture mesurée : 9,8 / 19,8 / 40,0 % pour les carrés, 10,8 / 20,8 / 40,7 % pour les
irréguliers). En entraînement, forme et taille
sont tirées au hasard (5-45 %) ; en test, les masques sont **déterministes**, donc identiques pour
toutes les méthodes.

![Aperçu des données](../results/figures/donnees_apercu.jpg)
![Formes et tailles de masques](../results/figures/masques_formes_tailles.png)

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
* ***mode seeking*** borné (d'après Mao et al., 2019, poids 1,0) : pour deux bruits z₁ ≠ z₂, on
  pénalise `max(0 ; 0,15 − d)`, où `d` est l'écart moyen entre les deux propositions **dans le trou**,
  divisé par |z₁ − z₂|. Sans ce terme, la perte L1 pousse le générateur à ignorer z (*mode collapse*).
  La L1 ne s'applique qu'à la première proposition, pour laisser la seconde libre de différer.

*Problème rencontré :* notre première version utilisait la forme d'origine, `1 / d`, mesurée sur
toute l'image. Non bornée, elle explose pour les petits trous, et le générateur remplissait les trous
d'**aplats de couleurs** aléatoires. La version bornée corrige ce défaut (voir § 4.7, vidéo 1).

Optimisation : Adam (β = 0,5 ; 0,999), lr 1e-4 (G) et 4e-4 (D), batch 16, 60 époques, moyenne
mobile exponentielle (EMA 0,995, décroissance progressive) des poids de G pour l'inférence.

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

*Problème rencontré :* la première version de l'échantillonnage relançait tout le PixelCNN pour chaque
code manquant, soit environ 118 000 passages dans le réseau. Nous avons estimé l'évaluation (notebook 05)
à 6 à 9 h sur un GPU T4, trop près de la limite d'une session Kaggle. *Solution :* un **cache** garde les
activations déjà calculées (pile verticale ligne par ligne, pile horizontale code par code)
(`src/fast_sampling.py`). Les logits sont les mêmes (écart maximal 2·10⁻⁵ sur 992 codes), et
l'évaluation complète a pu être faite en 45 minutes environ sur le processeur d'un PC portable. **Tous les
résultats ci-dessous viennent de cette évaluation sur CPU.**

*Limite assumée :* PSNR et SSIM pénalisent une complétion réaliste mais différente de l'original.
Nous les lisons avec LPIPS et les exemples visuels. Le FID n'est pas utilisé : avec 145
images de test, son estimation serait trop bruitée.

## 4. Résultats (2 pages)

### 4.1 Entraînement

| Modèle | Paramètres | Époques | Durée (T4) | VRAM max |
|---|---|---|---|---|
| GAN (G + D) | 8,61 M + 4,33 M | 60 | ≈ 23 min | 3,0 Go |
| VQ-VAE | 0,89 M | 400 | ≈ 15 min | 0,56 Go |
| PixelCNN | 15,47 M | 30 | ≈ 76 min* | 2,5 Go |

\* Estimation à 153 s par époque sur GPU : l'entraînement a été interrompu puis repris, et la dernière époque a
été calculée sur CPU.

GAN : PSNR de validation = 18,6 dB en fin d'entraînement (images recomposées, trous de 5 à 45 %). Le maximum
(18,9 dB) est atteint dès l'époque 14 : prolonger l'entraînement n'améliore plus la fidélité.

![Courbes du GAN](../results/figures/gan_courbes.png)

*Figure 2 — courbes d'entraînement du GAN (version finale).*

VQ-VAE : PSNR de reconstruction en validation = 21,2 dB, perplexité = 401 / 512. Le dictionnaire est
donc bien utilisé, mais la reconstruction reste imparfaite : c'est un plafond pour la méthode.

PixelCNN : l'entropie croisée de validation atteint son minimum à l'époque 19 (4,68), puis remonte
à 4,76 à l'époque 30, alors que celle d'entraînement continue de baisser. C'est un signe de
**surapprentissage**, attendu avec 672 images d'entraînement. Le modèle évalué est celui de la
dernière époque ; garder celui de l'époque 19 (arrêt anticipé) serait une amélioration simple.

![Courbes du VQ-VAE et du PixelCNN](../results/figures/vqvae_pixelcnn_courbes.png)

*Figure 2 bis — courbes d'entraînement du VQ-VAE et du PixelCNN.*

### 4.2 Comparaison quantitative

Moyenne sur les 145 images de test et les 3 formes de masque. Pour les méthodes génératives, PSNR, SSIM et
LPIPS portent sur la première proposition ; ms/img est le temps CPU (4 propositions pour les méthodes
génératives, deux évaluations en parallèle).

| Méthode | Trou | PSNR ↑ | SSIM ↑ | LPIPS ↓ | LPIPS meilleur-de-4 ↓ | Diversité ↑ | ms/img |
|---|---|---|---|---|---|---|---|
| Telea | 10 % | 22,36 | 0,912 | 0,118 | – | 0 | 9 |
| Telea | 20 % | 19,16 | 0,818 | 0,226 | – | 0 | 11 |
| Telea | 40 % | 16,07 | 0,629 | 0,406 | – | 0 | 22 |
| Navier-Stokes | 10 % | 22,25 | 0,912 | 0,117 | – | 0 | 10 |
| Navier-Stokes | 20 % | 19,04 | 0,819 | 0,224 | – | 0 | 13 |
| Navier-Stokes | 40 % | 15,93 | 0,629 | 0,401 | – | 0 | 30 |
| GAN | 10 % | 21,91 | 0,913 | 0,074 | 0,060 | 0,022 | 580 |
| GAN | 20 % | 19,03 | 0,823 | 0,162 | 0,141 | 0,039 | 523 |
| GAN | 40 % | 16,18 | 0,638 | 0,331 | 0,297 | 0,076 | 527 |
| VQ-VAE + PixelCNN | 10 % | 19,76 | 0,897 | 0,057 | 0,049 | 0,038 | 2073 |
| VQ-VAE + PixelCNN | 20 % | 16,62 | 0,792 | 0,110 | 0,098 | 0,071 | 2639 |
| VQ-VAE + PixelCNN | 40 % | 13,43 | 0,582 | 0,208 | 0,190 | 0,135 | 2372 |

* **Fidélité (PSNR)** : Telea est devant pour 10 et 20 %, le GAN fait jeu égal à 40 %. VQ-VAE + PixelCNN
  est nettement derrière (environ −2,6 dB à chaque taille).
* **Distance perçue (LPIPS)** : l'ordre s'inverse. VQ-VAE + PixelCNN est premier à toutes les tailles,
  suivi du GAN ; à 40 %, il fait mieux que Telea sur 90 % des cas et mieux que le GAN sur 80 %.
* **Diversité** : celle du PixelCNN est presque deux fois celle du GAN.

Telea et Navier-Stokes sont quasi identiques et déterministes (diversité nulle).

**Ce classement LPIPS doit être lu avec prudence** : les exemples du § 4.4 montrent que le PixelCNN
produit une texture nette mais ne reconstruit pas le motif.

### 4.3 Effet de la taille de la zone manquante

![Effet de la taille du trou](../results/figures/metrics_vs_ratio.png)

*Figure 3 — effet de la taille du trou, toutes méthodes.*

Pour Telea, passer de 10 % à 40 % de trou fait chuter le PSNR de 22,4 à 16,1 dB et monter le
LPIPS de 0,12 à 0,41. La forme compte autant : à 40 %, le LPIPS est de 0,27 pour un trou
irrégulier, contre 0,45 pour un carré aléatoire et 0,50 pour un carré central. Un trou fin laisse
toujours des pixels connus à proximité ; un grand carré n'en laisse pas en son centre, et la méthode
y étale les couleurs du bord.

De 10 à 40 %, le LPIPS est multiplié par 3,5 environ pour Telea, 4,5 pour le GAN et 3,7 pour VQ-VAE +
PixelCNN. En valeur absolue, c'est ce dernier qui monte le moins (0,06 → 0,21). Il est aussi le moins
sensible à la forme : à 40 %, son LPIPS va de 0,19 (irrégulier) à 0,22 (central), contre 0,20 à 0,42 pour
le GAN. Sur les trous irréguliers, le GAN et le PixelCNN sont presque à égalité (0,196 et 0,187 à 40 %).

### 4.4 Exemples visuels et diversité

![Exemples du GAN](../results/figures/gan_exemples_ep060.jpg)

*Exemples du GAN en validation : entrée, 3 propositions, original. Les couleurs suivent à peu près
le contexte, mais les trous restent flous et les lignes du motif ne sont pas reconstruites.*

![Comparaison, trou central 40 %](../results/figures/qualitative_central_40.png)

*Figure 4 — comparaison des méthodes, trou central de 40 % (voir aussi
[le trou irrégulier](../results/figures/qualitative_irregular_40.png)).*

Sur un grand trou, **aucune méthode ne reconstruit le motif** :
* Telea et Navier-Stokes étalent les couleurs du bord en rayons flous ;
* le GAN produit une zone floue ou une trame répétitive, parfois d'une couleur étrangère à l'image ;
* le PixelCNN produit une mosaïque nette de petits éclats, qui ressemble à du zellige de loin, mais sans
  symétrie ni continuité des lignes. Le bord du trou reste visible.

![Propositions du GAN](../results/figures/diversity_gan.png)
![Propositions du PixelCNN](../results/figures/diversity_vqvae_pixelcnn.png)

*Figure 5 — 4 propositions par image (GAN en haut, PixelCNN en bas), masque irrégulier 40 %.*

Les propositions du GAN diffèrent surtout par la teinte et la trame : il n'y a pas d'effondrement complet,
mais la diversité est limitée. Celles du PixelCNN varient davantage en formes et en couleurs, tout en
gardant le même style d'éclats.

### 4.5 Température du PixelCNN

50 images de test, trous irréguliers de 40 %.

| T | LPIPS ↓ | LPIPS meilleur-de-4 ↓ | Diversité ↑ |
|---|---|---|---|
| 0,7 | 0,220 | 0,193 | 0,151 |
| 1,0 | 0,210 | 0,192 | 0,149 |
| 1,3 | 0,223 | 0,205 | 0,141 |

Nous attendions plus de diversité à température haute ; ce n'est **pas** ce que nous observons. Les écarts
sont faibles, et la diversité baisse même légèrement à T = 1,3. Une explication possible : à température
haute, toutes les propositions deviennent un mélange semblable de petits éclats, que LPIPS juge proches.
T = 1,0 a le meilleur LPIPS ; nous la gardons.

### 4.6 Analyse des échecs

Les 8 pires cas de VQ-VAE + PixelCNN (LPIPS de 0,44 à 0,55) sont tous des trous de 40 % et ne concernent que
4 images : un dessin au trait gris sur fond blanc et trois zelliges **presque unis** (gris clair, vert pâle,
gris très foncé). Le modèle y place des éclats contrastés et parfois colorés, typiques du reste du jeu, au
lieu de suivre le contexte. Deux causes probables : ces images sont rares dans le jeu, et le modèle a
surappris (§ 4.1).

Un cas montre la limite du PSNR : sur l'image gris foncé, le PSNR atteint 28,6 dB alors que le LPIPS est
mauvais (0,44). Comme l'image est sombre et unie, une erreur bien visible coûte peu en pixels.

### 4.7 Démonstration et vidéos

La démo Gradio (`demo/app.py`, notebook 06) permet de charger une image, de peindre la zone abîmée
et d'obtenir 4 propositions avec la méthode choisie.

| | Vidéo | Contenu | Durée |
|---|---|---|---|
| 1 | [Notebook 03 : GAN](../demo/videos/notebook_03_gan.mp4) | entraînement et courbes de la **première version** du GAN, avec le défaut d'aplats de couleurs corrigé ensuite (§ 3.2) | 15 s |
| 2 | [Notebook 04 : VQ-VAE + PixelCNN](../demo/videos/notebook_04_vqvae_pixelcnn.mp4) | courbes, reconstructions et 4 propositions sur une image de validation | 29 s |
| 3 | [Notebook 06 : démo](../demo/videos/demo_notebook_06.mp4) | utilisation de la démo avec les modèles finaux | 1 min 16 |

[![Démo VQ-VAE + PixelCNN](../results/figures/demo_vqvae_pixelcnn.jpg)](../demo/videos/demo_notebook_06.mp4)

*Figure 6 — démo avec VQ-VAE + PixelCNN (cliquer pour ouvrir la vidéo). Les propositions sont variées
et reprennent des couleurs du zellige, mais ne prolongent pas l'étoile de la frise ; le calcul des
4 propositions prend quelques secondes.*

[![Démo GAN](../results/figures/demo_gan.jpg)](../demo/videos/demo_notebook_06.mp4)

*Figure 7 — démo avec le GAN sur un motif rouge et blanc : un échec net. Le trou est rempli d'une tache
dorée sans rapport avec le contexte, et les propositions se ressemblent.*

## 5. Discussion (1 page)

**Fidélité contre qualité perçue.** Le classement dépend de la mesure. Telea minimise l'erreur moyenne en
restant flou, ce que le PSNR récompense. Le PixelCNN dessine des formes nettes mais mal placées : l'erreur
par pixel augmente, alors que LPIPS, sensible à la texture, s'améliore. Un meilleur LPIPS ne veut donc
**pas** dire que le motif est restauré. Aucune de nos mesures n'évalue la symétrie ou la continuité des
lignes, pourtant essentielles pour un zellige.

**Diversité.** Le PixelCNN échantillonne naturellement plusieurs solutions. Le GAN a besoin d'une perte
dédiée, délicate à régler : trop forte, elle a produit des aplats de couleurs (§ 3.2) ; bornée, elle laisse
une diversité modérée.

**Coût.** Sur CPU, le GAN calcule 4 propositions en 0,5 s environ, contre 2 à 3 s pour le PixelCNN avec cache.
Le GAN reste plus simple à utiliser en interactif, mais le cache rend le PixelCNN utilisable.

**Plafond du VQ-VAE.** Avec un PSNR de reconstruction de 21,2 dB, même des codes parfaits donneraient une image
imparfaite.

**Limites.** Le jeu est petit (672 images d'entraînement), la résolution faible (128×128), et le GAN n'a été
entraîné que 60 époques. Les résultats viennent d'un seul entraînement par modèle : nous n'avons pas
mesuré la variabilité entre graines.

**Pistes.** Garder le meilleur PixelCNN en validation (époque 19) ; ajouter les images Wikimedia ; exploiter
explicitement la symétrie des zelliges ; tester un transformer bidirectionnel (MaskGIT) ou un modèle de
diffusion ; faire noter les propositions par des personnes.

## 6. Éthique (¼ page)

Une complétion est une hypothèse, pas une vérité historique. Les images générées doivent être
signalées comme telles. La licence du jeu de données est documentée, et le savoir-faire des artisans
doit être reconnu. Détails : `docs/ethique.md`.

## 7. Conclusion (¼ page)

Nous avons comparé une méthode simple, un GAN et un VQ-VAE + PixelCNN sur 145 zelliges, 3 formes et 3 tailles
de trou. Telea reste la plus fidèle en pixels sur les trous de 10 et 20 %. VQ-VAE + PixelCNN obtient la meilleure
distance perçue à toutes les tailles et la plus grande diversité. Mais sur les grands trous, aucune méthode ne
retrouve la géométrie du motif : ces modèles proposent des hypothèses de texture, pas une restauration.

## Contributions

| Membre | Contributions (issues, commits) |
|---|---|
| Hafsa Fakir | **[À COMPLÉTER]** |
| Maha El Yamni | **[À COMPLÉTER]** |
| Ilham Berrada | **[À COMPLÉTER]** |

## Références

Voir `docs/licences.md` (Telea 2004 ; Yu et al. 2019 ; Mao et al. 2019 ; van den Oord et al. 2016,
2017 ; Zhang et al. 2018).
