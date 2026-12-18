# Guide Colab : entraîner les modèles (notebooks 03 et 04)

Les entraînements demandent un GPU. Sur un PC sans GPU adapté, il faudrait environ 26 h pour le GAN
et 5 jours pour le PixelCNN (mesuré le 16/12/2026). Sur le GPU T4 gratuit de Colab, comptez
**1 à 2 h par notebook**.

Tout ce qui compte (modèles `.pt`, journaux, images d'exemple) est enregistré **sur votre Google
Drive**, dans `Mon Drive/inpainting/`. Si la session Colab se coupe, rien n'est perdu.

---

## Préparation (une seule fois, 10 min)

### 1. Créer un jeton GitHub (le dépôt est privé)
1. GitHub → photo de profil → **Settings** → tout en bas **Developer settings**
   → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
2. Nom : `colab-inpainting`. Expiration : 90 jours.
3. **Repository access** → *Only select repositories* → `inpainting-patrimoine`.
4. **Permissions** → *Repository permissions* → **Contents : Read-only**. Rien d'autre.
5. **Generate token** et copier le jeton (il commence par `github_pat_`). Il ne sera plus affiché.

> Ne collez jamais ce jeton dans un notebook ou un fichier : uniquement dans les *secrets* Colab (étape 4).

### 2. Déposer les données sur Google Drive
1. Ouvrir Google Drive et créer le dossier **`inpainting`** à la racine de *Mon Drive*.
2. Y déposer le fichier **`inpainting_donnees.zip`** (38 Mo), qui se trouve à la racine du projet
   sur le PC. Il contient les 958 images 128×128 et le découpage train/val/test.

Résultat attendu : `Mon Drive/inpainting/inpainting_donnees.zip`.

### 3. Ouvrir le notebook dans Colab
1. Aller sur **colab.research.google.com**.
2. Onglet **Importer** (*Upload*) → choisir `notebooks/04_modele_vqvae_pixelcnn.ipynb` depuis le PC.
   (Autre possibilité : onglet **GitHub**, cocher *Include private repos*, autoriser l'accès, puis
   choisir `Hafsa-Fakir/inpainting-patrimoine`.)

### 4. Ajouter le secret et choisir le GPU
1. Dans la barre de gauche du notebook, cliquer sur l'icône **🔑 Secrets**.
2. **Ajouter un secret** : nom `GITHUB_TOKEN`, valeur = le jeton de l'étape 1.
   Activer l'interrupteur **Accès au notebook**.
3. Menu **Exécution** → **Modifier le type d'exécution** → **GPU T4** → Enregistrer.

Le secret est lié à votre compte Google : il sera disponible dans tous vos notebooks Colab.

---

## Entraînement

Faire les deux notebooks **l'un après l'autre** : la version gratuite de Colab ne donne
généralement qu'un seul GPU à la fois.

### Notebook 04 : VQ-VAE puis PixelCNN (à faire en premier)
1. **Exécution → Tout exécuter** (Ctrl+F9).
2. Accepter l'accès à Google Drive quand la fenêtre s'ouvre.
3. La première cellule doit afficher `données extraites de …/inpainting_donnees.zip` et
   `Tesla T4, 15360 MiB`.
4. Durée indicative : VQ-VAE 1 à 1,5 h (400 époques), puis PixelCNN environ 40 min (30 époques).
5. Vérifier après le VQ-VAE (graphiques sous la cellule) : **PSNR de reconstruction ≳ 25 dB** et
   une **perplexité élevée** (beaucoup de codes utilisés). Sinon, le signaler avant de continuer.

### Notebook 03 : GAN
1. Importer `notebooks/03_modele_gan.ipynb`, choisir le **GPU T4**, puis **Tout exécuter**.
2. Durée estimée : 30 à 45 min pour 60 époques (version courte ; `--set train.epochs=150` pour la version longue, environ 2 h). Au premier lancement, les poids VGG (528 Mo) sont
   téléchargés automatiquement.
3. Toutes les 5 époques, une image d'exemple est écrite dans
   `Mon Drive/inpainting/results/train_samples/`. On peut l'ouvrir pendant l'entraînement pour suivre
   les progrès.

### Si la session se coupe
C'est fréquent sur Colab gratuit (inactivité d'environ 90 min, ou limite d'environ 12 h).
Il suffit de rouvrir le notebook et de refaire **Tout exécuter** : grâce à `--resume`,
l'entraînement **reprend à la dernière époque enregistrée** sur le Drive.

Conseils : laisser l'onglet ouvert, ne pas mettre l'ordinateur en veille.
En cas de message « GPU non disponible » (quota atteint), réessayer quelques heures plus tard.

### Noter pour l'issue #10
La mémoire GPU utilisée (la première cellule affiche la mémoire totale ; pendant l'entraînement :
menu **Exécution → Afficher les ressources**) et le temps moyen par époque (barre de progression).

---

## Après l'entraînement : rapatrier les résultats sur le PC

Depuis Google Drive, télécharger et placer dans le dossier du projet :

| Sur le Drive (`Mon Drive/inpainting/…`) | Dans le projet |
|---|---|
| `checkpoints/vqvae.pt`, `checkpoints/pixelcnn.pt`, `checkpoints/gan.pt` | `checkpoints/` |
| `results/logs/*.csv` | `results/logs/` |
| `results/train_samples/` (dernières images seulement) | `results/train_samples/` |

Les fichiers `.pt` ne vont **jamais dans Git** (exclus par `.gitignore`). Ils restent sur le Drive
partagé de l'équipe.

Ensuite, l'évaluation (notebook 05) et la démo (notebook 06) peuvent tourner sur le PC : elles
n'entraînent rien. L'évaluation complète prend plus longtemps à cause de l'échantillonnage du
PixelCNN ; on peut aussi la lancer sur Colab de la même façon.
