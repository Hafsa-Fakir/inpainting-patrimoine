# Planning et répartition des tâches

Le sujet demande un dépôt mis à jour **chaque semaine**, des **issues** pour répartir les tâches
et une **contribution visible de chaque membre**. Chaque issue ci-dessous est à créer sur GitHub
(onglet *Issues*), à assigner à un membre et à fermer par un commit (`Fixes #3`).

Hypothèse : 6 semaines et 4 membres (A, B, C, D). Adapter si besoin.

| Semaine | Objectif | Issues | Responsable |
|---|---|---|---|
| **S1** | Données prêtes | #1 Télécharger le jeu Kaggle + reporter la licence · #2 Récupérer le complément Wikimedia + vérifier `licenses.csv` · #3 Préparer les données (128×128, split) + remplir la fiche des données · #4 Notebook 01 : visualisation des images et des masques | A (+ tous) |
| **S2** | Baseline + premiers entraînements | #5 Évaluer Telea / Navier-Stokes (notebook 02) · #6 Premier entraînement GAN (20 époques) · #7 Entraînement VQ-VAE, vérifier PSNR de reconstruction et perplexité | A, B, C |
| **S3** | Modèles complets | #8 GAN : 150 époques + réglage des poids de perte (`w_adv`, `w_ms`) · #9 PixelCNN conditionnel · #10 Vérifier la VRAM (< 12 Go) et le temps par époque | B, C |
| **S4** | Évaluation | #11 Évaluation complète (notebook 05) · #12 Figures : effet de la taille du trou, exemples visuels, diversité · #13 Étude de la température PixelCNN · #14 Analyse des échecs (pires cas) | D (+ B, C) |
| **S5** | Démo + documentation | #15 Démo Gradio : test avec de vraies images · #16 Vidéo de démo (1-2 min) · #17 Fiche du modèle + éthique (remplir les chiffres) · #18 README : tableau des résultats | D, A |
| **S6** | Rapport + soutenance | #19 Rapport 6-8 pages · #20 Diapositives (10 min) · #21 Répétition chronométrée | tous |

## Règles de travail Git

* Une branche par issue : `git checkout -b 8-gan-reglage`, puis *pull request* vers `main`.
* Messages de commit précis : `GAN : ajout de la perte mode seeking (w_ms=0.05)`, pas `update`.
* Aucune image, aucun checkpoint dans Git (déjà exclus par `.gitignore`) : les checkpoints
  restent sur le Google Drive partagé de l'équipe.
* Les figures finales vont dans `results/figures/` et sont versionnées.
* `python scripts/smoke_test.py` avant chaque *pull request* qui touche `src/`.

## Partage des checkpoints

Dossier Drive partagé `inpainting/` (ajouté au « Mon Drive » de chacun via *Ajouter un raccourci*),
qui contient `checkpoints/`, `data/processed/` et `results/` : tout le monde peut reprendre un
entraînement ou relancer l'évaluation.
