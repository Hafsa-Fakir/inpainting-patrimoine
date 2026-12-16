# Réflexion éthique

## 1. Authenticité du patrimoine

Une complétion générée est **une hypothèse**, pas une vérité historique. Le risque principal est
qu'une image « restaurée » soit présentée ou diffusée comme l'état original d'une œuvre.

Mesures prises :
* la démo affiche plusieurs propositions (et non une seule « bonne réponse ») ;
* un avertissement est affiché dans la démo ;
* recommandation : toute image complétée diffusée doit être **marquée comme générée**
  (légende, métadonnées) et la zone complétée doit rester identifiable.

En conservation-restauration, le principe de **lisibilité de l'intervention** (charte de Venise,
1964) demande qu'une restitution se distingue de l'original : notre outil doit rester une aide
à la réflexion pour un expert, pas un substitut.

## 2. Droits sur les images

* Seules des images sous licence compatible sont utilisées ; auteur, URL et licence sont
  enregistrés pour chacune (`data/licenses.csv`).
* Pas de collecte massive : quelques centaines d'images, vignettes réduites.
* Les images dérivées d'une source CC BY-SA sont diffusées sous la même licence, avec attribution.

## 3. Dimension culturelle

Le zellige est un savoir-faire artisanal marocain. Un modèle génératif peut :
* **aider** à documenter et valoriser ce patrimoine ;
* mais aussi **produire en masse des motifs « à la manière de »** sans reconnaissance des
  artisans (*maâlems*), ou figer une vision stéréotypée du style.

Nous limitons l'usage à la restauration de zones manquantes (pas de génération libre de
nouveaux motifs) et citons les sources des images.

## 4. Biais du jeu de données

Le jeu reflète les photographies disponibles : certains styles, villes, couleurs ou époques
sont sur-représentés. Le modèle complètera mieux les motifs fréquents et pourra « normaliser »
un motif rare vers un motif courant. À analyser dans le rapport à partir des pires cas.

## 5. Coût environnemental

Entraînement sur un seul GPU T4 (≈ 70 W) pendant environ … h au total
→ environ … kWh (à compléter à partir des temps mesurés). Choix de conception sobres :
images 128×128, petits modèles, pas de réentraînement inutile (reprise sur checkpoint).

## 6. Manuscrits

Pour des manuscrits, le risque est plus fort : inventer des mots ou des lettres peut fausser
le sens d'un texte. Le modèle ne doit jamais servir à « compléter » un texte pour le lire ;
seuls les éléments décoratifs (marges, enluminures) sont un usage raisonnable.
