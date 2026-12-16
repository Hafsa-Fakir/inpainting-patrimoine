# Démo

```bash
python demo/app.py            # http://127.0.0.1:7860
python demo/app.py --share    # lien public temporaire (Colab)
```

ou le notebook `notebooks/06_demo.ipynb`.

1. Charger une image (zellige, motif, manuscrit).
2. Peindre en blanc la zone abîmée **ou** cocher *masque automatique* dans *Options*.
3. Choisir la méthode : simple, GAN ou VQ-VAE + PixelCNN.
4. Cliquer sur **Compléter** : 4 propositions s'affichent.

Les méthodes dont les checkpoints sont absents (`checkpoints/gan.pt`, `vqvae.pt`, `pixelcnn.pt`)
n'apparaissent pas dans la liste.

**Exemples** : déposer quelques images de test (PNG) dans `demo/examples/` ; elles apparaissent
sous l'éditeur.

**Vidéo** : enregistrer 1-2 min (chargement d'une image, dessin du masque, comparaison des
méthodes, variation de la température) → `demo/demo.mp4`. Si elle dépasse 20 Mo, la publier en
*Release* GitHub ou sur Drive et mettre le lien ici.
