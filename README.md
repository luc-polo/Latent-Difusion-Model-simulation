# Diffusion en pixels et dans l’espace latent

On compare le même U-Net résiduel à trois résolutions. Le protocole s’inspire des [sections 3 et 4.1 de Rombach et al.](https://arxiv.org/pdf/2112.10752#page=4).

| Facteur | Entrée du U-Net | Compression |
|---|---|---|
| 1 | 1 × 32 × 32 | Pixels |
| 2 | 1 × 16 × 16 | VAE convolutionnel |
| 4 | 1 × 8 × 8 | VAE convolutionnel |

## Lancer

Pour une première installation, utiliser Python 3.12 et [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
python -m pytest -q
python -m diffusion --donnees pacman --essai --reprendre
python -m diffusion --donnees pacman
```

**Seul l’essai Pac-Man a été exécuté.** Sur MPS à 50 pas, il a donné 100 %, 96,88 % et 97,66 % d’images invalides pour f = 1, 2 et 4. Il vérifie la chaîne de calcul. Il reste à lancer l’expérience complète pour comparer les facteurs.

| Exécution | Graines | Lot | Mises à jour VAE / U-Net | Images par budget |
|---|---|---:|---:|---:|
| Essai | 0 | 16 | 500 / 1 000 | 128 |
| Complète | 0, 1, 2 | 64 | 5 000 / 20 000 | 2 000 |

Ajouter `--reprendre` à la commande initiale pour reprendre au dernier bloc sauvegardé et réutiliser les générations. Garder les mêmes réglages et appareil. Pour un nouveau calcul, utiliser `--sortie autre_dossier`. Le choix automatique privilégie CUDA, puis MPS, puis le CPU. On peut le fixer avec `--appareil cpu`.

## Protocole

- Les [réglages](diffusion/reglages.py) sont communs aux deux jeux. Les mêmes 20 000 images d’entraînement, 2 000 de validation et 2 000 de test servent à tous les facteurs et graines. Si la marge est inférieure à 5,5 px, on tire à nouveau le centre dans le même mode. L’angle part de la droite et croît vers le bas.
- Le VAE minimise L1 + KL pondérée (`--poids-kl 1e-5`). Après gel, on centre et réduit les moyennes latentes avec les statistiques d’entraînement. On inverse cette transformation avant décodage.
- DDPM apprend à prédire le bruit par erreur quadratique, avec un niveau uniforme parmi 1 000 par image. DDIM reprend les mêmes bruits initiaux à 10, 25, 50 et 100 pas avec η = 0. Une expérience complète entraîne 6 VAE et 9 U-Net pour 36 évaluations.

## Lire les sorties

Les dossiers `resultats/pacman/essai/` et `resultats/pacman/complet/` séparent les deux exécutions. Chacun contient les réglages, les sauvegardes, les paramètres réels, six figures PNG et PDF et les mesures suivantes.

- `extraction.csv` indique les erreurs sur le test. On ajuste le cercle sur l’arc extérieur et repère le plus grand secteur vide. Après rejet des masques vides, multiples ou sans bouche, on compare le masque au dessin reconstruit. Le seuil d’IoU est le premier centile sur la validation.
- `references.csv` compare un second tirage indépendant au test. `mesures.csv` compare chaque génération au même test. Les positions utilisent 128 projections, les rayons Wasserstein-1 et les angles la variation totale sur 24 secteurs, face à l’uniforme (`angles_tv`) et au test (`angles_tv_ref`).
- `synthese.csv` donne la moyenne et l’écart-type entre graines. Le taux d’invalides porte sur toutes les images. Les distances utilisent les formes valides. Une mesure indéfinie vaut `nan`. Les temps de génération en ms/image incluent le décodage. Les temps d’entraînement en secondes sont communs aux quatre budgets.

## Passer à Fashion-MNIST

```sh
python -m diffusion --donnees fashion_mnist
```

Cette commande télécharge Fashion-MNIST, ajoute deux pixels noirs par bord avant normalisation dans [−1, 1] et réentraîne les mêmes réseaux de zéro. Les figures d’images et de temps sont disponibles. Les futures métriques se branchent dans [evaluer_fashion](diffusion/evaluation.py), seul point d’utilisation des étiquettes de test.
