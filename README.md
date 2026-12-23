# Diffusion en pixels et dans l’espace latent

On compare le même U-Net résiduel à quatre résolutions. Le protocole s’inspire des [sections 3 et 4.1 de Rombach et al.](https://arxiv.org/pdf/2112.10752#page=4).

| Facteur | Entrée du U-Net | Compression |
|---|---|---|
| 1 | 1 × 32 × 32 | Pixels |
| 2 | 1 × 16 × 16 | VAE convolutionnel |
| 4 | 1 × 8 × 8 | VAE convolutionnel |
| 6 | 1 × 6 × 6 | VAE convolutionnel avec bordure |

## Lancer

Pour une première installation, utiliser Python 3.12 et [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
python -m pytest -q
python -m diffusion --donnees pacman --essai --reprendre
python -m diffusion --donnees pacman --reprendre
```

**Les deux exécutions Pac-Man sont terminées.** L’essai sert à vérifier le programme. Seule l’expérience complète permet de comparer les trois graines.

| Exécution | Graines | Lot | Mises à jour VAE / U-Net | Images par budget |
|---|---|---:|---:|---:|
| Essai | 0 | 16 | 500 / 1 000 | 128 |
| Complète | 0, 1, 2 | 64 | 5 000 / 20 000 | 2 000 |

Ajouter `--reprendre` à la commande initiale pour reprendre au dernier bloc sauvegardé et réutiliser les générations. Garder les mêmes réglages et appareil. Pour un nouveau calcul, utiliser `--sortie autre_dossier`. Le choix automatique privilégie CUDA, puis MPS, puis le CPU. On peut le fixer avec `--appareil cpu`.

À **f = 6**, le VAE ajoute deux pixels noirs par bord (36 × 36), puis réduit le côté par 2 et par 3 pour obtenir 6 × 6 valeurs latentes. Il retire la bordure avant de calculer la perte et les métriques sur les 32 × 32 pixels d’origine.

## Protocole

- Les [réglages](diffusion/reglages.py) sont communs aux deux jeux. Pour chaque jeu, les mêmes 20 000 images d’entraînement, 2 000 de validation et 2 000 de test servent à tous les facteurs et graines.
- Pour Pac-Man, si la marge est inférieure à 5,5 px, on tire à nouveau le centre dans le même mode. L’angle part de la droite et croît vers le bas.
- Le VAE minimise L1 + KL pondérée (`--poids-kl 1e-5`). Après gel, on centre et réduit les moyennes latentes avec les statistiques d’entraînement. On inverse cette transformation avant décodage.
- DDPM apprend à prédire le bruit par erreur quadratique, avec un niveau uniforme parmi 1 000 par image. DDIM reprend les mêmes bruits initiaux à 10, 25, 50 et 100 pas avec η = 0. Une expérience complète entraîne 9 VAE et 12 U-Net pour 48 évaluations.

## Résultats Pac-Man à 50 pas DDIM

Les facteurs 1, 2 et 4 ont pris 2 h 32 min 41 s sur le GPU Apple M5 (MPS). Le facteur 6 a été entraîné séparément sur le même GPU. Chaque valeur donne la moyenne ± l’écart-type sur trois graines. La vitesse a varié au cours du calcul.

| Facteur | VAE (min) | U-Net (min) | Génération (ms/image) | Invalides (%) |
|---|---:|---:|---:|---:|
| 1 | — | 27,77 ± 11,33 | 25,07 ± 10,72 | 40,75 ± 9,36 |
| 2 | 1,25 ± 0,56 | 11,54 ± 5,85 | 5,40 ± 3,29 | 33,25 ± 3,24 |
| 4 | 1,25 ± 0,65 | 4,29 ± 3,06 | 2,63 ± 1,92 | 30,22 ± 2,21 |
| 6 | 0,91 ± 0,12 | 1,67 ± 0,13 | 1,13 ± 0,01 | 49,22 ± 3,75 |

Le facteur 4 donne le taux moyen de rejet le plus faible à 50 pas. Sur les formes valides, le facteur 1 reproduit le mieux les rayons et le facteur 2 les orientations selon les distances moyennes.

À f = 6, la génération est la plus rapide. À 50 pas, 3 047 images sur 6 000 sont valides, contre 4 187 à f = 4.

## Lire les sorties Pac-Man

Les dossiers `resultats/pacman/essai/` et `resultats/pacman/complet/` séparent les deux exécutions. Chacun contient les réglages, les sauvegardes, les paramètres réels, sept figures PNG et PDF et les mesures suivantes.

- La figure `erreurs` compare la MSE par pixel sur tout le test dans [−1, 1] après décodage de la moyenne latente (f = 2, 4 et 6). Sur les centres valides (x, y), elle donne la distance euclidienne entre moyennes et la norme de Frobenius de la différence des covariances entre générations et test.
- `extraction.csv` indique les erreurs sur le test. On ajuste le cercle sur l’arc extérieur et repère le plus grand secteur vide. Après rejet des masques vides, multiples ou sans bouche, on compare le masque au dessin reconstruit. Le seuil d’IoU est le premier centile sur la validation.
- `references.csv` compare un second tirage indépendant au test. `mesures.csv` compare chaque génération au même test. Les positions utilisent 128 projections, les rayons Wasserstein-1 et les angles la variation totale sur 24 secteurs, face à l’uniforme (`angles_tv`) et au test (`angles_tv_ref`).
- `synthese.csv` donne la moyenne et l’écart-type entre graines. Le taux d’invalides porte sur toutes les images. Les distances utilisent les formes valides. Une mesure indéfinie vaut `nan`. Les temps de génération en ms/image incluent le décodage. Les temps d’entraînement en secondes sont communs aux quatre budgets.
- `temps_entrainement.csv` donne une ligne par réseau entraîné, avec le temps total en secondes et le temps moyen par mise à jour en millisecondes. Le chronométrage exclut la préparation des latents, les sauvegardes et la génération.

## Fashion-MNIST

On réentraîne les mêmes VAE et U-Net de zéro, sans utiliser les étiquettes. Au premier lancement, torchvision télécharge Fashion-MNIST dans `donnees/`. On sépare l’entraînement et la validation par permutation du jeu d’apprentissage officiel. Le test provient du jeu de test officiel. Deux pixels noirs par bord portent les images de 28 × 28 à 32 × 32 avant normalisation dans [−1, 1].

```sh
python -m diffusion --donnees fashion_mnist --essai --reprendre
python -m diffusion --donnees fashion_mnist --reprendre
```

Chaque exécution produit **trois figures**, chacune en PNG et PDF, dans `resultats/fashion_mnist/essai/figures/` ou `resultats/fashion_mnist/complet/figures/`.

- `exemples` montre les originaux, leurs reconstructions et des générations indépendantes à 50 pas DDIM.
- `qualite` compare l’erreur de reconstruction des VAE sur les 32 × 32 pixels du test et deux distances entre les images générées et le test.
- `temps` donne le coût de l’entraînement par réseau et le temps de génération par image, décodage inclus.

Les [deux distances](diffusion/evaluation.py) portent sur les 28 × 28 pixels centraux. `images_sw1` est la moyenne des distances de Wasserstein-1 sur 128 projections unitaires fixes. `contraste_w1` compare la distribution du contraste local, défini par la moyenne des écarts absolus entre pixels voisins horizontalement et verticalement. Une distance faible indique un meilleur accord avec le test pour la grandeur mesurée. Les pointillés (`references.csv`) donnent les mêmes distances entre un échantillon de validation de la taille de la génération et les 2 000 images de test.

### Essai à 50 pas DDIM

Ces mesures sur le GPU Apple M5 portent sur une graine et 128 générations par facteur. L’essai vérifie la chaîne de calcul. Il faut trois graines et les budgets complets pour comparer les modèles entraînés plus longtemps.

| Facteur | MSE de reconstruction | Images (SW1) | Contraste (W1) | Génération (ms/image) |
|---|---:|---:|---:|---:|
| 1 | — | 0,2381 | 0,0475 | 8,68 |
| 2 | 0,0145 | 0,2385 | 0,0177 | 2,81 |
| 4 | 0,0328 | 0,1209 | 0,0542 | 2,34 |
| 6 | 0,0466 | 0,1590 | 0,0626 | 2,40 |
| Validation | — | 0,0591 | 0,0078 | — |

Dans cet essai, le facteur 4 reproduit le mieux la distribution des images selon la SW1. Le facteur 2 donne la plus faible erreur de reconstruction et le contraste le plus proche du test. Les mesures à 10, 25, 50 et 100 pas figurent dans `mesures.csv` et leur synthèse par facteur et nombre de pas dans `synthese.csv`.
