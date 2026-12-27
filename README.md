# Diffusion en pixels et dans l’espace latent

Pour une image de 32 × 32 pixels, le U-Net prédit 1 024 valeurs de bruit à chaque pas. Sur une grille latente de 8 × 8, il n’en prédit plus que 64. J’ai repris le principe de la [diffusion latente de Rombach et al.](https://arxiv.org/pdf/2112.10752#page=4) pour mesurer le gain de temps et voir quels détails disparaissent à la compression.

J’ai choisi Pac-Man pour pouvoir vérifier si le modèle retrouve les distributions que j’ai fixées pour le centre, le rayon et l’orientation de la bouche. J’ai ensuite réentraîné les mêmes réseaux sur Fashion-MNIST, sans utiliser les étiquettes des vêtements.

## Organisation du code

Dans [`diffusion/__main__.py`](diffusion/__main__.py), `main` lit les arguments de la commande et `experience` lance les entraînements et les évaluations pour chaque graine et chaque facteur de compression.

| Fichiers dans `diffusion/` | Rôle |
|---|---|
| [reglages.py](diffusion/reglages.py) et [donnees.py](diffusion/donnees.py) | Paramètres de l’expérience, dessin des Pac-Man et chargement de Fashion-MNIST |
| [modeles.py](diffusion/modeles.py) | Autoencodeur variationnel (VAE) et U-Net résiduel |
| [entrainement.py](diffusion/entrainement.py) | Entraînement des réseaux, normalisation des latents et reprise des calculs |
| [generation.py](diffusion/generation.py) | Échantillonnage DDIM et décodage des images |
| [metriques.py](diffusion/metriques.py) et [evaluation.py](diffusion/evaluation.py) | Extraction des paramètres des Pac-Man, comparaison des distributions et synthèse des mesures |
| [figures.py](diffusion/figures.py) | Comparaison visuelle des modèles et tracé des courbes |

## Installation et exécution

J’ai utilisé Python 3.12 et [uv](https://docs.astral.sh/uv/). Les commandes se lancent à la racine du dépôt.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest -q

# Essai en pixels et en 8 × 8 (une graine, 128 images par série)
python -m diffusion --donnees pacman --essai --facteurs 1 4 --sortie resultats/demo

# Expériences complètes, à lancer séparément
python -m diffusion --donnees pacman
python -m diffusion --donnees fashion_mnist
```

`torchvision` télécharge Fashion-MNIST dans `donnees/` au premier lancement. Le programme utilise CUDA si disponible, sinon MPS sur Mac ou le CPU. L’option `--appareil` permet de choisir entre `cuda`, `mps` et `cpu`.

`--reprendre` recharge les sauvegardes et réutilise les images déjà générées si les réglages et l’appareil sont identiques. Pour repartir de zéro, choisir un dossier neuf avec `--sortie`.

## Protocole

Le facteur de compression `f` s’applique à chaque côté de l’image. À f = 1, le U-Net travaille directement sur les pixels. À f = 2, 4 et 6, il reçoit une grille latente à un canal de 16 × 16, 8 × 8 et 6 × 6 respectivement. L’architecture du U-Net reste la même et, à graine fixée, ses poids initiaux aussi.

J’ai testé f = 6 après un premier essai à f = 8 où je n’ai obtenu aucun Pac-Man valide. Comme 32 n’est pas divisible par 6, le VAE ajoute deux pixels noirs sur chaque bord avant l’encodage et les retire après le décodage.

Pour chaque jeu, les quatre modèles partagent les mêmes 20 000 images d’entraînement, 2 000 de validation et 2 000 de test. En diffusion latente, je fige le VAE après son entraînement (L1 + 10⁻⁵ × KL), puis je normalise les moyennes latentes avec les statistiques du jeu d’entraînement.

Le U-Net apprend à prédire le bruit ajouté aux pixels ou aux latents (DDPM, 1 000 niveaux). Les entraînements complets comptent 5 000 mises à jour par VAE et 20 000 par U-Net, par lots de 64 images. Pour comparer 10, 25, 50 et 100 pas DDIM, je réutilise les mêmes bruits initiaux pour un modèle donné.

## Résultats à 50 pas DDIM

Les tableaux donnent les moyennes sur trois graines (0, 1 et 2), avec 2 000 images générées par graine et par modèle. Les temps de génération incluent le décodage. Pour les centres et les images, la distance projetée (SW1) est la moyenne des distances de Wasserstein-1 (W1) sur 128 projections.

### Pac-Man · Apple M5 (MPS)

Le programme redessine un Pac-Man à partir du centre, du rayon et de l’orientation estimés. Il rejette l’image s’il ne détecte pas une forme unique avec une bouche d’au moins 45° ou si le recouvrement des deux masques (IoU) est inférieur au seuil fixé sur la validation (84,2 %).

| f | Invalides | Centres (SW1, px) | Rayons (W1, px) | Orientations (TV) | ms/image |
|---|---:|---:|---:|---:|---:|
| 1 | 40,75 % | 1,36 | 0,058 | 0,104 | 25,07 |
| 2 | 33,25 % | 0,85 | 0,119 | 0,083 | 5,40 |
| 4 | 30,22 % | 0,70 | 0,086 | 0,092 | 2,63 |
| 6 | 49,22 % | 0,95 | 0,131 | 0,086 | 1,13 |

Sur les formes valides, le code compare les centres et les rayons (`rayons_px`) à ceux du test. Le tableau du rapport utilise une autre référence pour les rayons, la loi normale tronquée qui sert à les tirer. La variation totale (TV) compare les orientations à la loi uniforme sur 24 secteurs de 15°.

À f = 4, le modèle reproduit le mieux la répartition des centres et donne **4 187 formes valides sur 6 000**. À f = 6, le temps par image tombe de 2,63 à 1,13 ms, mais seules 3 047 formes sont valides.

### Fashion-MNIST · NVIDIA T4 (CUDA)

La MSE mesure l’erreur quadratique moyenne entre les images de test et leurs reconstructions par le VAE (32 × 32 pixels). Pour comparer les images générées au test, je garde les 28 × 28 pixels centraux. Le contraste local d’une image est l’écart absolu moyen entre pixels voisins.

| f | MSE du VAE | Images (SW1) | Contraste (W1) | ms/image |
|---|---:|---:|---:|---:|
| 1 | — | 0,1863 | 0,0146 | 8,18 |
| 2 | 0,00959 | 0,1034 | 0,0302 | 3,17 |
| 4 | 0,01998 | 0,0579 | 0,0420 | 3,11 |
| 6 | 0,02662 | 0,0710 | 0,0505 | 3,17 |
| Validation contre test | — | 0,0265 | 0,0034 | — |

Le VAE à f = 2 reconstruit le mieux les images. Dans la septième colonne de `figures/exemples.pdf`, les carreaux de la chemise restent visibles à f = 2 et disparaissent à f = 4.

En génération, **f = 4 donne la plus faible SW1 moyenne**, mais arrive en tête pour une seule des trois graines. Le modèle en pixels reproduit le mieux le contraste local. Sur la T4, les trois modèles latents prennent à peu près le même temps par image.

## Où trouver les résultats

Par défaut, chaque expérience écrit dans `resultats/<jeu>/essai/` ou `resultats/<jeu>/complet/`. Git ignore les données et les résultats.

- `figures/` contient les graphiques et les exemples en PNG et PDF.
- `mesures.csv` détaille chaque génération par graine, facteur et nombre de pas. `synthese.csv` donne les moyennes et écarts-types entre graines.
- `references.csv` compare le test à un second tirage de Pac-Man ou au jeu de validation de Fashion-MNIST.
- `temps_entrainement.csv` donne les durées par réseau. Les réglages sont dans `reglages.json` et les sauvegardes dans `graine_<n>/f_<facteur>/`.
