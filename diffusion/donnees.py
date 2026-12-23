"""Un jeu contient des images (N, 1, 32, 32) et leurs vérités pour l'évaluation."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm


@dataclass
class Jeu:
    images: np.ndarray
    verite: np.ndarray


def dessiner(parametres):
    """Coordonnées aux centres des pixels. L'angle croît de la droite vers le bas."""
    x, y, rayon, angle = np.asarray(parametres).T[:, :, None, None]
    grille = np.arange(32) + 0.5
    dx = grille[None, :] - x
    dy = grille[:, None] - y
    disque = dx**2 + dy**2 <= rayon**2
    ecart = (np.arctan2(dy, dx) - angle + np.pi) % (2 * np.pi) - np.pi
    blanc = disque & (np.abs(ecart) >= np.pi / 6)
    return blanc[:, None].astype(np.float32) * 2 - 1


def pacman(n, reglages, hasard):
    """On retire uniquement les centres refusés, en gardant leur mode initial."""
    modes = hasard.choice(len(reglages.centres), n, p=reglages.poids)
    cibles = np.asarray(reglages.centres)[modes]
    centres = np.empty((n, 2))
    if not 0 <= reglages.marge < 16:
        raise ValueError("La marge doit être comprise entre 0 et 16 pixels exclus.")
    a_tirer = np.arange(n)
    while len(a_tirer):
        candidats = hasard.normal(cibles[a_tirer], reglages.ecart_centre)
        centres[a_tirer] = candidats
        marge = np.minimum(candidats, 32 - candidats).min(axis=1)
        a_tirer = a_tirer[marge < reglages.marge]

    # Bornes standardisées de la normale tronquée, sans masse aux extrémités.
    moyenne, ecart = reglages.rayon_moyen, reglages.ecart_rayon
    rayons = truncnorm.rvs((reglages.rayon_min - moyenne) / ecart,
                           (reglages.rayon_max - moyenne) / ecart,
                           loc=moyenne, scale=ecart, size=n, random_state=hasard)
    angles = hasard.uniform(0, 2 * np.pi, n)
    parametres = np.column_stack((centres, rayons, angles))
    images = np.empty((n, 1, 32, 32), dtype=np.float32)
    for i in range(0, n, 512):
        images[i:i+512] = dessiner(parametres[i:i+512])
    return Jeu(images, parametres)


def preparer_fashion(images):
    """Accepte une image 28×28 ou un lot en niveaux de gris de 0 à 255."""
    images = np.asarray(images, dtype=np.uint8).reshape(-1, 28, 28)
    bordees = np.pad(images, ((0, 0), (2, 2), (2, 2)), constant_values=0)
    return bordees[:, None].astype(np.float32) / 127.5 - 1


def charger_fashion(reglages):
    from torchvision.datasets import FashionMNIST

    apprentissage = FashionMNIST("donnees", train=True, download=True)
    test = FashionMNIST("donnees", train=False, download=True)
    hasard = np.random.default_rng(reglages.graine_donnees)
    indices = hasard.permutation(len(apprentissage))
    debut = reglages.n_entrainement
    fin = debut + reglages.n_validation
    if fin > len(indices) or reglages.n_test > len(test):
        raise ValueError("Effectifs demandés trop grands pour Fashion-MNIST.")

    def extraire(source, choix):
        return Jeu(preparer_fashion(source.data.numpy()[choix]), source.targets.numpy()[choix])

    return (extraire(apprentissage, indices[:debut]), extraire(apprentissage, indices[debut:fin]),
            extraire(test, hasard.permutation(len(test))[:reglages.n_test]))


def charger(reglages, dossier=None):
    if reglages.donnees == "fashion_mnist":
        return charger_fashion(reglages)
    tailles = (reglages.n_entrainement, reglages.n_validation, reglages.n_test)
    graines = np.random.SeedSequence(reglages.graine_donnees).spawn(3)
    jeux = tuple(pacman(n, reglages, np.random.default_rng(g)) for n, g in zip(tailles, graines))
    if dossier is not None:
        for nom, jeu in zip(("entrainement", "validation", "test"), jeux):
            np.savetxt(dossier / f"parametres_{nom}.csv", jeu.verite, delimiter=",",
                       header="x_px,y_px,rayon_px,theta_rad", comments="")
    return jeux


def second_temoin(reglages):
    """Quatrième tirage indépendant, réservé à la comparaison avec le test."""
    graine = np.random.SeedSequence(reglages.graine_donnees).spawn(4)[3]
    return pacman(reglages.n_test, reglages, np.random.default_rng(graine))
