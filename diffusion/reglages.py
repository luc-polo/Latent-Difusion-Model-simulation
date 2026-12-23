"""Le jeu choisi ne change aucun hyperparamètre des réseaux."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Reglages:
    donnees: str = "pacman"
    essai: bool = False
    graine_donnees: int = 2026
    n_entrainement: int = 20_000
    n_validation: int = 2_000
    n_test: int = 2_000

    centres: tuple = ((8, 8), (8, 24), (24, 8), (24, 24))
    poids: tuple = (0.10, 0.20, 0.30, 0.40)
    ecart_centre: float = 1.5
    marge: float = 5.5
    rayon_moyen: float = 4.0
    ecart_rayon: float = 0.75
    rayon_min: float = 2.5
    rayon_max: float = 5.5
    quantile_iou: float = 0.01

    facteurs: tuple = (1, 2, 4, 6)
    graines: tuple = (0, 1, 2)
    lot: int = 64
    mises_a_jour_ae: int = 5_000
    mises_a_jour_unet: int = 20_000
    taux_ae: float = 1e-3
    taux_unet: float = 2e-4
    poids_kl: float = 1e-5
    sauvegarde_tous_les: int = 500
    niveaux: int = 1_000
    pas: tuple = (10, 25, 50, 100)
    n_generations: int = 2_000


def configurer(donnees="pacman", essai=False):
    reglages = Reglages(donnees=donnees, essai=essai)
    if essai:
        return replace(reglages, graines=(0,), n_generations=128, lot=16, mises_a_jour_ae=500,
                       mises_a_jour_unet=1_000, sauvegarde_tous_les=250)
    return reglages
