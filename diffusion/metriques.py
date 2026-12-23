"""Extraction géométrique de Pac-Man et comparaison des lois sur les formes valides."""

import numpy as np
from scipy.ndimage import label
from scipy.stats import wasserstein_distance

from .donnees import dessiner


def _bouche(points, centre):
    """Milieu du plus grand secteur vide, en ignorant les pixels proches du centre."""
    dx, dy = (points - centre).T
    distance = np.hypot(dx, dy)
    angles = np.sort(np.arctan2(dy, dx)[distance > 0.35 * distance.max()])
    ecarts = np.diff(angles, append=angles[0] + 2 * np.pi)
    i = ecarts.argmax()
    return (angles[i] + ecarts[i] / 2) % (2 * np.pi), ecarts[i]


def _ajuster(masque):
    """Ajuster le cercle aux milieux des arêtes entre pixels blancs et noirs."""
    # Écarter les taches de quelques pixels (un carré 2 × 2 peut avoir une IoU de 1).
    if masque.sum() < 10 or label(masque, np.ones((3, 3)))[1] != 1:
        return None

    y, x = np.nonzero(masque)
    points = np.column_stack((x, y)) + 0.5
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    lignes, colonnes = np.nonzero(masque[:, 1:] != masque[:, :-1])
    bord_x = np.column_stack((colonnes + 1, lignes + 0.5))
    lignes, colonnes = np.nonzero(masque[1:] != masque[:-1])
    bord_y = np.column_stack((colonnes + 0.5, lignes + 1))
    bord = np.vstack((bord_x, bord_y))

    # Écarter la bouche avec une marge de 15°, puis affiner le centre une seconde fois.
    for _ in range(2):
        theta, _ = _bouche(points, centre)
        dx, dy = (bord - centre).T
        arc = bord[np.cos(np.arctan2(dy, dx) - theta) < np.cos(np.pi / 4)]
        if len(arc) < 3:
            return None
        # x² + y² = 2 cx x + 2 cy y + (r² - cx² - cy²).
        matrice = np.column_stack((2 * arc, np.ones(len(arc))))
        solution, _, rang, _ = np.linalg.lstsq(matrice, (arc**2).sum(axis=1), rcond=None)
        if rang < 3:
            return None
        centre = solution[:2]
        rayon = np.sqrt(solution[2] + centre @ centre)
    theta, ouverture = _bouche(points, centre)
    # Une ouverture minimale de 45° tolère la pixellisation mais écarte les disques pleins.
    if ouverture < np.pi / 4:
        return None
    return (*centre, rayon, theta)


def extraire(images):
    """Une ligne (x, y, rayon, angle en radians, IoU) par image. Zéro si rejetée."""
    masques = np.asarray(images)[:, 0] > 0
    mesures = np.zeros((len(masques), 5))
    for i, masque in enumerate(masques):
        ajustement = _ajuster(masque)
        if ajustement is not None:
            mesures[i, :4] = ajustement

    indices = mesures[:, 2] > 0
    if indices.any():
        originaux = masques[indices]
        dessins = dessiner(mesures[indices, :4])[:, 0] > 0
        intersection = (originaux & dessins).sum(axis=(1, 2))
        union = (originaux | dessins).sum(axis=(1, 2))
        mesures[indices, 4] = intersection / union
    return mesures


def calibrer(mesures, quantile=0.01):
    """Calibrer uniquement sur les IoU de validation pour lesquelles un cercle existe."""
    scores = mesures[:, 4]
    if not (scores > 0).any():
        raise ValueError("Aucune forme détectée dans la validation.")
    return float(np.quantile(scores[scores > 0], quantile))


def _retenues(mesures, seuil):
    return (mesures[:, 4] > 0) & (mesures[:, 4] >= seuil)


def valides(mesures, seuil):
    return mesures[_retenues(mesures, seuil), :4]


def erreurs(mesures, verite, seuil):
    """Erreurs absolues moyennes sur les formes de test reconnues."""
    ecart = valides(mesures, seuil) - verite[_retenues(mesures, seuil)]
    if not len(ecart):
        return dict(centre_px=np.nan, rayon_px=np.nan, angle_deg=np.nan)
    angle = (ecart[:, 3] + np.pi) % (2 * np.pi) - np.pi
    return dict(
        centre_px=np.linalg.norm(ecart[:, :2], axis=1).mean(),
        rayon_px=np.abs(ecart[:, 2]).mean(),
        angle_deg=np.degrees(np.abs(angle)).mean(),
    )


def proportions(parametres, centres):
    """Fréquences selon le centre théorique le plus proche."""
    if not len(parametres):
        return np.full(len(centres), np.nan)
    differences = parametres[:, None, :2] - np.asarray(centres)
    modes = (differences**2).sum(axis=2).argmin(axis=1)
    return np.bincount(modes, minlength=len(centres)) / len(modes)


def _secteurs(formes):
    effectifs, _ = np.histogram(formes[:, 3], bins=24, range=(0, 2 * np.pi))
    return effectifs / len(formes)


def comparer(mesures, reference, seuil):
    """Distances entre échantillons valides et taux sur toutes les images."""
    formes, temoins = valides(mesures, seuil), valides(reference, seuil)
    taux = 100 * len(formes) / len(mesures) if len(mesures) else np.nan
    bilan = dict(
        invalides_pct=100 - taux, validite_pct=taux, positions_px=np.nan,
        rayons_px=np.nan, angles_tv=np.nan, angles_tv_ref=np.nan,
        erreur_moyenne_px=np.nan, erreur_covariance_px2=np.nan,
    )
    if len(formes):
        bilan["angles_tv"] = np.abs(_secteurs(formes) - 1 / 24).sum() / 2
    if len(formes) and len(temoins):
        centres, cible = formes[:, :2], temoins[:, :2]
        bilan["erreur_moyenne_px"] = np.linalg.norm(centres.mean(0) - cible.mean(0))
        if min(len(centres), len(cible)) >= 2:
            ecart = np.cov(centres.T) - np.cov(cible.T)
            bilan["erreur_covariance_px2"] = np.linalg.norm(ecart, "fro")
        # Moyenne des distances W1 sur 128 directions déterministes du demi-cercle.
        angles = np.arange(128) * np.pi / 128
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        bilan["positions_px"] = np.mean([
            wasserstein_distance(formes[:, :2] @ u, temoins[:, :2] @ u)
            for u in directions
        ])
        bilan["rayons_px"] = wasserstein_distance(formes[:, 2], temoins[:, 2])
        bilan["angles_tv_ref"] = np.abs(_secteurs(formes) - _secteurs(temoins)).sum() / 2
    return bilan
