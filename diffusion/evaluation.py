"""L'évaluation seule consulte les paramètres réels ou les étiquettes."""
import csv

import numpy as np
from scipy.stats import wasserstein_distance

from .donnees import second_temoin
from .metriques import calibrer, comparer, erreurs, extraire, proportions, valides


def ecrire_csv(chemin, lignes):
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        tableau = csv.DictWriter(fichier, fieldnames=list(lignes[0]))
        tableau.writeheader()
        tableau.writerows(lignes)


def temps_par_modele(lignes, reglages):
    """Les quatre budgets DDIM partagent un seul entraînement par graine et facteur."""
    couples = {(ligne["graine"], ligne["facteur"]): ligne for ligne in lignes}
    for (graine, facteur), ligne in couples.items():
        for nom, cle, etapes in (("VAE", "autoencodeur_s", reglages.mises_a_jour_ae),
                                 ("U-Net", "unet_s", reglages.mises_a_jour_unet)):
            if nom == "VAE" and facteur == 1:
                continue
            secondes = ligne[cle]
            yield dict(graine=graine, facteur=facteur, modele=nom, lot=reglages.lot,
                       mises_a_jour=etapes, entrainement_s=secondes,
                       ms_par_mise_a_jour=1_000 * secondes / etapes)


def resumer(lignes):
    """Une ligne par facteur et budget. L'écart-type est celui de l'échantillon."""
    groupes = {}
    for ligne in lignes:
        groupes.setdefault((ligne["facteur"], ligne["pas"]), []).append(ligne)
    for (facteur, pas), groupe in groupes.items():
        resume = dict(facteur=facteur, pas=pas, graines=len(groupe))
        if "validite_pct" in groupe[0]:
            resume["graines_avec_valides"] = sum(ligne["validite_pct"] > 0 for ligne in groupe)
        for cle in groupe[0]:
            if cle in ("facteur", "pas", "graine"):
                continue
            valeurs = [ligne[cle] for ligne in groupe if np.isfinite(ligne[cle])]
            resume[cle + "_moyenne"] = np.mean(valeurs) if valeurs else np.nan
            resume[cle + "_ecart_type"] = np.std(valeurs, ddof=1) if len(valeurs) > 1 else np.nan
        yield resume


def wasserstein_images(images, images_test):
    """SW1 sur les pixels, avec les mêmes 128 directions unitaires pour chaque comparaison."""
    pixels = images.reshape(len(images), -1)
    test = images_test.reshape(len(images_test), -1)
    directions = np.random.default_rng(2026).standard_normal((test.shape[1], 128))
    directions /= np.linalg.norm(directions, axis=0)
    projections, reference = pixels @ directions, test @ directions
    return np.mean([wasserstein_distance(x, y) for x, y in zip(projections.T, reference.T)])


class EvaluationPacman:
    def __init__(self, reglages, validation, test, dossier):
        self.centres = reglages.centres
        calibration = extraire(validation.images)
        self.seuil = calibrer(calibration, reglages.quantile_iou)
        self.images_test = test.images
        self.test = extraire(test.images)
        self.reference = valides(self.test, self.seuil)
        autre = second_temoin(reglages)
        self.temoin, _ = self.mesurer(autre.images)
        self.temoin["invalides_test_pct"] = 100 * (1 - len(self.reference) / len(self.test))
        for i, part in enumerate(proportions(self.reference, self.centres), start=1):
            self.temoin[f"mode_{i}_test_pct"] = 100 * part
        ecrire_csv(dossier / "references.csv", [self.temoin])

        bilan = dict(seuil_iou=self.seuil,
                     invalides_validation_pct=100 * (1 - len(valides(calibration, self.seuil)) / len(calibration)),
                     invalides_test_pct=self.temoin["invalides_test_pct"],
                     **erreurs(self.test, test.verite, self.seuil))
        ecrire_csv(dossier / "extraction.csv", [bilan])
        print(f"Seuil IoU {self.seuil:.4f} · test {bilan['invalides_test_pct']:.2f} % invalides"
              f" · témoin {self.temoin['invalides_pct']:.2f} % invalides", flush=True)

    def mesurer(self, images):
        mesures = extraire(images)
        formes = valides(mesures, self.seuil)
        bilan = comparer(mesures, self.test, self.seuil)
        bilan["n_valides"] = len(formes)
        for i, part in enumerate(proportions(formes, self.centres), start=1):
            bilan[f"mode_{i}_pct"] = 100 * part
        # Conserver les 32 × 32 pixels de toutes les images, même celles sans forme valide.
        bilan["images_sw1"] = wasserstein_images(images, self.images_test)
        return bilan, formes


def evaluer_fashion(images, images_test, etiquettes_test=None):
    """Comparer deux distributions d'images sans appariement ni étiquettes."""
    def contraste(pixels):
        return sum(np.abs(np.diff(pixels, axis=a)).mean(axis=(1, 2)) for a in (1, 2)) / 2

    # Retirer le cadre ajouté par preparer_fashion.
    pixels, test = images[:, 0, 2:-2, 2:-2], images_test[:, 0, 2:-2, 2:-2]
    return dict(
        images_sw1=wasserstein_images(pixels, test),
        contraste_w1=wasserstein_distance(contraste(pixels), contraste(test)),
    )


class EvaluationFashion:
    reference = None

    def __init__(self, reglages, validation, test, dossier):
        self.test = test.images
        # Le bruit d'échantillonnage dépend de l'effectif, en particulier en mode essai.
        self.temoin, _ = self.mesurer(validation.images[:reglages.n_generations])
        ecrire_csv(dossier / "references.csv", [self.temoin])

    def mesurer(self, images):
        return evaluer_fashion(images, self.test), None


def preparer_evaluation(reglages, validation, test, dossier):
    if reglages.donnees == "fashion_mnist":
        return EvaluationFashion(reglages, validation, test, dossier)
    return EvaluationPacman(reglages, validation, test, dossier)
