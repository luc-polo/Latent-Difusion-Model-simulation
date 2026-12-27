import numpy as np
import pytest

from diffusion.donnees import Jeu, dessiner
from diffusion.evaluation import EvaluationPacman
from diffusion.metriques import calibrer, comparer, erreurs, extraire, proportions, valides
from diffusion.reglages import Reglages


def test_sw1_pacman_inclut_les_rejets_et_les_bords(tmp_path):
    parametres = np.array([[8, 8, 4, 0], [24, 24, 4, np.pi]])
    test = Jeu(dessiner(parametres), parametres)
    evaluation = EvaluationPacman(Reglages(n_test=2), test, test, tmp_path)
    images = test.images[::-1].copy()
    assert evaluation.mesurer(images)[0]["images_sw1"] == pytest.approx(0)

    # Un point isolé au bord invalide les deux formes, mais la SW1 reste calculable.
    images[:, 0, 0, 0] = 1
    bilan, _ = evaluation.mesurer(images)
    assert bilan["n_valides"] == 0
    assert 0 < bilan["images_sw1"] < np.inf


def test_precision_sur_un_jeu_distinct_de_la_calibration():
    hasard = np.random.default_rng(42)
    parametres = hasard.uniform([5.5, 5.5, 2.5, 0], [26.5, 26.5, 5.5, 2 * np.pi], (512, 4))
    seuil = calibrer(extraire(dessiner(parametres[:256])))
    mesures = extraire(dessiner(parametres[256:]))
    bilan = erreurs(mesures, parametres[256:], seuil)
    assert 0.75 < seuil <= 1
    assert len(valides(mesures, seuil)) >= 0.95 * len(mesures)
    assert bilan["centre_px"] < 0.25
    assert bilan["rayon_px"] < 0.2
    assert bilan["angle_deg"] < 6


def test_rejet_vide_multiple_et_disque_plein():
    formes = dessiner(np.array([[8, 8, 4, 0], [24, 24, 4, np.pi]]))
    y, x = np.ogrid[0.5:32, 0.5:32]
    disque = 2 * ((x - 16) ** 2 + (y - 16) ** 2 <= 16) - 1
    tache = -np.ones_like(formes[0])
    tache[:, 8:10, 8:10] = 1
    images = np.stack([-np.ones_like(formes[0]), formes.max(axis=0), disque[None], tache])
    mesures = extraire(images)
    assert not len(valides(mesures, 0))
    bilan = comparer(mesures, extraire(formes), 0.8)
    assert bilan["invalides_pct"] == 100
    assert np.isnan(bilan["rayons_px"])
    assert np.isnan(bilan["angles_tv"])


def test_angle_circulaire_et_filtrage():
    verite = np.array([[8, 8, 4, 0], [8, 8, 4, np.deg2rad(359)]])
    mesures = np.array([[0, 0, 0, 0, 0], [8, 8, 4, np.deg2rad(1), 0.9]])
    assert erreurs(mesures, verite, 0.9)["angle_deg"] == pytest.approx(2)
    assert comparer(mesures, mesures, 0.9)["invalides_pct"] == 50
    assert np.isnan(comparer(mesures, mesures, 0.9)["erreur_covariance_px2"])


def test_distances_et_attribution():
    reference = np.tile([8., 8., 3., 0., 1.], (24, 1))
    reference[:, 3] = (np.arange(24) + 0.5) * 2 * np.pi / 24
    formes = reference.copy()
    formes[:, 0] += 16
    formes[:, 2] += 1
    formes[:, 3] = 0
    bilan = comparer(formes, reference, 0.8)
    assert bilan["erreur_moyenne_px"] == pytest.approx(16)
    assert bilan["erreur_covariance_px2"] == pytest.approx(0)
    assert bilan["positions_px"] == pytest.approx(16 * 2 / np.pi, rel=1e-4)
    assert bilan["rayons_px"] == pytest.approx(1)
    assert bilan["angles_tv"] == pytest.approx(23 / 24)
    assert bilan["angles_tv_ref"] == pytest.approx(23 / 24)
    centres = ((8, 8), (8, 24), (24, 8), (24, 24))
    np.testing.assert_equal(proportions(formes[:, :4], centres), [0, 0, 1, 0])
