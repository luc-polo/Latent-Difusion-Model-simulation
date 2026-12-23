from dataclasses import replace

import numpy as np

from diffusion.donnees import charger, dessiner, preparer_fashion, second_temoin
from diffusion.metriques import proportions
from diffusion.reglages import configurer


def test_pretraitement_fashion_sur_image_factice():
    image = np.full((28, 28), 255, dtype=np.uint8)
    image[0, 0] = 128
    resultat = preparer_fashion(image)
    assert resultat.shape == (1, 1, 32, 32)
    assert resultat.dtype == np.float32
    attendu = np.full((32, 32), -1.0)
    attendu[2:-2, 2:-2] = 1.0
    attendu[2, 2] = 128 / 127.5 - 1
    np.testing.assert_allclose(resultat[0, 0], attendu, atol=1e-7)


def test_pacman_lois_et_jeux_independants():
    reglages = configurer()
    apprentissage, validation, test = charger(reglages)
    assert [len(j.images) for j in (apprentissage, validation, test)] == [20_000, 2_000, 2_000]
    jeux = (apprentissage, validation, test, second_temoin(reglages))
    parametres = np.vstack([jeu.verite for jeu in jeux])
    assert len(np.unique(parametres, axis=0)) == len(parametres)
    x, y, rayons, angles = parametres.T
    assert np.minimum.reduce([x, y, 32-x, 32-y]).min() >= 5.5
    assert np.all((2.5 < rayons) & (rayons < 5.5))
    assert np.all((0 <= angles) & (angles < 2 * np.pi))
    np.testing.assert_allclose(proportions(parametres, reglages.centres), reglages.poids, atol=0.01)
    assert test.images.shape == (2_000, 1, 32, 32)
    assert test.images.dtype == np.float32
    np.testing.assert_array_equal(np.unique(test.images), [-1, 1])
    np.testing.assert_array_equal(test.images, dessiner(test.verite))
    reduit = replace(reglages, n_entrainement=10)
    np.testing.assert_array_equal(charger(reduit)[2].verite, test.verite)


def test_bouche_vers_la_droite():
    image = dessiner(np.array([[16.5, 16.5, 5, 0]]))[0, 0]
    assert image[16, 20] == image[18, 20] == -1  # 0° et 26,6°
    assert image[19, 20] == image[16, 12] == 1   # 36,9° et 180°
