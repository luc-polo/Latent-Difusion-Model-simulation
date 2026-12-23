import csv
from dataclasses import replace

import numpy as np
import pytest
import torch

from diffusion.__main__ import experience
from diffusion.donnees import charger_fashion
from diffusion.evaluation import evaluer_fashion
from diffusion.reglages import configurer


def test_distances_fashion_sans_appariement_ni_bordure():
    images = -np.ones((2, 1, 32, 32), dtype=np.float32)
    images[1, 0, 2:-2, 2:-2] = 2 * (np.indices((28, 28)).sum(axis=0) % 2) - 1
    copie = np.repeat(images[::-1], 2, axis=0)
    copie[:, :, :2] = 1
    assert evaluer_fashion(copie, images) == pytest.approx(dict(images_sw1=0, contraste_w1=0))

    # Remplacer le damier (contraste 2) par du noir donne W1 = 1.
    ecarts = evaluer_fashion(images[:1], images)
    assert ecarts["contraste_w1"] == pytest.approx(1)
    assert ecarts["images_sw1"] > 0
    assert evaluer_fashion(images[:1], images) == ecarts


def test_experience_fashion_hors_ligne(tmp_path, monkeypatch):
    class FashionFactice:
        def __init__(self, root, train, download):
            n = 28 if train else 10
            hasard = torch.Generator().manual_seed(int(train))
            self.data = torch.randint(256, (n, 28, 28), generator=hasard, dtype=torch.uint8)
            self.targets = torch.arange(n) % 10

        def __len__(self):
            return len(self.data)

    monkeypatch.setattr("torchvision.datasets.FashionMNIST", FashionFactice)
    reglages = replace(configurer("fashion_mnist", essai=True), facteurs=(1, 2), pas=(50,),
                       n_entrainement=16, n_validation=12, n_test=10, n_generations=8,
                       lot=8, mises_a_jour_ae=1, mises_a_jour_unet=1)
    experience(reglages, tmp_path, torch.device("cpu"))

    def lire(nom):
        with (tmp_path / nom).open() as fichier:
            return list(csv.DictReader(fichier))

    pixels, latent = lire("mesures.csv")
    temoin, = lire("references.csv")
    _, validation, test = charger_fashion(reglages)
    attendu = evaluer_fashion(validation.images[:reglages.n_generations], test.images)
    assert {cle: float(v) for cle, v in temoin.items()} == pytest.approx(attendu)
    assert (pixels["facteur"], latent["facteur"]) == ("1", "2")
    assert np.isnan(float(pixels["mse_reconstruction"]))
    assert 0 < float(latent["mse_reconstruction"]) <= 4
    for ligne in (pixels, latent, temoin):
        for cle in ("images_sw1", "contraste_w1"):
            assert 0 < float(ligne[cle]) < np.inf

    assert {f.name for f in (tmp_path / "figures").iterdir()} == {
        f"{nom}.{extension}" for nom in ("exemples", "temps", "qualite") for extension in ("png", "pdf")
    }
