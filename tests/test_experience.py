from dataclasses import replace

import numpy as np
import pytest
import torch

from diffusion.entrainement import apprendre, normaliser
from diffusion.evaluation import resumer
from diffusion.generation import bruits_initiaux, decoder, generer
from diffusion.modeles import construire
from diffusion.reglages import configurer


def test_plan_complet():
    r = configurer()
    assert r.graines == (0, 1, 2) and r.facteurs == (1, 2, 4, 6)
    assert r.pas == (10, 25, 50, 100) and r.niveaux == 1_000 and r.n_generations == 2_000
    couples = [(g, f) for g in r.graines for f in r.facteurs]
    assert sum(f > 1 for _, f in couples) == 9
    assert len(couples) == 12 and len(couples) * len(r.pas) == 48


@pytest.mark.parametrize("facteur", (1, 2, 4, 6))
def test_memes_architectures_entre_jeux(facteur):
    def initialiser(source):
        reglages = configurer(source)
        assert facteur in reglages.facteurs
        return reglages, construire(facteur)

    pacman, reseaux_p = initialiser("pacman")
    fashion, reseaux_f = initialiser("fashion_mnist")
    assert replace(fashion, donnees="pacman") == pacman
    for modele_p, modele_f in zip(reseaux_p, reseaux_f):
        assert type(modele_p) is type(modele_f)
        if modele_p is not None:
            assert modele_p is not modele_f
            assert repr(modele_p) == repr(modele_f)
            assert {k: v.shape for k, v in modele_p.named_parameters()} == {
                k: v.shape for k, v in modele_f.named_parameters()
            }


def test_normalisation_et_decodage():
    ae, _ = construire(4)
    ae.eval().requires_grad_(False)
    images = torch.randn(4, 1, 32, 32)
    normalises, statistiques = normaliser(ae, images, lot=2)
    assert normalises.mean().item() == pytest.approx(0, abs=1e-6)
    assert normalises.std(correction=0).item() == pytest.approx(1)
    torch.testing.assert_close(decoder(normalises, ae, statistiques), ae.decoder(ae.encoder(images)[0]))


@pytest.mark.parametrize("facteur,cote", [(1, 32), (6, 6)])
def test_ddim_deterministe_et_bruits_reutilises(facteur, cote):
    reglages = replace(configurer(), lot=2, n_generations=3)
    ae, unet = construire(facteur)
    bruits = bruits_initiaux(reglages, facteur, 0, "cpu")
    assert bruits.shape == (3, 1, cote, cote)
    attendu = bruits.clone()
    def simuler(pas):
        return generer(unet.eval(), ae, (0, 1), bruits, pas, reglages)[0]
    premier = simuler(2)
    simuler(4)
    torch.testing.assert_close(bruits, attendu)
    torch.testing.assert_close(premier, simuler(2))
    assert premier.shape == (3, 1, 32, 32)


def test_reprise_equivalente_a_un_entrainement_continu(tmp_path):
    reglages = replace(configurer(), lot=4, sauvegarde_tous_les=2)
    entrees = torch.randn(8, 3)
    def ajuster(chemin, total):
        torch.manual_seed(7)
        modele = torch.nn.Linear(3, 3)
        apprendre(modele, entrees, lambda m, x: (m(x) - torch.randn_like(x)).square().mean(),
                  total, 0.001, chemin, reglages, 4)
        assert not modele.training and all(not p.requires_grad for p in modele.parameters())
        return modele.state_dict()
    continu = ajuster(tmp_path / "continu.pt", 4)
    ajuster(tmp_path / "reprise.pt", 2)
    repris = ajuster(tmp_path / "reprise.pt", 4)
    torch.testing.assert_close(continu, repris, rtol=0, atol=0)


def test_agregation_ignore_les_distances_indefinies():
    lignes = [dict(graine=g, facteur=2, pas=50, validite_pct=v, rayons_px=d)
              for g, v, d in [(0, 0, np.nan), (1, 20, 1), (2, 40, 3)]]
    resume = next(resumer(lignes))
    assert resume["graines_avec_valides"] == 2
    assert resume["validite_pct_ecart_type"] == 20
    assert resume["rayons_px_moyenne"] == 2
    assert resume["rayons_px_ecart_type"] == pytest.approx(np.sqrt(2))


def test_apprentissage_et_reprise_en_8_par_8(tmp_path):
    from diffusion.donnees import pacman
    from diffusion.entrainement import entrainer

    reglages = replace(configurer(), lot=2, mises_a_jour_ae=2, mises_a_jour_unet=2)
    images = torch.from_numpy(pacman(6, reglages, np.random.default_rng(42)).images)
    ae, unet, statistiques, temps = entrainer(images, 4, 0, reglages, tmp_path)
    assert not ae.training and all(not p.requires_grad for p in ae.parameters())
    assert statistiques[1] > 0
    ae_repris, unet_repris, stats_reprises, temps_repris = entrainer(images, 4, 0, reglages, tmp_path)
    assert stats_reprises == statistiques and temps_repris == temps
    torch.testing.assert_close(ae_repris.state_dict(), ae.state_dict())
    torch.testing.assert_close(unet_repris.state_dict(), unet.state_dict())
