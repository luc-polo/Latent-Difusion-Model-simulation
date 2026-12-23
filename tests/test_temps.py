from diffusion.evaluation import temps_par_modele
from diffusion.reglages import configurer


def test_temps_sans_double_comptage():
    reglages = configurer()
    mesures = [
        dict(graine=graine, facteur=facteur, pas=pas, autoencodeur_s=0 if facteur == 1 else 50,
             unet_s=200)
        for graine in reglages.graines for facteur in reglages.facteurs for pas in reglages.pas
    ]
    temps = list(temps_par_modele(mesures, reglages))
    assert len(temps) == 21
    assert len({(t["graine"], t["facteur"], t["modele"]) for t in temps}) == 21
    assert all(t["modele"] == "U-Net" for t in temps if t["facteur"] == 1)
    assert sum(t["entrainement_s"] for t in temps) == 9 * 50 + 12 * 200
    assert all(t["ms_par_mise_a_jour"] == 10 for t in temps)
