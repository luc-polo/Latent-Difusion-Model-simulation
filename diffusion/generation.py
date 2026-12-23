"""DDIM déterministe avec un seul tirage initial par couple facteur-graine."""
from time import perf_counter

import torch
from diffusers import DDIMScheduler

from .entrainement import synchroniser


def bruits_initiaux(reglages, facteur, graine, appareil):
    cote = (32 + facteur - 1) // facteur
    hasard = torch.Generator().manual_seed(10_000 + graine)
    return torch.randn(reglages.n_generations, 1, cote, cote, generator=hasard).to(appareil)


def decoder(etat, autoencodeur, statistiques):
    if autoencodeur is None:
        return etat.clamp(-1, 1)
    moyenne, ecart = statistiques
    return autoencodeur.decoder(etat * ecart + moyenne)


@torch.inference_mode()
def generer(unet, autoencodeur, statistiques, bruits, pas, reglages):
    """Temps moyen incluant les pas DDIM et le décodage, hors copie vers le CPU."""
    ddim = DDIMScheduler(num_train_timesteps=reglages.niveaux, prediction_type="epsilon",
                        timestep_spacing="trailing", clip_sample=autoencodeur is None)
    ddim.set_timesteps(pas)
    instants = ddim.timesteps.tolist()
    appareil = bruits.device
    # Préchauffage hors chronomètre, notamment pour la compilation sur accélérateur.
    exemple = bruits[:reglages.lot]
    temps = torch.full((len(exemple),), instants[0], device=appareil)
    decoder(unet(exemple, temps), autoencodeur, statistiques)

    images = []
    synchroniser(appareil)
    debut = perf_counter()
    for etat in bruits.split(reglages.lot):
        for instant in instants:
            temps = torch.full((len(etat),), instant, device=appareil)
            bruit = unet(etat, temps)
            etat = ddim.step(bruit, instant, etat, eta=0.0).prev_sample
        images.append(decoder(etat, autoencodeur, statistiques))
    synchroniser(appareil)
    temps_ms = 1_000 * (perf_counter() - debut) / len(bruits)
    return torch.cat(images).cpu(), temps_ms
