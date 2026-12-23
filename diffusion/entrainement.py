"""Deux apprentissages successifs. Les réseaux ne reçoivent que les images."""
from time import perf_counter

import torch
from diffusers import DDPMScheduler
from torch.nn import functional as F

from .modeles import construire


def choisir_appareil(nom):
    if nom == "auto":
        nom = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(nom)


def synchroniser(appareil):
    if appareil.type == "cuda":
        torch.cuda.synchronize()
    elif appareil.type == "mps":
        torch.mps.synchronize()


def sauvegarder(etat, chemin):
    """Remplacer la sauvegarde précédente seulement une fois l'écriture terminée."""
    temporaire = chemin.with_suffix(".tmp")
    torch.save(etat, temporaire)
    temporaire.replace(chemin)


def perte_vae(reseau, images, poids_kl):
    reconstruction, moyenne, log_variance = reseau(images)
    kl = 0.5 * (moyenne.square() + log_variance.exp() - 1 - log_variance).mean()
    return F.l1_loss(reconstruction, images) + poids_kl * kl


def perte_ddpm(reseau, lot, ddpm):
    temps = torch.randint(ddpm.config.num_train_timesteps, (len(lot),), device=lot.device)
    bruit = torch.randn_like(lot)
    bruite = ddpm.add_noise(lot, bruit, temps)
    return F.mse_loss(reseau(bruite, temps), bruit)


def apprendre(reseau, donnees, perte, total, taux, chemin, reglages, graine):
    """Les blocs ont leur propre graine pour reprendre au même tirage de lots et de bruit."""
    appareil = donnees.device
    reseau.to(appareil).train()
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=taux)
    debut, duree = 0, 0.0
    if chemin.exists():
        etat = torch.load(chemin, map_location="cpu", weights_only=True)
        reseau.load_state_dict(etat["reseau"])
        optimiseur.load_state_dict(etat["optimiseur"])
        debut, duree = etat["etape"], etat["secondes"]

    intervalle = reglages.sauvegarde_tous_les
    for etape in range(debut, total, intervalle):
        torch.manual_seed(graine * 1_000_000 + etape)
        fin = min(etape + intervalle, total)
        synchroniser(appareil)
        depart = perf_counter()
        for _ in range(etape, fin):
            indices = torch.randint(len(donnees), (reglages.lot,), device=appareil)
            optimiseur.zero_grad(set_to_none=True)
            valeur = perte(reseau, donnees[indices])
            valeur.backward()
            optimiseur.step()
        synchroniser(appareil)
        duree += perf_counter() - depart
        if not torch.isfinite(valeur):
            raise FloatingPointError(f"Perte non finie pour {chemin}")
        sauvegarder(dict(etape=fin, secondes=duree, reseau=reseau.state_dict(),
                         optimiseur=optimiseur.state_dict()), chemin)
        print(f"  {chemin.stem} · {fin}/{total} · perte {valeur.item():.4f}", flush=True)

    reseau.eval().requires_grad_(False)
    return duree


@torch.no_grad()
def normaliser(autoencodeur, images, lot, statistiques=None):
    """Un latent déterministe par image, via la moyenne de la loi a posteriori."""
    latents = torch.cat([autoencodeur.encoder(x)[0] for x in images.split(lot)])
    if statistiques is None:
        moyenne = latents.mean().item()
        ecart = latents.std(correction=0).clamp_min(1e-6).item()
    else:
        moyenne, ecart = statistiques
    return (latents - moyenne) / ecart, (moyenne, ecart)


def entrainer(images, facteur, graine, reglages, dossier):
    torch.manual_seed(graine)
    autoencodeur, unet = construire(facteur)
    temps_ae, statistiques, donnees = 0.0, (0.0, 1.0), images
    if autoencodeur is not None:
        temps_ae = apprendre(autoencodeur, images, lambda modele, x: perte_vae(modele, x, reglages.poids_kl),
                             reglages.mises_a_jour_ae, reglages.taux_ae, dossier / "autoencodeur.pt",
                             reglages, graine + 100)
        chemin = dossier / "normalisation.pt"
        if chemin.exists():
            statistiques = torch.load(chemin, weights_only=True)
            donnees, _ = normaliser(autoencodeur, images, reglages.lot, statistiques)
        else:
            donnees, statistiques = normaliser(autoencodeur, images, reglages.lot)
            sauvegarder(statistiques, chemin)

    ddpm = DDPMScheduler(num_train_timesteps=reglages.niveaux, prediction_type="epsilon")
    temps_unet = apprendre(unet, donnees, lambda modele, x: perte_ddpm(modele, x, ddpm),
                           reglages.mises_a_jour_unet, reglages.taux_unet, dossier / "unet.pt",
                           reglages, graine + 200)
    return autoencodeur, unet, statistiques, dict(autoencodeur_s=temps_ae, unet_s=temps_unet)
