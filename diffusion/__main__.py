"""Point d'entrée de l'expérience, commun aux deux sources d'images."""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .donnees import charger
from .entrainement import choisir_appareil, entrainer, sauvegarder
from .evaluation import ecrire_csv, preparer_evaluation, resumer, temps_par_modele
from .figures import tracer
from .generation import bruits_initiaux, generer
from .reglages import configurer


def preparer_dossier(racine, reglages, appareil, reprendre):
    nom = "essai" if reglages.essai else "complet"
    dossier = racine / reglages.donnees / nom
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / "reglages.json"
    contenu = json.dumps(dict(appareil=str(appareil), **asdict(reglages)), indent=2)
    if fichier.exists():
        if not reprendre:
            raise SystemExit(f"{dossier} existe déjà. Utilisez --reprendre ou changez --sortie.")
        if fichier.read_text() != contenu:
            raise SystemExit("Réglages ou appareil différents. Choisissez un autre dossier avec --sortie.")
    else:
        fichier.write_text(contenu)
    return dossier


def experience(reglages, dossier, appareil):
    apprentissage, validation, test = charger(reglages, dossier)
    evaluation = preparer_evaluation(reglages, validation, test, dossier)
    images = torch.from_numpy(apprentissage.images).to(appareil)
    hasard = np.random.default_rng(reglages.graine_donnees)
    indices = hasard.choice(len(test.images), 8, replace=False)
    exemples = {"originaux": test.images[indices]}
    formes, lignes = {}, []

    for graine in reglages.graines:
        for facteur in reglages.facteurs:
            print(f"Graine {graine} · f = {facteur}", flush=True)
            chemin = dossier / f"graine_{graine}" / f"f_{facteur}"
            chemin.mkdir(parents=True, exist_ok=True)
            ae, unet, statistiques, temps = entrainer(images, facteur, graine, reglages, chemin)
            mse = np.nan  # Aucun autoencodeur en pixels.
            if ae is not None:
                originaux = torch.from_numpy(test.images).to(appareil)
                reconstructions = torch.cat([ae.decoder(ae.encoder(x)[0]) for x in originaux.split(reglages.lot)])
                mse = (reconstructions - originaux).square().mean().item()
                if graine == reglages.graines[0]:
                    exemples[f"reconstruction_{facteur}"] = reconstructions.cpu().numpy()[indices]

            bruits = bruits_initiaux(reglages, facteur, graine, appareil)
            for pas in reglages.pas:
                fichier = chemin / f"ddim_{pas}.pt"
                if fichier.exists():
                    sorties, duree = torch.load(fichier, weights_only=True, map_location="cpu")
                else:
                    sorties, duree = generer(unet, ae, statistiques, bruits, pas, reglages)
                    sauvegarder((sorties, duree), fichier)
                mesures, retenues = evaluation.mesurer(sorties.numpy())
                lignes.append(dict(graine=graine, facteur=facteur, pas=pas, temps_ms=duree,
                                   mse_reconstruction=mse, **temps, **mesures))
                if pas == 50:
                    formes[facteur, graine] = retenues
                    if graine == reglages.graines[0]:
                        exemples[f"generation_{facteur}"] = sorties[:8].numpy()
                if reglages.donnees == "fashion_mnist":
                    bilan = f"SW1 images {mesures['images_sw1']:.4f} · W1 contraste {mesures['contraste_w1']:.4f}"
                else:
                    bilan = f"{mesures['invalides_pct']:.2f} % invalides"
                print(f"  {pas} pas · {duree:.2f} ms/image · {bilan}", flush=True)
                ecrire_csv(dossier / "mesures.csv", lignes)

    ecrire_csv(dossier / "temps_entrainement.csv", list(temps_par_modele(lignes, reglages)))
    ecrire_csv(dossier / "synthese.csv", list(resumer(lignes)))
    tracer(dossier, reglages, lignes, exemples, formes, evaluation.reference, evaluation.temoin)


def main():
    analyseur = argparse.ArgumentParser(description="Diffusion en pixels et dans l’espace latent")
    analyseur.add_argument("--donnees", choices=("pacman", "fashion_mnist"), default="pacman")
    analyseur.add_argument("--appareil", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    analyseur.add_argument("--essai", action="store_true", help="Valider la chaîne avec de petits effectifs")
    analyseur.add_argument("--reprendre", action="store_true", help="Réutiliser les sauvegardes compatibles")
    analyseur.add_argument("--sortie", type=Path, default=Path("resultats"), help="Dossier racine")
    analyseur.add_argument("--facteurs", type=int, nargs="+", choices=(1, 2, 4, 6, 8),
                           help="Facteurs à tester (par défaut : 1 2 4 6)")
    analyseur.add_argument("--poids-kl", type=float, help="Poids de la divergence KL du VAE")
    choix = analyseur.parse_args()
    reglages = configurer(choix.donnees, choix.essai)
    if choix.facteurs:
        reglages = replace(reglages, facteurs=tuple(dict.fromkeys(choix.facteurs)))
    if choix.poids_kl is not None:
        if not np.isfinite(choix.poids_kl) or choix.poids_kl < 0:
            analyseur.error("Le poids KL doit être positif ou nul et fini.")
        reglages = replace(reglages, poids_kl=choix.poids_kl)
    appareil = choisir_appareil(choix.appareil)
    dossier = preparer_dossier(choix.sortie, reglages, appareil, choix.reprendre)
    print(f"{dossier} · {appareil}", flush=True)
    experience(reglages, dossier, appareil)
    print(f"Mesures et figures enregistrées dans {dossier}.")


if __name__ == "__main__":
    main()
