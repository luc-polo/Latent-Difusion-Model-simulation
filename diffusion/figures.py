"""Figures de l'expérience. Une graine donne une observation, quel que soit le taux de rejet."""

import matplotlib
import numpy as np
from scipy.stats import truncnorm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metriques import proportions


COULEURS = {1: "#2356ad", 2: "#c75219", 4: "#00816e", 6: "#b32851", 8: "#8742a6"}
ENCRE = "#26344b"
QUALITE = {
    "validite_pct": "Formes valides (%)",
    "positions_px": "Centres · Wasserstein projetée (px)",
    "rayons_px": "Rayons · Wasserstein-1 (px)",
    "angles_tv": "Angles · variation totale à l’uniforme (24 secteurs)",
}


def _statistiques(valeurs):
    """Ne pas attribuer une distance nulle aux graines sans forme valide."""
    valeurs = [v for v in valeurs if np.isfinite(v).all()]
    if not valeurs:
        return np.nan, np.nan
    return np.mean(valeurs, axis=0), np.std(valeurs, axis=0, ddof=int(len(valeurs) > 1))


def _exemples(reglages, exemples, taux):
    lignes = [("Originaux", "originaux")]
    for f in reglages.facteurs:
        if f != 1:
            lignes.append((f"Reconstruction\nf = {f}", f"reconstruction_{f}"))
    for f in reglages.facteurs:
        lignes.append((f"Génération   f = {f}" + taux.get(f, ""), f"generation_{f}"))
    figure, axes = plt.subplots(len(lignes), figsize=(11, len(lignes) * 1.15 + 1), layout="constrained")
    for axe, (titre, cle) in zip(axes, lignes):
        bande = np.hstack([np.pad(image[0], 1, constant_values=1) for image in exemples[cle][:8]])
        axe.imshow(bande, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        axe.set(xticks=[], yticks=[], frame_on=False)
        axe.set_ylabel(titre, rotation=0, ha="right", va="center", labelpad=10)
    return figure


def _centres(groupes, centres):
    figure = plt.figure(figsize=(12, 7), layout="constrained")
    grille = figure.add_gridspec(2, len(groupes))
    modes = figure.add_subplot(grille[1, :])
    actifs = sum(bool(jeux) for _, _, jeux in groupes)
    largeur = min(0.5, 0.8 / max(actifs, 1))
    indices = np.arange(len(centres))
    cartes = []
    for i, (titre, couleur, jeux) in enumerate(groupes):
        axe = figure.add_subplot(grille[0, i])
        axe.set(title=titre, xlabel="x (px)", ylabel="y (px)", xticks=[0, 16, 32], yticks=[0, 16, 32])
        axe.set(xlim=(0, 32), ylim=(32, 0), aspect="equal")
        if not jeux:
            axe.text(16, 16, "Aucune forme valide", ha="center")
            continue
        # Un pixel carré par case. Les cartes partagent la même échelle de couleur.
        cartes_par_graine = [np.histogram2d(p[:, 1], p[:, 0], bins=32, range=[[0, 32]] * 2)[0]
                             * 100 / len(p) for p in jeux]
        cartes.append(axe.imshow(np.mean(cartes_par_graine, axis=0), extent=(0, 32, 32, 0),
                                  cmap="Blues", interpolation="nearest"))
        axe.scatter(*np.asarray(centres).T, marker="+", color="#e56835")
        moyenne, ecart = _statistiques([100 * proportions(p, centres) for p in jeux])
        decalage = (len(cartes) - (actifs + 1) / 2) * largeur
        modes.bar(indices + decalage, moyenne, largeur, yerr=ecart, capsize=3,
                  color=couleur, label=titre.split("\n")[0])
    if cartes:
        maximum = max(carte.get_array().max() for carte in cartes)
        # La racine carrée garde les faibles densités visibles dans les petits essais.
        for carte in cartes:
            carte.set_norm(matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=maximum))
        figure.colorbar(cartes[0], ax=figure.axes[1:], label="Densité (% / px², échelle racine carrée)")
        modes.legend(ncols=len(groupes), loc="lower center", bbox_to_anchor=(0.5, 1))
    modes.set_xticks(indices, [f"({x:g}, {y:g})" for x, y in centres])
    modes.set(xlabel="Centre théorique le plus proche (px)", ylabel="Part des formes valides (%)")
    return figure


def _geometrie(groupes, reglages):
    figure = plt.figure(figsize=(12, 7.5), layout="constrained")
    moyenne, ecart = reglages.rayon_moyen, reglages.ecart_rayon
    bornes = (np.array([reglages.rayon_min, reglages.rayon_max]) - moyenne) / ecart
    rayons = [p[:, 2] for _, _, jeux in groupes for p in jeux]
    limites = np.concatenate([*rayons, [reglages.rayon_min - 0.5, reglages.rayon_max + 0.5]])
    classes = np.arange(np.floor(limites.min()), np.ceil(limites.max()) + 0.25, 0.25)
    secteurs = np.linspace(0, 2 * np.pi, 25)
    abscisses = np.linspace(classes[0], classes[-1], 500)
    densite = truncnorm.pdf(abscisses, *bornes, loc=moyenne, scale=ecart)
    histogrammes, polaires = [], []
    for i, (titre, couleur, jeux) in enumerate(groupes):
        rayon = figure.add_subplot(2, len(groupes), i + 1)
        angle = figure.add_subplot(2, len(groupes), len(groupes) + i + 1, projection="polar")
        histogrammes.append(rayon)
        polaires.append(angle)
        rayon.set(title=titre, xlabel="Rayon (px)", ylabel="Densité (px⁻¹)")
        rayon.plot(abscisses, densite, "--", color=ENCRE)
        angle.set(theta_direction=-1, xticks=secteurs[:24:6], rlabel_position=315)
        angle.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, 100 / 24), "--", color=ENCRE)
        if not jeux:
            rayon.text(0.5, 0.85, "Aucune forme\nvalide", transform=rayon.transAxes, ha="center",
                       bbox=dict(facecolor="white", edgecolor="none"))
            continue
        for axe, colonne, bords in [(rayon, 2, classes), (angle, 3, secteurs)]:
            largeur = bords[1] - bords[0]
            echelle = 1 / largeur if colonne == 2 else 100
            frequences = [np.histogram(p[:, colonne], bords)[0] * echelle / len(p) for p in jeux]
            hauteur, erreur = _statistiques(frequences)
            axe.bar(bords[:-1] + largeur / 2, hauteur, largeur * 0.93, yerr=erreur,
                    color=couleur, alpha=0.72, error_kw={"elinewidth": 1})
    for ligne in (histogrammes, polaires):
        maximum = max(axe.get_ylim()[1] for axe in ligne)
        for axe in ligne:
            axe.set_ylim(0, maximum)
    return figure


def _courbe(axe, reglages, groupes, cle, titre, selon_temps=False, temoin=None):
    presente = False
    for f in reglages.facteurs:
        # Apparier le temps et la qualité sur les mêmes graines à chaque budget.
        essais = [[ligne for ligne in groupes[f, pas] if np.isfinite(ligne[cle])]
                  for pas in reglages.pas]
        valeurs, erreurs = zip(*[_statistiques([ligne[cle] for ligne in jeu]) for jeu in essais])
        abscisses, ecarts = reglages.pas, None
        if selon_temps:
            abscisses, ecarts = zip(*[_statistiques([ligne["temps_ms"] for ligne in jeu]) for jeu in essais])
        presente |= np.any(np.isfinite(valeurs))
        axe.errorbar(abscisses, valeurs, yerr=erreurs, xerr=ecarts, marker="o", capsize=3,
                     color=COULEURS[f], label=f"f = {f}")
    if temoin:
        axe.axhline(temoin[cle], color=ENCRE, ls="--", lw=1.2, label="Référence")
    if not presente:
        axe.text(0.5, 0.45, "Aucune génération valide", ha="center", transform=axe.transAxes,
                 bbox=dict(facecolor="white", edgecolor="none"))
    if not selon_temps:
        axe.set_xticks(reglages.pas)
    axe.set(title=titre, xlabel="Temps par image (ms)" if selon_temps else "Pas DDIM")
    axe.grid(alpha=0.2)
    if cle == "validite_pct":
        axe.set_ylim(-2, 102)
    else:
        # Conserver toute la barre si l’écart-type dépasse la moyenne.
        axe.set_ylim(bottom=min(0, axe.get_ylim()[0]))


def _complement(taux):
    return 100 - taux


def _reconstruction(axe, reglages, groupes, facteurs):
    # Une seule MSE par VAE, commune aux quatre budgets de génération.
    for i, f in enumerate(facteurs):
        valeur, ecart = _statistiques([ligne["mse_reconstruction"] for ligne in groupes[f, reglages.pas[0]]])
        axe.errorbar(i, valeur, yerr=ecart, fmt="o", color=COULEURS[f], capsize=6, markersize=8)
        texte = np.format_float_positional(valeur, precision=3, fractional=False, trim="-")
        axe.annotate(texte.replace(".", ","), (i, valeur + ecart),
                     xytext=(0, 8), textcoords="offset points", ha="center", color=COULEURS[f])
    axe.set(title="Reconstruction du test", ylabel="MSE par pixel sur [−1, 1] · échelle log", yscale="log")
    axe.set_xticks(range(len(facteurs)), [f"VAE · f = {f}" for f in facteurs])
    axe.margins(x=0.45, y=0.2)
    axe.grid(axis="y", alpha=0.25)


def _ecarts_test(reglages, groupes, facteurs, temoin):
    taille = (12.5, 5.25) if reglages.donnees == "pacman" else (14, 5)
    figure, axes = plt.subplots(1, 3 if facteurs else 2, figsize=taille, layout="constrained")
    if facteurs:
        _reconstruction(axes[0], reglages, groupes, facteurs)
    images, dernier = axes[-2:]
    _courbe(images, reglages, groupes, "images_sw1", "Images · Wasserstein-1 projetée", temoin=temoin)
    if reglages.donnees == "pacman":
        _courbe(dernier, reglages, groupes, "positions_px", QUALITE["positions_px"], temoin=temoin)
    else:
        _courbe(dernier, reglages, groupes, "contraste_w1", "Contraste local · Wasserstein-1", temoin=temoin)
    figure.legend(*images.get_legend_handles_labels(), loc="outside right center", frameon=False)
    return figure


def tracer(dossier, reglages, lignes, exemples, formes, reference, temoin=None):
    destination = dossier / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    graines = reglages.graines
    pacman = reglages.donnees == "pacman"
    resume = (f"Moyenne ± écart-type sur {len(graines)} graines" if len(graines) > 1
              else f"Graine {graines[0]}")

    def sauver(figure, nom, titre, note):
        prefixe = "ESSAI RAPIDE   ·   " if reglages.essai else ""
        if not pacman:
            prefixe += "Fashion-MNIST   ·   "
        figure.suptitle(prefixe + titre, color=ENCRE, weight="bold", fontsize=15)
        figure.supxlabel(note, color=ENCRE, fontsize=9)
        for extension in ("png", "pdf"):
            figure.savefig(destination / f"{nom}.{extension}", dpi=160, bbox_inches="tight")
        plt.close(figure)

    groupes = {(f, pas): [ligne for ligne in lignes if ligne["facteur"] == f and ligne["pas"] == pas]
               for f in reglages.facteurs for pas in reglages.pas}
    taux, bilan = {}, ""
    if pacman:
        rejet = 100 * (1 - len(reference) / reglages.n_test)
        premier = [ligne for ligne in lignes if ligne["graine"] == graines[0] and ligne["pas"] == 50]
        taux = {ligne["facteur"]: f"\n{ligne['invalides_pct']:.1f} % invalides" for ligne in premier}
        bilan = f"   ·   Test avec {rejet:.1f} % d’invalides"
    sauver(_exemples(reglages, exemples, taux), "exemples", "Images à 50 pas DDIM",
           f"Graine {graines[0]}   ·   Exemples aléatoires sans filtrage" + bilan)

    figure, (generation, apprentissage) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    _courbe(generation, reglages, groupes, "temps_ms", "Génération avec décodage (ms / image)")
    generation.legend()
    indices = np.arange(len(reglages.facteurs))
    for i, (cle, nom) in enumerate([("autoencodeur_s", "Autoencodeur"), ("unet_s", "U-Net")]):
        mesures = [_statistiques([ligne[cle] for ligne in groupes[f, reglages.pas[0]]]) for f in reglages.facteurs]
        moyennes, ecarts = zip(*mesures)
        apprentissage.bar(indices + (i - 0.5) * 0.36, moyennes, 0.36, yerr=ecarts,
                          capsize=3, label=nom, color=[ENCRE, "#6390ce"][i])
    apprentissage.set_xticks(indices, [f"f = {f}" for f in reglages.facteurs])
    apprentissage.set_title("Entraînement par réseau (s)")
    apprentissage.legend()
    note_temps = resume + bilan
    if pacman:
        note_temps += "\nInvalides (%)    " + " / ".join(map(str, reglages.pas)) + " pas"
        for f in reglages.facteurs:
            rejets = [np.mean([ligne["invalides_pct"] for ligne in groupes[f, p]]) for p in reglages.pas]
            note_temps += f"      f = {f}    " + " / ".join(f"{r:.1f}" for r in rejets)
    sauver(figure, "temps", "Temps de calcul", note_temps)

    facteurs = [f for f in reglages.facteurs if f != 1]
    figure = _ecarts_test(reglages, groupes, facteurs, temoin)
    if pacman:
        effectif = f"{reglages.n_generations:,}".replace(",", " ")
        sauver(figure, "qualite", "Pac-Man   ·   Écarts au test",
               f"{resume}   ·   {effectif} images par génération   ·   "
               "SW1 sur toutes les images   ·   Centres des formes valides uniquement")
    else:
        sauver(figure, "qualite", "Écarts au jeu de test",
               f"{resume}   ·   {reglages.n_generations} images par génération   ·   "
               "Validation contre test en pointillés   ·   Plus bas = plus proche du test")
        return

    figure, axes = plt.subplots(1, 3 if facteurs else 2, figsize=(14, 5), layout="constrained")
    if facteurs:
        _reconstruction(axes[0], reglages, groupes, facteurs)

    moyenne, covariance = axes[-2:]
    _courbe(moyenne, reglages, groupes, "erreur_moyenne_px", "Moyenne des centres · distance (px)", temoin=temoin)
    _courbe(covariance, reglages, groupes, "erreur_covariance_px2", "Covariance · norme de Frobenius (px²)", temoin=temoin)
    moyenne.legend(ncols=2, fontsize=9)
    sauver(figure, "erreurs", "Reconstruction et erreurs sur la distribution des centres",
           note_temps + "\nMSE sur tout le test   ·   Centres (x, y) des formes valides uniquement")

    distributions = [(f"Test · {len(reference)} valides\n{rejet:.1f} % invalides",
                      ENCRE, [reference] if len(reference) else [])]
    for f in reglages.facteurs:
        moyenne, ecart = _statistiques([ligne["invalides_pct"] for ligne in groupes[f, 50]])
        incertitude = f" ± {ecart:.1f}" if len(graines) > 1 else ""
        jeux = [formes[f, g] for g in graines if len(formes[f, g])]
        effectif = sum(map(len, jeux))
        titre = f"f = {f} · {effectif} valides\n{moyenne:.1f}{incertitude} % invalides"
        distributions.append((titre, COULEURS[f], jeux))
    note = resume + "   ·   Distributions sur les graines ayant des formes valides"
    sauver(_centres(distributions, reglages.centres), "centres", "Positions à 50 pas DDIM", note)
    sauver(_geometrie(distributions, reglages), "geometrie", "Rayons et orientations à 50 pas DDIM",
           note + "\nAngles en % par secteur de 15°   ·   Lois cibles en pointillés")

    for selon_temps in (False, True):
        figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True)
        for axe, (cle, titre) in zip(axes.flat, QUALITE.items()):
            _courbe(axe, reglages, groupes, cle, titre, selon_temps, temoin)
        if selon_temps:
            # Les temps des petits latents se superposent sur une échelle linéaire.
            gauche, droite = axes[0, 0].dataLim.intervalx
            if gauche > 0 and droite / gauche > 20:
                axes[0, 0].set_xscale("log")
                axes[0, 0].xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
                axes[0, 0].xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
                for axe in axes.flat:
                    axe.set_xlabel("Temps par image (ms, échelle logarithmique)")
        validite = axes[0, 0]
        validite.legend(ncols=2, loc="center" if reglages.essai else "best", borderaxespad=1.4)
        validite.secondary_yaxis("right", functions=(_complement, _complement)).set_ylabel("Invalides (%)")
        for axe in axes[0]:
            axe.tick_params(labelbottom=True)
        nom = "temps" if selon_temps else "pas"
        critere = "le temps de génération, décodage inclus" if selon_temps else "le nombre de pas DDIM"
        sauver(figure, f"qualite_{nom}", f"Qualité selon {critere}", note + bilan)
