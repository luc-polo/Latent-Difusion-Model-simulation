"""Mêmes réseaux pour les deux jeux. Seul le facteur change la compression."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _etage(couche, entree, sortie):
    """Divise ou multiplie le côté par deux selon le sens de la convolution."""
    return nn.Sequential(
        couche(entree, sortie, 4, stride=2, padding=1), nn.GroupNorm(8, sortie), nn.SiLU()
    )


class Autoencodeur(nn.Module):
    """Un canal latent par position, décrit par sa moyenne et sa log-variance."""

    def __init__(self, facteur):
        super().__init__()
        if facteur not in (2, 4):
            raise ValueError("L'autoencodeur exige un facteur 2 ou 4.")
        self.facteur = facteur
        canaux = 32 if facteur == 2 else 64
        self.encodeur = nn.Sequential(
            _etage(nn.Conv2d, 1, 32),
            _etage(nn.Conv2d, 32, 64) if facteur == 4 else nn.Identity(),
            nn.Conv2d(canaux, canaux, 3, padding=1), nn.GroupNorm(8, canaux), nn.SiLU(),
            nn.Conv2d(canaux, 2, 3, padding=1),
        )
        self.decodeur = nn.Sequential(
            nn.Conv2d(1, canaux, 3, padding=1), nn.GroupNorm(8, canaux), nn.SiLU(),
            _etage(nn.ConvTranspose2d, 64, 32) if facteur == 4 else nn.Identity(),
            _etage(nn.ConvTranspose2d, 32, 32),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def encoder(self, images):
        # Le résidu affine une moyenne locale, pour garder les petits motifs.
        residu, log_variance = self.encodeur(images).chunk(2, dim=1)
        moyenne = F.avg_pool2d(images, self.facteur) + residu
        # Un bruit initial faible évite de masquer le signal du premier plan.
        return moyenne, (log_variance - 4).clamp(-20, 10)

    @staticmethod
    def echantillonner(moyenne, log_variance):
        return moyenne + (0.5 * log_variance).exp() * torch.randn_like(moyenne)

    def decoder(self, latents):
        base = F.interpolate(latents, scale_factor=self.facteur, mode="nearest")
        return (base + self.decodeur(latents)).tanh()

    def forward(self, images):
        moyenne, log_variance = self.encoder(images)
        latents = self.echantillonner(moyenne, log_variance)
        return self.decoder(latents), moyenne, log_variance


class BlocResiduel(nn.Module):
    """Ajoute l'information de temps à toutes les positions d'un même canal."""

    def __init__(self, entree, sortie):
        super().__init__()
        self.debut = nn.Sequential(
            nn.GroupNorm(8, entree), nn.SiLU(), nn.Conv2d(entree, sortie, 3, padding=1)
        )
        self.temps = nn.Sequential(nn.SiLU(), nn.Linear(128, sortie))
        self.fin = nn.Sequential(
            nn.GroupNorm(8, sortie), nn.SiLU(), nn.Conv2d(sortie, sortie, 3, padding=1)
        )
        self.raccourci = nn.Identity() if entree == sortie else nn.Conv2d(entree, sortie, 1)

    def forward(self, entree, temps):
        etat = self.debut(entree) + self.temps(temps)[:, :, None, None]
        return self.raccourci(entree) + self.fin(etat)


class UNet(nn.Module):
    """Prédit le bruit sur une grille de 32, 16 ou 8 pixels de côté."""

    def __init__(self):
        super().__init__()
        frequences = torch.exp(-math.log(10_000) * torch.arange(16) / 15)
        self.register_buffer("frequences", frequences)
        self.temps = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128))
        self.entree = nn.Conv2d(1, 32, 3, padding=1)
        self.haut = BlocResiduel(32, 32)
        self.reduction_1 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.milieu = BlocResiduel(64, 64)
        self.reduction_2 = nn.Conv2d(64, 128, 4, stride=2, padding=1)
        self.fond = BlocResiduel(128, 128)
        self.remontee_2 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)
        self.retour_2 = BlocResiduel(128, 64)
        self.remontee_1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.retour_1 = BlocResiduel(64, 32)
        self.sortie = nn.Sequential(nn.GroupNorm(8, 32), nn.SiLU(), nn.Conv2d(32, 1, 3, padding=1))

    def forward(self, images_bruitees, temps):
        angles = temps[:, None] * self.frequences
        codage = self.temps(torch.cat((angles.sin(), angles.cos()), dim=1))
        haut = self.haut(self.entree(images_bruitees), codage)
        milieu = self.milieu(self.reduction_1(haut), codage)
        fond = self.fond(self.reduction_2(milieu), codage)
        # Récupérer les détails de chaque résolution lors de la remontée.
        etat = self.retour_2(torch.cat((self.remontee_2(fond), milieu), dim=1), codage)
        etat = self.retour_1(torch.cat((self.remontee_1(etat), haut), dim=1), codage)
        # Aux niveaux très bruités, l'entrée approche déjà le bruit à prédire.
        return images_bruitees + self.sortie(etat)


def construire(facteur):
    # À graine égale, le U-Net commence avec les mêmes poids pour chaque facteur.
    unet = UNet()
    return (None if facteur == 1 else Autoencodeur(facteur)), unet
