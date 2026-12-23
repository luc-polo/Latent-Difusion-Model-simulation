import pytest
import torch
from torch.nn import functional as F

from diffusion.modeles import construire


def verifier_gradients(reseau):
    for nom, parametre in reseau.named_parameters():
        assert parametre.grad is not None, nom
        assert torch.isfinite(parametre.grad).all(), nom


@pytest.mark.parametrize("facteur", (1, 2, 4, 6, 8))
def test_dimensions_et_retropropagation(facteur):
    autoencodeur, unet = construire(facteur)
    images = torch.randn(2, 1, 32, 32).tanh()
    cote = 6 if facteur == 6 else 32 // facteur
    forme = (2, 1, cote, cote)
    if facteur == 1:
        assert autoencodeur is None
    else:
        reconstruction, moyenne, log_variance = autoencodeur(images)
        assert reconstruction.shape == images.shape
        assert moyenne.shape == log_variance.shape == forme
        F.l1_loss(reconstruction, images).backward()
        verifier_gradients(autoencodeur)

    niveaux = []
    for bloc in (unet.haut, unet.milieu, unet.fond):
        bloc.register_forward_hook(lambda module, entrees, sortie: niveaux.append(sortie.shape))
    prediction = unet(torch.randn(forme), torch.tensor([0, 999]))
    assert prediction.shape == forme
    # Avec f = 6 ou 8, la grille atteint 1 × 1 au fond du U-Net.
    assert niveaux == [(2, 32 * d, cote // d, cote // d) for d in (1, 2, 4)]
    F.mse_loss(prediction, torch.randn(forme)).backward()
    verifier_gradients(unet)


def test_meme_unet_pour_tous_les_facteurs():
    def initialiser(facteur):
        torch.manual_seed(0)
        _, unet = construire(facteur)
        return unet

    reference = initialiser(1)
    for facteur in (2, 4, 6, 8):
        unet = initialiser(facteur)
        assert type(unet) is type(reference)
        assert repr(unet) == repr(reference)
        torch.testing.assert_close(unet.state_dict(), reference.state_dict(), rtol=0, atol=0)
