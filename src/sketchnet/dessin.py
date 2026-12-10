"""Conversion et affichage d'un dessin.

Les outils de regard : tout le reste du projet s'en sert pour vérifier ce qui se passe.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SIZE = 28
NUANCES = " .:-=+*#%@"


def en_image(ligne: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Une ligne de size*size valeurs 0-255 vers une image (size, size) en float32 0-1.

    """
    return ligne.reshape(size, size).astype(np.float32) / 255


def apercu_texte(img: np.ndarray, nuances: str = NUANCES) -> str:
    """Le dessin en caractères, une ligne de texte par ligne de pixels.

    Chaque pixel devient un caractère de `nuances`, du plus clair au plus dense :
    une valeur de 0 donne nuances[0], une valeur de 1 donne le dernier caractère.

    """
    indices = np.round(img * (len(nuances) - 1)).astype(int)
    indices = np.clip(indices, 0, len(nuances) - 1)
    return "\n".join("".join(nuances[i] for i in rangee) for rangee in indices)


def planche(images: list[np.ndarray], titres: list[str], chemin: str | Path,
            colonnes: int = 8) -> Path:
    """Enregistre une grille d'images en PNG et renvoie le chemin.

    matplotlib, `imshow(img, cmap="gray")`, axes masqués, titres en petit.

    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chemin = Path(chemin)
    lignes = -(-len(images) // colonnes)
    fig, axes = plt.subplots(lignes, colonnes, figsize=(colonnes * 1.3, lignes * 1.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, titre in zip(axes.ravel(), images, titres):
        ax.imshow(img, cmap="gray")
        ax.set_title(titre, fontsize=7)
    fig.subplots_adjust(hspace=0.45)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=100)
    plt.close(fig)
    return chemin
